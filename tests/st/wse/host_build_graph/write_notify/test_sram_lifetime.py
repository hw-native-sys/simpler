# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Verify storage reuse in the presence of early Tensor notifications."""

import json
import os
from contextlib import ExitStack
from pathlib import Path

import pytest
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import DataType, RunPreparationRefused

from tests.st.wse.host_build_graph import scene_helpers as scenes
from tests.st.wse.host_build_graph.scene_helpers import build_callable, byte_args, capture_config

pytestmark = [pytest.mark.platforms(["wsesim"]), pytest.mark.runtime("host_build_graph"), pytest.mark.device_count(1)]


def test_notify_lifetime(tmp_path, st_platform, st_device_ids, capfd):
    """A shared Push source can be overwritten only after both sends are ordered."""
    program = build_callable(
        st_platform,
        Path(__file__).parent / "kernels",
        "notify_lifetime.cpp",
        [D.IN, D.OUT, D.OUT, D.OUT, D.SCALAR],
        [
            ("copy.cpp", [D.IN, D.OUT]),
            ("split_writer.cpp", [D.IN, D.OUT, D.SCALAR, D.SCALAR]),
            ("slot_writer.cpp", [D.IN, D.IN, D.OUT, D.SCALAR, D.SCALAR]),
        ],
        pools=((0, 1540), (1, 4), (3, 4)),
    )
    with scenes.dma_worker(st_platform, st_device_ids[0], gated=False) as (worker, _):
        handle = worker.register(program)
        memory = worker.device_memory()
        bufs = [memory.alloc_local([core], shape=(512,), dtype=DataType.UINT8)[0] for core in (2, 1, 3, 0)]
        data = bytearray(i % 251 for i in range(512))
        worker.copy_to(bufs[0], data)
        # A reader in the replacement Task itself keeps both buffers live.
        with pytest.raises(RunPreparationRefused):
            worker.submit(handle, byte_args(bufs, 4)).wait(timeout=60)
        assert "WSE SRAM exhausted Core 0" in capfd.readouterr().err
        assert not worker._run_local_allocations
        # The local calendar can order either missing fanin under pressure.
        for mode in range(4):
            worker.submit(handle, byte_args(bufs, mode), capture_config(tmp_path)).wait(timeout=60)
            for addr, expected in zip(bufs[1:], (data, data, bytearray(v ^ 2 for v in data))):
                actual = bytearray(512)
                worker.copy_from(actual, addr)
                assert actual == expected

        mem = json.loads((tmp_path / "wse_sram.json").read_bytes())
        old, new = [r for r in mem["intermediates"] if not r["landing"]]
        assert old["address"] == new["address"] and new["reused_from"] == [old["storage_id"]]
        assert old["last_task"] == 3 and new["first_task"] == 4 and new["peak"] == 1536

        _, *events = map(json.loads, (tmp_path / "wse_events.jsonl").read_text().splitlines())
        (started,) = [e["seq"] for e in events if e["task"] == 4 and e["kind"] == 4]
        for task in (2, 3):
            (returned,) = [e["seq"] for e in events if e["task"] == task and e["kind"] == 36]
            assert returned < started

        cal = json.loads((tmp_path / "calendar.json").read_bytes())
        assert set(cal["waits"][4]) == {2, 3}
        writer = next(row for row in cal["cores"][0] if row["task"] == 4)
        assert not writer["sync_waits"] and not cal["sync_words"]
        memory.free_local(bufs)


def test_managed_landing_slots(tmp_path, st_platform, st_device_ids):
    """Completion dependencies cannot make distinct receiving slots alias."""
    program = build_callable(
        st_platform,
        Path(__file__).parent / "kernels",
        "landing_slots.cpp",
        [D.IN, D.OUT, D.SCALAR],
        [("split_writer.cpp", [D.IN, D.OUT, D.SCALAR, D.SCALAR]), ("copy.cpp", [D.IN, D.OUT])],
        pools=((0, 1544),),
    )
    with scenes.dma_worker(st_platform, st_device_ids[0], gated=False) as (worker, _):
        handle = worker.register(program)
        memory = worker.device_memory()
        src, out = [memory.alloc_local([c], shape=(512,), dtype=DataType.UINT8)[0] for c in (2, 0)]
        data = bytearray(i % 251 for i in range(512))
        worker.copy_to(src, data)
        for mode in (0, 1):
            args = byte_args([src, out], mode)
            worker.copy_to(out, bytearray(512))
            worker.submit(handle, args, capture_config(tmp_path)).wait(timeout=60)
            actual = bytearray(512)
            worker.copy_from(actual, out)
            assert actual == data
            roots = json.loads((tmp_path / "wse_sram.json").read_bytes())["intermediates"]
            assert all(root["landing"] and not root["reused_from"] for root in roots)
            assert sorted(root["offset"] for root in roots) == [0, 1024]
        memory.free_local([src, out])


def test_preserve_task_layout(tmp_path, st_platform, st_device_ids):
    """An extra A -> B proof must not displace the two-slot A/C and D/B assignment."""
    program = build_callable(
        st_platform,
        Path(__file__).parent / "kernels",
        "task_layout.cpp",
        [D.IN, D.IN],
        [("copy.cpp", [D.IN, D.OUT]), ("split_writer.cpp", [D.IN, D.OUT, D.SCALAR, D.SCALAR])],
        pools=((0, 2564),),
    )
    with scenes.dma_worker(st_platform, st_device_ids[0], gated=False) as (worker, _):
        handle = worker.register(program)
        memory = worker.device_memory()
        source = memory.alloc_local([0, 2], shape=(512,), dtype=DataType.UINT8)
        args = byte_args(source, inputs=2)
        worker.copy_to(source[1], bytearray([42] * 512))
        worker.copy_to(source[0], bytearray(512))
        worker.submit(handle, args, capture_config(tmp_path)).wait(timeout=60)
        mem = json.loads((tmp_path / "wse_sram.json").read_bytes())
        roots = [r for r in mem["intermediates"] if not r["landing"]]
        a, b, c, d = [r["offset"] for r in roots]
        assert a == c and d == b and a != b
        assert all(r["peak"] == 2560 for r in roots)
        assert "releases" not in json.loads((tmp_path / "calendar.json").read_bytes())
        memory.free_local(source)


@pytest.mark.parametrize("capacity", [2564, 1540])
@pytest.mark.parametrize("side_read", [False, True], ids=["chain", "side-read"])
def test_copy_chain_layout(tmp_path, st_platform, st_device_ids, capacity, side_read, capfd):
    """Two local slots suffice even when A has a second reader before C is written."""
    program = build_callable(
        st_platform,
        Path(__file__).parent / "kernels",
        "copy_chain.cpp",
        [D.IN, D.OUT, D.SCALAR],
        [("copy.cpp", [D.IN, D.OUT]), ("split_writer.cpp", [D.IN, D.OUT, D.SCALAR, D.SCALAR])],
        pools=((0, capacity),),
    )
    with scenes.dma_worker(st_platform, st_device_ids[0], gated=False) as (worker, _):
        handle = worker.register(program)
        memory = worker.device_memory()
        src = memory.alloc_local([2], shape=(512,), dtype=DataType.UINT8)[0]
        dst = memory.alloc_local([0], shape=(1024 if side_read else 512,), dtype=DataType.UINT8)[0]
        waits = [[], [], [1], [1], [2], [4], [5]] if side_read else [[], [], [1], [2], [3], [4]]
        for reordered in (0, 1):
            data = bytearray((i + reordered) % 251 for i in range(512))
            worker.copy_to(src, data)
            args = byte_args([src, dst], reordered)
            if capacity == 1540:
                with pytest.raises(RunPreparationRefused):
                    worker.submit(handle, args).wait(timeout=60)
                assert "WSE SRAM exhausted Core 0" in capfd.readouterr().err
                continue
            worker.submit(handle, args, capture_config(tmp_path)).wait(timeout=60)
            actual = bytearray(dst.nbytes)
            worker.copy_from(actual, dst)
            assert actual == (data * 2 if side_read else data)
            roots = json.loads((tmp_path / "wse_sram.json").read_bytes())["intermediates"]
            a, b, c, d = sorted((r for r in roots if not r["landing"]), key=lambda r: r["first_task"])
            assert a["offset"] == c["offset"] != b["offset"] == d["offset"]
            assert a["peak"] == 2560
            calendar = json.loads((tmp_path / "calendar.json").read_bytes())
            assert calendar["waits"] == waits
            if side_read:
                # A and C hold identical bytes, so the output cannot expose a premature overwrite.
                order = [row["task"] for row in calendar["cores"][0]]
                assert order.index(3) < order.index(4)
            assert "releases" not in calendar
        memory.free_local([src, dst])


@pytest.mark.parametrize("ordered, capacity", [(False, 640), (False, 1544), (True, 1544)])
def test_landing_chain(tmp_path, st_platform, st_device_ids, ordered, capacity, capfd):
    """A and C are distinct landing slots even if their lifetimes could be serialized."""
    program = build_callable(
        st_platform,
        Path(__file__).parent / "kernels",
        "landing_chain.cpp",
        [D.IN] * 3 + [D.OUT] * 4 + [D.SCALAR] * 5,
        [
            ("split_writer.cpp", [D.IN, D.OUT, D.SCALAR, D.SCALAR]),
            ("slot_writer.cpp", [D.IN, D.IN, D.OUT, D.SCALAR, D.SCALAR]),
            ("copy.cpp", [D.IN, D.OUT]),
        ],
        pools=((0, capacity), (1, 640)),
    )
    with ExitStack() as stack:
        gates = (*os.pipe(), *os.pipe())
        for fd in gates:
            stack.callback(os.close, fd)
        worker, _ = stack.enter_context(scenes.dma_worker(st_platform, st_device_ids[0], gated=False))
        handle = worker.register(program)
        memory = worker.device_memory()
        bufs = [
            memory.alloc_local([c], shape=(1024 if i == 3 else 512,), dtype=DataType.UINT8)[0]
            for i, c in enumerate((2, 1, 3, 0, 2, 1, 0))
        ]
        for run in range(2):
            args = byte_args(bufs, *gates, int(ordered), inputs=3)
            data = [bytearray([value + run] * 512) for value in (11, 42, 73)]
            for addr, payload in zip(bufs[:3], data):
                worker.copy_to(addr, payload)
            if capacity == 640:
                with pytest.raises(RunPreparationRefused):
                    worker.submit(handle, args).wait(timeout=60)
                assert "WSE SRAM exhausted Core 0" in capfd.readouterr().err
                memory.free_local(bufs)
                return
            config = () if run else (capture_config(tmp_path),)
            worker.submit(handle, args, *config).wait(timeout=60)
            for addr, expected in zip(bufs[3:], (data[0] * 2, data[2], data[0], data[1])):
                actual = bytearray(len(expected))
                worker.copy_from(actual, addr)
                assert actual == expected
        memory.free_local(bufs)

    mem = json.loads((tmp_path / "wse_sram.json").read_bytes())
    a, c = (r for r in mem["intermediates"] if r["core"] == 0)
    assert a["address"] + a["reserved"] <= c["address"] and c["peak"] == 1536
    assert all(r["landing"] and not r["reused_from"] for r in mem["intermediates"])
    cal = json.loads((tmp_path / "calendar.json").read_bytes())
    assert cal["waits"] == [[], [], [0, 1] if ordered else [], [], []]
    assert "releases" not in cal
    # T1 and T3 each run on a single Core. T2 has Blocks on two Cores.
    words = {w["task_id"]: w for w in cal["sync_words"]}
    assert set(words) == ({0, 1} if ordered else set())
    sync = json.loads((tmp_path / "chip_swimlane_records.json").read_bytes())["calendar_sync"]
    assert not any(e["operation"] == "add" for e in sync)
    assert sorted(e["task_id"] for e in sync if e["operation"] == "store") == ([0, 1] if ordered else [])
    _, *events = map(json.loads, (tmp_path / "wse_events.jsonl").read_text().splitlines())
    for task in range(5):
        (done,) = [r["seq"] for r in events if r["kind"] == 6 and r["task"] == task]
        assert max(r["seq"] for r in events if r["kind"] == 5 and r["task"] == task) < done
    rows = [r for core in cal["cores"] for r in core]
    assert sum(len(r.get("tensor_waits", [])) for r in rows) == 6
    assert sum(r["ready_checks"] for r in rows) == 3


@pytest.mark.parametrize("capacity, tensor_wait", [(1536, False), (1536, True), (512, False)])
def test_output_reuse_group(tmp_path, st_platform, st_device_ids, capacity, tensor_wait):
    """The barrier must precede the first send even with an unrelated Tensor wait."""
    program = build_callable(
        st_platform,
        Path(__file__).parent / "kernels",
        "group_reuse.cpp",
        [D.IN] * 3 + [D.OUT] * 3 + [D.SCALAR],
        [
            ("notify_gate.cpp", [D.SCALAR]),
            ("block_reader.cpp", [D.IN, D.IN, D.OUT, D.SCALAR, D.SCALAR]),
            ("split_writer.cpp", [D.IN, D.OUT, D.SCALAR, D.SCALAR]),
            ("copy.cpp", [D.IN, D.OUT]),
        ],
        pools=((0, capacity), (2, 2048)),
    )
    with scenes.dma_worker(st_platform, st_device_ids[0], gated=False) as (worker, _):
        handle = worker.register(program)
        memory = worker.device_memory()
        bufs = [memory.alloc_local([c], shape=(512,), dtype=DataType.UINT8)[0] for c in (0, 0, 0, 2, 2, 2)]
        args = byte_args(bufs, int(tensor_wait), inputs=3)
        if capacity == 512:
            # A single slot cannot hold both live sources across the Group barrier.
            with pytest.raises(RunPreparationRefused):
                worker.submit(handle, args).wait(timeout=60)
            memory.free_local(bufs)
            return
        for run in range(2):
            data = [bytearray([value + run] * 512) for value in (5, 17, 43)]
            for addr, payload in zip(bufs[:3], data):
                worker.copy_to(addr, payload)
            config = () if run else (capture_config(tmp_path),)
            worker.submit(handle, args, *config).wait(timeout=60)
            for addr, expected in zip(bufs[3:], data):
                actual = bytearray(512)
                worker.copy_from(actual, addr)
                assert actual == expected
        memory.free_local(bufs)
    rows = json.loads((tmp_path / "calendar.json").read_bytes())["cores"][0]
    tasks = [r["task"] for r in rows]
    assert tasks.index(5) < tasks.index(2)


def _reuse_program(platform, capacity):
    return build_callable(
        platform,
        Path(__file__).parent / "kernels",
        "output_reuse.cpp",
        [D.IN] * 3 + [D.OUT] * 3 + [D.SCALAR],
        [("slot_writer.cpp", [D.IN, D.IN, D.OUT, D.SCALAR, D.SCALAR]), ("copy.cpp", [D.IN, D.OUT])],
        pools=((6, capacity), (1, 640)),
    )


def _run_reuse(worker, program, tmp_path, mode, capfd, exhausted):
    handle = worker.register(program)
    memory = worker.device_memory()
    bufs = [memory.alloc_local([c], shape=(512,), dtype=DataType.UINT8)[0] for c in (2, 6, 6, 1, 1, 1)]
    args = byte_args(bufs, mode, inputs=3)
    data = [bytearray([value] * 512) for value in (5, 17, 43)]
    for addr, payload in zip(bufs[:3], data):
        worker.copy_to(addr, payload)
    if exhausted:
        with pytest.raises(RunPreparationRefused):
            worker.submit(handle, args).wait(timeout=60)
        assert "WSE SRAM exhausted Core 6" in capfd.readouterr().err
        memory.free_local(bufs)
        return
    if mode == 1:
        with pytest.raises(RuntimeError):
            worker.submit(handle, args).wait(timeout=60)
        assert "WSE kernel must consume its DMA tickets before returning" in capfd.readouterr().err
        return
    worker.submit(handle, args, capture_config(tmp_path)).wait(timeout=15)
    for addr, expected in zip(bufs[3:], data):
        actual = bytearray(512)
        worker.copy_from(actual, addr)
        assert actual == expected
    memory.free_local(bufs)


@pytest.mark.parametrize("mode,capacity", [(0, 1540), (1, 1540), (-1, 1540), (2, 2564), (-1, 2564), (3, 1536)])
def test_output_reuse_after_dma(tmp_path, st_platform, st_device_ids, capfd, mode, capacity):
    """A delayed send needs two slots. A leaked ticket must fail before reuse."""
    exhausted = mode < 0 and capacity == 1540
    program = _reuse_program(st_platform, capacity)
    with scenes.dma_worker(st_platform, st_device_ids[0], gated=False) as (worker, _):
        _run_reuse(worker, program, tmp_path, mode, capfd, exhausted)
    if exhausted or mode == 1:
        return
    mem = json.loads((tmp_path / "wse_sram.json").read_bytes())
    landing, *work = mem["intermediates"]
    assert landing["landing"] and not landing["reused_from"]
    if mode < 0:
        assert work[0]["address"] != work[1]["address"]
        assert work[2]["address"] in {v["address"] for v in work[:2]}
        return

    cal = json.loads((tmp_path / "calendar.json").read_bytes())
    if mode == 3:
        # The packet and each reuse are protected by Task completion alone.
        assert [sorted(edges) for edges in cal["waits"]] == [[], [0], [1], [0, 2], [3], [0, 4], [5]]
        assert all(not row.get("tensor_waits") for row in cal["cores"][6])
    else:
        assert cal["waits"] == [[], [], [1], [], [2, 3] if mode == 2 else [3], [], [5]]
        assert not cal["sync_words"] and all(not r["sync_waits"] for r in cal["cores"][6])
    assert len({root["address"] for root in work}) == 1
    assert all(not root["landing"] and root["address"] != landing["address"] for root in work)
    _, *events = map(json.loads, (tmp_path / "wse_events.jsonl").read_text().splitlines())
    for task, pe in ((2, 0), (4, 3)):
        reclaimed = next(r for r in events if r["kind"] == 36 and r["task"] == task)
        writer = next(r for r in events if r["kind"] == 4 and r["task"] == task + 1)
        assert reclaimed["pe"] == pe
        assert reclaimed["seq"] < writer["seq"]


def test_local_reuse_with_dma(tmp_path, st_platform, st_device_ids):
    """A synchronous transfer releases its ticket before independent local reuse."""
    program = build_callable(
        st_platform,
        Path(__file__).parent / "kernels",
        "local_reuse.cpp",
        [D.IN, D.OUT, D.OUT],
        [
            ("copy.cpp", [D.IN, D.OUT]),
            ("slot_writer.cpp", [D.IN, D.IN, D.OUT, D.SCALAR, D.SCALAR]),
            ("split_writer.cpp", [D.IN, D.OUT, D.SCALAR, D.SCALAR]),
        ],
        pools=((6, 640), (2, 640)),
    )
    with scenes.dma_worker(st_platform, st_device_ids[0], gated=False) as (worker, _):
        handle = worker.register(program)
        memory = worker.device_memory()
        bufs = [memory.alloc_local([core], shape=(512,), dtype=DataType.UINT8)[0] for core in (6, 2, 2)]
        args = byte_args(bufs)
        data = bytearray([19] * 512)
        worker.copy_to(bufs[0], data)
        worker.submit(handle, args, capture_config(tmp_path)).wait(timeout=15)
        for dst in bufs[1:]:
            actual = bytearray(512)
            worker.copy_from(actual, dst)
            assert actual == data
        memory.free_local(bufs)
    _, *events = map(json.loads, (tmp_path / "wse_events.jsonl").read_text().splitlines())

    def stamp(task, kind):
        (seq,) = [event["seq"] for event in events if event["task"] == task and event["kind"] == kind]
        return seq

    # Core 6 retires its previous row before advancing. No signal or wait is needed.
    cal = json.loads((tmp_path / "calendar.json").read_bytes())
    assert "releases" not in cal
    mem = json.loads((tmp_path / "wse_sram.json").read_bytes())
    first, second = [r for r in mem["intermediates"] if r["core"] == 6]
    assert first["address"] == second["address"] and not cal["waits"][2]
    assert stamp(0, 16) < stamp(0, 36) < stamp(0, 28) < stamp(1, 16) < stamp(1, 5) < stamp(2, 16)
