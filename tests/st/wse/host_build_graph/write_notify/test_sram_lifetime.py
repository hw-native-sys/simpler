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
from itertools import permutations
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


@pytest.mark.parametrize(
    "capacity, size, modes",
    [(1544, 512, (7, 0, 1, 8)), (520, 1024, (9, 10))],
    ids=["managed", "reuse-after-read"],
)
def test_managed_landing_slots(tmp_path, st_platform, st_device_ids, capfd, drain_host_log, capacity, size, modes):
    """Remote writes can share SRAM once all old reads and writes have completed."""
    program = build_callable(
        st_platform,
        Path(__file__).parent / "kernels",
        "landing_slots.cpp",
        [D.IN, D.OUT, D.SCALAR],
        [
            ("split_writer.cpp", [D.IN, D.OUT, D.SCALAR, D.SCALAR]),
            ("copy.cpp", [D.IN, D.OUT]),
            ("notify_producer.cpp", [D.IN, D.OUT, D.OUT, D.SCALAR, D.SCALAR]),
        ],
        pools=((0, capacity),),
    )
    with scenes.dma_worker(st_platform, st_device_ids[0], gated=False) as (worker, _):
        handle = worker.register(program)
        memory = worker.device_memory()
        src, out = [memory.alloc_local([c], shape=(size,), dtype=DataType.UINT8)[0] for c in (2, 0)]
        data = bytearray(i % 251 for i in range(size))
        worker.copy_to(src, data)
        for mode in modes:
            args = byte_args([src, out], mode)
            if mode in (7, 9):
                with pytest.raises(RunPreparationRefused, match=r"prepare_native_run failed with code -5\b"):
                    worker.submit(handle, args).wait(timeout=60)
                error = drain_host_log(capfd)
                assert "WSE SRAM exhausted Core 0" in error
                if mode == 9:
                    assert "lower_bound=512 reason=no-fitting-layout" in error
                continue
            worker.copy_to(out, bytearray(size))
            worker.submit(handle, args, capture_config(tmp_path)).wait(timeout=60)
            actual = bytearray(size)
            worker.copy_from(actual, out)
            assert actual == data
            roots = json.loads((tmp_path / "wse_sram.json").read_bytes())["intermediates"]
            if mode == 8:
                packet, tmp = roots
                assert packet["landing"] and not tmp["landing"]
                assert packet["address"] == tmp["address"] and tmp["peak"] == 1024
                continue
            a, b = roots
            assert a["landing"] and b["landing"] and a["address"] == b["address"]
            assert b["reused_from"] == [a["storage_id"]] and b["peak"] == 512
            if mode == 10:
                cal = json.loads((tmp_path / "calendar.json").read_bytes())
                assert cal["waits"] == [[], [], [1], []]
        memory.free_local([src, out])


def _check_reclaim(events, send, writer):
    reclaimed = next(e for e in events if e["kind"] == 36 and e["task"] == send)
    started = next(e for e in events if e["kind"] == 4 and e["task"] == writer)
    assert reclaimed["seq"] < started["seq"]


@pytest.mark.parametrize("capacity", [512, 1536])
def test_block_reuse(tmp_path, st_platform, st_device_ids, capacity, capfd):
    """The chosen calendar determines reuse, including two Blocks of a single Task."""
    program = build_callable(
        st_platform,
        Path(__file__).parent / "kernels",
        "block_reuse.cpp",
        [D.IN, D.OUT, D.SCALAR],
        [("copy.cpp", [D.IN, D.OUT]), ("block_reader.cpp", [D.IN, D.IN, D.OUT, D.SCALAR, D.SCALAR])],
        pools=((0, capacity), (2, 8)),
    )
    with scenes.dma_worker(st_platform, st_device_ids[0], gated=False) as (worker, _):
        handle = worker.register(program)
        memory = worker.device_memory()
        src, out, remote = [memory.alloc_local([c], shape=(1024,), dtype=DataType.UINT8)[0] for c in (0, 0, 2)]
        for mode in (0, 1, 2, 3):
            dst = remote if mode == 3 else out
            args = byte_args([src, dst], mode)
            if mode == 2 and capacity == 512:
                with pytest.raises(RunPreparationRefused, match=r"prepare_native_run failed with code -5\b"):
                    worker.submit(handle, args).wait(timeout=60)
                assert "WSE SRAM exhausted Core 0" in capfd.readouterr().err
                continue
            data = bytearray((i + mode) % 251 for i in range(1024))
            worker.copy_to(src, data)
            worker.submit(handle, args, capture_config(tmp_path)).wait(timeout=60)
            actual = bytearray(1024)
            worker.copy_from(actual, dst)
            assert actual == data
            cal = json.loads((tmp_path / "calendar.json").read_bytes())
            a, b = json.loads((tmp_path / "wse_sram.json").read_bytes())["intermediates"]
            shared = mode == 1 or capacity == 512
            assert (a["address"] == b["address"]) == shared
            assert b["reused_from"] == ([a["storage_id"]] if shared else [])
            if mode in (1, 2):
                assert cal["waits"] == [[], [0], [1]]
                assert a["last_task"] == b["first_task"] == 1
            else:
                assert cal["waits"] == [[], [0], [], [2]]
                assert [row["task"] for row in cal["cores"][0]] == ([0, 1, 2, 3] if shared else [0, 2, 1, 3])
            if mode == 3 and shared:
                _, *events = map(json.loads, (tmp_path / "wse_events.jsonl").read_text().splitlines())
                _check_reclaim(events, 1, 2)
        memory.free_local([src, out, remote])


@pytest.mark.parametrize(
    "capacity, peak, sizes",
    [
        pytest.param(1792, 1792, (1024, 256, 512), id="tight"),
        pytest.param(4096, 1792, (1024, 256, 512), id="roomy"),
        pytest.param(9344, 9280, (1024, 256, 1024), id="task-bound"),
        pytest.param(9216, 9280, (1024, 256, 1024), id="rejected"),
        pytest.param(10240, 9728, (1024, 384, 384), id="six-sends"),
        pytest.param(2560, 2176, (1152, 512, 512), id="two-sends"),
    ],
)
def test_mixed_size_heap(tmp_path, st_platform, st_device_ids, capfd, capacity, peak, sizes):
    """Compare layouts with mixed buffer sizes and both local and remote copies."""
    six_sends = sizes[1] == 384
    remote = sizes[0] == 1152 or six_sends
    program = build_callable(
        st_platform,
        Path(__file__).parent / "kernels",
        "heap_layout.cpp",
        [D.IN, D.OUT, D.OUT],
        [("copy.cpp", [D.IN, D.OUT])],
        pools=((0, capacity), (2, 128)) if remote else ((0, capacity),),
    )
    with scenes.dma_worker(st_platform, st_device_ids[0], gated=False) as (worker, _):
        handle = worker.register(program)
        memory = worker.device_memory()
        cores = (0, 2, 2) if remote else (0, 0, 0)
        bufs = [memory.alloc_local([c], shape=(n,), dtype=DataType.UINT8)[0] for c, n in zip(cores, sizes)]
        data = bytearray(i % 251 for i in range(sizes[0]))
        worker.copy_to(bufs[0], data)
        if capacity < peak:
            with pytest.raises(RunPreparationRefused):
                worker.submit(handle, byte_args(bufs)).wait(timeout=60)
            error = capfd.readouterr().err
            assert f"available={capacity} peak={peak} " in error
            assert "reason=no-fitting-layout" in error
            assert not worker._run_local_allocations
            memory.free_local(bufs)
            return
        worker.submit(handle, byte_args(bufs), capture_config(tmp_path)).wait(timeout=60)
        end = 768 if six_sends else 1024
        for out, expected in zip(bufs[1:], (data[: sizes[1]], data[end - sizes[2] : end])):
            actual = bytearray(out.nbytes)
            worker.copy_from(actual, out)
            assert actual == expected
        report = json.loads((tmp_path / "wse_sram.json").read_bytes())
        pool = next(p for p in report["hbg_layout"] if p["core"] == 0)
        assert pool["pool_bytes"] == pool["pool_reserved"] == capacity
        assert {r["peak"] for r in report["intermediates"]} == {peak}
        if remote:
            tmp, *copies = report["intermediates"]
            assert all(root["offset"] != tmp["offset"] for root in copies)
        elif sizes[2] == 512:
            cal = json.loads((tmp_path / "calendar.json").read_bytes())
            assert cal["waits"] == [[], [], [1], [0], [3], [2]]
        memory.free_local(bufs)


@pytest.mark.parametrize(
    "count, capacity, size",
    [(3, 2048, 1024), (3, 2052, 512), (4, 1024, 1024), (4, 2048, 1024), (4, 3072, 1024)],
    ids=["two-sends", "small-landing", "chain-too-small", "chain-tight", "chain-roomy"],
)
def test_heap_declaration_order(tmp_path, st_platform, st_device_ids, capfd, drain_host_log, count, capacity, size):
    """The two sends and the four-root copy chain each fit two slots in every declaration order."""
    remote = count == 3
    program = build_callable(
        st_platform,
        Path(__file__).parent / "kernels",
        "heap_order.cpp",
        [D.IN, D.OUT, D.SCALAR, D.SCALAR],
        [("copy.cpp", [D.IN, D.OUT])],
        pools=((0, capacity), (2, 8)),
    )
    with scenes.dma_worker(st_platform, st_device_ids[0], gated=False) as (worker, _):
        handle = worker.register(program)
        memory = worker.device_memory()
        bufs = [
            memory.alloc_local([c], shape=(size,), dtype=DataType.UINT8)[0]
            for c in (2 if size == 512 else 0, 2 if remote else 0)
        ]
        for run, order in enumerate(permutations(range(count))):
            path = tmp_path / str(run)
            path.mkdir()
            data = bytearray((i + run) % 251 for i in range(size))
            worker.copy_to(bufs[0], data)
            key = sum(slot << (2 * i) for i, slot in enumerate(order))
            args = byte_args(bufs, key, count)
            actual = bytearray(size)
            if capacity < 2048:
                sentinel = bytearray([0xA5] * size)
                worker.copy_to(bufs[1], sentinel)
                with pytest.raises(RunPreparationRefused):
                    worker.submit(handle, args, capture_config(path)).wait(timeout=60)
                error = drain_host_log(capfd)
                assert "available=1024 peak=2048 " in error
                assert "lower_bound=2048 reason=capacity" in error
                assert not worker._run_local_allocations and not (path / "wse_events.jsonl").exists()
                worker.copy_from(actual, bufs[1])
                assert actual == sentinel
                continue
            worker.submit(handle, args, capture_config(path)).wait(timeout=60)
            worker.copy_from(actual, bufs[1])
            assert actual == data
            roots = json.loads((path / "wse_sram.json").read_bytes())["intermediates"]
            assert {r["peak"] for r in roots} == {1024 + size}
            if not remote:
                a, b, c, d = (roots[i]["offset"] for i in order)
                assert a == c and b == d and a != b
                cal = json.loads((path / "calendar.json").read_bytes())
                assert cal["waits"] == [[], [0], [1], [2], [3]]
                continue
            tmp, a, b = (roots[i] for i in order)
            assert tmp["landing"] == (size == 512)
            assert tmp["offset"] != a["offset"] == b["offset"]
            _, *events = map(json.loads, (path / "wse_events.jsonl").read_text().splitlines())
            _check_reclaim(events, 2, 3)
        memory.free_local(bufs)


@pytest.mark.parametrize("wide, peak", [(False, 1536), (True, 2560)])
def test_calendar_layout(tmp_path, st_platform, st_device_ids, wide, peak):
    """A remote write follows A. The local outputs share the other slot in calendar order."""
    program = build_callable(
        st_platform,
        Path(__file__).parent / "kernels",
        "task_layout.cpp",
        [D.IN, D.IN, D.SCALAR],
        [("copy.cpp", [D.IN, D.OUT]), ("split_writer.cpp", [D.IN, D.OUT, D.SCALAR, D.SCALAR])],
        pools=((0, peak + 4),),
    )
    with scenes.dma_worker(st_platform, st_device_ids[0], gated=False) as (worker, _):
        handle = worker.register(program)
        memory = worker.device_memory()
        source = memory.alloc_local([0, 2], shape=(512,), dtype=DataType.UINT8)
        args = byte_args(source, int(wide), inputs=2)
        worker.copy_to(source[1], bytearray([42] * 512))
        worker.copy_to(source[0], bytearray(512))
        worker.submit(handle, args, capture_config(tmp_path)).wait(timeout=60)
        mem = json.loads((tmp_path / "wse_sram.json").read_bytes())
        *roots, packet = mem["intermediates"]
        assert packet["landing"] and all(not r["landing"] for r in roots)
        assert len({r["offset"] for r in roots[1:]}) == 1
        for r in roots[1:]:
            assert (
                r["offset"] + r["reserved"] <= packet["offset"] or packet["offset"] + packet["reserved"] <= r["offset"]
            )
        cal = json.loads((tmp_path / "calendar.json").read_bytes())
        if wide:
            assert cal["waits"] == [[], [], [0], [2]]
        else:
            # Both the completion of Task 1 and the Ready from Task 3 are required.
            assert cal["waits"] == [[], [], [0], [0], [1]]
            assert cal["cores"][0][-1]["tensor_waits"]
        assert all(r["peak"] == peak for r in roots)
        assert "releases" not in cal
        memory.free_local(source)


@pytest.mark.parametrize("capacity", [2564, 1540, 516])
@pytest.mark.parametrize("side_read", [False, True], ids=["chain", "side-read"])
def test_copy_chain_layout(tmp_path, st_platform, st_device_ids, capacity, side_read, capfd):
    """B reuses the consumed packet while the remote producer is still running."""
    program = build_callable(
        st_platform,
        Path(__file__).parent / "kernels",
        "copy_chain.cpp",
        [D.IN, D.OUT, D.SCALAR, D.SCALAR, D.SCALAR],
        [
            ("copy.cpp", [D.IN, D.OUT]),
            ("split_writer.cpp", [D.IN, D.OUT, D.SCALAR, D.SCALAR]),
            ("slot_writer.cpp", [D.IN, D.IN, D.OUT, D.SCALAR, D.SCALAR]),
        ],
        pools=((0, capacity),),
    )
    with ExitStack() as stack:
        gate = os.pipe()
        for fd in gate:
            stack.callback(os.close, fd)
        worker, _ = stack.enter_context(scenes.dma_worker(st_platform, st_device_ids[0], gated=False))
        handle = worker.register(program)
        memory = worker.device_memory()
        src = memory.alloc_local([2], shape=(512,), dtype=DataType.UINT8)[0]
        dst = memory.alloc_local([0], shape=(1024 if side_read else 512,), dtype=DataType.UINT8)[0]
        waits = [[], [], [1], [1], [2], [4], [5]] if side_read else [[], [], [1], [2], [3], [4]]
        for reordered in (0, 1):
            data = bytearray((i + reordered) % 251 for i in range(512))
            worker.copy_to(src, data)
            args = byte_args([src, dst], reordered, *gate)
            if capacity == 516:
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
            (packet,) = (r for r in roots if r["landing"])
            assert packet["offset"] == b["offset"] == d["offset"] != a["offset"]
            assert b["reused_from"] == [packet["storage_id"]]
            calendar = json.loads((tmp_path / "calendar.json").read_bytes())
            assert calendar["waits"] == waits
            if side_read and capacity == 2564:
                assert c["offset"] not in (a["offset"], b["offset"]) and c["peak"] == 2560
            else:
                assert a["offset"] == c["offset"] and c["peak"] == 1536
                if side_read:
                    order = [row["task"] for row in calendar["cores"][0]]
                    assert order.index(3) < order.index(4)
            assert "releases" not in calendar
        memory.free_local([src, dst])


@pytest.mark.parametrize("ordered, capacity", [(False, 640), (False, 1544), (True, 1544)])
def test_landing_chain(tmp_path, st_platform, st_device_ids, ordered, capacity, capfd):
    """The forwarding Block can still use A after publishing B. Ready alone cannot allow C to overwrite A."""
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


@pytest.mark.parametrize(
    "capacity, sends, wait_peer, tensor_wait",
    [
        (1536, 3, True, False),
        (1536, 3, True, True),
        (512, 3, True, False),
        (512, 2, False, False),
        (512, 2, True, False),
        (1536, 2, True, False),
        # The first send waits for the barrier. Another writer can reuse its slot.
        pytest.param(2560, 4, True, False, id="alternate-wrap"),
    ],
)
def test_output_reuse_group(tmp_path, st_platform, st_device_ids, capacity, sends, wait_peer, tensor_wait):
    """A send may precede the Group writer unless it waits for the other barrier member."""
    program = build_callable(
        st_platform,
        Path(__file__).parent / "kernels",
        "group_reuse.cpp",
        [D.IN] * sends + [D.OUT] * sends + [D.SCALAR] * 3,
        [
            ("notify_gate.cpp", [D.SCALAR]),
            ("block_reader.cpp", [D.IN, D.IN, D.OUT, D.SCALAR, D.SCALAR]),
            ("split_writer.cpp", [D.IN, D.OUT, D.SCALAR, D.SCALAR]),
            ("copy.cpp", [D.IN, D.OUT]),
        ],
        pools=((0, capacity), (2, 8 if sends == 2 else 2048)),
    )
    with scenes.dma_worker(st_platform, st_device_ids[0], gated=False) as (worker, _):
        handle = worker.register(program)
        memory = worker.device_memory()
        bufs = [memory.alloc_local([c], shape=(512,), dtype=DataType.UINT8)[0] for c in [0] * sends + [2] * sends]
        args = byte_args(bufs, sends, int(wait_peer), int(tensor_wait), inputs=sends)
        if capacity == 512 and wait_peer:
            with pytest.raises(RunPreparationRefused):
                worker.submit(handle, args, capture_config(tmp_path)).wait(timeout=60)
            assert not (tmp_path / "wse_events.jsonl").exists()
            memory.free_local(bufs)
            return
        for run in range(2):
            data = [bytearray([value + run] * 512) for value in (5, 17, 43, 61)[:sends]]
            for addr, payload in zip(bufs[:sends], data):
                worker.copy_to(addr, payload)
            config = () if run else (capture_config(tmp_path),)
            worker.submit(handle, args, *config).wait(timeout=60)
            for addr, expected in zip(bufs[sends:], data):
                actual = bytearray(512)
                worker.copy_from(actual, addr)
                assert actual == expected
        memory.free_local(bufs)
    cal = json.loads((tmp_path / "calendar.json").read_bytes())
    tasks = [row["task"] for row in cal["cores"][0]]
    if wait_peer:
        assert 0 in cal["waits"][2]
        assert tasks.index(2 * sends - 1) < tasks.index(2)
        if sends == 4:
            roots = json.loads((tmp_path / "wse_sram.json").read_bytes())["intermediates"]
            assert roots[0]["address"] != roots[-1]["address"]
            assert roots[0]["address"] in {r["address"] for r in roots[1:3]}
        return
    assert tasks == [1, 2, 3, 4]
    assert cal["waits"] == [[], [], [1], [], [3]]
    a, b = json.loads((tmp_path / "wse_sram.json").read_bytes())["intermediates"]
    assert a["address"] == b["address"] and b["peak"] == 512
    _, *events = map(json.loads, (tmp_path / "wse_events.jsonl").read_text().splitlines())
    _check_reclaim(events, 2, 3)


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


@pytest.mark.parametrize(
    "mode,capacity", [(0, 1540), (1, 1540), (-1, 1540), (2, 1540), (2, 2564), (-1, 2564), (3, 1536), (-2, 1540)]
)
def test_output_reuse_after_dma(tmp_path, st_platform, st_device_ids, capfd, mode, capacity):
    """A delayed send needs two slots. A leaked ticket must fail before reuse."""
    exhausted = mode == -1 and capacity == 1540
    program = _reuse_program(st_platform, capacity)
    with scenes.dma_worker(st_platform, st_device_ids[0], gated=False) as (worker, _):
        _run_reuse(worker, program, tmp_path, mode, capfd, exhausted)
    if exhausted or mode == 1:
        return
    mem = json.loads((tmp_path / "wse_sram.json").read_bytes())
    landing, *work = mem["intermediates"]
    assert landing["landing"] and not landing["reused_from"]
    if mode == -2:
        cal = json.loads((tmp_path / "calendar.json").read_bytes())
        assert [r["task"] for r in cal["cores"][6]] == [1, 3, 2, 4, 5, 6]
        assert len({root["address"] for root in work}) == 1
        _, *events = map(json.loads, (tmp_path / "wse_events.jsonl").read_text().splitlines())
        _check_reclaim(events, 3, 2)
        return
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
    # With space for two outputs, the third writer runs before the second send.
    overlap = mode == 2 and capacity == 2564
    assert work[0]["address"] == work[1]["address"]
    assert (work[1]["address"] != work[2]["address"]) == overlap
    assert all(not root["landing"] and root["address"] != landing["address"] for root in work)
    _, *events = map(json.loads, (tmp_path / "wse_events.jsonl").read_text().splitlines())
    for task, pe in ((2, 0), (4, 3)):
        reclaimed = next(r for r in events if r["kind"] == 36 and r["task"] == task)
        writer = next(r for r in events if r["kind"] == 4 and r["task"] == task + 1)
        assert reclaimed["pe"] == pe
        assert (writer["seq"] < reclaimed["seq"]) == (overlap and task == 4)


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
    assert [row["task"] for row in cal["cores"][6]] == [2, 3, 0, 1]
    assert first["reused_from"] == [second["storage_id"]] and not second["reused_from"]
    assert stamp(2, 5) < stamp(3, 16) < stamp(3, 36) < stamp(0, 16)
    assert stamp(0, 16) < stamp(0, 36) < stamp(0, 28) < stamp(1, 16)
