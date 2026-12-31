# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Repeated DATA_DRIVEN writes reuse one landing slot and cumulative Ready thresholds."""

import json
from pathlib import Path

import pytest
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import DataType, RunPreparationRefused

from tests.st.wse.host_build_graph.scene_helpers import build_callable, byte_args, capture_config, dma_worker

pytestmark = [pytest.mark.platforms(["wsesim"]), pytest.mark.runtime("host_build_graph"), pytest.mark.device_count(1)]


# The first two scenes have room for the payload and exactly one or two counters.
@pytest.mark.parametrize(
    ("modes", "capacity"),
    [([0, 0, 2], 1028), ([1, 1], 1032), ((*range(3, 9), 18), 1032), ((*range(9, 16), 17), 4096), ([16], 1036)],
    ids=["whole", "split", "invalid-views", "closure", "local-prefetch"],
)
def test_tensor_rounds(tmp_path, st_platform, st_device_ids, capfd, drain_host_log, modes, capacity):
    failures = {
        3: "unwritten data-driven WSE Tensor range",
        4: "overlapping data-driven WSE outputs",
        5: "output layout changed between rounds",
        6: "unconsumed WSE Tensor round output",
        7: "WSE Tensor cannot change rounds within a Task",
        8: "cumulative notification threshold overflow",
        10: "reader task=1 block=0 may overlap writer task=2",  # early publication
        11: "reader task=5 block=0 may overlap writer task=6",  # late side reader
        17: "reader task=5 block=0 may overlap writer task=6",  # delayed forwarding DMA
        14: "reader task=1 block=0 may overlap writer task=4",  # unrelated sibling
        18: "open WSE Tensor round",
    }
    program = build_callable(
        st_platform,
        Path(__file__).parent / "kernels",
        "tensor_rounds.cpp",
        [D.IN, D.IN, D.OUT, D.OUT, D.SCALAR],
        [
            ("split_writer.cpp", [D.IN, D.OUT, D.SCALAR, D.SCALAR]),
            ("copy.cpp", [D.IN, D.OUT, D.IN]),
            ("copy.cpp", [D.IN, D.OUT]),
        ],
        pools=((0, capacity), (2, 4096), (3, 128)),
    )
    with dma_worker(st_platform, st_device_ids[0], gated=False) as (worker, _):
        handle = worker.register(program)
        memory = worker.device_memory()
        buffers = [
            memory.alloc_local([c], shape=(n,), dtype=DataType.UINT8)[0]
            for c, n in [(2, 3072), (3, 512), (0, 3584), (3, 512)]
        ]
        worker.copy_to(buffers[1], bytearray(512))
        for run, mode in enumerate(modes):
            data = bytearray((i + run) % 251 for i in range(3072))
            src = buffers[0]
            if mode == 16:
                gm = memory.get_base_addr(memory="global")
                src = gm + (gm.nbytes - len(data))
            worker.copy_to(src, data)
            path = tmp_path / str(run)
            path.mkdir()
            args = byte_args([src, *buffers[1:]], mode, inputs=2)
            if mode in failures:
                with pytest.raises(RunPreparationRefused):
                    worker.submit(handle, args, capture_config(path)).wait(timeout=30)
                assert failures[mode] in drain_host_log(capfd)
                assert not (path / "wse_events.jsonl").exists()
                continue
            worker.submit(handle, args, capture_config(path)).wait(timeout=30)
            expected = data[:512] if 9 <= mode < 16 else data + (data[1024:1536] if mode == 1 else b"")
            actual = bytearray(len(expected))
            worker.copy_from(actual, buffers[2])
            assert actual == expected
            if mode in (12, 13):
                worker.copy_from(actual, buffers[3])
                assert actual == expected
            _check_rounds(path, mode)
        memory.free_local(buffers)


def _check_rounds(path, mode):
    cal = json.loads((path / "calendar.json").read_text())
    mem = json.loads((path / "wse_sram.json").read_text())
    counters = {p["core"]: p["counter_values"] for p in mem["hbg_pools"]}
    rows = cal["cores"][0]
    if mode == 16:
        # Three independent GM prefetches fit one payload plus three Ready counters.
        assert counters[0] == [1024] * 3
        assert len(mem["intermediates"]) == 3
        assert all(not r["landing"] and r["offset"] == 0 for r in mem["intermediates"])
        return
    if mode >= 9:
        assert [w for w in cal["waits"] if w] == ([[2]] if mode == 13 else [])
        if mode != 13:
            assert not cal["sync_words"]
        if mode == 12:
            # The copy kernel retires before the local feedback writer, without a Task wait.
            order = [row["task"] for row in rows]
            assert order.index(2) < order.index(4)
        if mode == 9:
            assert len(mem["intermediates"]) == 4
            assert counters[0] == counters[2] == [512 * 40] * 2
        return
    (root,) = mem["intermediates"]
    assert root["landing"] and root["peak"] == 1024
    if mode == 2:
        # Only the first part of each rewrite waits for the previous reader.
        assert cal["waits"] == [[], [], [], [2], [], [], [5], [], []]
        assert [row["task"] for row in cal["cores"][2]] == [0, 1, 3, 4, 6, 7]
    count = 2 if mode == 1 else 1
    assert counters[0] == [3072 // count] * count
    assert all(not cal["waits"][row["task"]] for row in rows)
    whole = [row["tensor_waits"] for row in rows if len(row["tensor_waits"]) == 2]
    assert len(whole) == 3
    for r, waits in enumerate(whole, 1):
        assert {w["counter_id"] for w in waits} == set(range(count))
        assert {w["target"] for w in waits} == {1024 * r // count}
    assert sum(row["ready_checks"] for row in rows) == 3 * count


@pytest.mark.parametrize("payload", [2176, 2560, 3200, 4096])
@pytest.mark.parametrize(
    "mode", range(5), ids=["local", "remote-after-copy", "remote-unordered", "copy-after-read", "writer-unordered"]
)
def test_round_order_with_dma(tmp_path, st_platform, st_device_ids, payload, mode, capfd, drain_host_log):
    """A smaller payload peak must not suppress a necessary local calendar retry."""
    writer_side = mode in (3, 4)
    work_core = 2 if writer_side else 0
    program = build_callable(
        st_platform,
        Path(__file__).parent / "kernels",
        "round_heap.cpp",
        [D.IN, D.IN, D.OUT, D.OUT, D.OUT, D.SCALAR],
        [("copy.cpp", [D.IN, D.OUT]), ("split_writer.cpp", [D.IN, D.OUT, D.SCALAR, D.SCALAR])],
        pools=((0, 516), (2, payload)) if writer_side else ((0, payload + 4), (2, 8)),
    )
    with dma_worker(st_platform, st_device_ids[0], gated=False) as (worker, _):
        handle = worker.register(program)
        memory = worker.device_memory()
        outputs = memory.alloc_local([0, 1 if writer_side else 2], shape=(1024,), dtype=DataType.UINT8)
        source, aux, copied = [
            memory.alloc_local([c], shape=(1024,), dtype=DataType.UINT8)[0] for c in (2, work_core, work_core)
        ]
        if mode == 0:
            gm = memory.get_base_addr(memory="global")
            src = gm + (gm.nbytes - 1024)
        else:
            src = source
        data = bytearray(i % 251 for i in range(1024))
        worker.copy_to(src, data)
        worker.copy_to(aux, data[::-1])
        args = byte_args([src, aux, *outputs, copied], mode, inputs=2)
        if mode in (2, 4):
            with pytest.raises(RunPreparationRefused):
                worker.submit(handle, args, capture_config(tmp_path)).wait(timeout=30)
            assert "reader task=1 block=0 may overlap writer task=3" in drain_host_log(capfd)
            assert not (tmp_path / "wse_events.jsonl").exists()
            memory.free_local([source, aux, copied, *outputs])
            return
        worker.submit(handle, args, capture_config(tmp_path)).wait(timeout=30)
        actual = bytearray(1024)
        for output in outputs:
            worker.copy_from(actual, output)
            assert actual == data
        if mode:
            worker.copy_from(actual, copied)
            assert actual == data[::-1]
        memory.free_local([source, aux, copied, *outputs])
    cal = json.loads((tmp_path / "calendar.json").read_bytes())
    rows = cal["cores"][0]
    if writer_side:
        assert [row["task"] for row in rows] == [1, 4]
        assert [row["task"] for row in cal["cores"][2]] == [0, 2, 3, 5, 6, 7, 8, 9]
        assert cal["waits"][:6] == [[], [], [1], [0], [], [4]]
    elif mode:
        assert [row["task"] for row in rows] == [1, 2, 4, 5, 6, 7, 8, 9]
        assert cal["waits"][:5] == [[], [], [], [2], []]
    else:
        assert [row["task"] for row in rows] == list(range(9))
        assert cal["waits"][:4] == [[], [], [], []]
    assert [(w["counter_id"], w["target"]) for row in rows for w in row.get("tensor_waits", [])] == [
        (0, 512),
        (0, 1024),
    ]
    mem = json.loads((tmp_path / "wse_sram.json").read_bytes())
    assert next(p["counter_values"] for p in mem["hbg_pools"] if p["core"] == 0) == [1024]
    peaks = {(r["core"], r["peak"]) for r in mem["intermediates"]}
    assert peaks == ({(0, 512), (2, 2176)} if writer_side else {(0, 2176)})
    assert len({r["address"] for r in mem["intermediates"][-2:]}) == 1


@pytest.mark.parametrize("rounds", [False, True], ids=["shared-slot", "second-round"])
@pytest.mark.parametrize("path", range(3), ids=["reader", "either", "both"])
def test_round_overlap(tmp_path, st_platform, st_device_ids, rounds, path):
    """Ordering X must preserve an independent read before a delayed write on the writer Core."""
    program = build_callable(
        st_platform,
        Path(__file__).parent / "kernels",
        "round_overlap.cpp",
        [D.IN] * 3 + [D.OUT] * 2 + [D.SCALAR] * 2,
        [("copy.cpp", [D.IN, D.OUT]), ("split_writer.cpp", [D.IN, D.OUT, D.SCALAR, D.SCALAR])],
        pools=((0, 516), (2, 516 if rounds else 1024)),
    )
    with dma_worker(st_platform, st_device_ids[0], gated=False) as (worker, _):
        handle = worker.register(program)
        memory = worker.device_memory()
        src, aux, out, other = [
            memory.alloc_local([core], shape=(size,), dtype=DataType.UINT8)[0]
            for core, size in ((2, 2048), (0, 1024), (0, 2048), (2, 2048))
        ]
        gm = memory.get_base_addr(memory="global")
        seed = gm + (gm.nbytes - 512)
        data = bytearray(i % 251 for i in range(2048))
        side = data[1024:][::-1]
        worker.copy_to(src, data)
        worker.copy_to(aux, side)
        worker.copy_to(seed, data[:512])
        args = byte_args([src, aux, seed, out, other], int(rounds), path, inputs=3)
        worker.submit(handle, args, capture_config(tmp_path)).wait(timeout=30)
        actual = bytearray(2048)
        worker.copy_from(actual, out)
        assert actual == data[:1024] + side
        worker.copy_from(actual, other)
        assert actual == (data[:512] + side[:512] + data[1024:] if rounds else data)
        memory.free_local([src, aux, out, other])
    cal = json.loads((tmp_path / "calendar.json").read_bytes())
    order = [r["task"] for r in cal["cores"][2]]
    assert order.index(8) < order.index(7)
    if path == 2:
        # The T2 to T3 edge carries completion across Cores. Both ends need a local order.
        assert cal["waits"][2:5] == [[], [2], [0]]
        assert [r["task"] for r in cal["cores"][0]][:2] == [1, 2]
        assert order.index(3) < order.index(4)
    else:
        assert cal["waits"][2:5] == [[1] if path else [], [], [0, 3]]
    mem = json.loads((tmp_path / "wse_sram.json").read_bytes())
    roots = [r for r in mem["intermediates"] if r["core"] == 2]
    assert {r["peak"] for r in roots} == {512 if rounds else 1024}
    assert len(roots) == (1 if rounds else 2)
    assert len({r["address"] for r in roots}) == 1
    if rounds:
        assert next(p["counter_values"] for p in mem["hbg_pools"] if p["core"] == 2) == [1024]
