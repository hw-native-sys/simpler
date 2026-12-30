# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check managed DMA progress alongside a hand-written DMA or an InCore AllToAllV."""

import json
import sys
from pathlib import Path

import pytest
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import DataType, TaskArgs, TensorArgType

from tests.st.wse.host_build_graph import scene_helpers as scenes

pytestmark = [
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
    pytest.mark.skipif(sys.platform != "linux", reason="The DMA copy gate uses Linux LD_PRELOAD"),
]

THREAD_BEGIN, THREAD_END, COMM_SUBMITTED, COMM_ARRIVED, COMM_RELEASED = 16, 17, 29, 30, 31


def _submissions(path):
    dma = json.loads((path / "chip_swimlane_records.json").read_text())["dma_records"]
    managed, private = [e for e in dma if e["phase"] == "submit"]
    for record in (managed, private):
        assert (record["core_id"], record["pe_id"], record["dst_core"], record["notify_bytes"]) == (6, 0, 2, 64)
    assert managed["dst_counter_offset"] != private["dst_counter_offset"]
    return managed, private


def _check_events(output, lanes):
    calendar = json.loads((output / "calendar.json").read_text())
    assert calendar["waits"] == [[], [0], []]
    assert [row["task"] for row in calendar["cores"][6] if 0 in row["thread_pes"]] == [0, 1]
    _, *events = map(json.loads, (output / "wse_events.jsonl").read_text().splitlines())

    def selected(task, kind):
        return [e for e in events if (e["task"], e["kind"]) == (task, kind)]

    (submit,) = selected(0, COMM_SUBMITTED)
    (arrival,) = selected(0, COMM_ARRIVED)
    (send,) = selected(1, THREAD_BEGIN)
    waits, exits = selected(2, THREAD_BEGIN), selected(2, THREAD_END)
    assert len(waits) == len(exits) == lanes
    assert submit["seq"] < arrival["seq"] < send["seq"]
    assert max(e["seq"] for e in waits) < arrival["seq"]
    assert send["seq"] < min(e["seq"] for e in exits)
    managed, private = _submissions(output)
    assert managed["monotonic_ns"] <= arrival["monotonic_ns"] <= private["monotonic_ns"]


def _check_handoff(path):
    _, *events = map(json.loads, (path / "wse_events.jsonl").read_text().splitlines())
    entered = [e["seq"] for e in events if e["kind"] == THREAD_BEGIN and e["task"] == 1]
    (submit,) = [e for e in events if e["kind"] == COMM_SUBMITTED]
    (sender,) = [e for e in events if e["kind"] == THREAD_BEGIN and e["core"] == 6]
    assert submit["seq"] < sender["seq"]
    (arrival,) = [e for e in events if e["kind"] == COMM_ARRIVED]
    (release,) = [e for e in events if e["kind"] == COMM_RELEASED]
    assert len(entered) == 2
    assert min(entered) < release["seq"] < arrival["seq"] < sender["seq"]
    managed, collective = _submissions(path)
    assert managed["request_id"] == release["request_id"]
    assert release["monotonic_ns"] <= collective["monotonic_ns"]
    layout = json.loads((path / "wse_sram.json").read_text())
    (scratch,) = layout["intermediates"]
    (pool,) = layout["hbg_layout"]
    assert scratch["bytes"] == 72 and pool["counter_bytes"] == 4
    assert pool["pool_base"] <= scratch["address"] <= pool["pool_base"] + pool["pool_bytes"] - 76


def _run(program, platform, device, path, *, lanes=None, fail=False):
    # The collective also publishes its expected counter alongside the observed one.
    collective = lanes is None
    size = 72 if collective else 68
    with scenes.dma_worker(platform, device) as (worker, gate):
        memory = worker.device_memory()
        source, managed = memory.alloc_local([6, 2], shape=(64,), dtype=DataType.UINT8)
        (private,) = memory.alloc_local([2], shape=(size,), dtype=DataType.UINT8)
        payload = bytearray(range(64))
        worker.copy_to(source, payload)
        if not collective:
            worker.copy_to(private, bytearray(size))
        args = TaskArgs()
        args.add_tensor(source.tensor((64,), DataType.UINT8), TensorArgType.INPUT)
        args.add_tensor(managed.tensor((64,), DataType.UINT8), TensorArgType.OUTPUT_EXISTING)
        tag = TensorArgType.OUTPUT_EXISTING if collective else TensorArgType.INOUT
        args.add_tensor(private.tensor((size,), DataType.UINT8), tag)
        tables = []
        if collective:
            tables = memory.alloc_local([6, 2], shape=(64,), dtype=DataType.UINT8)
            for table in tables:
                args.add_tensor(table.tensor((64,), DataType.UINT8), TensorArgType.INOUT)
        args.add_scalar(gate)
        args.add_scalar(int(fail) if collective else lanes)
        run = worker.submit(worker.register(program), args, scenes.capture_config(path))
        if fail:
            with pytest.raises(RuntimeError):
                run.wait(timeout=30)
            return
        run.wait(timeout=30)
        counters = (64).to_bytes(4, sys.byteorder) * (2 if collective else 1)
        for dst, expected in ((managed, payload), (private, payload + counters)):
            actual = bytearray(len(expected))
            worker.copy_from(actual, dst)
            assert actual == expected
        if collective:
            _check_handoff(path)
        else:
            _check_events(path, lanes)
        memory.free_local([source, managed, private, *tables])


@pytest.mark.parametrize("lanes", [3, 4], ids=["idle-receiver", "busy-receiver"])
def test_managed_receive_progress(tmp_path, st_platform, st_device_ids, pytestconfig, lanes):
    scenes.run_with_dma_gate(__spec__.name, pytestconfig.rootpath, tmp_path, st_platform, st_device_ids[0], str(lanes))


def test_collective_handoff(tmp_path, st_platform, st_device_ids, pytestconfig):
    result = scenes.run_with_dma_gate(__spec__.name, pytestconfig.rootpath, tmp_path, st_platform, st_device_ids[0])
    assert "injected collective failure" in result.stderr


if __name__ == "__main__":
    platform, device, root, *extra = scenes.dma_scene_args()
    kernels = Path(__file__).parent / "kernels"
    if extra:
        program = scenes.build_callable(
            platform,
            kernels,
            "orchestration.cpp",
            [D.IN, D.OUT, D.INOUT, D.SCALAR, D.SCALAR],
            [("hand.cpp", [D.IN, D.INOUT, D.SCALAR])],
            pools=((6, 4096), (2, 4096)),
        )
        _run(program, platform, device, root, lanes=int(extra[0]))
    else:
        program = scenes.build_callable(
            platform,
            kernels,
            "mixed.cpp",
            [D.IN, D.OUT, D.OUT, D.INOUT, D.INOUT, D.SCALAR, D.SCALAR],
            [("collective.cpp", [D.IN, D.OUT, D.IN, D.IN, D.SCALAR, D.SCALAR])],
            pools=((2, 256),),
        )
        _run(program, platform, device, root / "fail", fail=True)
        _run(program, platform, device, root / "retry")
