# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Independent byte thresholds for two successive versions of a shared, two-writer SRAM root."""

import json
from enum import IntEnum
from pathlib import Path

import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import DataType, TaskArgs, TensorArgType

from simpler_setup.tools.wse.swimlane import generate_wse_trace
from tests.st.wse.host_build_graph.scene_helpers import build_callable, capture_config, requested_chip_level

pytestmark = [pytest.mark.platforms(["wsesim"]), pytest.mark.runtime("host_build_graph"), pytest.mark.device_count(1)]


class Case(IntEnum):
    LEFT_FIRST = 0
    RIGHT_FIRST = 1
    LOCAL_RIGHT = 2


def _check_rounds(path, mode):
    calendar = json.loads((path / "calendar.json").read_text())
    report = json.loads((path / "wse_sram.json").read_text())
    assert {r["core"]: (r["pool_bytes"], r["pool_reserved"]) for r in report["hbg_layout"]} == {
        72: (3080, 3200),
        108: (8, 128),
    }
    (root,) = report["intermediates"]
    assert root["core"] == 72 and root["bytes"] == 3072
    waits = [sorted(edges) for edges in calendar["waits"]]
    assert waits[:4] == [[], [], [0, 1], [1, 2]]
    first_left = 2 if mode == Case.RIGHT_FIRST else 1
    assert 3 in waits[4] and 3 in waits[5] and 4 in waits[5] and waits[6] == [first_left, 4, 5]
    _, *events = map(json.loads, (path / "wse_events.jsonl").read_text().splitlines())
    block_begin, task_done = 4, 6
    assert sorted(e["task"] for e in events if e["kind"] == task_done) == list(range(7))
    finished = {e["task"]: e["seq"] for e in events if e["kind"] == task_done}
    started = {e["task"]: e["seq"] for e in events if e["kind"] == block_begin}
    assert finished[0] < started[2] and finished[1] < started[2]
    assert finished[3] < min(started[4], started[5])
    assert finished[4] < started[5]
    arrivals = {e["task"]: e["value"] for e in events if e["kind"] == 30}
    counters = {}
    local = mode == Case.LOCAL_RIGHT
    readers = {row["task"]: row for row in calendar["cores"][72] if 0 in row["thread_pes"]}
    for round_id, first in enumerate((1, 4)):
        waits = readers[first + 2]["arrival_waits"]
        payloads = [2048] if local else [1024, 2048]
        targets = [(round_id + 1) * width for width in payloads]
        assert sorted(w["target"] for w in waits) == ([2048] if round_id else []) + targets
        assert not readers[first + 2]["sync_waits"]
        writers = calendar["transfers"][first : first + 2]
        reverse = mode == Case.RIGHT_FIRST or (local and round_id == 1)
        if reverse:
            writers.reverse()
        for part, transfer in enumerate(writers):
            width = (2048, 1024)[part]
            assert transfer["dst"] == root["address"] + part * 2048
            assert transfer["rows"] * transfer["row_bytes"] == width
            if local and part:
                assert transfer["kind"] == "local_copy" and transfer["counter"] == transfer["target"] == 0
                continue
            assert transfer["kind"] == "write_with_notify"
            assert arrivals[transfer["task"]] == width
            assert transfer["generation"] == round_id
            assert transfer["target"] == (round_id + 1) * width
            assert transfer["counter_id"] == next(w["counter_id"] for w in waits if w["counter"] == transfer["counter"])
            binding = transfer["counter_id"], transfer["counter"]
            assert counters.setdefault(part, binding) == binding
            if round_id:
                (pool,) = (p for p in report["hbg_pools"] if p["core"] == 72)
                start = pool["base"] + pool["bytes"] - pool["counter_bytes"]
                offset = transfer["counter"] - start
                assert 0 <= offset < pool["counter_bytes"] and offset % 4 == 0
                assert pool["counter_values"][offset // 4] == transfer["target"]
    assert len(set(counters.values())) == (1 if local else 2)


def test_notify_rounds(tmp_path, st_platform, st_device_ids, request):
    level = requested_chip_level(request, default=2)
    program = build_callable(
        st_platform,
        Path(__file__).parent / "kernels",
        "rounds.cpp",
        [D.IN, D.IN, D.INOUT, D.SCALAR],
        [],
        pools=((72, 3080), (108, 8)),
    )
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        handle = worker.register(program)
        memory = worker.device_memory()
        left = bytearray((n * 41) % 251 for n in range(4096))
        right = bytearray((n * 29 + 7) % 251 for n in range(2048))
        result = bytearray([0xFF]) * 6144 + b"DE"
        expected = left[:2048] + right[:1024] + left[2048:] + right[1024:] + b"DD"
        for mode in Case:
            path = tmp_path / mode.name
            path.mkdir()
            config = capture_config(path, level)
            args = TaskArgs()
            addresses = []
            for core, data in ((0, left), (72 if mode == Case.LOCAL_RIGHT else 36, right), (108, result)):
                addr = memory.alloc_local([core], shape=(len(data),), dtype=DataType.UINT8)[0]
                addresses.append(addr)
                worker.copy_to(addr, data)
                tag = TensorArgType.INOUT if core == 108 else TensorArgType.INPUT
                args.add_tensor(addr.tensor((len(data),), DataType.UINT8), tag)
            args.add_scalar(int(mode))
            worker.submit(handle, args, config).wait(timeout=60)
            actual = bytearray(len(expected))
            worker.copy_from(actual, addresses[-1])
            assert actual == expected
            _check_rounds(path, mode)
            if level and mode == Case.LEFT_FIRST:
                raw = json.loads((path / "chip_swimlane_records.json").read_text())
                events = generate_wse_trace(raw, max_level=1)["traceEvents"]
                for phase in ("i", "s"):
                    assert min(e["ts"] for e in events if e["ph"] == phase and e["name"].startswith("DMA submit")) >= 0
            memory.free_local(addresses)
