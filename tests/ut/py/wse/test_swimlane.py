# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Offline conversion of WSE executor and PE recordings."""

import pytest

from simpler_setup.tools.wse.swimlane import generate_wse_trace


def _capture(level):
    records = []

    def record(kind, task, pe=None, **fields):
        seq = len(records) + 1
        row = dict(kind=kind, task_id=task, seq=seq, monotonic_ns=1000 * seq, core_id=0, pe_id=pe, **fields)
        if kind != "TASK_DONE":
            row["block_idx"] = 0
        records.append(row)

    if level >= 2:
        record("ROW_BEGIN", 0)
        if level >= 3:
            record("READ_ROW", 0, duration_ns=100)
        record("READY", 0)
    record("CORE_KERNEL_BEGIN", 0)
    record("CORE_KERNEL_END", 0)
    if level >= 2:
        record("TASK_DONE", 0)
        record("ROW_RETIRED", 0)
        record("ROW_BEGIN", 1)
        record("READY", 1)
        record("DISPATCH", 1)
    record("KERNEL_BEGIN", 1, 2)
    record("KERNEL_END", 1, 2)
    if level >= 2:
        record("WORKER_RETURN", 1, 2)
        record("ROW_RETIRED", 1)
        record("TASK_DONE", 1)
    return {
        "metadata": dict(wse_swimlane_version=3, device_clock_domain="host_monotonic_ns", core_count=1, pes_per_core=4),
        "chip_swimlane_level": level,
        "tasks": [
            dict(task_id=0, block_num=1, mode="SINGLE_THREAD", sync_start=False, waits=[]),
            dict(task_id=1, block_num=1, mode="MULTI_THREAD", sync_start=False, waits=[0]),
        ],
        "pe_records": records,
    }


@pytest.mark.parametrize("level", [1, 2, 3, 4])
def test_capture_and_projection(level):
    for trace in (generate_wse_trace(_capture(level)), generate_wse_trace(_capture(4), max_level=level)):
        assert trace["metadata"]["chip_swimlane_level"] == level
        events = trace["traceEvents"]
        lanes = {e["tid"]: e["args"]["name"] for e in events if e["name"] == "thread_name"}
        kernels = [e for e in events if e["cat"] == "wse.kernel"]
        assert [lanes[e["tid"]] for e in kernels] == ["Core 0 / Executor", "Core 0 / PE 2"]
        assert [e["dur"] for e in kernels] == [1, 1]
        assert {e["pid"] for e in events} == set(range(1, min(level, 3) + 1))
        assert [e["ph"] for e in events if e["name"] == "dependency"] == (["s", "f"] if level >= 2 else [])


@pytest.mark.parametrize("version", [None, 1, 2, 3.0, 4])
def test_requires_current_version(version):
    capture = _capture(1)
    if version is None:
        del capture["metadata"]["wse_swimlane_version"]
    else:
        capture["metadata"]["wse_swimlane_version"] = version
    with pytest.raises(ValueError, match="unsupported WSE swimlane version"):
        generate_wse_trace(capture)


def test_projection_rejects_unknown_records_and_invalid_levels():
    capture = _capture(2)
    with pytest.raises(ValueError, match="requested WSE swimlane level"):
        generate_wse_trace(capture, max_level=3)
    capture["pe_records"][0]["kind"] = "UNKNOWN"
    with pytest.raises(ValueError, match="unknown WSE PE record kind"):
        generate_wse_trace(capture, max_level=1)


def test_core_kernel_cannot_run_on_a_pe_lane():
    capture = _capture(1)
    for row in capture["pe_records"]:
        if row["kind"].startswith("CORE_KERNEL_"):
            row["pe_id"] = 0
    with pytest.raises(ValueError, match="invalid WSE execution identity"):
        generate_wse_trace(capture)


def test_split_output_tracks_last_write_before_dma_completion():
    capture = _capture(2)
    capture["metadata"]["core_count"] = 3
    capture["tasks"][1]["waits"] = []
    outputs = [dict(task=0, block=i, slot=1, bytes=64) for i in range(2)]
    capture["tensor_arrivals"] = [
        dict(
            seq=21,
            core_id=0,
            counter_id=3,
            target=128,
            monotonic_ns=4900,
            outputs=outputs,
            readers=[dict(task=1, block=0)],
        )
    ]
    dma = []
    for core in (1, 2):
        # Request IDs are local to an engine. Reversing submission order must preserve ownership.
        key = dict(core_id=core, pe_id=2, request_id=1)
        dma.append(
            dict(
                **key,
                phase="submit",
                monotonic_ns=3000,
                src_core=core,
                dst_core=0,
                rows=1,
                row_bytes=64,
                task_id=0,
                block_idx=core - 1,
                output_slot=1,
                output_offset=0,
                notify_bytes=64,
            )
        )
        dma.append(dict(**key, phase="begin", monotonic_ns=3200))
        dma.append(dict(**key, phase="complete", monotonic_ns=5100, last_write_ns=4000 + core * 200))
    capture["dma_records"] = dma[::-1]
    events = generate_wse_trace(capture)["traceEvents"]
    writes = [e for e in events if e["name"] == "DMA last write"]
    assert sorted((e["args"]["core_id"], e["args"]["block_idx"], e["ts"]) for e in writes) == [(1, 0, 3.2), (2, 1, 3.4)]
    assert all(e["args"]["arrival_seq"] == 21 for e in events if e["cat"] == "wse.dma")
    tips = [e for e in events if e["ph"] == "f" and e["name"] == "Tensor contribution"]
    assert len(tips) == 2 and all(e["ts"] == 3.9 for e in tips)
    assert not any(e["cat"] == "wse.tensor" for e in generate_wse_trace(capture, max_level=1)["traceEvents"])
    dma[2]["last_write_ns"] = 5000
    with pytest.raises(ValueError, match="write follows its arrival"):
        generate_wse_trace(capture)


def test_store_requires_the_declared_output_and_byte_count():
    capture = _capture(2)
    capture["tensor_arrivals"] = [
        dict(
            seq=21,
            core_id=0,
            counter_id=3,
            target=128,
            monotonic_ns=4900,
            outputs=[dict(task=0, block=0, slot=2, bytes=128)],
            readers=[dict(task=1, block=0)],
        )
    ]
    store = dict(
        core_id=0, pe_id=None, task_id=0, block_idx=0, output_slot=2, output_offset=0, bytes=128, monotonic_ns=3400
    )
    capture["tstore_records"] = [store]
    events = generate_wse_trace(capture)["traceEvents"]
    (point,) = [e for e in events if e["name"] == "TSTORE write"]
    assert point["args"]["pe_id"] is None and point["args"]["output_slot"] == 2 and point["ts"] == 2.4
    store["output_offset"] = 8
    with pytest.raises(ValueError, match="exceeds its output"):
        generate_wse_trace(capture)
    store.update(output_offset=0, bytes=64)
    with pytest.raises(ValueError, match="incomplete WSE Tensor"):
        generate_wse_trace(capture)
    store["output_slot"] = 3
    with pytest.raises(ValueError, match="unknown WSE Tensor"):
        generate_wse_trace(capture)
