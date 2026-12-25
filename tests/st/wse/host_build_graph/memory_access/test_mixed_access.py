# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check WSE per-call attribution for dense, indexed and ordinary memory operations."""

import json
from array import array
from collections import Counter
from pathlib import Path

import pytest
from simpler import WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, DataType, TaskArgs, TensorArgType
from simpler.worker import Worker

from simpler_setup.tools.wse import traffic_bytes
from tests.st.wse.host_build_graph.scene_helpers import build_callable

pytestmark = [pytest.mark.platforms(["wsesim"]), pytest.mark.runtime("host_build_graph"), pytest.mark.device_count(1)]
KERNELS = Path(__file__).resolve().parent / "kernels"
INDICES = [1, 6, 1, 3, 7, 0, 3, 1]


def run_case(output, platform="wsesim", device_id=0, *, chip_level=1):
    output.mkdir(parents=True, exist_ok=True)
    signature = [D.IN, D.INOUT, D.OUT, D.IN]
    callable_ = build_callable(platform, KERNELS, "mixed_orch.cpp", signature, [("mixed.cpp", signature)])
    worker = Worker(WorkerSpec(2, device_id=device_id), runtime="host_build_graph", platform=platform)
    worker.init()
    try:
        memory = worker.device_memory()
        indices = memory.get_base_addr(coreid=2) + 64
        remote = memory.get_base_addr(coreid=6) + 128
        local = memory.get_base_addr(coreid=2) + 256
        global_output = memory.get_base_addr(memory="global") + 512
        worker.copy_to(indices, array("i", INDICES))
        worker.copy_to(remote, array("f", [*range(1, 9), *([0] * 8), *range(20, 28)]))
        args = TaskArgs()
        for window, elements, dtype, role in [
            (indices, 8, DataType.INT32, TensorArgType.INPUT),
            (remote, 24, DataType.FLOAT32, TensorArgType.INOUT),
            (local, 11, DataType.FLOAT32, TensorArgType.OUTPUT_EXISTING),
        ]:
            args.add_tensor(window.tensor(shapes=(elements,), dtype=dtype), role)
        args.add_scalar(global_output.base)
        config = CallConfig()
        config.enable_chip_swimlane = chip_level
        config.output_prefix = str(output)
        worker.run(worker.register(callable_), args, config)
        for window, expected in [
            (global_output, [2, 7, 2, 4, 8, 1, 4, 2]),
            (remote + 32, [1, 6, 0, 8, 0, 0, 7, 8]),
            (local, [*range(20, 28), 1, 2, 8]),
        ]:
            values = array("f", [0]) * len(expected)
            worker.copy_from(values, window)
            assert list(values) == expected
    finally:
        worker.close()


def test_mixed_access(tmp_path, st_platform, st_device_ids, request):
    run_case(
        tmp_path, st_platform, st_device_ids[0], chip_level=request.config.getoption("--enable-chip-swimlane") or 0
    )


def verify_capture(output):
    trace = json.loads((output / "memory_accesses.json").read_text())
    assert trace["complete"]
    tile_only = trace["tile_detail"] == "tile_only"
    events = [event for event in trace["accesses"] if event["actor"] == "pe"]
    assert {(event["issuer_core_id"], event["pe_id"]) for event in events} == {(2, 2)}
    totals = Counter()
    calls = {}
    for event in events:
        name = event["instruction"]
        if "pto_call" in event:
            assert calls.setdefault(event["pto_call"], name) == name
        else:
            assert name in ("scalar", "operand")
            name = "C++"
        if tile_only:
            assert "pto_call" in event and event["measured_bytes"] is None
            totals[name, event["locality"], event["op"]] += event["bytes"]
        else:
            totals[name, event["locality"], event["op"]] += traffic_bytes(event)
    expected = {
        ("TLOAD", "local", "read"): 32,
        ("MGATHER", "remote", "read"): 32,
        ("MSCATTER_ADD", "remote", "read"): 32,
        ("MSCATTER_ADD", "remote", "write"): 32,
        ("TSTORE", "global", "write"): 32,
        ("TSTORE", "local", "write"): 32,
        ("TLOAD", "remote", "read"): 32,
        ("C++", "remote", "read"): 12,
        ("C++", "local", "write"): 12,
    }
    if tile_only:
        expected = {
            key: 20 if key[0] in ("MGATHER", "MSCATTER_ADD") else value
            for key, value in expected.items()
            if key[0] != "C++"
        }
    if trace["mode"] == "remote":
        expected = {key: value for key, value in expected.items() if key[1] == "remote"}
    assert totals == expected, (totals, expected)
    assert trace["remote_bytes"] == (None if tile_only else {"read": 108, "write": 32})
    expected_calls = ["MGATHER", "MSCATTER_ADD", "TLOAD"]
    if trace["mode"] != "remote":
        expected_calls += ["TLOAD", "TSTORE", "TSTORE"]
    assert sorted(calls.values()) == sorted(expected_calls)
    for event in events:
        if event["instruction"] in ("MGATHER", "MSCATTER_ADD"):
            base = 128 if event["instruction"] == "MGATHER" else 160
            assert event["ranges"] == [[base, 8], [base + 12, 4], [base + 24, 8]]
            if trace["tile_detail"] == "operands":
                assert event["footprint_source"] == "observed" and event["measured_bytes"] == 32
            else:
                assert event["footprint_source"] == "semantic" and event["logical_bytes"] == 32
                assert event["measured_bytes"] is None and event["operand_count"] is None
            assert event["bytes"] == 20


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--verify-capture", action="store_true")
    options = parser.parse_args()
    if options.verify_capture:
        verify_capture(options.output)
    else:
        run_case(options.output)
