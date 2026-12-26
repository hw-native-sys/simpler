# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Disabled LINX gather lanes generate no addresses; repeated active lanes keep traffic counts."""

import json
import os
import shutil
import sys
from array import array
from pathlib import Path

import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, DataType, TaskArgs, TensorArgType

from simpler_setup.tools.wse import traffic_bytes
from simpler_setup.tools.wse.runner import run_capture
from tests.st.wse.host_build_graph.scene_helpers import DEFAULT_CORES, build_callable

pytestmark = [pytest.mark.platforms(["wsesim"]), pytest.mark.runtime("host_build_graph"), pytest.mark.device_count(1)]


def run_case(output, platform="wsesim", device=0):
    kernel = Path(__file__).parent / "kernels"
    signature = [D.IN, D.IN, D.INOUT, D.OUT, D.SCALAR]
    entry = build_callable(platform, kernel, "masked_orch.cpp", signature, [("masked.cpp", signature)])
    worker = Worker(WorkerSpec(2, device_id=device), platform=platform, runtime="host_build_graph")
    try:
        worker.init()
        memory = worker.device_memory()
        indices = memory.get_base_addr(coreid=2) + 64
        mask = memory.get_base_addr(coreid=2) + 96
        remote = memory.get_base_addr(coreid=6) + 128
        last_core = memory.get_base_addr(coreid=DEFAULT_CORES - 1)
        observed = last_core + (last_core.nbytes - 16)
        output_global = memory.get_base_addr(memory="global")
        worker.copy_to(indices, array("i", [4, 2147483647, -2147483648, 12, 2147483647, -2147483648, 12, 2147483647]))
        worker.copy_to(mask, array("B", [1, 0, 0, 1, 0, 0, 1, 0]))
        worker.copy_to(remote, array("f", [*range(1, 9), *([0] * 8)]))
        args = TaskArgs()
        for address, count, dtype, role in [
            (indices, 8, DataType.INT32, TensorArgType.INPUT),
            (mask, 8, DataType.UINT8, TensorArgType.INPUT),
            (remote, 16, DataType.FLOAT32, TensorArgType.INOUT),
            (observed, 4, DataType.UINT32, TensorArgType.OUTPUT_EXISTING),
        ]:
            args.add_tensor(address.tensor(shapes=(count,), dtype=dtype), role)
        args.add_scalar(output_global.base)
        config = CallConfig()
        config.enable_chip_swimlane = 2
        config.output_prefix = str(output)
        worker.submit(worker.register(entry), args, config).wait(timeout=60)
        for address, expected, code in [
            (output_global, [2, 0, 0, 4, 0, 0, 4, 0], "f"),
            (remote + 32, [0, 2, 0, 4, 0, 0, 0, 0], "f"),
            (observed, [3, 3, 2, 12], "I"),
        ]:
            actual = array(code, [0]) * len(expected)
            worker.copy_from(actual, address)
            assert actual.tolist() == expected
    finally:
        worker.close()


def _verify_runtime(directory, capture):
    layout = json.loads((directory / "wse_sram.json").read_text())
    cores = {c["owner"]: c for c in layout["cores"]}
    runtime = capture["runtime_accesses"]
    deployed = [
        (r["core_id"], r["section"], cores[r["core_id"]]["base"] + r["offset"], r["bytes"])
        for r in runtime
        if r["actor"] == "host"
    ]
    expected = [(s["owner"], s["name"], s["address"], s["bytes"]) for s in layout["sections"]]
    assert sorted(deployed) == sorted(expected)
    for r in runtime:
        core = cores[r["core_id"]]
        assert core["capacity"] - core["reserve"] <= r["offset"] < r["offset"] + r["bytes"] <= core["capacity"]

    (kernel,) = capture["kernel_scopes"]
    lane = [r for r in runtime if r["actor"] == "pe" and (r["issuer_core_id"], r["pe_id"]) == (2, 3)]
    executor = [r for r in runtime if r.get("issuer_core_id") == 2 and r["pe_id"] is None]
    assert any(r["section"] == "block_queue" and r["monotonic_ns"] < kernel["begin_ns"] for r in executor)
    assert any(r["section"] == "tensors" and kernel["begin_ns"] <= r["monotonic_ns"] <= kernel["end_ns"] for r in lane)
    assert any(r["op"] == "write" and r["monotonic_ns"] > kernel["end_ns"] for r in executor)


def verify_capture(directory, *, require_sync=False):
    root = json.loads((directory / "memory_accesses.json").read_text())
    assert root["complete"] and root["mode"] == "all"
    events = [e for e in root["accesses"] if e.get("instruction") in ("MGATHER_MASK", "MSCATTER_MASK")]
    assert len(events) == 2
    for event in events:
        assert (event["issuer_core_id"], event["pe_id"]) == (2, 3)
        base = 128 if event["instruction"] == "MGATHER_MASK" else 160
        assert event["ranges"] == [[base + 4, 4], [base + 12, 4]]
        assert event["bytes"] == 8 and traffic_bytes(event) == 12
        if root["tile_detail"] == "operands":
            assert event["footprint_source"] == "observed" and event["operand_count"] > 0
        else:
            assert event["footprint_source"] == "semantic"
            assert event["measured_bytes"] is None and event["operand_count"] is None
    (store,) = (e for e in root["accesses"] if e.get("instruction") == "TSTORE")
    assert (store["locality"], store["offset"], traffic_bytes(store)) == ("global", 0, 32)
    end = next(w["bytes"] for w in root["windows"] if w.get("core_id") == DEFAULT_CORES - 1)
    scalars = [e for e in root["accesses"] if e.get("instruction") == "scalar"]
    assert [(e["locality"], e["op"], e["offset"], e["bytes"]) for e in scalars] == [
        ("remote", "write", end - 16, 4),
        ("remote", "write", end - 12, 4),
        ("remote", "write", end - 8, 4),
        ("local", "read", 76, 4),
        ("global", "write", 44, 4),
        ("global", "read", 44, 4),
        ("remote", "write", end - 4, 4),
    ]
    if require_sync:
        with (directory / "memory_access_records.jsonl").open() as stream:
            calls = [r for r in map(json.loads, stream) if r["kind"].startswith("pto")]
        assert all(r["kind"] == "pto" and r["monotonic_ns"] <= r["end_ns"] for r in calls)
        assert [(call["monotonic_ns"], call["end_ns"]) for call in calls] == [
            (e["monotonic_ns"], e["end_ns"]) for e in root["accesses"] if "pto_call" in e
        ]
        assert [r["op"] for r in calls] == ["TLOAD", "TLOAD", "MGATHER_MASK", "TSTORE", "MSCATTER_MASK"]
        for call in (calls[0], calls[1], calls[3]):
            layout = call["layout"]
            assert (layout["rows"], layout["columns"]) == (1, 8)
        assert calls[2]["indexed"][0]["offsets"] == [132, 140, 140]
        assert calls[4]["indexed"][0]["offsets"] == [164, 172, 172]
        assert root["sync_capture"]
        _verify_runtime(directory, root)
    if root["sync_capture"]:
        write, read = root["sync_accesses"]
        assert (write["op"], write["offset"], write["bytes"], write["written"]) == ("write", 12, 4, 12)
        assert (read["op"], read["offset"], read["bytes"], read["observed"]) == ("read", 12, 4, 12)


@pytest.mark.manual(["wsesim"])
def test_native_linx_masked_access(tmp_path, st_platform, st_device_ids):
    run_case(tmp_path, st_platform, st_device_ids[0])


def test_native_linx_masked_access_capture(tmp_path, st_device_ids):
    if not os.environ.get("DYNAMORIO_ROOT") and not shutil.which("drrun"):
        pytest.skip("DynamoRIO SDK required for native memory capture")
    run_capture(
        tmp_path,
        [sys.executable, "-m", __spec__.name, str(tmp_path), "--device", str(st_device_ids[0])],
        memory=True,
        sync=True,
        chip_level=2,
    )
    verify_capture(tmp_path, require_sync=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--verify-capture", action="store_true")
    parser.add_argument("--device", type=int, default=0)
    options = parser.parse_args()
    verify_capture(options.output) if options.verify_capture else run_case(options.output, device=options.device)
