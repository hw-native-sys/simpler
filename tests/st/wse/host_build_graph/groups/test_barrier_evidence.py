# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Sync-only capture includes startup, Block and Device-local Group evidence."""

import json
import os
import shutil
import sys
from pathlib import Path

import pytest

from simpler_setup.tools.wse.capture_export import export_capture
from simpler_setup.tools.wse.runner import run_capture
from tests.st.wse.host_build_graph.groups.test_groups import run_lanes

pytestmark = [pytest.mark.platforms(["wsesim"]), pytest.mark.runtime("host_build_graph"), pytest.mark.device_count(2)]


def test_sync_only_barriers_are_joined_to_their_dispatch_and_kernel(tmp_path, st_device_ids):
    if not os.environ.get("DYNAMORIO_ROOT") and not shutil.which("drrun"):
        pytest.skip("DynamoRIO SDK required for sync-only capture")
    run_capture(
        tmp_path,
        [sys.executable, "-m", __spec__.name, str(tmp_path), "--devices", *map(str, st_device_ids)],
        memory=False,
        sync=True,
        chip_level=0,
    )
    assert not list(tmp_path.rglob("chip_swimlane_records.json"))
    report = tmp_path / "merged_swimlane.json"
    trace = json.loads(report.read_bytes())
    assert trace["metadata"]["dfx"] == dict(chip_swimlane_level=0, memory=False, sync=True)
    evidence = trace["metadata"]["barrier_evidence"]
    assert len(evidence) == 2 and all(e["status"] == "complete" for e in evidence)
    assert all(e["startup_rounds"] == 1 and e["block_rounds"] > 0 and e["barrier_rounds"] > 0 for e in evidence)
    kernels = [e for e in trace["traceEvents"] if e.get("cat") == "wse.kernel" and e["ph"] == "X"]
    waits = [e for e in trace["traceEvents"] if e.get("cat") == "wse.sync.barrier" and e["ph"] == "X"]
    assert {e["args"]["kind"] for e in waits} == {"startup", "block", "group"}
    assert {e["args"]["device_id"] for e in waits} == set(st_device_ids)
    assert {(e["pid"], e["tid"]) for e in waits} <= {(e["pid"], e["tid"]) for e in kernels}
    assert max(e["args"]["epoch"] for e in waits if e["args"]["kind"] == "block") > 1
    assert any(e["args"]["last_arrival"] for e in waits if e["args"]["kind"] == "startup")
    names = [e["args"]["name"] for e in trace["traceEvents"] if e["ph"] == "M" and e["name"] == "process_name"]
    assert all("Reticle" not in name for name in names)
    stream = next(tmp_path.rglob("wse_barriers.*.jsonl"))
    with stream.open() as records:
        missing_device = json.loads(records.readline())["device_id"]
    held = stream.with_suffix(".withheld")
    stream.rename(held)
    try:
        export_capture(tmp_path, memory=False, sync=True, chip_level=0)
        incomplete = json.loads(report.read_bytes())["metadata"]["barrier_evidence"]
        assert {e["device_id"] for e in incomplete if e["status"] == "incomplete"} == {missing_device}
    finally:
        held.rename(stream)
        export_capture(tmp_path, memory=False, sync=True, chip_level=0)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--devices", type=int, nargs=2, required=True)
    args = parser.parse_args()
    run_lanes(args.output, args.devices, "wsesim", chip_level=0)
