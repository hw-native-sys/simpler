# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Exercise local SRAM reads and remote stores, a strided remote write, and scalar tails in one SS-to-Group run."""

import json
import shutil
from array import array
from pathlib import Path

import pytest
from simpler import WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, DataType, TaskArgs, TensorArgType
from simpler.worker import Worker

from simpler_setup.tools.wse import traffic_bytes
from tests.st.wse.host_build_graph.scene_helpers import build_callable

pytestmark = [pytest.mark.platforms(["wsesim"]), pytest.mark.runtime("host_build_graph"), pytest.mark.device_count(1)]
HERE = Path(__file__).resolve().parent


def run_case(output, platform="wsesim", device_id=0, *, chip_level=1):
    output.mkdir(parents=True, exist_ok=True)
    annotations = HERE / "memory_annotations.json"
    callable_ = build_callable(
        platform,
        HERE / "kernels",
        "orchestration.cpp",
        [D.IN, D.OUT, D.OUT, D.OUT, D.OUT],
        [("producer.cpp", [D.IN, D.OUT, D.OUT]), ("consumer.cpp", [D.IN, D.OUT])],
    )
    weights = array("f", range(-4, 5))
    padding = array("f", [12345.0, -54321.0])
    worker = Worker(WorkerSpec(2, device_id=device_id), platform=platform, runtime="host_build_graph")
    worker.init()
    try:
        args = TaskArgs()
        windows = {}
        for region in json.loads(annotations.read_text())["regions"]:
            name = region["name"]
            window = worker.device_memory().get_base_addr(coreid=region["core_id"]) + region["offset"]
            elements = region["bytes"] // weights.itemsize
            assert region["bytes"] <= window.nbytes
            windows[name] = window
            args.add_tensor(
                window.tensor(shapes=(elements,), dtype=DataType.FLOAT32),
                TensorArgType.INPUT if name == "W" else TensorArgType.OUTPUT_EXISTING,
            )
        worker.copy_to(windows["W"], weights)
        worker.copy_to(windows["Y2"] + 16, padding)
        config = CallConfig()
        config.enable_chip_swimlane = chip_level
        config.output_prefix = str(output)
        worker.run(worker.register(callable_), args, config)
        for name, increment in (("X", 1), ("Y2", 3), ("Y6", 7)):
            expected = [value + increment for value in weights]
            if name == "Y2":
                expected[4:4] = padding
            result = array("f", [0]) * len(expected)
            worker.copy_from(result, windows[name])
            assert result.tolist() == expected
    finally:
        worker.close()

    calendar = json.loads((output / "calendar.json").read_text())
    assert calendar["waits"] == [[], [0]]
    assert {
        (entry["task"], entry["block"], core, pe)
        for core, entries in enumerate(calendar["cores"])
        for entry in entries
        for pe in entry["thread_pes"]
    } == {(0, 0, 2, 2), (1, 0, 2, 2), (1, 1, 6, 3)}
    shutil.copyfile(annotations, output / annotations.name)


def verify_capture(output):
    """Compare traffic and PE attribution with the application's static placement and calendar."""
    measured = json.loads((output / "memory_accesses.json").read_text())
    if measured.get("tile_detail") == "tile_only":
        raise ValueError("Tile-only capture has no measured byte totals. Use --verify-operations for its footprint.")
    records = json.loads((output / "chip_swimlane_records.json").read_text())
    assert measured["capture_id"] == records["metadata"]["memory_capture_id"]
    assert measured["complete"]
    assert measured["remote_bytes"] == {"read": 0, "write": 72}
    bounds = {
        (r["kind"], r["task_id"], r["block_idx"], r["core_id"], r["pe_id"]): r["monotonic_ns"]
        for r in records["pe_records"]
        if r["kind"] in ("KERNEL_BEGIN", "KERNEL_END")
    }
    # Each row lists the physical PE, its read window and base, and its write window and base.
    transfers = [
        ((0, 0, 2, 2), (2, 64), (2, 128)),
        ((1, 0, 2, 2), (2, 128), (6, 256)),
        ((1, 1, 6, 3), (6, 128), (6, 192)),
    ]
    expected = []
    for lane, source, destination in transfers:
        for op, (owner, base) in (("read", source), ("write", destination)):
            if measured["mode"] == "remote" and lane[2] == owner:
                continue
            tail = 40 if (owner, base) == (6, 256) else 32
            expected.extend([(lane, op, owner, base, 32), (lane, op, owner, base + tail, 4)])
    expected.extend([((0, 0, 2, 2), "write", 6, 128, 32), ((0, 0, 2, 2), "write", 6, 160, 4)])
    actual = []
    host = []
    for r in measured["accesses"]:
        if r["actor"] == "host":
            assert r["locality"] == "host"
            host.append((r["op"], r["core_id"], r["offset"], r["bytes"]))
            continue
        lane = tuple(r[k] for k in ("task_id", "block_idx", "issuer_core_id", "pe_id"))
        assert r["locality"] == ("local" if lane[2] == r["core_id"] else "remote")
        assert (
            bounds[("KERNEL_BEGIN", *lane)]
            <= r["monotonic_ns"]
            <= r.get("end_ns", r["monotonic_ns"])
            <= bounds[("KERNEL_END", *lane)]
        )
        actual.append((lane, r["op"], r["core_id"], r["offset"], traffic_bytes(r)))
        if r["instruction"] == "TSTORE" and r["offset"] == 256:
            assert r["ranges"] == [[256, 16], [280, 16]]
    assert sorted(actual) == sorted(expected)
    assert host == (
        [("write", 2, 64, 36), ("write", 6, 272, 8), ("read", 2, 128, 36), ("read", 6, 256, 44), ("read", 6, 192, 36)]
        if measured["mode"] == "all"
        else []
    )


def verify_operations(output):
    """Inspect the accesses on the issuing PE's Perfetto track."""
    trace = json.loads((output / "merged_swimlane.json").read_text())
    memory = trace["metadata"]["wse_memory"]
    events = [e["args"] for e in trace["traceEvents"] if e.get("cat") == "wse.memory"]
    remote = [r for r in events if r.get("access_path") == "remote"]
    tiles = sorted(
        (r["instruction"], r["core_id"], r["pe_id"], r["target"], r["offset"], r["footprint_bytes"], r["objects"])
        for r in remote
        if r["instruction"] in ("TLOAD", "TSTORE")
    )
    assert tiles == [("TSTORE", 2, 2, "core-6", 128, 32, "X6"), ("TSTORE", 2, 2, "core-6", 256, 32, "Y2")]
    if memory["remote_bytes"] is not None:
        scalars = sorted((r["operation"], r["offset"], r["bytes"]) for r in remote if r["instruction"] == "scalar")
        assert scalars == [("write", 160, 4), ("write", 296, 4)]
        assert memory["remote_bytes"] == {"read": 0, "write": 72}
    print("Verified producer stores and row-strided TSTORE with an untouched 8-byte gap.")


@pytest.mark.manual(["wsesim"])
def test_ss_group_memory_access(st_platform, st_device_ids, tmp_path, request):
    run_case(
        tmp_path, st_platform, st_device_ids[0], chip_level=request.config.getoption("--enable-chip-swimlane") or 0
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--verify-capture", action="store_true", help="verify an existing capture")
    parser.add_argument("--verify-operations", action="store_true", help="verify the operation-level Perfetto events")
    options = parser.parse_args()
    if options.verify_operations:
        verify_operations(options.output)
    elif options.verify_capture:
        verify_capture(options.output)
    else:
        run_case(options.output)
