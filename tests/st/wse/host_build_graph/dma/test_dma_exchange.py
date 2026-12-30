# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Exercise producer-issued DMA pushes and receiver notifications within one Device."""

import json
from array import array
from pathlib import Path

import pytest
from simpler import WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, DataType, TaskArgs, TensorArgType
from simpler.worker import Worker

from tests.st.wse.host_build_graph.scene_helpers import build_callable, requested_chip_level

pytestmark = [pytest.mark.platforms(["wsesim"]), pytest.mark.runtime("host_build_graph"), pytest.mark.device_count(1)]


def run_case(output, platform="wsesim", device_id=0, *, chip_level=2):
    output.mkdir(parents=True, exist_ok=True)
    signature = [D.INOUT, D.INOUT, D.OUT]
    callable_ = build_callable(
        platform, Path(__file__).parent / "kernels", "orchestration.cpp", signature, [("exchange.cpp", signature)]
    )
    guard = -1.0
    initial = array("f", [guard]) * 112
    initial[111] = 21
    worker = Worker(WorkerSpec(2, device_id=device_id), platform=platform, runtime="host_build_graph")
    worker.init()
    try:
        memory = worker.device_memory()
        source = memory.get_base_addr(coreid=2)
        destination = memory.get_base_addr(coreid=6)
        consumed = destination + 512
        args = TaskArgs()
        for window, size, direction in (
            (source, 176, TensorArgType.INOUT),
            (destination, 113, TensorArgType.INOUT),
            (consumed, 65, TensorArgType.OUTPUT_EXISTING),
        ):
            args.add_tensor(window.tensor(shapes=(size,), dtype=DataType.FLOAT32), direction)
        worker.copy_to(source, array("f", [guard]) * 176)
        worker.copy_to(destination, initial + array("f", [0]))
        config = CallConfig()
        config.enable_chip_swimlane = chip_level
        config.output_prefix = str(output)
        worker.run(worker.register(callable_), args, config)

        a = [[float(100 * row + col + 1) for col in range(16)] for row in range(3)]
        b = [float(1000 + col) for col in range(16)]
        expected = initial.tolist()
        for row, values in enumerate(a):
            expected[24 * row : 24 * row + 16] = values
        expected[80:96] = b
        actual = array("f", [0]) * 112
        worker.copy_from(actual, destination)
        assert actual.tolist() == expected
        counter = array("I", [0])
        worker.copy_from(counter, destination + 448)
        assert counter[0] == 3 * 64 + 64
        results = array("f", [0]) * 65
        worker.copy_from(results, consumed)
        assert results.tolist() == [value for row in a for value in row] + b + [42.0]
    finally:
        worker.close()

    layout = json.loads((output / "wse_sram.json").read_text())
    by_core = {s["owner"]: s for s in layout["sections"] if s["name"] == "dma_descriptors"}
    assert set(by_core) == {core["owner"] for core in layout["cores"]}
    for core in layout["cores"]:
        pool = by_core[core["owner"]]
        assert (
            core["runtime_base"] <= pool["address"] < pool["address"] + pool["bytes"] <= core["base"] + core["capacity"]
        )
    sync = layout["sync_memory"]
    assert sync["calendar_offset"] + sync["calendar_bytes"] <= sync["dma_offset"]
    assert sync["dma_offset"] + len(by_core) * sync["dma_bytes_per_core"] <= sync["bytes"]

    write_annotations(output)
    if not chip_level:
        return
    raw = json.loads((output / "chip_swimlane_records.json").read_text())
    submissions = sorted((r for r in raw["dma_records"] if r["phase"] == "submit"), key=lambda r: r["pe_id"])
    assert [(r["core_id"], r["pe_id"], r["rows"], r["row_bytes"]) for r in submissions] == [
        (2, 2, 3, 64),
        (2, 3, 1, 64),
    ]
    for request in submissions:
        assert (request["src_core"], request["dst_core"]) == (2, 6)
        assert (
            request["completion_sync_offset"]
            == sync["dma_offset"] + 2 * sync["dma_bytes_per_core"] + request["slot"] * 8
        )
        assert request["dst_counter_offset"] == 448
        assert request["notify_op"] == "add_bytes"
        assert request["notify_bytes"] == request["rows"] * request["row_bytes"]
        events = [r for r in raw["dma_records"] if r["request_id"] == request["request_id"]]
        assert [r["phase"] for r in sorted(events, key=lambda r: r["monotonic_ns"])] == ["submit", "begin", "complete"]


def write_annotations(output):
    regions = []

    def add(name, kind, core, offset, size):
        regions.append(
            {"name": name, "kind": kind, "memory": "local", "core_id": core, "offset": offset, "bytes": size}
        )

    for core, endpoint, stride, b_offset in ((2, "source", 256, 640), (6, "destination", 96, 320)):
        for row in range(3):
            start = row * stride
            end = start + 64
            next_start = (row + 1) * stride if row < 2 else b_offset
            add(f"A {endpoint} row {row}", "activation", core, start, 64)
            add(f"{endpoint.title()} guard after row {row}", "runtime_sync", core, end, next_start - end)
        add(f"B {endpoint}", "activation", core, b_offset, 64)
    add("Destination tail guard", "runtime_sync", 6, 384, 60)
    add("Previous input", "activation", 6, 444, 4)
    add("DMA counter", "runtime_sync", 6, 448, 4)
    add("Consumed A", "activation", 6, 512, 192)
    add("Consumed B", "activation", 6, 704, 64)
    add("Independent result", "activation", 6, 768, 4)

    annotations = {"regions": regions, "expected_remote_read_bytes": 0, "expected_remote_write_bytes": 256}
    (output / "memory_annotations.json").write_text(json.dumps(annotations, indent=2) + "\n")


def test_dma_exchange(tmp_path, st_platform, st_device_ids, request):
    run_case(tmp_path, st_platform, st_device_ids[0], chip_level=requested_chip_level(request, 2))


def test_dma_push(tmp_path, st_platform, st_device_ids, request):
    signature = [D.IN, D.INOUT, D.INOUT]
    program = build_callable(
        st_platform, Path(__file__).parent / "kernels", "push_orchestration.cpp", signature, [("push.cpp", signature)]
    )
    worker = Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph")
    worker.init()
    try:
        memory = worker.device_memory()
        args = TaskArgs()
        for core in (0, 6, 29):
            window = memory.get_base_addr(coreid=core)
            values = array("f", range(128)) if core == 0 else array("f", [-1]) * 160
            if core == 29:
                values.append(0)
            worker.copy_to(window, values)
            args.add_tensor(
                window.tensor(shapes=(len(values),), dtype=DataType.FLOAT32),
                TensorArgType.INPUT if core == 0 else TensorArgType.INOUT,
            )
        config = CallConfig()
        config.enable_chip_swimlane = requested_chip_level(request, 2)
        config.output_prefix = str(tmp_path)
        worker.run(worker.register(program), args, config)
    finally:
        worker.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run_case(parser.parse_args().output)
