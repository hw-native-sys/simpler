# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Full-size L0 golden through one Host submission and one native graph per Device."""

import json
import uuid
from pathlib import Path

import pytest
from simpler import Worker
from simpler.task_interface import CallConfig

from simpler_setup.tools.wse.group_trace import generate_group_trace
from tests.st.wse.host_build_graph.dsv41.cases.common.layer_outputs import collect
from tests.st.wse.host_build_graph.dsv41.layers.l0_swa import program
from tests.st.wse.host_build_graph.dsv41.layers.l0_swa.single_submission import collect_arguments

from . import golden

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(4, aligned=True),
]


def verify_source_placement(capture):
    evidence = {}
    for folder in capture.glob("rank*/d*"):
        device = json.loads((folder / "wse_sram.json").read_text())["device_id"]
        graph = json.loads((folder / "deps.json").read_text())
        kernels = {int(t["task_id"]): t["kernel_ids"][0] for t in graph["tasks"]}
        tasks = json.loads((folder / "chip_swimlane_records.json").read_text())["tasks"]
        waits = {t["task_id"]: t["waits"] for t in tasks}

        def ancestor(producer, consumer):
            pending, seen = [consumer], set()
            while pending:
                task = pending.pop()
                if task == producer:
                    return True
                if task not in seen:
                    seen.add(task)
                    pending.extend(waits[task])
            return False

        q = [task for task, kernel in kernels.items() if kernel == 17]
        kv = sorted(task for task, kernel in kernels.items() if kernel == 18)
        assert q and len(kv) == 3
        assert not any(ancestor(query, value) or ancestor(value, query) for query in q for value in kv), (
            "Q and KV compute have a false cross-branch dependency"
        )
        rows = [json.loads(line) for line in (folder / "wse_events.jsonl").read_text().splitlines()][1:]
        for kernel, expected in (
            *((kernel, set(range(20))) for kernel in (1, 14, 101, 1101, 34, 35, 135, 36)),
            (17, set(range(16))),
            (18, set(range(20, 30))),
            (20, set(range(20, 28))),
            (1802, {19}),
        ):
            starts = [r for r in rows if r["kind"] == 16 and kernels[r["task"]] == kernel]
            assert {r["core"] for r in starts} == expected
            if kernel != 1802:
                assert {(r["core"], r["pe"]) for r in starts} == {(core, pe) for core in expected for pe in range(4)}
        core_tasks = {}
        for row in rows:
            if row["kind"] == 16:
                core_tasks.setdefault(row["core"], set()).add(row["task"])
        unordered = {
            (core, first, second)
            for core, members in core_tasks.items()
            for first in members
            for second in members
            if first < second and not ancestor(first, second) and not ancestor(second, first)
        }
        assert not unordered, f"shared Core tasks need completion dependencies: {sorted(unordered)[:8]}"
        evidence[device] = dict(
            query_cores=list(range(16)),
            kv_cores=list(range(20, 30)),
            cache_cores=list(range(20, 28)),
            independent_compute=True,
            shared_core_tasks_ordered=True,
        )
    assert len(evidence) == 4
    return evidence


def verify_native_binding(worker, binding):
    intervals = {}
    for row in binding.reservations["intervals"]:
        intervals.setdefault((row["device_id"], row["core"]), []).append(row)
    assert set(intervals) == {(device, core) for device in binding.device_ids for core in range(30)}
    for rows in intervals.values():
        end = 0
        for row in sorted(rows, key=lambda r: r["start"]):
            assert end <= row["start"] < row["end"]
            assert row["start"] == row["logical_base"] + row["omitted_prefix"]
            end = row["end"]
    hc = [row for row in binding.reservations["intervals"] if row["stage"] == "hc_ffn"]
    assert len(hc) == 80 and all(row["omitted_prefix"] == 4096 for row in hc)
    assert not binding.reservations["lifetime_reuse"]
    assert binding.next_global_offset == binding.reservations["gm_end"]
    arguments = collect_arguments(worker, binding)
    root = arguments.root_arguments(
        gm_extent=binding.next_global_offset, scalar=sum(1 << device for device in binding.device_ids)
    )
    assert all(args.tensor_count() == 31 and args.scalar_count() == 1 for args in root)
    for args in root:
        assert args.tensor(30).shapes == (binding.next_global_offset,)
    manifest = json.loads((Path(binding.native_codegen["directory"]) / "bindings.json").read_text())
    assert manifest == arguments.manifest()
    return dict(
        root_tensor_count=31,
        root_scalar_count=1,
        gm_argument_table_bytes=0,
        child_calls=sum(len(device["calls"]) for device in manifest),
        child_tensor_views=sum(len(call["tensors"]) for device in manifest for call in device["calls"]),
        original_argument_fingerprints_verified_before_each_call=True,
        reservations=binding.reservations,
        bindings_sha256=binding.native_codegen["bindings_sha256"],
        cache_key=binding.native_codegen["cache_key"],
    )


def test_single_submission_l0(tmp_path, st_device_ids, st_platform, monkeypatch):
    monkeypatch.setenv("SIMPLER_WSE_CAPTURE_SYNC", "1")
    monkeypatch.setenv("SIMPLER_WSE_CAPTURE_MEMORY", "0")
    monkeypatch.setenv("SIMPLER_WSE_MEMORY_CAPTURE_ID", uuid.uuid4().hex)
    inputs = golden.make_inputs("l0_swa")
    expected = golden.reference(inputs)
    worker = Worker(
        level=3, platform=st_platform, runtime="host_build_graph", device_ids=st_device_ids, num_sub_workers=0
    )
    try:
        worker.init()
        binding = program.prepare(worker, inputs, build_dir=tmp_path / "build", device_ids=st_device_ids)
        compiled = None
        for repeat in range(2):
            output = tmp_path / f"run-{repeat}"
            output.mkdir()
            capture = output / "capture"
            config = CallConfig()
            config.output_prefix = str(capture)
            config.enable_chip_swimlane = 2
            config.enable_dep_gen = True
            run, handle = program.launch(worker, binding, config)
            try:
                run.wait(timeout=1200)
                actual = collect(worker, binding, expected)
                checks = golden.check(actual, expected)
                failures = {name: result for name, result in checks.items() if not result["passed"]}
                assert not failures, json.dumps(failures)
                routes = dict(
                    front=binding.stages["front"].verify_routes(worker),
                    gate=binding.stages["gate"].verify(worker),
                    ffn=binding.stages["ffn"].verify(worker),
                )
                placement = verify_source_placement(capture)
                native_binding = verify_native_binding(worker, binding)
                if compiled is not None:
                    assert compiled == binding.native_codegen
                compiled = binding.native_codegen.copy()
                assert len(list(capture.rglob("wse_events.jsonl"))) == 4
                trace = generate_group_trace(capture)
                assert trace["metadata"]["status"] == "complete", trace["metadata"]
                assert trace["metadata"]["dispatches"] == 4
                (output / "groups.perfetto.json").write_text(json.dumps(trace))
                (output / "evidence.json").write_text(
                    json.dumps(
                        dict(
                            checks=checks,
                            routes=routes,
                            placement=placement,
                            native_binding=native_binding,
                            host_submissions=1,
                            native_dispatches=4,
                            trace=trace["metadata"],
                        ),
                        indent=2,
                    )
                    + "\n"
                )
            finally:
                worker.unregister(handle)
    finally:
        worker.close()
