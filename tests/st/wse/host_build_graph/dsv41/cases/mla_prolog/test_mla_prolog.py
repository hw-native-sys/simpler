# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Standalone MLA Prolog on four Devices with resident replay and parallel QA and KV dispatch."""

import json
from graphlib import TopologicalSorter

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig

from simpler_setup.tools.wse.memory_capture import dispatch_files
from tests.st.wse.host_build_graph.dsv41.cases.common.dispatch_counts import capture_counts, host_counts
from tests.st.wse.host_build_graph.dsv41.cases.common.measurement import collect
from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import check_groups, read
from tests.st.wse.host_build_graph.dsv41.cases.mla_prolog import application, golden
from tests.st.wse.host_build_graph.dsv41.cases.mla_prolog.audit import submitted, verify_tables
from tests.st.wse.host_build_graph.dsv41.common.deployment import FA_GROUPS
from tests.st.wse.host_build_graph.dsv41.common.host_binding import tensor_endpoint
from tests.st.wse.host_build_graph.dsv41.operators.hc_qa.kernels.orchestration.layout import FIELDS as HC_FIELDS
from tests.st.wse.host_build_graph.dsv41.operators.mla_prolog import program
from tests.st.wse.host_build_graph.dsv41.operators.qa_norm.kernels.orchestration.layout import FIELDS as QA_FIELDS
from tests.st.wse.host_build_graph.dsv41.operators.window_cache.kernels.orchestration.layout import (
    FIELDS as CACHE_FIELDS,
)
from tests.st.wse.host_build_graph.dsv41.operators.window_qkv.kernels.orchestration.layout import FIELDS as QKV_FIELDS
from tests.st.wse.host_build_graph.scene_helpers import requested_chip_level

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(4, aligned=True),
]


def _output_endpoints(worker, binding):
    endpoints = {
        name: {
            rank: tensor_endpoint(
                view["tensor"],
                worker.device_memory(worker_id=view["child"]),
                child=view["child"],
                core=view["core"],
                device_id=view["device_id"],
            )
            for rank, view in owners.items()
        }
        for name, owners in program.output_bindings(binding).items()
    }
    endpoints["qr_scale_shards"] = binding["qa"].output_endpoints["qr_scales"]
    return endpoints


def _check_placement(worker, binding, outputs, device_ids, qa_cores, kv_cores):
    for endpoints, counts, (offset, nbytes), stage, cores in (
        (outputs["norm"], 80, HC_FIELDS["norm"], "hc", qa_cores),
        (outputs["qa"], 80, HC_FIELDS["qa"], "hc", qa_cores),
        (binding["qa"].output_endpoints["qr_codes"], 80, QA_FIELDS["qr_codes"], "qa", qa_cores),
        (binding["qa"].output_endpoints["qr_scales"], 80, QA_FIELDS["qr_scales"], "qa", qa_cores),
        (outputs["projected_query"], 64, QKV_FIELDS["query"], "qkv", qa_cores),
        (outputs["kv_sum"], 40, QKV_FIELDS["kv_sum"], "qkv", kv_cores),
        (binding["qkv"].output_endpoints["kv_rotation"], 32, QKV_FIELDS["kv_rotation"], "qkv", kv_cores),
        (outputs["kv_shards"], 32, CACHE_FIELDS["shard"], "cache", kv_cores),
    ):
        assert set(endpoints) == set(range(counts))
        for rank, endpoint in endpoints.items():
            block, child = divmod(rank, 4)
            core = cores[child][block]
            assert (endpoint.child, endpoint.core, endpoint.device_id, endpoint.nbytes) == (
                child,
                core,
                device_ids[child],
                nbytes,
            )
            actual_window = worker.device_memory(worker_id=child).get_base_addr(coreid=core)
            assert endpoint.address.identity == actual_window.identity
            assert endpoint.address.base == binding[stage]["allocations"][child][core].base + offset
    recipients = {owner for members in FA_GROUPS for owner in members}
    for name, nbytes in (("query", 32 * 512 * 2), ("window", 256 * 544)):
        assert set(outputs[name]) == recipients
        for owner, endpoint in outputs[name].items():
            child, core = divmod(owner, 30)
            assert (endpoint.child, endpoint.core, endpoint.device_id, endpoint.nbytes) == (
                child,
                core,
                device_ids[child],
                nbytes,
            )


def _check_dispatches(trace, handle, device_ids, qa_cores, kv_cores):
    seen = []
    for path in dispatch_files(trace, "chip_swimlane_records.json"):
        identity = json.loads(path.with_name("dispatch_identity.json").read_text())
        assert identity["callable_digest"] == handle.digest.hex()
        device = json.loads(path.with_name("wse_sram.json").read_text())["device_id"]
        child = device_ids.index(device)
        qa, kv = qa_cores[child], kv_cores[child]
        graph = json.loads(path.with_name("deps.json").read_text())
        kernels = {str(t["task_id"]): t["kernel_ids"][0] for t in graph["tasks"]}
        physical = {
            201: qa,
            229: tuple(qa) + tuple(kv),
            1: qa,
            14: qa,
            226: qa,
            17: qa[:16],
            137: qa[:16],
            18: kv,
            20: kv[:8],
            216: list(range(30)),
            221: list(range(30)),
        }
        records = json.loads(path.read_text())
        tasks = records["tasks"]
        rows = [physical[kernels[str(t["task_id"])]] for t in tasks]
        assert [task["block_num"] for task in tasks] == [len(row) for row in rows]
        expected = {
            (task["task_id"], block, core, pe)
            for task, row in zip(tasks, rows, strict=True)
            for block, core in enumerate(row)
            for pe in range(4)
        }
        for kind in ("KERNEL_BEGIN", "KERNEL_END"):
            actual = [
                (row["task_id"], row["block_idx"], row["core_id"], row["pe_id"])
                for row in records["pe_records"]
                if row["kind"] == kind
            ]
            assert len(actual) == len(expected) and set(actual) == expected
        seen.append(device)
    assert sorted(seen) == sorted(device_ids)


def _check_branches(trace):
    graphs = list(trace.rglob("deps.json"))
    assert len(graphs) == 4
    for path in graphs:
        graph = json.loads(path.read_text())
        kernels = {str(t["task_id"]): t["kernel_ids"][0] for t in graph["tasks"]}
        query = 137 if 137 in kernels.values() else 17
        assert len(kernels) == 10 and set(kernels.values()) == {201, 229, 1, 14, 226, query, 216, 18, 20, 221}
        parents = {kernel: set() for kernel in kernels.values()}
        for edge in graph["edges"]:
            parents[kernels[str(edge["succ"])]].add(kernels[str(edge["pred"])])
        ancestors = {}
        for kernel in TopologicalSorter(parents).static_order():
            ancestors[kernel] = set(parents[kernel])
            for parent in parents[kernel]:
                ancestors[kernel].update(ancestors[parent])
        for chain in ((201, 229, 1, 14, 226, query, 216), (201, 229, 18, 20, 221)):
            for source, target in zip(chain[:-1], chain[1:], strict=True):
                assert source in ancestors[target], (path, source, target)
        assert 229 in ancestors[1] and 1 not in ancestors[229], path
        # The full-die gathers reuse Cores from both branches.
        for q in (1, 14, 226, query):
            for kv in (18, 20):
                assert q not in ancestors[kv] and kv not in ancestors[q], (path, q, kv)


def _score(path, actual, reference):
    results = golden.check(actual, reference)
    (path / "precision.json").write_text(json.dumps(results, indent=2) + "\n")
    errors = {name: result for name, result in results.items() if not result["passed"]}
    assert results and not errors, errors


def _run(worker, handle, binding, tmp_path, device_ids, qa_cores, kv_cores, chip_level, *, repetitions, first=None):
    outputs = _output_endpoints(worker, binding)
    _check_placement(worker, binding, outputs, device_ids, qa_cores, kv_cores)
    for child, row in enumerate(qa_cores):
        for core in row:
            source = binding["hc"]["outputs"]["qa"]["windows"][child][core]
            bound = binding["qa"]["inputs"][child]["qa"][core]
            assert bound.buffer == source.buffer and bound.byte_offset == source.byte_offset
            assert (bound.shapes, bound.strides, bound.dtype) == (source.shapes, source.strides, source.dtype)
    assert "qr" not in binding["qa"].output_endpoints
    assert binding["qa"].input_endpoints["qa"] == binding["hc"].output_endpoints["qa"]
    assert binding["cache"].input_endpoints["kv_sum"] == {
        rank: binding["qkv"].output_endpoints["kv_sum"][rank] for rank in range(32)
    }
    assert binding["cache"].input_endpoints["rotation"] == binding["qkv"].output_endpoints["kv_rotation"]
    config = CallConfig()
    config.enable_chip_swimlane = chip_level
    config.enable_dep_gen = True
    previous = None
    for iteration in range(repetitions):
        trace = tmp_path / "trace" / str(iteration)
        config.output_prefix = str(trace)
        with submitted("mla", binding):
            run = program.launch(worker, handle, binding, config)
            run.wait(timeout=3600)
        counts = capture_counts(trace)
        assert (counts["runs"], counts["next_level"], counts["dispatches"], counts["tasks"], counts["blocks"]) == (
            1,
            1,
            4,
            40,
            816,
        )
        assert counts["ordered_devices"] == list(device_ids)
        assert not any(counts[key] for key in ("directory", "copy", "bind", "unclassified"))
        _check_branches(trace)
        verify_tables(binding)
        if chip_level:
            _check_dispatches(trace, handle, device_ids, qa_cores, kv_cores)
        codes = binding["qa"].output_endpoints["qr_codes"]
        scales = binding["qa"].output_endpoints["qr_scales"]
        source = program.qr_source(codes, dict(reversed(tuple(scales.items()))), run)
        assert source["shards"] == [
            dict(owner=rank, row=rank // 10, column=128 * (rank % 10), payload=codes[rank], scale=scales[rank])
            for rank in range(80)
        ]
        actual = {
            name: {rank: read(worker, endpoint, dtype, shape) for rank, endpoint in outputs[name].items()}
            for name, (_, shape, dtype) in golden.OUTPUTS.items()
        }
        if iteration == 0 and first is not None:
            _score(trace, actual, first)
        if previous is not None:
            for name, owners in actual.items():
                assert owners.keys() == previous[name].keys()
                for rank, value in owners.items():
                    np.testing.assert_array_equal(value, previous[name][rank], err_msg=f"{name}[{rank}]")
        previous = actual
    return previous


def _check_overwritten_shard(case, views):
    # Token 7 overwrites token 0 at slot 17. Corrupt only token 0, keeping every final window intact.
    shards = views["kv_shards"].copy()
    assert not np.array_equal(shards[0], shards[28])
    np.testing.assert_array_equal(views["window"][FA_GROUPS[0][0]][17, :128], shards[28][:128])
    shards[0] = shards[0].copy()
    shards[0][0] ^= 1
    errors, _ = application.final_checks["operator_precision"](case, dict(views, kv_shards=shards))
    assert len(errors) == 1 and "kv_shards" in errors[0], errors


@pytest.mark.parametrize("case", application.cases)
def test_mla_prolog(request, case, tmp_path, native_profile, st_platform, st_device_ids):
    qa_cores = [list(range(20)) for _ in range(4)]
    kv_cores = [list(range(20, 30)) for _ in range(4)]
    swapped = case == "swapped_cores"
    if swapped:
        qa_cores[0][0], qa_cores[0][12] = qa_cores[0][12], qa_cores[0][0]
        kv_cores[0][0], kv_cores[0][7] = kv_cores[0][7], kv_cores[0][0]
    device_ids = tuple(st_device_ids[i] for i in (3, 1, 0, 2)) if swapped else tuple(st_device_ids)
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in device_ids]),
        platform=st_platform,
        runtime="host_build_graph",
    )
    try:
        worker.init()
        views = {}
        chip_level = requested_chip_level(request)
        groups = {}

        def run(inputs):
            placement = dict(qa_cores=qa_cores, kv_cores=kv_cores) if swapped else {}
            binding = application.deploy(worker, inputs, device_ids=device_ids, **placement)
            built = application.build_spec(binding, st_platform, build_dir=tmp_path / "build")
            handle = program.register(worker, built)
            actual = _run(
                worker,
                handle,
                binding,
                tmp_path,
                device_ids,
                qa_cores,
                kv_cores,
                chip_level,
                repetitions=2,
                first=golden.reference(inputs),
            )
            views.update(actual)
            return views

        def compare(actual, *, final_check):
            name = next(name for name, value in views.items() if value is actual)
            groups.setdefault(final_check, []).append(name)

        with collect(tmp_path) as events:
            application.example(case, run, compare)
        host = host_counts(tmp_path / "measurement.json")
        assert host["host_submissions"] == host["grouped"] == 2
        assert [e["op"] for e in events if e["op"] in ("submit", "wait")] == [
            "submit",
            "wait",
            "submit",
            "wait",
        ]
        assert not host["singles"] and not host["gm_h2d_bytes"] and not host["gm_tensor_views"]
        assert host["h2d_bytes"] > 0
        first_wait = next(i for i, row in enumerate(events) if row["op"] == "wait")
        assert not any(row["op"] == "h2d" for row in events[first_wait:])
        assert groups.keys() == application.final_checks.keys()
        results = {}
        checks = check_groups(case, application.final_checks, groups, views, observations=results)
        if case == "duplicate_window_slots":
            _check_overwritten_shard(case, views)
        (tmp_path / "validation.json").write_text(
            json.dumps(
                dict(
                    scope="MLA Prolog",
                    case=case,
                    device_ids=device_ids,
                    qa_cores=qa_cores,
                    kv_cores=kv_cores,
                    repetitions=2,
                    checks=checks,
                    results=results,
                    chip_swimlane_level=chip_level,
                ),
                indent=2,
            )
        )
    finally:
        worker.close()


def test_changed_input_rebind(request, tmp_path, native_profile, st_platform, st_device_ids):
    """Change both projection branches while holding the compiled layout fixed."""
    devices = tuple(st_device_ids)
    qa = [list(range(20)) for _ in devices]
    kv = [list(range(20, 30)) for _ in devices]
    chip_level = requested_chip_level(request)
    original = golden.make_inputs("component_chain")
    (x, pre, *weights), gamma = original["front"]
    changed = dict(original, front=((np.roll(x, 1, axis=0), np.roll(pre, 1, axis=0), *weights), gamma))
    spec = WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in devices])
    options = dict(platform=st_platform, runtime="host_build_graph")

    def execute(worker, binding, handle, path):
        return _run(worker, handle, binding, path, devices, qa, kv, chip_level, repetitions=1)

    def check_upload(path):
        counts = host_counts(path / "measurement.json")
        assert counts["host_submissions"] == counts["grouped"] == counts["completion_waits"] == 1
        assert counts["h2d_bytes"] > 0 and not counts["gm_h2d_bytes"] and not counts["singles"]
        return counts["h2d_bytes"]

    def run_changed(worker, handle, path, layout):
        with collect(path):
            binding = application.deploy(worker, changed, device_ids=devices)
            assert binding["bindings"].records == layout
            observed = execute(worker, binding, handle, path)
        return observed, check_upload(path)

    worker = Worker(spec, **options)
    try:
        worker.init()
        initial = tmp_path / "initial"
        with collect(initial):
            binding = application.deploy(worker, original, device_ids=devices)
            layout = binding["bindings"].records
            compiled = application.build_spec(binding, st_platform, build_dir=tmp_path / "build")
            handle = program.register(worker, compiled)
            first = execute(worker, binding, handle, initial)
        _score(initial, first, golden.reference(original))
        uploaded = check_upload(initial)
        rebound, rebound_upload = run_changed(worker, handle, tmp_path / "rebound", layout)
        for name in ("norm", "qa", "query", "kv_sum", "window"):
            assert any(not np.array_equal(value, first[name][rank]) for rank, value in rebound[name].items()), name
    finally:
        worker.close()
    fresh_worker = Worker(spec, **options)
    try:
        fresh_worker.init()
        fresh_handle = program.register(fresh_worker, compiled)
        fresh, fresh_upload = run_changed(fresh_worker, fresh_handle, tmp_path / "fresh", layout)
    finally:
        fresh_worker.close()
    assert uploaded == rebound_upload == fresh_upload
    assert rebound.keys() == fresh.keys() == golden.OUTPUTS.keys()
    for name, owners in rebound.items():
        assert owners.keys() == fresh[name].keys()
        for rank, value in owners.items():
            assert value.tobytes() == fresh[name][rank].tobytes(), (name, rank)
    expected = golden.reference(changed)
    _score(tmp_path / "rebound", rebound, expected)
    _score(tmp_path / "fresh", fresh, expected)
