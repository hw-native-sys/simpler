# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check MLA numerical outputs and branch dependencies on one WSE Device."""

import json
from graphlib import TopologicalSorter
from unittest.mock import patch

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig

from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import read
from tests.st.wse.host_build_graph.dsv41.cases.mla_prolog import golden
from tests.st.wse.host_build_graph.dsv41.common.host_binding import tensor_endpoint
from tests.st.wse.host_build_graph.dsv41.operators.mla_prolog import program

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


def _output_endpoints(worker, binding):
    endpoints = {
        name: {
            rank: tensor_endpoint(
                view["tensor"],
                worker.device_memory(),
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


def _check_branches(trace):
    graphs = list(trace.rglob("deps.json"))
    assert len(graphs) == 1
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
        for chain in ((201, 1, 14, 226, query, 216), (201, 229, 18, 20, 221)):
            for source, target in zip(chain[:-1], chain[1:], strict=True):
                assert source in ancestors[target], (path, source, target)
        assert 229 not in ancestors[1] and 1 not in ancestors[229], path
        # The full-die gathers reuse Cores from both branches.
        for q in (1, 14, 226, query):
            for kv in (18, 20):
                assert q not in ancestors[kv] and kv not in ancestors[q], (path, q, kv)


@pytest.mark.parametrize("case", golden.CASES)
def test_mla_prolog(case, tmp_path, st_platform, st_device_ids, monkeypatch):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    inputs = golden.make_inputs(case)
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        placement = {}
        if case == "swapped_cores":
            qa_cores = [list(range(20)) for _ in range(4)]
            kv_cores = [list(range(20, 30)) for _ in range(4)]
            qa_cores[0][0], qa_cores[0][12] = qa_cores[0][12], qa_cores[0][0]
            kv_cores[0][0], kv_cores[0][7] = kv_cores[0][7], kv_cores[0][0]
            placement.update(qa_cores=qa_cores, kv_cores=kv_cores)
        binding = program.deploy(worker, inputs, **placement)
        entry = worker.register(program.build(binding, build_dir=tmp_path / "build"))
        config = CallConfig()
        config.enable_dep_gen = True
        config.output_prefix = str(tmp_path / "capture")
        actual = _observe(worker, entry, binding, config)
        with patch.object(worker, "copy_to", side_effect=AssertionError("MLA uploaded inputs again during replay")):
            replayed = _observe(worker, entry, binding, config)
        _same_outputs(actual, replayed)
        errors, checked = golden.check_precision(case, actual)
        assert checked > 0 and not errors, "\n".join(errors)
        calendar = json.loads((tmp_path / "capture/calendar.json").read_text())
        assert {job["task"] for core in calendar["cores"] for job in core} == set(range(10))
        assert sum(bool(core) for core in calendar["cores"]) == 120
        _check_branches(tmp_path / "capture")
        binding["batch"].close()


def _observe(worker, entry, binding, config=None, *, compiled_for=None):
    run = program.launch(worker, entry, binding, config, compiled_for=compiled_for)
    binding["batch"].wait(run, timeout=300)
    endpoints = _output_endpoints(worker, binding)
    return {
        name: {rank: read(worker, endpoint, dtype, shape) for rank, endpoint in endpoints[name].items()}
        for name, (_, shape, dtype) in golden.OUTPUTS.items()
    }


def _same_outputs(first, second):
    assert first.keys() == second.keys()
    for name, owners in first.items():
        assert owners.keys() == second[name].keys()
        for rank, value in owners.items():
            assert value.tobytes() == second[name][rank].tobytes(), (name, rank)


def test_changed_input_rebind(tmp_path, st_platform, st_device_ids, monkeypatch):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    case = "component_chain"
    original = golden.make_inputs(case)
    (x, pre, *weights), gamma = original["front"]
    changed = dict(original, front=((np.roll(x, 1, axis=0), np.roll(pre, 1, axis=0), *weights), gamma))
    worker_options = dict(
        spec=WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph"
    )

    def run(worker, sample, handle=None, compiled_for=None):
        with patch.object(worker, "copy_to", wraps=worker.copy_to) as copies:
            binding = program.deploy(worker, sample)
        try:
            if handle is None:
                handle = program.register(worker, program.build(binding, build_dir=tmp_path / "build"))
            with patch.object(worker, "copy_to", side_effect=AssertionError("MLA uploaded inputs during launch")):
                result = _observe(worker, handle, binding, CallConfig(), compiled_for=compiled_for)
            return result, copies.call_count, handle, binding
        finally:
            binding["batch"].close()

    with Worker(**worker_options) as worker:
        worker.init()
        first, first_uploads, handle, compiled_for = run(worker, original)
        rebound, rebound_uploads, _, _ = run(worker, changed, handle, compiled_for)
        worker.unregister(handle)
    with Worker(**worker_options) as worker:
        worker.init()
        fresh, fresh_uploads, fresh_handle, fresh_binding = run(worker, changed)
        worker.unregister(fresh_handle)
    assert fresh_binding["bindings"].records == compiled_for["bindings"].records
    assert first_uploads == rebound_uploads == fresh_uploads > 0
    for name in ("norm", "qa", "query", "kv_sum", "window"):
        assert any(not np.array_equal(value, first[name][rank]) for rank, value in rebound[name].items()), name
    _same_outputs(rebound, fresh)
    for actual, sample in ((first, original), (rebound, changed), (fresh, changed)):
        checks = golden.check(actual, golden.reference(sample))
        assert checks and all(value["passed"] for value in checks.values()), checks
