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
from unittest.mock import patch

import numpy as np
import pytest
from simpler import Worker
from simpler.task_interface import CallConfig

from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import read
from tests.st.wse.host_build_graph.dsv41.cases.mla_prolog import golden
from tests.st.wse.host_build_graph.dsv41.cases.mla_prolog.checks import _check_branches, _output_endpoints
from tests.st.wse.host_build_graph.dsv41.operators.mla_prolog import program

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


@pytest.mark.parametrize("case", golden.CASES)
def test_mla_prolog(case, tmp_path, st_platform, st_device_ids, monkeypatch):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    inputs = golden.make_inputs(case)
    with Worker(level=2, platform=st_platform, runtime="host_build_graph", device_id=st_device_ids[0]) as worker:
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
        _check_branches(tmp_path / "capture", devices=1)
        binding["batch"].close()


def _observe(worker, entry, binding, config=None):
    run = program.launch(worker, entry, binding, config)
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
    worker_options = dict(level=2, platform=st_platform, runtime="host_build_graph", device_id=st_device_ids[0])

    def run(worker, sample, handle=None, layout=None):
        with patch.object(worker, "copy_to", wraps=worker.copy_to) as copies:
            binding = program.deploy(worker, sample)
        try:
            records = binding["bindings"].records
            if handle is None:
                handle = program.register(worker, program.build(binding, build_dir=tmp_path / "build"))
            else:
                assert records == layout
            with patch.object(worker, "copy_to", side_effect=AssertionError("MLA uploaded inputs during launch")):
                result = _observe(worker, handle, binding, CallConfig())
            return result, copies.call_count, handle, records
        finally:
            binding["batch"].close()

    with Worker(**worker_options) as worker:
        worker.init()
        first, first_uploads, handle, layout = run(worker, original)
        rebound, rebound_uploads, _, _ = run(worker, changed, handle, layout)
        worker.unregister(handle)
    with Worker(**worker_options) as worker:
        worker.init()
        fresh, fresh_uploads, fresh_handle, fresh_layout = run(worker, changed)
        worker.unregister(fresh_handle)
    assert fresh_layout == layout
    assert first_uploads == rebound_uploads == fresh_uploads > 0
    for name in ("norm", "qa", "query", "kv_sum", "window"):
        assert any(not np.array_equal(value, first[name][rank]) for rank, value in rebound[name].items()), name
    _same_outputs(rebound, fresh)
    for actual, sample in ((first, original), (rebound, changed), (fresh, changed)):
        checks = golden.check(actual, golden.reference(sample))
        assert checks and all(value["passed"] for value in checks.values()), checks
