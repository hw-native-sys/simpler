# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check MLA numerical outputs and branch dependencies on one WSE Device."""

from unittest.mock import patch

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig

from tests.st.wse.host_build_graph.dsv41.cases.operators.mla_prolog import golden
from tests.st.wse.host_build_graph.dsv41.cases.operators.mla_prolog.test_mla_prolog import _observe, _same_outputs
from tests.st.wse.host_build_graph.dsv41.operators.mla_prolog import program

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


def test_changed_input_rebind(tmp_path, st_platform, st_device_ids, monkeypatch):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    case = "component_chain"
    original = golden.make_inputs(case)
    (x, pre, *weights), gamma = original["front"]
    changed = dict(original, front=((np.roll(x, 1, axis=0), np.roll(pre, 1, axis=0), *weights), gamma))
    worker_options = dict(
        spec=WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph"
    )

    qa = [list(range(20)) for _ in range(4)]
    qa[0][0], qa[0][12] = qa[0][12], qa[0][0]

    def run(worker, sample, entry=None, *, qa_cores=None):
        with patch.object(worker, "copy_to", wraps=worker.copy_to) as copies:
            binding = program.deploy(worker, sample, qa_cores=qa_cores)
        try:
            if entry is None:
                entry = program.register(worker, program.build(binding, build_dir=tmp_path / "build"))
            with patch.object(worker, "copy_to", side_effect=AssertionError("MLA uploaded inputs during launch")):
                result = _observe(worker, entry, binding, CallConfig())
                if qa_cores is not None:
                    _same_outputs(result, _observe(worker, entry, binding, CallConfig()))
            return result, copies.call_count, entry
        finally:
            binding["batch"].close()

    with Worker(**worker_options) as worker:
        worker.init()
        first, first_uploads, entry = run(worker, original)
        rebound, rebound_uploads, _ = run(worker, changed, entry, qa_cores=qa)
        entry.unregister()
    with Worker(**worker_options) as worker:
        worker.init()
        fresh, fresh_uploads, fresh_entry = run(worker, changed, qa_cores=qa)
        fresh_entry.unregister()
    assert fresh_entry.signature == entry.signature
    assert first_uploads == rebound_uploads == fresh_uploads > 0
    for name in ("norm", "qa", "query", "kv_sum", "window"):
        assert any(not np.array_equal(value, first[name][rank]) for rank, value in rebound[name].items()), name
    _same_outputs(rebound, fresh)
    for actual, sample in ((first, original), (rebound, changed), (fresh, changed)):
        checks = golden.check(actual, golden.reference(sample))
        assert checks and all(value["passed"] for value in checks.values()), checks


def test_mismatched_query_variant(tmp_path, st_platform, st_device_ids, monkeypatch):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    options = dict(spec=WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph")
    inputs = golden.make_inputs("component_chain")
    with Worker(**options) as worker, Worker(**options) as other:
        worker.init()
        other.init()
        binding = program.deploy(worker, inputs)
        ordinary = program.build(binding, build_dir=tmp_path / "ordinary")
        compensated = program.build(dict(binding, compensated=True), build_dir=tmp_path / "compensated")
        retired = program.register(worker, ordinary)
        retired.unregister()
        entries = (program.register(worker, ordinary), program.register(worker, compensated))
        foreign = program.register(other, ordinary)
        raw = worker.register(ordinary)
        with patch.object(binding["batch"], "launch", side_effect=AssertionError("submitted foreign MLA")):
            for invalid in (raw, retired, foreign):
                with pytest.raises(ValueError, match="MLA"):
                    program.launch(worker, invalid, binding, CallConfig())
        worker.unregister(raw)
        foreign.unregister()
        for mode, entry in enumerate(entries):
            if mode:
                inputs = golden.make_inputs("compensated_component_chain")
                binding = program.deploy(worker, inputs)
            opposite = dict(binding, compensated=not inputs["compensated_wq_b"])
            wrong_signature = dict(binding, signature=binding["signature"][:-1])
            wrong_entry = entries[1 - mode]
            with patch.object(binding["batch"], "launch", side_effect=AssertionError("submitted mismatched MLA")):
                for invalid, request in (
                    (wrong_entry, binding),
                    (wrong_entry, opposite),
                    (entry, opposite),
                    (entry, wrong_signature),
                ):
                    with pytest.raises(ValueError, match="MLA callable variant mismatch"):
                        program.launch(worker, invalid, request, CallConfig())
            actual = _observe(worker, entry, binding, CallConfig())
            checks = golden.check(actual, golden.reference(inputs))
            assert checks and all(value["passed"] for value in checks.values()), checks
            binding["batch"].close()
        for entry in entries:
            entry.unregister()
