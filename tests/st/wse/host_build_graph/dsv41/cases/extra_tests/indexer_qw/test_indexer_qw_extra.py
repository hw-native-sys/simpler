# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check Indexer Q/W and its local Scan inputs on one Device."""

from unittest.mock import patch

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig
from simpler.worker import RunReclamationUnconfirmed

from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_validation import (
    run_indexer_binding,
    unregister,
)
from tests.st.wse.host_build_graph.dsv41.cases.operators.indexer_qw import golden
from tests.st.wse.host_build_graph.dsv41.cases.operators.indexer_qw import inputs as samples
from tests.st.wse.host_build_graph.dsv41.cases.operators.indexer_qw.test_indexer_qw import _outputs
from tests.st.wse.host_build_graph.dsv41.operators.indexer_qw import program as indexer_qw

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


def compare(actual, expected, *, exact):
    assert exact and actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)


def test_replay_and_rebind(tmp_path, st_platform, st_device_ids):
    built = None
    options = dict(spec=WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph")

    def run(worker, case, repetitions):
        nonlocal built
        inputs = samples.make_inputs(case)
        expected = golden.reference(inputs)
        binding = indexer_qw.prepare(worker, inputs)
        if built is None:
            built = indexer_qw.build(binding, build_dir=tmp_path / "build")
        entry = worker.register(built)
        values = []
        completion = None
        try:
            with patch.object(worker, "copy_to", side_effect=AssertionError("Indexer replay uploaded SRAM")):
                for _ in range(repetitions):
                    completion = binding.launch(entry, CallConfig())
                    binding.batch.wait(completion, timeout=180)
                    actual = _outputs(worker, binding, inputs)
                    assert actual.keys() == expected.keys()
                    for name, reference in expected.items():
                        compare(actual[name], reference, exact=True)
                    values.append(actual)
            addresses = tuple(
                (ep.core, ep.address.base - worker.device_memory().get_base_addr(coreid=ep.core).base)
                for ep in binding.replicas
            )
        except BaseException as exc:
            if (
                isinstance(exc, RunReclamationUnconfirmed)
                or binding.batch._state in ("interrupted", "quarantined")
                or (completion is not None and not completion.finalized)
            ):
                worker._dsv41_pending = (binding, entry, completion)
            else:
                unregister(worker, entry, propagate=False)
                binding.batch.close()
            raise
        try:
            unregister(worker, entry)
        finally:
            binding.batch.close()
        return values, addresses

    with Worker(**options) as worker:
        worker.init()
        (first, replay), original = run(worker, "fixed_batch", 2)
        (rebound,), changed = run(worker, "query_midpoints", 1)
    with Worker(**options) as worker:
        worker.init()
        (fresh,), final = run(worker, "query_midpoints", 1)
    assert original == changed == final
    for name, value in first.items():
        compare(replay[name], value, exact=True)
    for name, value in rebound.items():
        compare(fresh[name], value, exact=True)
    assert not np.array_equal(first["scan_q"], rebound["scan_q"])


@pytest.mark.parametrize("explicit", [False, True], ids=["model", "request"])
def test_hadamard(explicit, tmp_path, st_platform, st_device_ids):
    values = samples.make_inputs("fixed_batch")
    options = {"index_transform": "hadamard"}
    if explicit:
        options = {"li_hadamard_transpose": np.eye(128, dtype="<u2") * 0x3F80}
    values["options"] = options
    expected = golden.reference(values)
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        binding = indexer_qw.prepare(worker, values)
        try:
            run_indexer_binding(worker, indexer_qw, binding, tmp_path)
            actual = _outputs(worker, binding, values)
            for name, reference in expected.items():
                np.testing.assert_array_equal(actual[name], reference)
        finally:
            if getattr(worker, "_dsv41_pending", None) is None:
                binding.batch.close()


def test_transform_basis():
    matrix = np.eye(128, dtype="<u2") * 0x3F80
    opts = dict(index_ratio=1, li_hadamard_transpose=matrix)
    basis = indexer_qw.index_cache_basis(opts)
    indexer_qw.require_index_cache_basis(basis, opts)
    matrix[-1, -1] ^= 1
    with pytest.raises(ValueError, match="index K history"):
        indexer_qw.require_index_cache_basis(basis, opts)
    with pytest.raises(ValueError, match="Fused"):
        indexer_qw.transform_mode(dict(opts, index_ratio=2))
