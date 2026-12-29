# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Validate the single-Device residual and expert stages against their original goldens."""

import numpy as np
import pytest
from simpler import Worker, WorkerSpec

from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import read
from tests.st.wse.host_build_graph.dsv41.cases.gate import application as gate_case
from tests.st.wse.host_build_graph.dsv41.cases.gate import runner as gate_runner
from tests.st.wse.host_build_graph.dsv41.cases.gate import wse_views
from tests.st.wse.host_build_graph.dsv41.cases.hc_ffn import golden as hc_golden
from tests.st.wse.host_build_graph.dsv41.cases.hc_ffn import runner as hc_runner
from tests.st.wse.host_build_graph.dsv41.common.topology import CORES, physical_core_id
from tests.st.wse.host_build_graph.dsv41.operators.gate import program as gate
from tests.st.wse.host_build_graph.dsv41.operators.hc_ffn import program as hc_ffn

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


@pytest.fixture
def worker(st_platform, st_device_ids):
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as runtime:
        runtime.init()
        yield runtime


@pytest.mark.parametrize("case", gate_case.cases)
def test_gate(worker, case, tmp_path):
    module, case_module, collector = gate, gate_case, gate_runner.collect
    inputs = case_module.golden.make_inputs(case)
    compiled = module.build(build_dir=tmp_path)
    binding = module.prepare(worker, inputs)
    handle = compiled.register(worker)
    batch = binding["batch"]
    previous = None
    try:
        for _ in range(2):
            run, handles = module.launch(worker, compiled, binding, group_ids=(0, 1))
            batch.wait(run, timeout=300)
            for token in handles:
                worker.unregister(token)
            outputs = collector(worker, binding)
            for check in case_module.final_checks.values():
                errors, count = check(case, outputs)
                assert count > 0 and not errors, "\n".join(errors)
            if previous is not None:
                for name, tensors in outputs.items():
                    for rank, value in tensors.items():
                        np.testing.assert_array_equal(value, previous[name][rank])
            previous = outputs
    finally:
        batch.close()
    try:
        placement = (143, *(physical_core_id(owner) for owner in range(1, CORES)))
        remapped = module.prepare(worker, inputs, placement=placement)
        try:
            run = remapped["batch"].launch(handle, module.arguments(remapped, group_ids=(0, 1)))
            remapped["batch"].wait(run, timeout=300)
            outputs = collector(worker, remapped)
            for check in case_module.final_checks.values():
                errors, count = check(case, outputs)
                assert count > 0 and not errors, "\n".join(errors)
        finally:
            remapped["batch"].close()

        # All 384 columns fall in one threshold bin. Compare the raw Top6 order before any route sorting.
        tied = module.prepare(
            worker, dict(inputs, weights=np.zeros_like(inputs["weights"]), bias=np.zeros_like(inputs["bias"]))
        )
        try:
            batch = tied["batch"]
            batch.wait(batch.launch(handle, module.arguments(tied, group_ids=(0, 1))), timeout=300)
            results = module.output_bindings(worker, tied)
            for ids, weights in zip(results["selected"], results["weights"], strict=True):
                np.testing.assert_array_equal(read(worker, ids, "<i4", (6,)), np.arange(6))
                np.testing.assert_allclose(read(worker, weights, "<f4", (6,)), 0.25, atol=1e-6)
        finally:
            tied["batch"].close()
    finally:
        worker.unregister(handle)


def test_resident_hc_ffn(worker, tmp_path, monkeypatch):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    case = "fixed_batch"
    inputs = hc_golden.make_inputs(case)
    placement = (143, *(physical_core_id(owner) for owner in range(1, CORES)))
    producer = hc_ffn.prepare(worker, inputs, placement=placement)
    producer_entry = hc_ffn.register_device(hc_ffn.build(build_dir=tmp_path / "hc"), producer)
    producer["batch"].wait(hc_ffn.launch_device(worker, producer_entry, producer), timeout=300)
    worker.unregister(producer_entry)

    values = hc_runner._outputs(worker, producer)
    errors, count = hc_golden.check_precision(case, inputs, values)
    assert count > 0 and not errors, errors
    original = producer["outputs"]["xffn"]
    gate_inputs = dict(gate_case.golden.make_inputs(case), local=values["xffn"].transpose(1, 0, 2).reshape(8, 5120))
    binding = gate.prepare(worker, dict(gate_inputs, hc_binding=producer))
    allocations = {ep.address.identity for ep in original}
    assert allocations <= worker._fixed_allocations.keys()
    assert any(ep.core == 143 for ep in original)
    assert [view.base for view in binding["sources"]] == [ep.address.base for ep in original]
    for rank, source in zip(binding["scores"], original, strict=True):
        table = binding["plans"][rank].endpoint("source")
        assert read(worker, table, "<u8", (5,))[0] == source.address.base

    run, (entry,) = gate.launch(worker, gate.build(build_dir=tmp_path / "gate"), binding, group_ids=(0, 1))
    try:
        binding["batch"].wait(run, timeout=300)
        assert allocations <= worker._fixed_allocations.keys()
        expected = wse_views.device_reference(gate_inputs, gate_case.golden.reference(gate_inputs))
        observations, _ = wse_views.device_observations(gate_runner.collect(worker, binding), expected)
        errors, count = wse_views.report(case, observations)
        assert count > 0 and not errors, errors
    finally:
        binding["batch"].close()
        worker.unregister(entry)
    assert allocations.isdisjoint(worker._fixed_allocations)
