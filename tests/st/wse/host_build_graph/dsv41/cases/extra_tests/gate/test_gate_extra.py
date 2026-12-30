# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Validate the single-Device residual and expert stages against their original goldens."""

from contextlib import ExitStack

import pytest
from simpler import Worker, WorkerSpec

from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import CORES, physical_core_id
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_validation import native_span, same_span
from tests.st.wse.host_build_graph.dsv41.cases.operators.gate import golden
from tests.st.wse.host_build_graph.dsv41.cases.operators.gate import inputs as samples
from tests.st.wse.host_build_graph.dsv41.cases.operators.gate import test_gate as gate_runner
from tests.st.wse.host_build_graph.dsv41.cases.operators.hc_ffn import golden as hc_golden
from tests.st.wse.host_build_graph.dsv41.cases.operators.hc_ffn import inputs as hc_samples
from tests.st.wse.host_build_graph.dsv41.cases.operators.hc_ffn import test_hc_ffn as hc_runner
from tests.st.wse.host_build_graph.dsv41.operators.gate import program as gate
from tests.st.wse.host_build_graph.dsv41.operators.hc_ffn import program as hc_ffn
from tests.st.wse.host_build_graph.dsv41.operators.wo_input.program import preparation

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


def test_resident_hc_ffn(worker, tmp_path, monkeypatch):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    case = "fixed_batch"
    inputs = hc_samples.make_inputs(case)
    placement = (119, *(physical_core_id(owner) for owner in range(1, CORES - 1)), 0)
    producer = hc_ffn.prepare_fields(worker, inputs, placement=placement)
    with ExitStack() as resources:
        resources.callback(producer["batch"].close)
        producer_entry = hc_ffn.register_device(hc_ffn.build_fields(build_dir=tmp_path / "hc"), producer)
        try:
            producer["batch"].wait(hc_ffn.launch_device(worker, producer_entry, producer), timeout=300)
        finally:
            worker.unregister(producer_entry)

        values = hc_runner._outputs(worker, producer)
        errors, count = hc_golden.check_precision(case, inputs, values)
        assert count > 0 and not errors, errors
        original = producer["outputs"]["xffn"]
        allocations = {ep.address.identity for ep in original}
        assert original[0].core == 119
        sample = samples.make_inputs(case)
        gate_inputs = dict(sample, local=values["xffn"].transpose(1, 0, 2).reshape(8, 5120))

        # Hold the HC allocation across the next SRAM acquisition through Gate readback.
        handle = worker.register(gate.build_fields(build_dir=tmp_path / "gate", resident=True))
        resources.callback(worker.unregister, handle)
        with preparation(worker, None, producer) as batch:
            args, fields = gate.prepare_fields(batch, dict(sample, local=original))
        resources.callback(batch.close)
        assert (args.tensor_count(), args.scalar_count()) == (406, 26)
        assert args.scalar(25) == 8
        assert allocations <= worker._fixed_allocations.keys()
        for rank, (source, endpoint) in enumerate(zip(fields["sources"], original, strict=True)):
            assert same_span(source, endpoint)
            assert (args.scalar(15 + rank // 8) >> (8 * (rank % 8))) & 255 == endpoint.core
            assert native_span(args.tensor(200 + rank)) == (endpoint.address.base, endpoint.nbytes)

        batch.wait(batch.launch(handle, args), timeout=300)
        assert allocations <= worker._fixed_allocations.keys()
        expected = golden.device_reference(gate_inputs, golden.reference(gate_inputs))
        outputs = gate_runner.collect_fields(worker, gate.gate_outputs(fields, observe_dispatch=True), 16)
        observations, _ = golden.device_observations(outputs, expected)
        errors, count = golden.report(case, observations)
        assert count > 0 and not errors, errors
    assert allocations.isdisjoint(worker._fixed_allocations)
