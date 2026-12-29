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

from tests.st.wse.host_build_graph.dsv41.cases.common import SWAPPED_CORE_IDS
from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import read
from tests.st.wse.host_build_graph.dsv41.cases.ffn import application as ffn_case
from tests.st.wse.host_build_graph.dsv41.cases.ffn import runner as ffn_runner
from tests.st.wse.host_build_graph.dsv41.cases.gate import golden as gate_golden
from tests.st.wse.host_build_graph.dsv41.cases.gate import runner as gate_runner
from tests.st.wse.host_build_graph.dsv41.cases.gate import wse_views
from tests.st.wse.host_build_graph.dsv41.common.deployment import EXPERT_UP
from tests.st.wse.host_build_graph.dsv41.common.topology import DEFAULT_CORE_IDS
from tests.st.wse.host_build_graph.dsv41.operators.ffn import program as ffn
from tests.st.wse.host_build_graph.dsv41.operators.gate import program as gate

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


@pytest.mark.parametrize("case", ffn_case.cases)
def test_ffn(worker, case, tmp_path):
    module, case_module, collector = ffn, ffn_case, ffn_runner.collect
    inputs = case_module.golden.make_inputs(case)
    compiled = module.build(build_dir=tmp_path)
    binding = module.prepare(worker, inputs)
    handle = compiled.register(worker)
    batch = binding["batch"]
    previous = None
    try:
        for _ in range(2):
            run, handles = module.launch(worker, compiled, binding, group_ids=(0,))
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
        placement = SWAPPED_CORE_IDS
        remapped = module.prepare(worker, inputs, placement=placement)
        try:
            run = remapped["batch"].launch(handle, module.arguments(remapped, group_ids=(0,)))
            remapped["batch"].wait(run, timeout=300)
            outputs = collector(worker, remapped)
            for check in case_module.final_checks.values():
                errors, count = check(case, outputs)
                assert count > 0 and not errors, "\n".join(errors)
        finally:
            remapped["batch"].close()
    finally:
        worker.unregister(handle)


def test_resident_gate_dispatch(worker, tmp_path):
    case = "fixed_batch"
    gate_inputs = gate_golden.make_inputs(case)
    producer = gate.prepare(worker, gate_inputs)
    run, (producer_entry,) = gate.launch(worker, gate.build(build_dir=tmp_path / "gate"), producer, group_ids=(0, 1))
    producer["batch"].wait(run, timeout=300)
    worker.unregister(producer_entry)
    views = gate_runner.collect(worker, producer)
    errors, count = wse_views.check_precision(case, views)
    assert count > 0 and not errors, errors

    inputs = ffn_case.golden.make_inputs(case)
    binding = ffn.prepare(worker, dict(inputs, gate=producer))
    cap = producer["capacity"]
    for rank, sources in enumerate(binding["sources"]):
        for slot, view in sources.items():
            members = EXPERT_UP[slot]
            owner = next((i for i in members if producer["owners"][i] == binding["owners"][rank]), members[0])
            source = producer["plans"][owner].endpoint("dispatch")
            assert view.base == source.address.base + (0 if rank in members else cap * 5280)
            table = binding["plans"][rank].endpoint(f"{slot}_source")
            assert read(worker, table, "<u8", (5,))[0] == view.base
    retained = {view.tensor.buffer.identity for sources in binding["sources"] for view in sources.values()}
    assert retained <= worker._fixed_allocations.keys()

    run, (entry,) = ffn.launch(worker, ffn.build(build_dir=tmp_path / "ffn"), binding, group_ids=(0,))
    try:
        binding["batch"].wait(run, timeout=300)
        assert retained <= worker._fixed_allocations.keys()
        actual = ffn_runner.collect(worker, binding)
        for slot in range(4):
            prefix = f"slot{slot}_"
            rows = int(wse_views.gather(views[prefix + "slot_count"])[0].view("<u8").item())
            codes = wse_views.gather(views[prefix + "expert_input_q"])[0, :rows]
            scales = wse_views.gather(views[prefix + "expert_input_s"])[0, :rows]
            expected = ffn_case.golden.expert_rows(inputs, slot, codes, scales)
            fields = ("expert_full_q", "expert_full_s", "result")
            for field, kind, reference in zip(fields, ("codes", "scales", "result"), expected, strict=True):
                for observed in actual[prefix + field].values():
                    verdict = ffn_case.golden.measure(observed[:rows], reference, kind)
                    assert verdict["passed"], (slot, field, verdict)
                    np.testing.assert_array_equal(observed[rows:], 0)
    finally:
        binding["batch"].close()
        worker.unregister(entry)
    assert retained.isdisjoint(worker._fixed_allocations)


def test_resident_gate_dispatch_disjoint_slot0(worker, tmp_path):
    """Move all 24 Slot 0 consumers away from their Gate replicas on one Device."""
    case = "fixed_batch"
    gate_inputs = gate_golden.make_inputs(case)
    producer = gate.prepare(worker, gate_inputs)
    run, (producer_entry,) = gate.launch(worker, gate.build(build_dir=tmp_path / "gate"), producer, group_ids=(0, 1))
    producer["batch"].wait(run, timeout=300)
    worker.unregister(producer_entry)
    views = gate_runner.collect(worker, producer)
    errors, count = wse_views.check_precision(case, views)
    assert count > 0 and not errors, errors

    slot0_gate_cores = {producer["owners"][r] for r in EXPERT_UP[0]}
    ffn_placement = tuple(reversed(DEFAULT_CORE_IDS))
    inputs = ffn_case.golden.make_inputs(case)
    binding = ffn.prepare(worker, dict(inputs, gate=producer), placement=ffn_placement)
    slot0_ffn_cores = {binding["owners"][r] for r in EXPERT_UP[0]}
    assert len(slot0_ffn_cores) == len(slot0_gate_cores) == 24
    assert slot0_gate_cores.isdisjoint(slot0_ffn_cores)

    run, (entry,) = ffn.launch(worker, ffn.build(build_dir=tmp_path / "ffn"), binding, group_ids=(0,))
    try:
        binding["batch"].wait(run, timeout=300)
        actual = ffn_runner.collect(worker, binding)
        for slot in range(4):
            prefix = f"slot{slot}_"
            rows = int(wse_views.gather(views[prefix + "slot_count"])[0].view("<u8").item())
            codes = wse_views.gather(views[prefix + "expert_input_q"])[0, :rows]
            scales = wse_views.gather(views[prefix + "expert_input_s"])[0, :rows]
            expected = ffn_case.golden.expert_rows(inputs, slot, codes, scales)
            fields = ("expert_full_q", "expert_full_s", "result")
            for field, kind, reference in zip(fields, ("codes", "scales", "result"), expected, strict=True):
                for observed in actual[prefix + field].values():
                    verdict = ffn_case.golden.measure(observed[:rows], reference, kind)
                    assert verdict["passed"], (slot, field, verdict)
                    np.testing.assert_array_equal(observed[rows:], 0)
    finally:
        binding["batch"].close()
        worker.unregister(entry)
