# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Standalone Gate -> FFN -> Combine, with no host-supplied EP requests or returns."""

import numpy as np
import pytest
from simpler.task_interface import DataType

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.cann_hc import hc_post
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.experts import weights
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.layer_math import combine_experts
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.mhc import ffn_inputs
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16, mx_quantize
from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import read
from tests.st.wse.host_build_graph.dsv41.cases.ffn import golden as ffn_cpu
from tests.st.wse.host_build_graph.dsv41.cases.gate import golden as gate_cpu
from tests.st.wse.host_build_graph.dsv41.cases.multilayers.l0_l39_ep2 import test_l0_l39_ep2 as backbone
from tests.st.wse.host_build_graph.dsv41.cases.multilayers.l20_l24_l25.golden import nrms
from tests.st.wse.host_build_graph.dsv41.common.topology import CORES, physical_core_id
from tests.st.wse.host_build_graph.dsv41.multilayers.l0_l39.moe.program import deploy_moe_ep2

pytestmark = backbone.pytestmark
ep2_worker = backbone.ep2_worker


def _sample(rank, weight, bias):
    x, post, comb, _, _ = ffn_inputs(41080 + rank)
    routes = [[(origin, token) for origin in range(2) for token in range(8)] for _ in range(3)]
    routes.append([(0, t) for t in range(8)])
    rng = np.random.default_rng(41100 + rank)
    coeff = np.concatenate((rng.random((8, 4), dtype=np.float32), post, comb.reshape(8, 16)), axis=1)
    residual = bf16(rng.normal(0, 0.01, (8, 4, 5120)))
    return dict(
        gate=dict(local=x, weights=weight, bias=bias, external_mx=None, options=dict(slot_rows=routes)),
        expert=dict(expert_weights=weights, options=dict(seed=41112 + 1000 * rank)),
        coeff=coeff,
        residual=residual,
    )


def _reference(sample, peer):
    local = sample["gate"]
    external = mx_quantize(np.stack((local["local"], peer["gate"]["local"])))
    dispatch = gate_cpu.reference(dict(local, external_mx=external))
    np.testing.assert_array_equal(dispatch.selected, np.broadcast_to(np.arange(6), (8, 6)))
    experts = [
        ffn_cpu.expert_rows(sample["expert"], i, slot.codes, slot.scales)[2] for i, slot in enumerate(dispatch.slots)
    ]
    return dispatch, experts


def _check(layer, sample, ref, peer_ref):
    dispatch, experts = ref

    def collect(name, dtype, shape):
        return np.stack([read(layer.worker, ep, dtype, shape) for ep in layer.outputs[name]])

    np.testing.assert_array_equal(collect("selected", "<i4", (6,)), dispatch.selected)
    verdict = gate_cpu.measure(collect("weights", "<f4", (6,)), dispatch.weights, gate_cpu.GATE_WEIGHT)
    assert verdict["passed"], verdict
    packed = layer.outputs["packed"]
    outgoing = []
    for i, slot in enumerate(dispatch.slots):
        n = len(slot.rows)
        prefix = f"slot{i}_"
        np.testing.assert_array_equal(collect(prefix + "count", "<u8", (1,)), n)
        for suffix, expected in (("q", slot.codes), ("s", slot.scales)):
            ep = layer.outputs[prefix + "expert_input_" + suffix][0]
            actual = read(layer.worker, ep, "u1", (-1, expected.shape[1]))
            np.testing.assert_array_equal(actual[:n], expected)
        actual = np.concatenate([read(layer.worker, ep, "bf16", (n, -1)) for ep in packed[prefix + "result"]], axis=1)
        verdict = ffn_cpu.measure(actual, experts[i], "result")
        assert verdict["passed"], (i, verdict)
        if i < 3:
            # The peer's relative IDs 3..5 name our slots 0..2. Check the
            # transmitted selection positions and weights against its CPU Gate.
            peer_gate = peer_ref[0]
            positions = (peer_gate.selected == i + 3).argmax(axis=1)
            expected = peer_gate.weights[np.arange(8), positions]
            indices = [collect(prefix + f"index_{t + 8}", "<i4", (1,)).item() for t in range(8)]
            weights = [collect(prefix + f"weight_{t + 8}", "<f4", (1,)).item() for t in range(8)]
            np.testing.assert_array_equal(indices, positions)
            verdict = gate_cpu.measure(np.asarray(weights, dtype="<f4"), expected, gate_cpu.GATE_WEIGHT)
            assert verdict["passed"], (i, verdict)
            outgoing.append(actual[8:])

    remote = np.stack([slot[8:] for slot in peer_ref[1][:3]], axis=1)
    assert len(layer.outputs["rx"]) == 80
    incoming = np.concatenate(collect("rx", "bf16", (8, 3, 64)), axis=-1)
    verdict = ffn_cpu.measure(incoming, remote, "result")
    assert verdict["passed"], verdict
    logical = dict(
        choices=dispatch.selected,
        weights=dispatch.weights,
        expert=experts,
        mapping=sample["gate"]["options"]["slot_rows"],
    )
    combined = combine_experts(logical, remote)
    expected = hc_post(combined["ffn_output"], sample["residual"], sample["coeff"])
    actual = collect("x", "bf16", (8, 4, 64))
    for owner, part in enumerate(np.split(expected, 80, axis=-1)):
        error = nrms(actual[owner], part)
        assert error <= 0.008, (owner, error)
    np.testing.assert_array_equal(
        collect("pre_mix", "<f4", (8, 4)), np.broadcast_to(sample["coeff"][:, :4], (80, 8, 4))
    )
    return np.stack(outgoing, axis=1), incoming


def _run_moe(worker, devices, trace, root, *, asymmetric=False):
    start = trace.stat().st_size if trace.exists() else 0
    _, _, _, weight, bias = ffn_inputs(41080)
    # The same six relative routes on each rank: three local slots, then three on the peer.
    bias.fill(-10)
    bias[:6] = (60, 50, 40, 30, 20, 10)
    samples = [_sample(i, weight, bias) for i in range(2)]
    with deploy_moe_ep2(worker, samples, device_ids=devices, build_dir=root) as layers:
        backbone._traffic(trace, devices, [[layer] for layer in layers], start=start)
        if asymmetric:
            left, right = (layer.stages["gate"]["ep2_config"] for layer in layers)
            for stage in ("gate", "combine"):
                for a, b in zip(left.endpoints(stage), right.endpoints(stage)):
                    assert a.address.l2_addr != b.address.l2_addr
        refs = [_reference(samples[i], samples[1 - i]) for i in range(2)]
        (tx0, rx0), (tx1, rx1) = [_check(layer, samples[i], refs[i], refs[1 - i]) for i, layer in enumerate(layers)]
        assert not np.array_equal(tx0, tx1)
        np.testing.assert_array_equal(rx0, tx1)
        np.testing.assert_array_equal(rx1, tx0)


def test_moe_ep2(ep2_worker, tmp_path):
    worker, devices, trace = ep2_worker
    _run_moe(worker, devices, trace, tmp_path / "moe")
    assert not worker._fixed_allocations


@pytest.mark.device_count(4)
def test_moe_ep2_relaunch(ep2_worker, tmp_path):
    """Reuse the same two children with non-contiguous devices and opposite launch orders."""
    worker, devices, trace = ep2_worker
    assert devices[1] - devices[0] > 1
    memory = worker.device_memory(worker_id=0)
    padding = memory.alloc_local([physical_core_id(i) for i in range(CORES)], shape=(4096,), dtype=DataType.UINT8)
    try:
        for index, order in enumerate((devices, devices[::-1])):
            _run_moe(worker, order, trace, tmp_path / f"launch{index}", asymmetric=True)
            assert set(worker._fixed_allocations) == {addr.identity for addr in padding}
    finally:
        memory.free_local(padding)
    assert not worker._fixed_allocations
