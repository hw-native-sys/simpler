# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Validate the single-Device residual and expert stages against their original goldens."""

import json
from contextlib import ExitStack

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig, RunPreparationRefused
from simpler.wse import SramBinding

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import CORES, EXPERT_UP, expert_owners
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_validation import native_span, read
from tests.st.wse.host_build_graph.dsv41.cases.extra_tests.dispatch_counts import verify_routed_sends
from tests.st.wse.host_build_graph.dsv41.cases.layers.dspark_swa.golden import draft_moe
from tests.st.wse.host_build_graph.dsv41.cases.layers.dspark_swa.test_dspark_swa import _check_draft
from tests.st.wse.host_build_graph.dsv41.cases.operators.ffn import golden
from tests.st.wse.host_build_graph.dsv41.cases.operators.ffn import inputs as samples
from tests.st.wse.host_build_graph.dsv41.cases.operators.ffn import test_ffn as ffn_runner
from tests.st.wse.host_build_graph.dsv41.cases.operators.gate import golden as gate_golden
from tests.st.wse.host_build_graph.dsv41.cases.operators.gate import inputs as gate_samples
from tests.st.wse.host_build_graph.dsv41.cases.operators.gate import test_gate as gate_runner
from tests.st.wse.host_build_graph.dsv41.layers.dspark_swa import program as moe
from tests.st.wse.host_build_graph.dsv41.operators.ffn import program as ffn
from tests.st.wse.host_build_graph.dsv41.operators.gate import program as gate
from tests.st.wse.host_build_graph.dsv41.operators.wo_input.program import preparation
from tests.st.wse.host_build_graph.scene_helpers import requested_chip_level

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


# ── Execution ─────────────────────────


def test_resident_gate_dispatch(worker, tmp_path):
    _run_resident_dispatch(worker, tmp_path, disjoint=False)


def test_resident_gate_dispatch_disjoint_slot0(worker, tmp_path):
    _run_resident_dispatch(worker, tmp_path, disjoint=True)


def _run_resident_dispatch(worker, tmp_path, *, disjoint):
    case = "fixed_batch"
    inputs = samples.make_inputs(case)
    with ExitStack() as resources:
        # Only dispatch survives the next acquisition. Read all other Gate fields before it.
        with SramBinding(worker) as producer:
            cleanup = ExitStack()
            producer.callback(cleanup.close)
            args, routes = gate.prepare_fields(producer, gate_samples.make_inputs(case), cleanup=cleanup)
            handle = worker.register(gate.build_fields(build_dir=tmp_path / "gate"))
            producer.callback(worker.unregister, handle)
        resources.callback(producer.close)
        producer.wait(producer.launch(handle, args), timeout=300)
        views = gate_runner.collect_fields(worker, gate.gate_outputs(routes, observe_dispatch=True), 16)
        errors, count = gate_golden.check_precision(case, views)
        assert count > 0 and not errors, errors

        dispatch = routes["dispatch"]
        retained = {ep.address.identity for ep in dispatch}
        gate_cores = tuple(expert_owners())
        assert tuple(ep.core for ep in dispatch) == tuple(gate_cores[r] for group in EXPERT_UP for r in group)
        slot0 = {gate_cores[r] for r in EXPERT_UP[0]}
        # Rotate by 40 Cores so the rebound owners of EXPERT_UP[0] avoid the
        # 24 Cores that still hold the first dispatch slot. A 30-Core rotation
        # no longer separates them on the single 120-Core die.
        placement = (*range(40, 120), *range(40)) if disjoint else None
        owners = expert_owners(placement=placement)
        if disjoint:
            assert len(placement) == CORES and slot0.isdisjoint({owners[r] for r in EXPERT_UP[0]})

        # K244 consumes the original dispatch records, including nonlocal row counts.
        with preparation(worker, None, dict(batch=producer, cleanup=cleanup)) as batch:
            args, fields, cap = ffn.prepare_resident(batch, inputs, routes, placement=placement)
            entry = worker.register(ffn.build_resident(build_dir=tmp_path / "ffn"))
            batch.callback(worker.unregister, entry)
        resources.callback(batch.close)
        assert (args.tensor_count(), args.scalar_count(), cap) == (352, 16, 16)
        assert args.scalar(15) == 0
        for rank, core in enumerate(owners):
            assert (args.scalar(rank // 8) >> (8 * (rank % 8))) & 255 == core
        assert retained <= worker._fixed_allocations.keys()
        for index, endpoint in enumerate(dispatch):
            assert native_span(args.tensor(240 + index)) == (endpoint.address.base, endpoint.nbytes)
        batch.wait(batch.launch(entry, args), timeout=300)
        assert retained <= worker._fixed_allocations.keys()
        actual = ffn_runner.collect_fields(worker, fields, cap)
        for slot in range(4):
            prefix = f"slot{slot}_"
            rows = int(gate_golden.gather(views[prefix + "slot_count"])[0].view("<u8").item())
            codes = gate_golden.gather(views[prefix + "expert_input_q"])[0, :rows]
            scales = gate_golden.gather(views[prefix + "expert_input_s"])[0, :rows]
            expected = golden.expert_rows(inputs, slot, codes, scales)
            fields = ("expert_full_q", "expert_full_s", "result")
            for field, kind, reference in zip(fields, ("codes", "scales", "result"), expected, strict=True):
                for observed in actual[prefix + field].values():
                    verdict = golden.measure(observed[:rows], reference, kind)
                    assert verdict["passed"], (slot, field, verdict)
                    np.testing.assert_array_equal(observed[rows:], 0)
    assert retained.isdisjoint(worker._fixed_allocations)


def test_top6_boundary_tie():
    logits = np.zeros((1, 384), "f4")
    bias = np.zeros(384, "f4")
    bias[[7, 31, 49, 95, 383]] = 1
    choices, weights = gate_golden.select_from_logits(logits, bias)
    np.testing.assert_array_equal(choices, [[7, 31, 49, 95, 383, 0]])
    np.testing.assert_allclose(weights, 0.25, atol=1e-6)


def test_routed_transfer_boundaries():
    sources = (1024, 2048, 3072)
    pair = dict(device=0, sender=128, receiver=127, sources=sources, workspace=32768, notify_slot=0)
    sends = [
        dict(
            core_id=128,
            pe_id=0,
            src_device_id=0,
            src_core=128,
            dst_device_id=0,
            dst_core=127,
            src_offset=source,
            dst_offset=49152 + slot * 1024,
            rows=1,
            row_bytes=1024,
            dst_counter_offset=44736,
            notify_op="add_bytes",
            notify_bytes=1024,
            phases=["submit", "begin", "complete"],
        )
        for slot, source in enumerate(sources)
    ]
    assert verify_routed_sends(sends, **pair) == 3072
    with pytest.raises(ValueError, match="three routed"):
        verify_routed_sends([dict(sends[0], row_bytes=3072, notify_bytes=3072)], **pair)
    with pytest.raises(ValueError, match="three routed"):
        verify_routed_sends([dict(sends[0], row_bytes=256, notify_bytes=256)] * 12, **pair)
    for field, bad in (
        ("src_offset", sources[2]),
        ("dst_offset", 49152),
        ("dst_core", 126),
        ("notify_bytes", 0),
        ("dst_counter_offset", 44744),
        ("phases", ["submit", "begin"]),
    ):
        changed = [sends[0], dict(sends[1], **{field: bad}), sends[2]]
        with pytest.raises(ValueError, match=f"slot 1 {field}"):
            verify_routed_sends(changed, **pair)
    with pytest.raises(ValueError, match="notification offset"):
        # The notification field is 32 bits: a workspace ending exactly at 2**32 is rejected.
        verify_routed_sends(sends, **dict(pair, workspace=(1 << 32) - 11968, notify_slot=0))


def test_draft_fields(worker, tmp_path):
    rng = np.random.default_rng(414)
    post = bf16(rng.normal(size=(8, 4, 5120)))
    x = bf16(rng.normal(size=(8, 5120)))
    coeff = rng.normal(size=(8, 24)).astype("f4")
    coeff[:, 4] = 1
    coeff[:, 8::4] = 0
    x[:, 0] = [-1, 1, -1, 1, -1, 1, -1, 10]
    inputs, expected = draft_moe(post, x, coeff, seed=415)
    program = ffn.build_draft_moe(build_dir=tmp_path)
    with SramBinding(worker) as batch:
        fields = ffn.prepare_draft_inputs(batch, inputs)
        binding = moe.prepare_moe(batch, post, x, coeff, fields)
        args = moe.moe_arguments(binding)
        handle = worker.register(program)
        batch.callback(worker.unregister, handle)
    try:
        assert (args.tensor_count(), args.scalar_count()) == (960, 12)
        for rank in range(80):
            weights = fields["root"][9][rank]
            request = fields["root"][10][rank]
            assert request.nbytes == 5280
            assert weights.address.base != request.address.base
            assert fields["up_w"][rank].address.base == weights.address.base + 16896
            assert fields["down_w"][rank].address.base == weights.address.base + 16896 + fields["up_w"][rank].nbytes
        for slot, size in ((5, 64), (11, 3167), (9, 16896), (10, 5279)):
            groups = list(binding["root"])
            groups[slot] = (*groups[slot][:-1], groups[slot][-1].slice(0, size))
            bad = moe.moe_arguments(dict(binding, root=groups))
            with pytest.raises(RunPreparationRefused, match="dispatch_id=0"):
                worker.submit(handle, bad, CallConfig()).wait(timeout=300)
            ws = fields["gate_workspace"][0]
            assert not read(worker, ws, "u1", (ws.nbytes,)).any()
        batch.wait(batch.launch(handle, args), timeout=300)
        _check_draft(moe.collect_moe(worker, binding, observe=True), inputs, expected)
    finally:
        batch.close()


def test_expert_fields(worker, tmp_path):
    gate_data = gate_samples.make_inputs("fixed_batch")
    inputs = dict(
        gate=(gate_data["weights"], gate_data["bias"]),
        ep_mx=gate_data["external_mx"],
        xffn=gate_data["local"],
        options=gate_data["options"],
        expert_weights=samples.weights,
    )
    program = ffn.build_experts(build_dir=tmp_path)
    with SramBinding(worker) as batch:
        args, fields = ffn.prepare_experts(batch, inputs)
        handle = worker.register(program)
        batch.callback(worker.unregister, handle)
    try:
        assert args.tensor_count() == 450
        batch.wait(batch.launch(handle, args), timeout=300)
        views = ffn.expert_outputs(fields)
        expected = gate_golden.reference(gate_data)
        for name, dt, ref in (("selected", "<i4", expected.selected), ("weights", "<f4", expected.weights)):
            observed = np.stack([read(worker, ep, dt, (6,)) for ep in views[name]])
            if name == "selected":
                np.testing.assert_array_equal(observed, ref)
            else:
                np.testing.assert_allclose(observed, ref, atol=1e-3, rtol=1e-2)
        for slot, ref in enumerate(expected.slots):
            rows = len(ref.rows)
            for ep in views[f"slot{slot}_count"]:
                assert read(worker, ep, "<u8", (1,))[0] == rows
            result = read(worker, fields["output"][slot], "bf16", (16, 5120))
            target = golden.expert_rows(inputs, slot, ref.codes, ref.scales)[2]
            verdict = golden.measure(result[:rows], target, "result")
            assert verdict["passed"], (slot, verdict)
            np.testing.assert_array_equal(result[rows:], 0)
    finally:
        batch.close()


def test_activation_fields(worker, tmp_path, request):
    sample = gate_samples.make_inputs("fixed_batch")
    rng = np.random.default_rng(41136)
    coeff = np.zeros((8, 24), "f4")
    coeff[:, :4] = rng.normal(size=(8, 4))
    coeff[:, 4:8] = 1
    coeff[:, 8:12] = 1
    inputs = dict(
        gate=(sample["weights"], sample["bias"]),
        ep_mx=sample["external_mx"],
        xffn=sample["local"],
        options=sample["options"],
        expert_weights=samples.weights,
        publish_layer_output=True,
        post_z=bf16(rng.normal(size=(8, 4, 5120))),
        ffn_coeff=coeff,
        remote=bf16(rng.normal(size=(8, 3, 5120))),
    )
    program = ffn.build_experts(build_dir=tmp_path, keep=True, compensated_projection=True)
    with SramBinding(worker) as batch:
        args, fields = ffn.prepare_experts(batch, inputs)
        handle = worker.register(program)
        batch.callback(worker.unregister, handle)
    try:
        assert args.tensor_count() == 1253
        config = CallConfig()
        config.enable_dep_gen = True
        config.enable_chip_swimlane = requested_chip_level(request)
        config.output_prefix = str(tmp_path / "capture")
        batch.wait(batch.launch(handle, args, config), timeout=300)
        graph = json.loads((tmp_path / "capture/deps.json").read_bytes())
        assert [(task["kernel_ids"][0], task["block_num"]) for task in graph["tasks"]] == [
            (238, 120),
            (244, 120),
            (136, 120),
        ]
        gate_id, expert_id, combine_id = (int(task["task_id"]) for task in graph["tasks"])
        assert {(int(edge["pred"]), int(edge["succ"]), edge["source"]) for edge in graph["edges"]} == {
            (gate_id, expert_id, "tensormap"),
            (gate_id, combine_id, "tensormap"),
            (expert_id, combine_id, "tensormap"),
        }
        views = ffn.expert_outputs(fields)
        ids = np.stack([read(worker, e, "<i4", (6,)) for e in views["selected"]])
        weights = np.stack([read(worker, e, "<f4", (6,)) for e in views["weights"]])
        np.testing.assert_array_equal(ids, gate_golden.reference(sample).selected)
        routed = np.concatenate([read(worker, e, "bf16", (3, 8, 64)) for e in fields["packed"][:80]], axis=2)
        shared = np.concatenate([read(worker, e, "bf16", (8, 128)) for e in fields["packed"][80:]], axis=1)
        expected = np.zeros((8, 5120), "f4")
        for t in range(8):
            for i, weight in zip(ids[t], weights[t], strict=True):
                value = routed[i, t] if i < 3 else inputs["remote"][t, i - 3]
                expected[t] += weight * value
        expected = bf16(bf16(bf16(expected) + shared) + inputs["post_z"][:, 0])
        for rank in range(80):
            span = slice(rank * 64, rank * 64 + 64)
            np.testing.assert_array_equal(read(worker, fields["pre_mix"][rank], "<f4", (8, 4)), coeff[:, :4])
            np.testing.assert_array_equal(read(worker, fields["landing"][rank], "bf16", (8, 64)), shared[:, span])
            actual = read(worker, fields["x"][rank], "bf16", (8, 4, 64))
            np.testing.assert_array_equal(actual, np.broadcast_to(expected[:, None, span], actual.shape))
    finally:
        batch.close()
