# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Host unit tests for DSv4.1 C2 Full golden alignment contracts."""

import struct
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from tests.st.wse.host_build_graph.dsv41.cases.common.golden import index_projection, layer_math
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.attention import _a5_pv, recipes_attention_rows
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_encoding import fp4_pack
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_history import index_keys
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_projection import fused_query_packet
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_search import main_cache_encoding
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import encode_fp8
from tests.st.wse.host_build_graph.dsv41.cases.layers import context as layer_context
from tests.st.wse.host_build_graph.dsv41.cases.layers.l2_c2_full import application as l2_application
from tests.st.wse.host_build_graph.dsv41.common.indexer_qw import (
    index_cache_basis,
    require_index_cache_basis,
)
from tests.st.wse.host_build_graph.dsv41.common.tensor_transfer import Endpoint
from tests.st.wse.host_build_graph.dsv41.operators.k import program as k
from tests.st.wse.host_build_graph.dsv41.operators.mla_prolog.kernels.orchestration import deploy as mla_deploy
from tests.st.wse.host_build_graph.dsv41.operators.q.kernels.orchestration import layout as q_layout
from tests.st.wse.host_build_graph.dsv41.operators.qa_norm.kernels.orchestration.deploy import Binding as QaNormBinding


def test_a5_partial_tile_uses_zero_for_max_only():
    query = np.eye(1, 16, dtype=np.float32)
    sink = np.array([-5], dtype=np.float32)
    a5 = recipes_attention_rows(query, [-query], sink, a5_mla=True)
    wse = recipes_attention_rows(query, [-query], sink)
    assert a5[0, 0] == -0.98828125
    assert wse[0, 0] == -0.9921875


def test_a5_pv_accumulates_k16_before_adding_tail():
    values = np.zeros((17, 1), dtype=np.float32)
    values[[0, 1, 16], 0] = [2**24, 1, -(2**24)]
    result = _a5_pv(np.ones((1, 17), dtype=np.float32), values)
    assert result[0, 0] == 0


def test_main_cache_preserves_signed_zero_in_empty_groups():
    row = np.zeros(512, np.float32)
    row[-4:] = [-0.0, 0.0, 0.0, -0.0]
    packed = main_cache_encoding(row)
    assert packed[254:256] == bytes((0x08, 0x80))
    assert packed[256:] == bytes(64)


def test_split_half_rotation_and_zero_scale():
    qr = np.eye(1, 32, dtype="f4")
    w = np.zeros((128, 32), "f4")
    w[64, 0], w[96, 0] = 1, -6
    cs = np.zeros((1, 32, 2), "f4")
    cs[..., 1] = 1
    packet = fused_query_packet(qr, [(encode_fp8(w), np.full((128, 1), 127, "u1"))], cs)
    expected = np.zeros((1, 1, 68), "u1")
    expected[0, 0, [32, 48]] = [7, 6]
    expected[..., 64:] = [127, 127, 127, 125]
    np.testing.assert_array_equal(packet, expected)


def test_fp4_midpoints_are_specific_to_each_prologue():
    x = np.zeros((1, 32), "f4")
    x[0, :8] = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5, 6]
    for mode, codes in (
        ("k", [0x10, 0x32, 0x54, 0x76]),
        ("fused_q", [0x21, 0x43, 0x65, 0x77]),
        ("q", [0x20, 0x42, 0x64, 0x76]),
    ):
        np.testing.assert_array_equal(fp4_pack(x, mode)[0, :4], codes)


def test_history_is_not_relabelled():
    c2 = dict(index_ratio=2)
    with pytest.raises(ValueError, match="rope-mxfp4-fused-k-v1.*received .*rope-mxfp4-rne-v1"):
        require_index_cache_basis(index_cache_basis({}), c2)
    old, new = (index_keys(41083, 511, options) for options in ({}, c2))
    assert np.any(old[0] != new[0])
    np.testing.assert_array_equal(old[1], new[1])


def test_l2_application_comparison_rules_and_wse_flags():
    outputs = {
        "slot0_result": np.zeros((1, 16, 5120), "f4"),
        "weights": np.zeros((8, 1, 6), "f4"),
        "c2_state": np.zeros((8, 2, 64), "f4"),
        "split_k": np.zeros(64, "u1"),
    }
    rules = {}

    def compare(name, expected, **options):
        rules[name] = options

    sample = SimpleNamespace(options={"layer": 14})
    with (
        patch.object(l2_application.context, "make_inputs", return_value=sample) as make_inputs,
        patch.object(layer_context.layer_math, "layer_reference", return_value=outputs) as reference,
    ):
        l2_application.example("with_engram", lambda _inputs: {key: key for key in outputs}, compare)
    make_inputs.assert_called_once_with(2, "with_engram")
    reference.assert_called_once_with(sample, wse_mhc=True)
    assert rules["split_k"] == {}
    assert rules["weights"] == dict(atol=1e-5, rtol=1e-4, max_nrms=0.008)
    assert rules["c2_state"] == dict(atol=1e-5, rtol=1e-4, max_nrms=0.008)
    assert rules["slot0_result"] == dict(atol=0.002, rtol=0.016, max_nrms=0.008)

    # Context binding forwards cross_page_top512 and uses WSE mHC reductions for L2, L14, and L3.
    with patch.object(layer_context.c2, "make_inputs", return_value=sample) as c2_inputs:
        assert layer_context.make_inputs(2, "cross_page_top512") is sample
    c2_inputs.assert_called_once_with("cross_page_top512")

    l3_sample = SimpleNamespace(options={"layer": 3})
    l3_cpu = SimpleNamespace(options={"layer": 3, "cpu": True})
    with (
        patch.object(layer_context, "cpu_inputs", return_value=l3_cpu) as cpu_inputs,
        patch.object(layer_context.layer_math, "layer_reference", return_value=outputs) as reference,
    ):
        layer_context.reference(l3_sample)
    cpu_inputs.assert_called_once_with(l3_sample)
    reference.assert_called_once_with(l3_cpu, wse_mhc=True)


def test_qa_norm_output_endpoints_preserve_logical_rank_order():
    cores = (tuple(reversed(range(20))),) * 4

    def windows(size):
        return tuple({core: (4 * i + child, size) for i, core in enumerate(row)} for child, row in enumerate(cores))

    binding = QaNormBinding(
        cores=cores,
        device_ids=tuple(range(4)),
        token_count=8,
        worker=SimpleNamespace(device_memory=lambda worker_id: worker_id),
        outputs={
            name: dict(cores=cores, windows=windows(size)) for name, size in (("qr_codes", 128), ("qr_scales", 4))
        },
    )

    def endpoint(window, *, memory, child, core, device_id):
        rank, size = window
        assert rank == 4 * cores[child].index(core) + child
        return Endpoint(SimpleNamespace(nbytes=size), size, child, core, device_id)

    with patch("tests.st.wse.host_build_graph.dsv41.operators.qa_norm.kernels.orchestration.deploy.endpoint", endpoint):
        endpoints = binding.output_endpoints
    assert list(endpoints["qr_codes"]) == list(range(80))
    assert list(endpoints["qr_scales"]) == list(range(80))
    assert all(isinstance(ep, Endpoint) for ep in endpoints["qr_codes"].values())
    with patch.object(mla_deploy, "TaskHandle", object):
        source = mla_deploy.qr_source(endpoints["qr_codes"], endpoints["qr_scales"], object())
    shards = source["shards"]
    assert isinstance(shards, list)
    for rank, shard in enumerate(shards):
        assert isinstance(shard, dict)
        assert (shard["owner"], shard["row"], shard["column"]) == (rank, rank // 10, 128 * (rank % 10))


def test_fused_q_sram_layout():
    for fused, profile, width in ((False, 2, 128), (True, 3, 256)):
        frame = q_layout.Frame(7, (3, 0), range(8), local_weight=False, transform=False, fused_q=fused)
        assert frame.sizes["rope"] == 64 * width
        assert frame.sizes["other"] == 7 * width
        assert frame.sizes.get("angles", 0) == (512 if fused else 0)
        assert frame.outputs[3] == frame.offsets["rope"] + 7 * width
        assert set(frame.outputs.values()) == set(struct.unpack("<16I", frame.projection_control())[8:])
        post = q_layout.POST.unpack(frame.post_control(profile, 1))
        assert post[2] == profile
        assert post[4] == 64 * width
    with pytest.raises(ValueError, match="direct quantization"):
        q_layout.Frame(7, (3, 0), range(8), local_weight=False, transform=True, fused_q=True)


def test_flash_layer_uses_checkpoint_rms_epsilon():
    x = np.full((8, 1), 2.0**-16, "f4")
    wk = np.ones((512, 1), "f4")
    gamma = np.ones(512, "f4")
    state = np.zeros((2, 512), "f4")
    data = dict(x=x, wk=wk, wg=wk, gamma=gamma, state=state, start=0, ratio=2)
    assert np.all(index_projection.compressor_outputs(data)["latent_k64"] == np.float32(0.0152587890625))
    sample = dict(operands=(None, None, None, wk, wk, gamma, state, None), history=())
    with patch.object(layer_math, "fused_index_cache", return_value={}) as write:
        layer_math._recipes_source_cache(dict(index_ratio=2, index_start=0), x, {}, sample)
    np.testing.assert_array_equal(write.call_args.args[0], np.ones((4, 512), "f4"))


def test_k_orchestration_signatures():
    with (
        patch.object(k, "_kernel") as kernel,
        patch.object(k.indexer_exchange, "build_core"),
        patch.object(k.indexer_runtime, "Program"),
    ):
        k.build(build_dir="build")
    post, pipeline = kernel.call_args_list
    assert post.args[2] == [k.D.IN] * 5 + [k.D.INOUT] * 5 + [k.D.SCALAR]
    assert pipeline.args[2] == [k.D.INOUT, k.D.IN] + [k.D.SCALAR] * 10


def test_a5_pre_mix_rounds_between_k16_fragments():
    x = np.ones((1, 4, 16), dtype=np.float32)
    fn = np.zeros((24, 4, 16), dtype=np.float32)
    # Adding one to 2**24 rounds back to 2**24 before cancellation.
    fn[0, :3, 0] = (2**24, 1, -(2**24))
    result = layer_math._recipes_hc_pre_rms(
        x, np.ones((1, 4), "f4"), fn, np.ones(16, "f4"), np.ones(3, "f4"), np.zeros(24, "f4"), a5_mhc=True
    )
    assert result["coefficients"][0, 0] == np.float32(0.5 + 1e-6)
