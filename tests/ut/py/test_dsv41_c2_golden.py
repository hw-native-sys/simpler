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
from tests.st.wse.host_build_graph.dsv41.cases.layers.l2_c2_full import application as l2_application
from tests.st.wse.host_build_graph.dsv41.common.indexer_qw import (
    index_cache_basis,
    make_qw_inputs,
    q_arguments,
    require_index_cache_basis,
)
from tests.st.wse.host_build_graph.dsv41.common.tensor_transfer import Endpoint
from tests.st.wse.host_build_graph.dsv41.operators.k import program as k
from tests.st.wse.host_build_graph.dsv41.operators.mla_prolog.kernels.orchestration import deploy as mla_deploy
from tests.st.wse.host_build_graph.dsv41.operators.q.kernels.orchestration import deploy as q_deploy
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


def test_wse_wo_comparison_includes_nrms_and_keeps_bytes_exact():
    outputs = {"attention_out": np.zeros((80, 8, 64), "f4"), "split_k": np.zeros(64, "u1")}
    rules = {}

    def compare(name, expected, **options):
        rules[name] = options

    with (
        patch.object(l2_application.golden, "make_inputs", return_value=None),
        patch.object(l2_application.golden, "reference", return_value=outputs) as reference,
    ):
        l2_application.example("with_engram", lambda _inputs: {key: key for key in outputs}, compare)
    reference.assert_called_once_with(None, wse_mhc=True, wse_wo=True)
    assert rules["split_k"] == {}
    assert rules["attention_out"] == dict(atol=0.01, rtol=1 / 128, max_nrms=0.008)


def test_qa_norm_output_endpoints_preserve_logical_rank_order():
    # Simulate bind_qa_norm populating outputs in child-major order (0, 4, 8, ...).
    outputs = {
        name: {
            4 * local + child: SimpleNamespace(base=(4 * local + child) * 4096, nbytes=4096)
            for child in range(4)
            for local in range(20)
        }
        for name in ("qr", "qr_codes", "qr_scales")
    }
    binding = QaNormBinding((0, 1, 2, 3), (tuple(range(20)),) * 4, (), (), {}, outputs, True)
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


def test_fused_q_header_and_phase_stride():
    args = q_arguments(make_qw_inputs(index_projection.sample(2), 120))
    for fused, mode in ((False, 2), (True, 3)):
        states = q_deploy.pack_initial_states(dict(args, fused_q=fused), 120)
        assert struct.unpack("<10I", states[0]["header"])[5] == mode
        if fused:
            assert all(state["sine"] and state["cosine"] for state in states)
    with pytest.raises(ValueError, match="phase_stride"):
        q_deploy._validate_fused_q(dict(args, fused_q=True, phase_stride=64))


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


def test_stage_inputs_cannot_override_wse_projection():
    with pytest.raises(ValueError, match="stage_inputs"):
        layer_math.evaluate_recipes(None, stage_inputs={}, wse_wo=True)


def test_k_orchestration_signatures():
    scalars = 7 + k.CORE_LIST_WORDS
    for count in (1, 4):
        fields = k.SIGNATURE(count)
        assert len(fields) == 11 * count + scalars
        assert fields[-scalars:] == [k.D.SCALAR] * scalars
        reads = (0, 1, 2, 3, 4, 10) if count == 1 else (0, 1, 3, 4, 5, 6, 10)
        assert fields[:-scalars] == [k.D.IN if i in reads else k.D.INOUT for i in range(11)] * count


def test_a5_pre_mix_rounds_between_k16_fragments():
    x = np.ones((1, 4, 16), dtype=np.float32)
    fn = np.zeros((24, 4, 16), dtype=np.float32)
    # Adding one to 2**24 rounds back to 2**24 before cancellation.
    fn[0, :3, 0] = (2**24, 1, -(2**24))
    result = layer_math._recipes_hc_pre_rms(
        x, np.ones((1, 4), "f4"), fn, np.ones(16, "f4"), np.ones(3, "f4"), np.zeros(24, "f4"), a5_mhc=True
    )
    assert result["coefficients"][0, 0] == np.float32(0.5 + 1e-6)
