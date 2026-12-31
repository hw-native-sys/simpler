# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Host unit tests for DSv4.1 C2 Full golden alignment contracts."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from simpler import Worker, WorkerSpec

from tests.st.wse.host_build_graph.dsv41.cases.common.golden import index_projection, layer_math
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.attention import _a5_pv, recipes_attention_rows
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.backbone import index_keys
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_projection import fp4_pack, fused_query_packet
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_search import main_cache_encoding
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import encode_fp8
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support import context as layer_context
from tests.st.wse.host_build_graph.dsv41.cases.layers.l2_c2_full import inputs as l2_application
from tests.st.wse.host_build_graph.dsv41.common.communication.tensor_transfer import Endpoint
from tests.st.wse.host_build_graph.dsv41.operators.indexer_k import program as k
from tests.st.wse.host_build_graph.dsv41.operators.indexer_q import program as q_layout
from tests.st.wse.host_build_graph.dsv41.operators.indexer_qw.program import (
    index_cache_basis,
    require_index_cache_basis,
)
from tests.st.wse.host_build_graph.dsv41.operators.qa_norm import program as qa_norm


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
    with patch.object(l2_application, "make_inputs", return_value=sample) as c2_inputs:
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
    placement = tuple(reversed(range(120)))
    with Worker(WorkerSpec(2, device_id=0), platform="wsesim", runtime="host_build_graph") as worker:
        worker.init()
        values = dict(qa=np.ones((8, 1280), "f4"), gamma=np.ones(1280, "f4"))
        binding = qa_norm.prepare(worker, values, cores=placement, publish_bf16=False)
        try:
            endpoints = binding.output_endpoints
            assert list(endpoints["qr_codes"]) == list(range(80))
            assert list(endpoints["qr_scales"]) == list(range(80))
            shards = q_layout.pending_source(binding)["shards"]
            assert isinstance(shards, list) and len(shards) == 80
            for rank, shard in enumerate(shards):
                assert isinstance(shard, dict)
                assert (shard["owner"], shard["row"], shard["column"]) == (rank, rank // 10, 128 * (rank % 10))
                packet = binding.args.tensor(rank)
                for name, field, size, offset in (("qr_codes", "payload", 128, 0), ("qr_scales", "scale", 4, 128)):
                    ep = shard[field]
                    assert isinstance(ep, Endpoint)
                    assert ep == endpoints[name][rank]
                    assert (ep.child, ep.device_id, ep.core, ep.nbytes) == (
                        0,
                        0,
                        placement[30 * (rank % 4) + rank // 4],
                        size,
                    )
                    assert ep.address.base == int.from_bytes(packet.buffer.body, "little") + packet.byte_offset + offset
        finally:
            binding["batch"].close()


def test_fused_q_sram_layout(tmp_path):
    import subprocess  # noqa: PLC0415

    from simpler_setup.kernel_compiler import KernelCompiler  # noqa: PLC0415

    compiler = KernelCompiler("wsesim")
    source = tmp_path / "query.cpp"
    source.write_text(r"""
#include "operators/indexer_qw/kernels/orchestration/layout.h"
#include <cassert>
using namespace dsv41::indexer_qw;
int main() {
    IndexInputs fields{};
    fields.rank[7]=7;
    fields.token[7]=3;
    for (bool c1 : {true,false}) {
        fields.c1=c1;
        unsigned width=c1?128:256;
        unsigned first=17408+64;
        assert(fields.half()==width);
        assert(rope_start(fields,7)==first+7*width);
        for (unsigned t=0;t<8;++t) {
            unsigned expected=t==3?rope_start(fields,7)+7*width:first+(t-(t>3))*width;
            assert(half_offset(fields,7,t)==expected);
        }
        assert(workspace_bytes(fields,7)==rope_start(fields,7)+64*width+24576);
    }
}
""")
    binary = tmp_path / "query"
    subprocess.run(
        [
            compiler.gxx15.cxx_path,
            "-std=c++17",
            *["-I" + p for p in compiler.get_orchestration_include_dirs("host_build_graph")],
            "-I" + str(compiler.project_root / "tests/st/wse/host_build_graph/dsv41"),
            str(source),
            str(compiler.project_root / "src/common/host_build_graph/host/orchestration/orch_binding.cpp"),
            "-o",
            str(binary),
        ],
        check=True,
        timeout=60,
    )
    subprocess.run([str(binary)], check=True, timeout=10)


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
        patch.object(k, "Program"),
    ):
        k.build(build_dir="build")
    post, pipeline = kernel.call_args_list
    assert post.args[2] == [k.D.IN] * 5 + [k.D.OUT] * 5 + [k.D.SCALAR]
    assert pipeline.args[2] == [k.D.INOUT, k.D.IN, k.D.IN, k.D.INOUT] + [k.D.SCALAR] * 5
    assert pipeline.kwargs["alternate"] == [k.D.INOUT, k.D.IN, k.D.IN] + [k.D.OUT] * 9 + [k.D.SCALAR] * 5


def test_a5_pre_mix_rounds_between_k16_fragments():
    x = np.ones((1, 4, 16), dtype=np.float32)
    fn = np.zeros((24, 4, 16), dtype=np.float32)
    # Adding one to 2**24 rounds back to 2**24 before cancellation.
    fn[0, :3, 0] = (2**24, 1, -(2**24))
    result = layer_math._recipes_hc_pre_rms(
        x, np.ones((1, 4), "f4"), fn, np.ones(16, "f4"), np.ones(3, "f4"), np.zeros(24, "f4"), a5_mhc=True
    )
    assert result["coefficients"][0, 0] == np.float32(0.5 + 1e-6)
