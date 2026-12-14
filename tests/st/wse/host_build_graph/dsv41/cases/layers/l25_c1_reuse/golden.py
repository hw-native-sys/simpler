# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""L25 CPU reference for the live L20/L24 handoff and four expert slots."""

from pathlib import Path

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.attention import (
    c1_reuse_attention,
    read_bf16,
    rotate,
    update_window,
    window_qkv,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.cann_hc import hc_post, hc_pre_rms
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.gate import select_from_logits
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.layer_math import evaluate_experts, tail_outputs
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16, mx_decode, rms_norm
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.projection import grouped_wo_logical, qa_projection
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.quant import quantize
from tests.st.wse.host_build_graph.dsv41.cases.common.layer_outputs import check, measure
from tests.st.wse.host_build_graph.dsv41.cases.layers.l20_c1_full.golden import make_inputs as source_inputs
from tests.st.wse.host_build_graph.dsv41.cases.layers.predecessors import bind_selection, private_window_and_cache


def make_inputs(case):
    inp = source_inputs("l20_c1_full")
    inp.options["layer"] = 25
    base, cache, incoming = private_window_and_cache(inp, layer=25, cache_layer=20)
    bind_selection(inp, base, cache, incoming, id_layer=24)
    return inp


def _read_mx_weights(root, n, k, *, groups=()):
    codes = np.fromfile(root / "w_nz.bin", "u1").reshape(*groups, n // 32, k, 32)
    scales = np.fromfile(root / "w_scale.bin", "u1").reshape(*groups, k // 64, n, 2)
    return (
        codes.swapaxes(-1, -2).reshape(*groups, n, k),
        scales.swapaxes(-2, -3).reshape(*groups, n, k // 32),
    )


def logical_inputs(sample):
    """Read the same logical operands as deployment, including live cache and selection."""
    opts, incoming = sample.options, sample.incoming
    (hidden, pre, fn, gamma, scale, base, wqa, wqa_scale), qr_gamma = sample.front
    window = Path(opts.get("rotated_cache_by_layer", {}).get(str(opts["layer"]), opts["cache_capture"]))
    native = Path(opts["native_root"])
    ffn = native / "ffn-hc-950"
    wo = Path(opts["capture_root"])
    positions = np.full((len(hidden), 512), -1, dtype="<i4")
    counts = np.asarray([len(row) for row in incoming["ids"]], dtype="<i4")
    for dest, row in zip(positions, incoming["ids"], strict=True):
        dest[: len(row)] = row

    operands = dict(
        hidden_states=hidden,
        pre_mix=pre,
        hc_attn_fn=fn,
        attn_gamma=gamma,
        hc_attn_scale=scale,
        hc_attn_base=base,
        wqa=wqa,
        wqa_scale=wqa_scale,
        qr_gamma=qr_gamma,
        kv_gamma=read_bf16(Path(opts["kv_norm"]) / "gamma.bin", 512),
        hc_ffn_fn=np.fromfile(ffn / "fn.bin", "<f4").reshape(24, 4, 5120),
        hc_ffn_scale=np.fromfile(ffn / "scales.bin", "<f4"),
        hc_ffn_base=np.fromfile(ffn / "base.bin", "<f4"),
        ffn_gamma=read_bf16(native / "norm-a3-D105/gamma.bin", 5120),
        gate_weight=sample.gate[0],
        gate_bias=sample.gate[1],
        window=np.fromfile(window / "initial.bin", "u1").reshape(256, 544),
        window_slots=np.fromfile(window / "slots.bin", "<u4"),
        window_visible=sample.attention["visible"],
        sink=sample.attention["sink"],
        compressed_pool=incoming["pool"],
        compressed_pages=incoming["table"],
        selected_positions=positions,
        selected_counts=counts,
    )
    for name in ("cos", "sin"):
        angles = Path(opts["rotation"]) / f"{name}.bin"
        operands[f"rope_{name}"] = np.fromfile(angles, "<f4").reshape(8, 64)[:, ::2]
    for name, directory, n, k, groups in (
        ("wqb", Path(opts["projection"]), 32768, 1280, ()),
        ("wkv", Path(opts["kv_projection"]), 512, 5120, ()),
        ("wo_a", wo / "D99", 1024, 4096, (8,)),
        ("wo_b", wo / "D102", 5120, 8192, ()),
    ):
        operands[name], operands[f"{name}_scale"] = _read_mx_weights(directory, n, k, groups=groups)
    return operands


def reference_pre_dispatch(inputs):
    """Evaluate the logical observations through the input to MoE dispatch."""
    x = inputs
    residual = x["hidden_states"]
    attn = hc_pre_rms(residual, x["pre_mix"], x["hc_attn_fn"], x["attn_gamma"], x["hc_attn_scale"], x["hc_attn_base"])
    codes, scales = quantize(attn["norm"], "ocp_e4m3")
    qa = qa_projection(codes, scales, x["wqa"], x["wqa_scale"])
    qr = rms_norm(qa, x["qr_gamma"])
    cos, sin = bf16(x["rope_cos"]), bf16(x["rope_sin"])
    qkv = window_qkv(qr, attn["norm"], x["wqb"], x["wqb_scale"], x["wkv"], x["wkv_scale"], cos, sin)
    window = update_window(qkv["kv_sum"], x["kv_gamma"], cos, sin, x["window"], x["window_slots"], norm_eps=1e-6)
    positions = [row[:count] for row, count in zip(x["selected_positions"], x["selected_counts"], strict=True)]
    fa = c1_reuse_attention(
        qkv["query"], window, x["window_visible"], x["sink"], x["compressed_pool"], x["compressed_pages"], positions
    )
    wo_input = mx_decode(*quantize(rotate(fa, cos, -sin).reshape(len(qa), 8, 4096), "ocp_e4m3"))
    attention, _ = grouped_wo_logical(wo_input, x["wo_a"], x["wo_a_scale"], x["wo_b"], x["wo_b_scale"])
    attn_residual = hc_post(attention, residual, attn["coefficients"])
    ffn = hc_pre_rms(
        attn_residual, attn["coefficients"][:, :4], x["hc_ffn_fn"], x["ffn_gamma"], x["hc_ffn_scale"], x["hc_ffn_base"]
    )
    hidden = ffn["norm"]
    selected, weights = select_from_logits(hidden @ x["gate_weight"].T, x["gate_bias"], upstream=True)
    return dict(
        attn_coefficients=attn["coefficients"],
        attn_norm=attn["norm"],
        qa=qa,
        qr=qr,
        window=window,
        attention=attention,
        attn_residual=attn_residual,
        ffn_coefficients=ffn["coefficients"],
        ffn_pre=ffn["coefficients"][:, :4],
        ffn_norm=hidden,
        selected=selected,
        weights=weights,
        dispatch_input=hidden,
    )


def evaluate(inputs):
    prefix = reference_pre_dispatch(logical_inputs(inputs))
    tail = evaluate_experts(inputs, prefix["dispatch_input"], prefix["selected"], prefix["weights"])
    return dict(tail, window=prefix["window"], post_z=prefix["attn_residual"], ffn_coeff=prefix["ffn_coefficients"])


def reference(inputs):
    return tail_outputs(inputs, evaluate(inputs))


__all__ = ["make_inputs", "reference", "check", "measure"]
