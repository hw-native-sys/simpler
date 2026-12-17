# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""L25 CPU reference for the live L20/L24 handoff and four expert slots."""

import hashlib
import io
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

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
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.layer_math import evaluate_experts
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16, mx_decode, rms_norm
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.projection import grouped_wo_logical, qa_projection
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.quant import quantize
from tests.st.wse.host_build_graph.dsv41.cases.ffn import golden as ffn_golden
from tests.st.wse.host_build_graph.dsv41.cases.gate import golden as gate_golden
from tests.st.wse.host_build_graph.dsv41.cases.gate import wse_views as gate_views
from tests.st.wse.host_build_graph.dsv41.cases.layers.l20_c1_full.golden import make_inputs as source_inputs
from tests.st.wse.host_build_graph.dsv41.cases.layers.predecessors import bind_selection, private_window_and_cache

from .remote_experts import remote_contribution

PRECISION_CHECK = "layer_precision"


def make_inputs(case):
    inp = source_inputs("l20_c1_full")
    inp.options["layer"] = 25

    base, cache, incoming = private_window_and_cache(inp, layer=25, cache_layer=20)
    bind_selection(inp, base, cache, incoming, id_layer=24)

    inp.ep_mx = gate_golden.quantize_round_up(inp.tensors["ep"].data)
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
    """Evaluate the resident multilayer path with its own Gate and FFN rules."""
    prefix = reference_pre_dispatch(logical_inputs(inputs))
    tail = evaluate_experts(inputs, prefix["dispatch_input"], prefix["selected"], prefix["weights"])
    return dict(tail, window=prefix["window"], post_z=prefix["attn_residual"], ffn_coeff=prefix["ffn_coefficients"])


def gate_inputs(inputs, prefix):
    return dict(local=prefix["dispatch_input"], external_mx=inputs.ep_mx, options=inputs.options)


def expert_inputs(inputs):
    return dict(options=dict(seed=inputs.options.get("expert_seed", 41112)), expert_weights=inputs.expert_weights)


def reference_experts(inputs, dispatch):
    """Evaluate the four slots through the last device output."""
    expert = expert_inputs(inputs)
    outputs = {}

    for slot, result in enumerate(dispatch.slots):
        hq, hs, value = ffn_golden.expert_rows(expert, slot, result.codes, result.scales)
        outputs.update(
            {
                f"slot{slot}_rows": result.rows,
                f"slot{slot}_codes": result.codes,
                f"slot{slot}_scales": result.scales,
                f"slot{slot}_hidden_codes": hq,
                f"slot{slot}_hidden_scales": hs,
                f"slot{slot}_output": value,
            }
        )
    return outputs


def combine_experts(ids, weights, experts, remote):
    """Combine BF16 expert rows using the single-card EP128 offload order."""
    local_by_token = {}
    for slot in range(3):
        rows = experts[f"slot{slot}_rows"]
        values = experts[f"slot{slot}_output"]
        local_by_token.update(
            {(slot, token): value for (rank, token), value in zip(rows, values, strict=True) if rank == 0}
        )

    # Local combine consumes FP32 routing weights and returns BF16 activations.
    combined = np.zeros_like(remote)
    for token, (route, weight) in enumerate(zip(ids, weights, strict=True)):
        for slot, scale in zip(route, weight, strict=True):
            value = local_by_token.get((slot, token))
            if value is not None:
                combined[token] += scale * value
    local = bf16(combined)
    routed = bf16(local + remote)

    shared = np.empty_like(remote)
    shared[experts["slot3_rows"][:, 1]] = experts["slot3_output"]
    return dict(local_output=local, routed_output=routed, ffn_output=bf16(routed + shared))


def reference_post_dispatch(inputs, prefix, experts):
    """Complete the layer reference for the Recipes replay."""
    hidden, ids, weights = (prefix[key] for key in ("dispatch_input", "selected", "weights"))
    remote = remote_contribution(hidden, ids, weights, expert_inputs(inputs)["options"]["seed"])
    combined = combine_experts(ids, weights, experts, remote)
    output = hc_post(combined["ffn_output"], prefix["attn_residual"], prefix["ffn_coefficients"])
    return dict(experts, **combined, remote_output=remote, layer_output=output)


def evaluate_device(sample, *, logical=None):
    prefix = reference_pre_dispatch(logical_inputs(sample) if logical is None else logical)
    dispatch = gate_golden.reference_dispatch(gate_inputs(sample, prefix), prefix["selected"], prefix["weights"])
    return prefix, reference_experts(sample, dispatch), dispatch


def device_reference(inputs, prefix, tail, dispatch):
    expected = gate_views.device_reference(gate_inputs(inputs, prefix), dispatch)
    expected["window"] = np.broadcast_to(prefix["window"], (80, 256, 544))
    for slot in range(4):
        expected[f"slot{slot}_count"] = expected.pop(f"slot{slot}_slot_count")

    cap = expected["slot3_expert_input_q"].shape[1]
    for slot in range(4):
        value = tail[f"slot{slot}_output"]
        result = np.zeros((1, cap, 5120), "f4")
        result[0, : len(value)] = value
        expected[f"slot{slot}_result"] = result
    return expected


def save_device_reference(inputs, directory):
    """Persist the reference from the same input object used to prepare the scene."""
    prefix, experts, dispatch = evaluate_device(inputs)
    expected = device_reference(inputs, prefix, experts, dispatch)
    with NamedTemporaryFile(dir=directory, prefix=".l25-reference-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            np.savez_compressed(stream, **expected)
            stream.flush()
            digest = hashlib.sha256(temporary.read_bytes()).hexdigest()
            path = directory / f"l25-reference-{digest}.npz"
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    return dict(file=str(path.resolve()), sha256=digest)


def load_device_reference(reference):
    contents = Path(reference["file"]).read_bytes()
    if hashlib.sha256(contents).hexdigest() != reference["sha256"]:
        raise ValueError("L25 reference digest mismatch")
    with np.load(io.BytesIO(contents), allow_pickle=False) as archive:
        return dict(archive)


def check_precision(case, views, *, comparisons=None, exported=None):
    expected = load_device_reference(views["window"].reference)
    if views.keys() != expected.keys():
        raise ValueError("L25 outputs differ from the bound reference")

    if exported is not None and (
        exported.keys() != expected.keys()
        or any(
            value.dtype != exported[name].dtype or not np.array_equal(value, exported[name])
            for name, value in expected.items()
        )
    ):
        raise ValueError("L25 per-output references differ from the bound archive")

    # The layer keeps its original *_count view names. The Gate checker also
    # compares every replica and aligns the valid rows before checking metadata.
    dispatch_fields = {
        (name[:-6] + "_slot_count" if name.endswith("_count") else name): value
        for name, value in expected.items()
        if name != "window" and not name.endswith("_result")
    }
    dispatch_views = dict(views)
    for slot in range(4):
        dispatch_views[f"slot{slot}_slot_count"] = views[f"slot{slot}_count"]

    observations, orders = gate_views.device_observations(dispatch_views, dispatch_fields)
    results = {name: gate_golden.measure(*values) for name, values in observations.items()}
    results["window"] = gate_golden.measure(gate_views.gather(views["window"]), expected["window"])

    for slot in range(4):
        name = f"slot{slot}_result"
        actual = gate_views.gather(views[name])
        reference_value = expected[name]
        if slot < 3 and slot not in orders:
            results[name] = dict(passed=False, elements=int(reference_value.size), reason="invalid source mapping")
            continue
        if actual.shape != reference_value.shape or actual.dtype != reference_value.dtype:
            results[name] = ffn_golden.measure(actual, reference_value, "exact")
            continue
        if slot in orders:
            actual = actual[:, orders[slot]]
        rows = expected[f"slot{slot}_count"][0].view("<u8").item()
        # Keep the FFN budget per token so another token cannot absorb a bad shard.
        for row in range(rows):
            results[f"{name}/row{row}"] = ffn_golden.measure(actual[:, row], reference_value[:, row], "result")
        results[f"{name}/padding"] = ffn_golden.measure(actual[:, rows:], reference_value[:, rows:], "exact")

    if comparisons is not None:
        comparisons.update(output_comparisons(expected, results))
    print(json.dumps(dict(case=case, observations=results), sort_keys=True), flush=True)
    return (
        [f"{case} {name}: {result}" for name, result in results.items() if not result["passed"]],
        sum(result["elements"] for result in results.values()),
    )


def output_comparisons(expected, results):
    """Retain every final-check observation under its original device output."""
    grouped = {name: {} for name in expected}
    for observation, result in results.items():
        name = observation.partition("/")[0].replace("_slot_count", "_count")
        name = name.replace("_local_expert_", "_index_").replace("_selection_weight_", "_weight_")
        grouped[name][observation] = result
    if not all(grouped.values()):
        raise ValueError("missing L25 output comparison")
    return {
        name: dict(
            passed=all(result["passed"] for result in checks.values()),
            elements=sum(result["elements"] for result in checks.values()),
            observations=checks,
        )
        for name, checks in grouped.items()
    }
