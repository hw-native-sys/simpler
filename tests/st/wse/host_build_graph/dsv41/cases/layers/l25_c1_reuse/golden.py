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

from tests.st.wse.host_build_graph.dsv41.cases.common.golden import layer_math, remote_experts
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.attention import (
    c1_reuse_attention,
    rotate,
    update_window,
    window_qkv,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.cann_hc import (
    RMS_NORM_EPS,
    hc_post,
    hc_pre,
    hc_pre_rms,
    recipes_rms_norm,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.gate import select_from_logits
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16, mx_decode, rms_norm
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.projection import recipes_mx_dot, recipes_wo
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.quant import quantize
from tests.st.wse.host_build_graph.dsv41.cases.ffn import golden as ffn_golden
from tests.st.wse.host_build_graph.dsv41.cases.gate import golden as gate_golden
from tests.st.wse.host_build_graph.dsv41.cases.gate import wse_views as gate_views
from tests.st.wse.host_build_graph.dsv41.cases.layers.c1_inputs import expert_inputs, front_inputs
from tests.st.wse.host_build_graph.dsv41.cases.layers.l20_c1_full.golden import make_inputs as source_inputs
from tests.st.wse.host_build_graph.dsv41.cases.layers.predecessors import bind_selection, private_window_and_cache
from tests.st.wse.host_build_graph.dsv41.cases.layers.production_moe import reference_experts

PRECISION_CHECK = "layer_precision"


def make_inputs(case):
    inp = source_inputs("l20_c1_full")
    inp.options["layer"] = 25

    base, cache, incoming = private_window_and_cache(inp, layer=25, cache_layer=20)
    bind_selection(inp, base, cache, incoming, id_layer=24)
    # The input factory already quantized the rows that other ranks request
    # with the round-up MX rule of production routing (``ep_mx``).
    return inp


def logical_inputs(sample):
    """Read the same logical operands as deployment, including live cache and selection."""
    operands = front_inputs(sample)
    positions = np.full((len(operands["hidden_states"]), 512), -1, dtype="<i4")
    counts = np.asarray([len(row) for row in sample.incoming["ids"]], dtype="<i4")
    for dest, row in zip(positions, sample.incoming["ids"]):
        dest[: len(row)] = row
    operands.update(selected_positions=positions, selected_counts=counts)
    return operands


def reference_pre_dispatch(inputs):
    """Evaluate the logical observations through the input to MoE dispatch."""
    x = inputs
    residual = x["hidden_states"]
    # Every normalisation of the layer takes the epsilon of the model's configuration.
    attn = hc_pre_rms(
        residual,
        x["pre_mix"],
        x["hc_attn_fn"],
        x["attn_gamma"],
        x["hc_attn_scale"],
        x["hc_attn_base"],
        norm_eps=RMS_NORM_EPS,
    )
    codes, scales = quantize(attn["norm"], "ocp_e4m3")
    qa = bf16(recipes_mx_dot(mx_decode(codes, scales), mx_decode(x["wqa"], x["wqa_scale"])))
    qr = rms_norm(qa, x["qr_gamma"], eps=RMS_NORM_EPS)

    cos, sin = bf16(x["rope_cos"]), bf16(x["rope_sin"])
    qkv = window_qkv(qr, attn["norm"], x["wqb"], x["wqb_scale"], x["wkv"], x["wkv_scale"], cos, sin)
    window = update_window(
        qkv["kv_sum"], x["kv_gamma"], cos, sin, x["window"], x["window_slots"], norm_eps=RMS_NORM_EPS
    )

    positions = [row[:count] for row, count in zip(x["selected_positions"], x["selected_counts"])]
    fa = c1_reuse_attention(
        qkv["query"], window, x["window_visible"], x["sink"], x["compressed_pool"], x["compressed_pages"], positions
    )

    wo_input = mx_decode(*quantize(rotate(fa, cos, -sin).reshape(len(qa), 8, 4096), "ocp_e4m3"))
    attention = recipes_wo(wo_input, x["wo_a"], x["wo_a_scale"], x["wo_b"], x["wo_b_scale"])
    attn_residual = hc_post(attention, residual, attn["coefficients"])

    ffn = hc_pre(
        attn_residual,
        attn["coefficients"][:, :4],
        x["hc_ffn_fn"],
        x["hc_ffn_scale"],
        x["hc_ffn_base"],
        norm_eps=RMS_NORM_EPS,
    )
    hidden = recipes_rms_norm(ffn["y"], x["ffn_gamma"], eps=RMS_NORM_EPS)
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
    """Evaluate L25 for the resident chain, in the layout of layer_math.evaluate_recipes.

    The three-layer case calls this and feeds the result to
    layer_math.tail_outputs and layer_math.recipes_moe_tail. The values come
    from the same reference as the L25 precision check and the L25 replay.
    """
    prefix, experts, dispatch = evaluate_device(inputs)
    return dict(
        expert=[experts[f"slot{slot}_output"] for slot in range(4)],
        mapping=[list(map(tuple, result.rows)) for result in dispatch.slots],
        choices=prefix["selected"],
        weights=prefix["weights"],
        window=prefix["window"],
        post_z=prefix["attn_residual"],
        ffn_coeff=prefix["ffn_coefficients"],
        dispatch_input=prefix["dispatch_input"],
    )


def gate_inputs(inputs, prefix):
    return dict(local=prefix["dispatch_input"], external_mx=inputs.ep_mx, options=inputs.options)


def expert_result(ids, weights, experts):
    """The MoE operands of one dispatch, in the layout of layer_math.evaluate_recipes.

    ``experts`` holds ``slot{slot}_rows`` and ``slot{slot}_output`` of the
    four slots.
    """
    return dict(
        choices=np.asarray(ids),
        weights=np.asarray(weights),
        mapping=[[(int(rank), int(token)) for rank, token in experts[f"slot{slot}_rows"]] for slot in range(4)],
        expert=[experts[f"slot{slot}_output"] for slot in range(4)],
    )


def reference_post_dispatch(inputs, prefix, experts, *, remote_rows=None):
    """Complete the layer reference after the experts, for one dispatch.

    ``prefix`` and ``experts`` must describe the same dispatch: the expert
    rows are evaluated from ``dispatch_input``, ``selected`` and ``weights``
    of ``prefix``. ``remote_rows`` are the unweighted rows of the experts of
    the other ranks for that dispatch; they are evaluated when not given. The
    combine is the one of ``layer_math.combine_experts`` and the final
    ``hc_post`` produces the layer output.
    """
    hidden, ids, weights = (prefix[key] for key in ("dispatch_input", "selected", "weights"))
    if remote_rows is None:
        remote_rows = remote_experts.expert_outputs(hidden, ids, expert_inputs(inputs)["options"]["seed"])
    combined = layer_math.combine_experts(expert_result(ids, weights, experts), remote_rows)
    output = hc_post(combined["ffn_output"], prefix["attn_residual"], prefix["ffn_coefficients"])
    return dict(experts, **combined, layer_output=output)


def reference_from_dispatch(sample, observed, *, remote_rows=None):
    """Evaluate the experts and the tail from the dispatch a replay observed.

    Every expert row is evaluated again from the observed ``dispatch_input``,
    ``selected`` and ``weights``, so the result and the observations share one
    dispatch. The attention residual and the mHC coefficients are the observed
    ones as well. ``remote_rows`` are the rows of that dispatch when the
    replay already holds them.
    """
    dispatch = gate_golden.reference_dispatch(gate_inputs(sample, observed), observed["selected"], observed["weights"])
    return reference_post_dispatch(sample, observed, reference_experts(sample, dispatch), remote_rows=remote_rows)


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
