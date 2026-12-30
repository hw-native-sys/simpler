# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""L25 CPU reference for the live L20/L24 handoff and four expert slots."""

import argparse
import hashlib
import io
import json
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import NamedTemporaryFile
from unittest.mock import patch

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden import experts as remote_experts
from tests.st.wse.host_build_graph.dsv41.cases.common.golden import layer_math
from tests.st.wse.host_build_graph.dsv41.cases.common.golden import recipes as replay
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.attention import (
    c1_reuse_attention,
    recipes_mx_dot,
    recipes_wo,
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
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.experts import reference_experts
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16, mx_decode, quantize, rms_norm
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.tolerances import (
    GATE_WEIGHT,
    HC_COEFFICIENT,
    LAYER_OUTPUT,
    MOE_OUTPUT,
    QKV_BF16,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import expert_inputs, front_inputs
from tests.st.wse.host_build_graph.dsv41.cases.operators.ffn import golden as ffn_golden
from tests.st.wse.host_build_graph.dsv41.cases.operators.gate import golden as gate_golden
from tests.st.wse.host_build_graph.dsv41.cases.operators.gate import golden as gate_views
from tests.st.wse.host_build_graph.dsv41.cases.operators.gate.golden import select_from_logits

from .inputs import make_inputs

PRECISION_CHECK = "layer_precision"


# CANN Recipes 2239704f, ops/ascendc/examples/:
# test_npu_hc_pre.py:39-79,234-243 (separate pre/post/comb outputs).
# test_npu_moe_gating_top_k.py:155-213 (384 experts, top-k 6).
# test_npu_kv_compress_epilog_v2.py:376-387 (512-wide MXFP8, BF16 scales).
COEFFICIENTS = {"attn_coefficients", "ffn_coefficients"}
MHC_OUTPUTS = COEFFICIENTS | {"ffn_pre"}
EXACT = {"window", "selected"}
MHC_DIFF = HC_COEFFICIENT.diff_thd
MHC_BAD_FRACTION = HC_COEFFICIENT.pct_thd
GATE_WEIGHT_TOLERANCE = (GATE_WEIGHT.atol, GATE_WEIGHT.rtol)

# Rules come from the shared table: recipes operator tests first, then the
# matching PyPTO-Lib layer/operator checks.
QKV_TOLERANCE = (QKV_BF16.atol, QKV_BF16.rtol, QKV_BF16.max_error_ratio)
PY_PTO_TOLERANCES = {
    "attn_norm": QKV_TOLERANCE,
    "qa": QKV_TOLERANCE,
    "qr": QKV_TOLERANCE,
    "attention": QKV_TOLERANCE,
    "attn_residual": (1e-2, 1e-2, 0.01),
    "ffn_norm": QKV_TOLERANCE,
    "dispatch_input": QKV_TOLERANCE,
}

# The MoE outputs follow the rule of the MoE output of PyPTO-Lib and the layer
# output the rule of the layer output there, as the L24 replay does. Expert
# observations use their standalone comparator instead.
PY_PTO_TOLERANCES.update(
    routed_output=(MOE_OUTPUT.atol, MOE_OUTPUT.rtol, MOE_OUTPUT.max_error_ratio),
    ffn_output=(MOE_OUTPUT.atol, MOE_OUTPUT.rtol, MOE_OUTPUT.max_error_ratio),
    layer_output=(LAYER_OUTPUT.atol, LAYER_OUTPUT.rtol, LAYER_OUTPUT.max_error_ratio),
)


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


def _compare_mhc(value, reference, delta):
    denom = np.maximum(np.maximum(np.abs(value), np.abs(reference)), (2.0**-14) / MHC_DIFF) + 1e-9
    relative_diff = np.where(delta < MHC_DIFF, delta, delta / denom)
    bad = int(np.count_nonzero(relative_diff > MHC_DIFF))
    return dict(
        passed=bad / value.size <= MHC_BAD_FRACTION,
        out_of_tolerance=bad,
        elements=value.size,
        max_relative_diff=float(relative_diff.max()),
    )


def compare_tensor(name, value, reference):
    if value is None:
        return {"pass": False, "reason": "missing observation"}
    if value.shape != reference.shape or value.dtype != reference.dtype:
        return {"pass": False, "reason": "shape/dtype mismatch", "actual": [list(value.shape), value.dtype.str]}

    if name.startswith("slot"):
        if name.endswith(("_hidden_codes", "_hidden_scales", "_output")):
            kind = {"codes": "codes", "scales": "scales", "output": "result"}[name.rsplit("_", 1)[-1]]
            result = ffn_golden.measure(value, reference, kind)
        else:
            result = gate_golden.measure(value, reference)
        return {"pass": result["passed"], **result}

    if name in EXACT:
        bad = int(np.count_nonzero(value != reference))
        return {"pass": bad == 0, "different_elements": bad}
    if not (np.isfinite(value).all() and np.isfinite(reference).all()):
        return {"pass": False, "reason": "non-finite values"}

    value, reference = value.astype(np.float32, copy=False), reference.astype(np.float32, copy=False)
    delta = np.abs(value - reference)
    max_abs = float(delta.max())

    if name in MHC_OUTPUTS:
        parts = {"pre": slice(0, 4)}
        if name in COEFFICIENTS:
            parts.update(post=slice(4, 8), comb=slice(8, 24))
        results = {
            key: _compare_mhc(value[..., cols], reference[..., cols], delta[..., cols]) for key, cols in parts.items()
        }
        return {
            "pass": all(result["passed"] for result in results.values()),
            "method": "cann_recipes_data_compare",
            "diff_thd": MHC_DIFF,
            "pct_thd": MHC_BAD_FRACTION,
            "max_abs": max_abs,
            "parts": results,
        }

    if name == "weights":
        atol, rtol = GATE_WEIGHT_TOLERANCE
        max_error_ratio = 0.0
        method = "cann_recipes_allclose"
    else:
        atol, rtol, max_error_ratio = PY_PTO_TOLERANCES[name]
        method = "pypto_ratio_allclose"

    bad = int(np.count_nonzero(delta > atol + rtol * np.abs(reference)))
    allowed = round(max_error_ratio * value.size)
    return {
        "pass": bad <= allowed,
        "method": method,
        "atol": atol,
        "rtol": rtol,
        "max_error_ratio": max_error_ratio,
        "max_abs": max_abs,
        "out_of_tolerance": bad,
        "allowed_out_of_tolerance": allowed,
        "elements": value.size,
    }


def compare_observations(actual, expected, *, names):
    actual, expected = dict(actual), dict(expected)
    if "selected" in actual and "selected" in expected and actual["selected"].shape == expected["selected"].shape:
        for side in (actual, expected):
            order = side["selected"].argsort(axis=1, kind="stable")
            for name in ("selected", "weights"):
                if name in side and side[name].shape == expected[name].shape:
                    side[name] = np.take_along_axis(side[name], order, axis=1)
    return {name: compare_tensor(name, actual.get(name), expected[name]) for name in names}


def compare_combine(actual, expected):
    """Require numeric equality at each boundary when the operands are identical.

    Positive and negative zero compare equal; the bits are not compared.
    """
    results = {}
    for name, reference in expected.items():
        value = actual[name]
        if value.shape != reference.shape or value.dtype != reference.dtype:
            results[name] = {"pass": False, "reason": "shape/dtype mismatch"}
        elif not (np.isfinite(value).all() and np.isfinite(reference).all()):
            results[name] = {"pass": False, "reason": "non-finite values"}
        else:
            different = int(np.count_nonzero(value != reference))
            results[name] = {
                "pass": different == 0,
                "different_elements": different,
                "elements": value.size,
                "max_abs": float(np.abs(value - reference).max()),
            }
    return results


def compare_layer(actual, prefix, tail, same_dispatch, remote_rows):
    """Compare the observations with references that use different operands.

    ``prefix`` and ``tail`` come from the independent CPU forward and decide
    the outcome. ``same_dispatch`` evaluates every expert and the tail again
    from the dispatch, the attention residual and the mHC coefficients the NPU
    produced; it is a diagnostic and never decides the outcome. The
    same-input combine feeds the expert rows of the NPU and the remote rows
    that entered its combine (``remote_rows``) to the CPU combine of the
    Golden, and must equal the routed and the FFN output of the NPU. The
    same-input HC Post feeds the FFN output, the attention residual and the
    FFN coefficients the NPU produced to the HC Post of the Golden and
    compares it with the final output of the NPU. ``same_dispatch`` and
    ``same_input_combine`` check that the NPU computes what its operands
    imply; ``pre_dispatch`` and ``post_dispatch`` check that these operands
    agree with the independent reference. The equality of the combine is
    numeric: positive and negative zero compare equal.
    """
    names = list(tail)
    replay_combine = layer_math.combine_experts(
        expert_result(actual["selected"], actual["weights"], actual), remote_rows
    )
    stages = dict(
        pre_dispatch=compare_observations(actual, prefix, names=prefix),
        post_dispatch=compare_observations(actual, tail, names=names),
        same_dispatch=compare_observations(actual, same_dispatch, names=names),
        same_input_combine=compare_combine(actual, replay_combine),
        hc_post_same_input={replay.HC_POST_SAME_INPUT: replay.hc_post_same_input(actual)},
    )

    attribution = dict(
        with_same_dispatch=stages["same_dispatch"]["routed_output"],
        independent=stages["post_dispatch"]["routed_output"],
    )
    return stages, attribution, replay.passed(stages, diagnostic={"same_dispatch"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--compat-unused-indexer-imports", action="store_true")
    args = parser.parse_args()

    recipes, wse = Path.cwd().resolve(), Path(__file__).resolve().parents[8]
    if replay.decoder_revision(recipes) != replay.RECIPES_REVISION:
        parser.error(f"run from the Recipes checkout at {replay.RECIPES_REVISION}")
    sources = dict(recipes=replay.decoder_source_status(recipes), wse=replay.decoder_source_status(wse))
    args.out.mkdir(parents=True, exist_ok=False)

    sample = make_inputs("l25_c1_reuse")
    inputs = logical_inputs(sample)
    prefix, experts, _ = evaluate_device(sample, logical=inputs)
    expert_digests = replay.expert_input_digests(expert_inputs(sample))

    with ExitStack() as stack:
        stack.enter_context(patch.object(sys, "path", [path for path in sys.path if Path(path).resolve() != wse]))
        stack.enter_context(replay.recipes_model_namespace())
        if args.compat_unused_indexer_imports:
            replay.optional_imports(stack)
        import torch  # noqa: PLC0415
        import torch_npu  # noqa: PLC0415
        from models.deepseek_v4_1.models import modeling_deepseek  # noqa: PLC0415

        wanted = recipes / "models/deepseek_v4_1/models/modeling_deepseek.py"
        if Path(modeling_deepseek.__file__).resolve() != wanted:
            raise RuntimeError(f"production module resolved outside the pin: {modeling_deepseek.__file__}")
        with torch.inference_mode():
            actual = replay.run_layer(inputs, sample)

    # The acceptance reference is the independent CPU forward, from the logical
    # inputs through the tail. The dispatch the NPU produced only enters the
    # diagnostic reference.
    tail = reference_post_dispatch(sample, prefix, experts)
    remote_rows = actual["remote_rows"]
    same_dispatch = reference_from_dispatch(sample, actual, remote_rows=remote_rows)
    stages, attribution, passed = compare_layer(actual, prefix, tail, same_dispatch, remote_rows)

    inputs.update(
        external=sample.tensors["ep"].data,
        requests=np.array(
            [(slot, rank, token) for slot, route in enumerate(sample.options["slot_rows"]) for rank, token in route],
            "i4",
        ),
    )
    inputs.update(
        {f"expert_{name}_digest": np.frombuffer(bytes.fromhex(digest), "u1") for name, digest in expert_digests.items()}
    )
    report = dict(
        case="l25_c1_reuse",
        recipes_revision=replay.RECIPES_REVISION,
        golden_revision=replay.decoder_revision(wse),
        source_status=sources,
        production_source=str(wanted),
        input_sha256=replay.input_sha256(inputs),
        local_combine="torch_npu.npu_moe_token_unpermute with FP32 probs",
        expert_weight_sha256=expert_digests,
        predecessors=sample.incoming.get("provenance", []),
        torch=torch.__version__,
        torch_npu=torch_npu.__version__,
        numpy=np.__version__,
        device=torch.npu.get_device_name(0),
        rms_norm_eps=actual.get("rms_norm_eps"),
        results=stages,
        routed_attribution=attribution,
        tail_reference="independent CPU forward",
        passed=passed,
    )

    text = json.dumps(report, indent=2) + "\n"
    (args.out / "report.json").write_text(text, encoding="utf-8")
    # The observations of the NPU and the references they were compared with, as the L24 replay saves them.
    np.savez_compressed(
        args.out / "observations.npz",
        **{f"actual_{name}": value for name, value in actual.items() if isinstance(value, np.ndarray)},
        **{f"expected_{name}": value for name, value in prefix.items() if isinstance(value, np.ndarray)},
        **{f"tail_{name}": value for name, value in tail.items() if isinstance(value, np.ndarray)},
    )
    print(text, end="")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
