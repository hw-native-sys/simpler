# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""CPU reference for grouped MXFP8 WO-A and WO-B."""

import argparse
import json
import sys
from contextlib import ExitStack
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import numpy as np

from ...common.golden import tolerances
from ...common.golden.attention import logical_wo_weights, recipes_wo
from ...common.golden.numerics import mx_decode
from ...common.golden.recipes import RECIPES_REVISION, input_sha256, optional_imports, recipes_model_namespace, revision
from ...common.golden.tolerances import O_PROJECTION
from .inputs import make_inputs

ATOL = O_PROJECTION.atol
RTOL = O_PROJECTION.rtol
MAX_ERROR_RATIO = O_PROJECTION.max_error_ratio


def logical_inputs(inputs):
    return dict(codes=inputs["codes"], scales=inputs["scales"], **logical_wo_weights(inputs))


def compute(codes, scales, wa, sa, wb, sb):
    activation = mx_decode(codes, scales).reshape(len(codes), 8, 4096)
    return recipes_wo(activation, wa, sa, wb, sb)


def reference(inputs):
    value = compute(**logical_inputs(inputs))
    return dict(attention_out=value.reshape(8, 80, 64).transpose(1, 0, 2))


def compare_output(actual, expected):
    """Apply upstream ratio_allclose to one logical BF16 output."""
    if actual.shape != expected.shape:
        return dict(passed=False, elements=0, actual_shape=actual.shape, expected_shape=expected.shape)
    actual = actual.astype(np.float32, copy=False)
    expected = expected.astype(np.float32, copy=False)
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        return dict(passed=False, elements=expected.size, reason="non-finite output")
    error = np.abs(actual - expected)
    tolerance = ATOL + RTOL * np.abs(expected)
    flat = np.flatnonzero(error > tolerance)
    allowed = round(MAX_ERROR_RATIO * expected.size)
    first = tuple(map(int, np.unravel_index(flat[0], expected.shape))) if flat.size else None
    ref_norm = float(np.linalg.norm(expected.astype(np.float64).ravel()))
    err_norm = float(np.linalg.norm(error.astype(np.float64).ravel()))
    return dict(
        passed=flat.size <= allowed,
        elements=expected.size,
        bad=int(flat.size),
        allowed=allowed,
        atol=ATOL,
        rtol=RTOL,
        max_error_ratio=MAX_ERROR_RATIO,
        max_abs=float(error.max(initial=0)),
        nrms=err_norm / ref_norm if ref_norm else (None if err_norm else 0.0),
        first=first,
        actual=float(actual[first]) if first is not None else None,
        expected=float(expected[first]) if first is not None else None,
        first_abs_error=float(error[first]) if first is not None else None,
        first_tolerance=float(tolerance[first]) if first is not None else None,
    )


def check_precision(case, views):
    expected = compute(**logical_inputs(make_inputs(case)))
    shards = views.get("attention_out", {})
    if shards.keys() != set(range(80)) or any(value.shape != (8, 64) for value in shards.values()):
        result = dict(passed=False, elements=0, received_blocks=sorted(shards), expected_block_shape=(8, 64))
    else:
        actual = np.stack([shards[block] for block in sorted(shards)], axis=1).reshape(expected.shape)
        result = compare_output(actual, expected)
    print(json.dumps(dict(case=case, observations={"attention_out": result}), sort_keys=True), flush=True)
    errors = [] if result["passed"] else [f"{case} attention_out: {result}"]
    return errors, result["elements"]


# ── Execution ─────────────────────────

RULES = dict(attention_out=tolerances.O_PROJECTION)


def prepare(case):
    logical = logical_inputs(make_inputs(case))
    return logical, dict(attention_out=compute(**logical)), RULES


def _wo_a(engine, weights):
    from module.quantization.utils.quant_utils import reshape_mx_scale  # noqa: PLC0415

    return SimpleNamespace(
        weight=engine.tensor(weights["wa"].transpose(0, 2, 1)).view(engine.torch.float8_e4m3fn),
        weight_scale=reshape_mx_scale(engine.tensor(weights["sa"])).transpose(1, 2).contiguous(),
    )


def attn_post(engine, fa, weights, *, attention_type, metadata):
    """Apply the model's inverse RoPE and both WO projections to an attention tensor."""
    context = SimpleNamespace(
        attention_type=attention_type,
        partial_slice=[448, 512],
        num_groups_per_rank=8,
        mm_quant_mode="w8a8mxfloat8",
        oproj_tp_size=1,
        attn_tp_size=1,
        low_latency_tp=False,
        wo_a=_wo_a(engine, weights),
        wo_b=lambda hidden: engine.linear(hidden, weights["wb"], weights["sb"]),
    )
    context.apply_rope = MethodType(engine.model.Attention.apply_rope, context)
    return engine.model.Attention.attn_post(context, fa, metadata)


def execute(engine, inputs):
    torch = engine.torch
    tokens = len(inputs["codes"])
    # cann-recipes-infer 2239704f, Attention.attn_post with w8a8mxfloat8: Wo-A
    # consumes the quantized attention output, then self.wo_b(o) projects the
    # concatenated groups. The operator's input is that quantized output, so
    # the fixture bytes are passed to the same two calls unchanged.
    wo_a = _wo_a(engine, inputs)
    activation = engine.tensor(inputs["codes"].reshape(tokens, 8, 4096)).view(torch.float8_e4m3fn)
    # The dynamic MX call publishes scales as (..., K/64, 2); the operator
    # requires that four-dimensional layout for x1Scale.
    scale = engine.tensor(inputs["scales"].reshape(tokens, 8, 128)).view(torch.float8_e8m0fnu).view(tokens, 8, 64, 2)
    hidden = engine.npu.npu_transpose_quant_batchmatmul(
        activation,
        wo_a.weight,
        dtype=torch.bfloat16,
        x1_scale=scale,
        x2_scale=wo_a.weight_scale.view(torch.float8_e8m0fnu),
        group_sizes=(0, 0, 32),
        perm_x1=(1, 0, 2),
        perm_x2=(0, 1, 2),
        perm_y=(1, 0, 2),
    )
    # self.wo_b(o) is MxFp8LinearMethod.apply: the standard dynamic MX call
    # on the Wo-A output, then npu_quant_matmul. The call is made explicit so
    # the quantized Wo-B input can be recorded next to the output.
    flat = hidden.view(tokens, -1)
    quantized, quantized_scale = engine.mx(flat)
    wo_b = SimpleNamespace(
        weight=engine.tensor(inputs["wb"]).view(torch.float8_e4m3fn),
        weight_scale=engine.tensor(inputs["sb"]),
        bias=None,
    )
    method = engine.linear_method()
    method.process_weights_after_loading(wo_b)
    output = method.apply(wo_b, quantized, bias=None, dynamic_scale=quantized_scale, out_dtype=torch.bfloat16)
    # The intermediate observations are recorded for offline analysis; only
    # attention_out decides the replay.
    return dict(
        attention_out=engine.host(output),
        wo_a_output=engine.host(hidden),
        wo_b_input_codes=quantized.view(torch.uint8).cpu().numpy().reshape(tokens, -1),
        wo_b_input_scales=quantized_scale.view(torch.uint8).cpu().numpy().reshape(tokens, -1),
    ), ["wo_a_output", "wo_b_input_codes", "wo_b_input_scales"]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("case", choices=("fixed_batch", "native_grouped_projection"))
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--compat-unused-indexer-imports", action="store_true")
    args = cli.parse_args()
    recipes = Path.cwd().resolve()
    if revision(recipes) != RECIPES_REVISION:
        cli.error(f"run from the Recipes checkout at {RECIPES_REVISION}")
    wse = Path(__file__).resolve().parents[8]
    logical, expected, rules = prepare(args.case)
    wanted = recipes / "models/deepseek_v4_1/models/modeling_deepseek.py"
    args.out.mkdir(parents=True, exist_ok=False)
    with ExitStack() as stack:
        # Adapter preparation may have imported WSE's models package. Recipes
        # uses the same top-level name for its production Python modules.
        stack.enter_context(patch.object(sys, "path", [p for p in sys.path if Path(p).resolve() != wse]))
        stack.enter_context(recipes_model_namespace())
        if args.compat_unused_indexer_imports:
            optional_imports(stack)
        from ..window_qkv.golden import Recipes  # noqa: PLC0415

        engine = Recipes()
        if Path(engine.model.__file__).resolve() != wanted:
            raise RuntimeError(f"production module resolved outside the pin: {engine.model.__file__}")
        with engine.torch.inference_mode():
            actual, pending = execute(engine, logical)
    results = {
        name: tolerances.measure(actual[name], expected[name], rules[name])
        if name in actual
        else dict(passed=False, reason="missing production observation")
        for name in expected
        if name not in pending
    }
    passed = bool(results) and all(result["passed"] for result in results.values())
    np.savez_compressed(
        args.out / "observations.npz", **actual, **{"golden_" + name: value for name, value in expected.items()}
    )
    report = dict(
        operator="wo_projection",
        case=args.case,
        recipes_revision=RECIPES_REVISION,
        golden_revision=revision(wse),
        input_sha256=input_sha256(logical),
        production_source=str(wanted),
        torch=engine.torch.__version__,
        torch_npu=engine.npu.__version__,
        numpy=np.__version__,
        device=engine.torch.npu.get_device_name(0),
        results=results,
        pending=pending,
        passed=passed,
    )
    text = json.dumps(report, indent=2) + "\n"
    (args.out / "report.json").write_text(text, encoding="utf-8")
    print(text, end="")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
