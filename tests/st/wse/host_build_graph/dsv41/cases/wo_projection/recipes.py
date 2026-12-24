# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Replay the pinned Recipes production operators for wo_projection.

# Activate the Recipes NPU environment and set the absolute checkout/output paths.
# CASE is one of fixed_batch, native_grouped_projection. Choose a new RECIPES_OUT for each case.
# Set FIXTURE_CACHE to a writable directory for generated inputs.
# export DSV41_FIXTURES="$FIXTURE_CACHE"
# cd "$RECIPES_REPO"  # commit 2239704f489094605cf6db9bf9d5837841754c1c
# PYTHONPATH="$SIMPLER_REPO:$RECIPES_REPO${PYTHONPATH:+:$PYTHONPATH}" \
#   python -m tests.st.wse.host_build_graph.dsv41.cases.wo_projection.recipes "$CASE" \
#   --out "$RECIPES_OUT" --compat-unused-indexer-imports
"""

import argparse
import json
import sys
from contextlib import ExitStack
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden import tolerances
from tests.st.wse.host_build_graph.dsv41.cases.gate.recipes import (
    RECIPES_REVISION,
    input_sha256,
    optional_imports,
    recipes_model_namespace,
    revision,
)
from tests.st.wse.host_build_graph.dsv41.cases.window_qkv.recipes import Recipes
from tests.st.wse.host_build_graph.dsv41.cases.wo_projection import golden

RULES = dict(attention_out=tolerances.O_PROJECTION)


def prepare(case):
    logical = golden.logical_inputs(golden.make_inputs(case))
    return logical, dict(attention_out=golden.compute(**logical)), RULES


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
    wse = Path(__file__).resolve().parents[7]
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
