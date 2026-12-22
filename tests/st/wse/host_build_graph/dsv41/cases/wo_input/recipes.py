# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Replay the pinned Recipes production operators for wo_input.

# Activate the Recipes NPU environment and set the absolute checkout/output paths.
# CASE is fixed_batch. Choose a new RECIPES_OUT for each run.
# Set FIXTURE_CACHE to a writable directory for generated inputs.
# export DSV41_FIXTURES="$FIXTURE_CACHE"
# cd "$RECIPES_REPO"  # commit 2239704f489094605cf6db9bf9d5837841754c1c
# PYTHONPATH="$SIMPLER_REPO:$RECIPES_REPO${PYTHONPATH:+:$PYTHONPATH}" \
#   python -m tests.st.wse.host_build_graph.dsv41.cases.wo_input.recipes "$CASE" \
#   --out "$RECIPES_OUT" --compat-unused-indexer-imports
"""

import argparse
import json
import sys
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden import tolerances
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import mx_decode
from tests.st.wse.host_build_graph.dsv41.cases.gate.recipes import (
    RECIPES_REVISION,
    input_sha256,
    optional_imports,
    recipes_model_namespace,
    revision,
)
from tests.st.wse.host_build_graph.dsv41.cases.window_qkv.recipes import Recipes
from tests.st.wse.host_build_graph.dsv41.cases.wo_input import golden

RULES = dict(rotated=tolerances.PARTIAL_ROPE, quantized=tolerances.MXFP8_DEQUANT)


def prepare(case):
    logical = golden.logical_inputs(golden.make_inputs(case))
    # One Golden serves the WSE case and this replay: the same rotated values
    # and the same FP8 bytes and scales that the device is checked against.
    values = golden.rotated(**logical)
    codes, scales = golden.compute(**logical)
    # The fixture injects NaN and Inf into two MX32 groups. The WSE case checks
    # their sentinel bytes; production behaviour for non-finite input has no
    # reference, so those groups are left out of the replay comparison.
    keep = np.repeat(golden.finite_groups(values), 32, axis=-1)
    expected = dict(rotated=values[keep], quantized=mx_decode(codes, scales)[keep])
    return dict(logical, keep=keep), expected, RULES, int((~keep).sum() // 32)


def execute(engine, inputs):
    torch = engine.torch
    tokens = len(inputs["fa"])

    def lane(angle):
        return engine.tensor(np.repeat(angle, 2, axis=-1).reshape(tokens, 1, 1, 64), torch.bfloat16)

    # cann-recipes-infer 2239704f, Attention.attn_post: the sparse attention
    # output is rotated back with the negated sine, viewed per head group as
    # BF16 and quantized by the standard dynamic MX call.
    context = SimpleNamespace(attention_type="c1a", partial_slice=[448, 512])
    inverse = lane(inputs["sin"])
    metadata = {"cos_sin": {"comp": (lane(inputs["cos"]), -inverse), "comp_neg_sin": inverse}}
    values = engine.tensor(inputs["fa"], torch.bfloat16)
    engine.model.Attention.apply_rope(context, values, metadata, inverse=True)
    rotated = values.clone()
    codes, scales = engine.mx(values.view(tokens, 8, -1))
    shape = inputs["fa"].shape
    codes = codes.view(torch.uint8).cpu().numpy().reshape(shape)
    scales = scales.view(torch.uint8).cpu().numpy().reshape(*shape[:-1], shape[-1] // 32)
    keep = inputs["keep"]
    # The comparison is made on dequantized values, so an equivalent
    # payload/scale encoding of the Golden bytes also passes.
    return dict(rotated=engine.host(rotated)[keep], quantized=mx_decode(codes, scales)[keep]), {}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("case", choices=("fixed_batch",))
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--compat-unused-indexer-imports", action="store_true")
    args = cli.parse_args()
    recipes = Path.cwd().resolve()
    if revision(recipes) != RECIPES_REVISION:
        cli.error(f"run from the Recipes checkout at {RECIPES_REVISION}")
    wse = Path(__file__).resolve().parents[7]
    logical, expected, rules, skipped = prepare(args.case)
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
    report = dict(
        operator="wo_input",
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
        groups_not_compared=skipped,
        passed=passed,
    )
    text = json.dumps(report, indent=2) + "\n"
    (args.out / "report.json").write_text(text, encoding="utf-8")
    print(text, end="")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
