# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""CPU reference for inverse RoPE and the MX32 input to WO-A."""

import argparse
import json
import sys
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ...common.golden import tolerances
from ...common.golden.attention import rotate
from ...common.golden.numerics import bf16, mx_decode, quantize
from ...common.golden.recipes import RECIPES_REVISION, input_sha256, optional_imports, recipes_model_namespace, revision
from .inputs import make_inputs


def logical_inputs(inputs):
    rotation = inputs["rotation"].data
    return dict(fa=inputs["attention"].data.reshape(8, 64, 512), cos=rotation[..., 0], sin=-rotation[..., 1])


def rotated(fa, cos, sin):
    """BF16 values after the inverse rotation of the last 64 channels of each head."""
    return rotate(fa, bf16(cos), bf16(sin))


def finite_groups(values):
    """Mask of the MX32 groups whose 32 values are all finite, shape (..., groups)."""
    return np.isfinite(values.reshape(*values.shape[:-1], -1, 32)).all(axis=-1)


def compute(fa, cos, sin):
    """Return logical FP8 bytes and E8M0 scales after inverse RoPE and MX32."""
    values = rotated(fa, cos, sin)
    groups = values.reshape(*values.shape[:-1], -1, 32)
    finite = np.isfinite(groups).all(axis=-1, keepdims=True)
    codes, scales = quantize(np.where(finite, groups, 0), "ocp_e4m3")
    codes = np.where(finite, codes, np.uint8(0x7F)).reshape(values.shape)
    scales = np.where(finite, scales, np.uint8(0xFF)).reshape(*values.shape[:-1], -1)
    return codes, scales


def reference(inputs):
    """Adapt logical FP8 and scale tensors to the WSE replicated output views."""
    codes, scales = compute(**logical_inputs(inputs))

    def gathered(x):
        by_group = x.reshape(8, 8, 8, -1).transpose(1, 0, 2, 3).reshape(8, 8, -1)
        return np.repeat(by_group, 8, axis=0)

    return dict(codes=gathered(codes), scales=gathered(scales))


# ── Execution ─────────────────────────

RULES = dict(rotated=tolerances.PARTIAL_ROPE, quantized=tolerances.MXFP8_DEQUANT)


def prepare(case):
    logical = logical_inputs(make_inputs(case))
    # One Golden serves the WSE case and this replay: the same rotated values
    # and the same FP8 bytes and scales that the device is checked against.
    values = rotated(**logical)
    codes, scales = compute(**logical)
    # The fixture injects NaN and Inf into two MX32 groups. The WSE case checks
    # their sentinel bytes; production behaviour for non-finite input has no
    # reference, so those groups are left out of the replay comparison.
    keep = np.repeat(finite_groups(values), 32, axis=-1)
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
    wse = Path(__file__).resolve().parents[8]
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
