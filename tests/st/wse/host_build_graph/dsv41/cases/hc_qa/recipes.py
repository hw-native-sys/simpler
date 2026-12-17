# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# ruff: noqa: PLC0415 -- vendor packages load only for the standalone NPU replay.
"""Replay the pinned Recipes production operators for hc_qa."""

import argparse
import json
import sys
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.hc_qa import golden

from ..common.golden.recipes import (
    RECIPES_REVISION,
    input_sha256,
    optional_imports,
    recipes_model_namespace,
    revision,
)


class Recipes:
    def __init__(self):
        import torch
        import torch_npu
        import custom_ops  # noqa: F401  # isort: skip
        from models.deepseek_v4_1.models import modeling_deepseek as model
        from module.quantization.mxfp8 import MxFp8LinearMethod

        if torch.npu.device_count() != 1:
            raise RuntimeError("bind exactly one physical device before running this command")
        torch.npu.set_device(0)
        self.torch = torch
        self.npu = torch_npu
        self.model = model
        self.linear_method = MxFp8LinearMethod

    def tensor(self, array, dtype=None):
        return self.torch.from_numpy(np.array(array, copy=True, order="C")).to("npu:0", dtype=dtype)

    @staticmethod
    def host(tensor):
        return tensor.float().cpu().numpy()

    def rms(self, values, gamma):
        torch = self.torch
        layer = self.model.DeepseekV41RMSNorm(len(gamma), getattr(self, "rms_norm_eps", golden.STANDALONE_RMS_EPS)).to(
            "npu:0"
        )
        layer.weight = torch.nn.Parameter(self.tensor(gamma, torch.bfloat16), requires_grad=False)
        return layer(values)

    def linear_with_mx(self, values, weight, scale):
        torch = self.torch
        layer = SimpleNamespace(
            weight=self.tensor(weight).view(torch.float8_e4m3fn), weight_scale=self.tensor(scale), bias=None
        )
        method = self.linear_method()
        method.process_weights_after_loading(layer)
        dynamic_mx_quant = self.npu.npu_dynamic_mx_quant
        observed = []

        def capture_quant(*args, **kwargs):
            result = dynamic_mx_quant(*args, **kwargs)
            observed.append(result)
            return result

        # Capture the bytes consumed by the production WQ-A matmul.
        with patch.object(self.npu, "npu_dynamic_mx_quant", capture_quant):
            output = method.apply(layer, values, bias=None, out_dtype=torch.bfloat16)
        ((codes, scales),) = observed
        return output, codes.view(torch.uint8).cpu().numpy(), scales.view(torch.uint8).cpu().numpy()

    def hc_pre(self, x, pre, fn, scale, bias):
        torch = self.torch
        from models.deepseek_v4_1.models.modules.op_impls.mhc import hc_pre_ascendc

        y, post, comb, next_pre = hc_pre_ascendc(
            x,
            pre,
            self.tensor(fn.reshape(len(fn), -1), torch.float32),
            self.tensor(scale),
            self.tensor(bias),
            4,
            20,
            golden.HC_PRE_RMS_EPS,
            golden.HC_EPS,
        )
        return y, torch.cat((next_pre.reshape(-1, 4), post.reshape(-1, 4), comb.reshape(-1, 16)), dim=-1)


def prepare(case):
    if case not in ("sharded", "boundary"):
        raise ValueError(f"unknown hc_qa case: {case}")
    logical = golden.logical_inputs(golden.make_inputs(case))
    return logical, golden.observations(golden.logical_reference(logical)), golden.RULES


def execute(engine, inputs):
    bf16 = engine.torch.bfloat16
    y, coefficients = engine.hc_pre(
        engine.tensor(inputs["x"], bf16), engine.tensor(inputs["pre"]), inputs["fn"], inputs["scale"], inputs["bias"]
    )
    norm = engine.rms(y, inputs["gamma"])
    qa, codes, scales = engine.linear_with_mx(norm, inputs["weight"], inputs["weight_scale"])
    values = dict(
        y=engine.host(y),
        norm=engine.host(norm),
        qa=engine.host(qa),
        coefficients=engine.host(coefficients),
        q=codes.reshape(tuple(norm.shape)),
        qscale=scales.reshape(len(norm), -1)[:, : norm.shape[-1] // 32],
    )
    return golden.observations(values), {}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("case")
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
        name: golden.measure(actual[name], expected[name], rules[name])
        if name in actual
        else dict(passed=False, reason="missing production observation")
        for name in expected
        if name not in pending
    }
    passed = bool(results) and all(result["passed"] for result in results.values())
    report = dict(
        operator="hc_qa",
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
