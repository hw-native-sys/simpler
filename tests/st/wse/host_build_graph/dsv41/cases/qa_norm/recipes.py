# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Replay the pinned Recipes production operators for qa_norm."""

# Activate the Recipes NPU environment and set the absolute checkout/output paths.
# CASE is one of fixed_batch, random, boundary, or low_rms. Choose a new RECIPES_OUT for each case.
# cd "$RECIPES_REPO"  # commit 2239704f489094605cf6db9bf9d5837841754c1c
# ASCEND_RT_VISIBLE_DEVICES=7 PYTHONPATH="$GOLDEN_REPO:$RECIPES_REPO${PYTHONPATH:+:$PYTHONPATH}" \
#   python -m tests.st.wse.host_build_graph.dsv41.cases.qa_norm.recipes "$CASE" \
#   --out "$RECIPES_OUT" --compat-unused-indexer-imports

import argparse
import json
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ..common.golden.recipes import (
    RECIPES_REVISION,
    input_sha256,
    optional_imports,
    recipes_model_namespace,
    revision,
)
from . import golden


class Recipes:
    def __init__(self):
        import custom_ops  # noqa: F401, PLC0415  Register installed production kernels.
        import torch  # noqa: PLC0415
        import torch_npu  # noqa: PLC0415
        from models.deepseek_v4_1.models import modeling_deepseek as model  # noqa: PLC0415

        if torch.npu.device_count() != 1:
            raise RuntimeError("bind exactly one physical device before running this command")
        torch.npu.set_device(0)
        self.torch = torch
        self.npu = torch_npu
        self.model = model

    def tensor(self, array, dtype=None):
        return self.torch.from_numpy(np.array(array, copy=True, order="C")).to("npu:0", dtype=dtype)

    @staticmethod
    def host(tensor):
        return tensor.float().cpu().numpy()

    def rms(self, values, gamma):
        torch = self.torch
        layer = self.model.DeepseekV41RMSNorm(len(gamma), golden.RMS_NORM_EPS).to("npu:0")
        layer.weight = torch.nn.Parameter(self.tensor(gamma, torch.bfloat16), requires_grad=False)
        return layer(values)

    def mx(self, values):
        return self.npu.npu_dynamic_mx_quant(values, dst_type=self.torch.float8_e4m3fn)

    def mx_bytes(self, values):
        codes, scales = self.mx(values)
        return codes.view(self.torch.uint8).cpu().numpy(), scales.view(self.torch.uint8).cpu().numpy()


def prepare(case):
    inputs = golden.make_inputs(case)
    qr = golden.compute(inputs["qa"], inputs["gamma"])
    codes, scales = golden.mx(qr)
    qr_tolerance = golden.QKV_BF16 if case == "random" else None
    return inputs, dict(qr=qr, codes=codes, scales=scales), dict(qr=qr_tolerance, codes=None, scales=None)


def execute(engine, inputs):
    bf16 = engine.torch.bfloat16
    qa, gamma = inputs["qa"], inputs["gamma"]
    qr = engine.rms(engine.tensor(qa, bf16), gamma)
    codes, scales = engine.mx_bytes(qr)
    return dict(
        qr=engine.host(qr), codes=codes.reshape(qa.shape), scales=scales.reshape(len(qa), -1)[:, : qa.shape[-1] // 32]
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("case", choices=golden.CASES)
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
            actual = execute(engine, logical)
    results = {
        name: golden.measure(actual[name], expected[name], rules[name])
        if name in actual
        else dict(passed=False, reason="missing production observation")
        for name in expected
    }
    if args.case == "random":
        results.update(golden.check_random_rows(actual["qr"], expected["qr"]))
    passed = bool(results) and all(result["passed"] for result in results.values())
    report = dict(
        operator="qa_norm",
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
        passed=passed,
    )
    text = json.dumps(report, indent=2) + "\n"
    (args.out / "report.json").write_text(text, encoding="utf-8")
    print(text, end="")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
