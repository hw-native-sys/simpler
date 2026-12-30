# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Independent CPU reference and logical comparisons for hc_ffn."""

import argparse
import json
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ...common.golden.attention import read_bf16
from ...common.golden.cann_hc import hc_post, hc_pre, recipes_rms_norm
from ...common.golden.recipes import RECIPES_REVISION, input_sha256, optional_imports, recipes_model_namespace, revision
from ...common.golden.tolerances import HC_COEFFICIENT, RMS_BF16, Rule
from ...common.golden.tolerances import measure_tensor as measure
from .inputs import make_inputs

RMS_EPS = 1e-20
HC_EPS = 1e-6


def report(case, observations):
    """Return the final_check verdict and emit the per-observation evidence."""
    results = {name: measure(*values) for name, values in observations.items()}
    print(json.dumps(dict(case=case, observations=results), sort_keys=True), flush=True)
    errors = [f"{case} {name}: {result}" for name, result in results.items() if not result["passed"]]
    return errors, sum(result["elements"] for result in results.values())


def coefficients(actual, expected):
    return {
        name: (actual[..., lo:hi], expected[..., lo:hi], HC_COEFFICIENT)
        for name, lo, hi in (("pre_mix", 0, 4), ("post_mix", 4, 8), ("residual_mix", 8, 24))
    }


def hc_ffn(residual, attention, coefficients, fn, gamma, scale, bias):
    post = hc_post(attention, residual, coefficients)
    output = hc_pre(post, coefficients[:, :4], fn, scale, bias, norm_eps=RMS_EPS, hc_eps=HC_EPS)
    output["norm"] = recipes_rms_norm(output["y"], gamma, eps=RMS_EPS)
    return dict(output, post_z=post)


# PyPTO V4.1 hc.py uses this rule at the standalone HC Post boundary.
# Its output is FP32. Here both references observe the BF16 storage boundary.
POST = Rule("allclose", 1e-6, 1e-5, 0.005, source="deepseek_v4_1_flash/hc.py:HC Post output")
RULES = dict(post_z=POST, xffn=RMS_BF16, pre_mix=HC_COEFFICIENT, post_mix=HC_COEFFICIENT, residual_mix=HC_COEFFICIENT)


def logical_inputs(inputs):
    root = Path(inputs["native_root"])
    pre = root / "ffn-hc-950"
    return dict(
        attention=(inputs["attention"].astype("<u4") << 16).view("<f4"),
        residual=(inputs["residual"].astype("<u4") << 16).view("<f4"),
        coefficients=inputs["coeff"],
        fn=np.fromfile(pre / "fn.bin", "<f4").reshape(24, 4, 5120),
        gamma=read_bf16(root / "norm-a3-D105/gamma.bin", 5120),
        scale=np.fromfile(pre / "scales.bin", "<f4"),
        bias=np.fromfile(pre / "base.bin", "<f4"),
    )


def values(result):
    return dict(
        post_z=result["post_z"],
        xffn=result["norm"],
        **{name: group[0] for name, group in coefficients(result["coefficients"], result["coefficients"]).items()},
    )


def check_precision(case, inputs, outputs):
    expected = hc_ffn(**logical_inputs(inputs))
    observations = {}
    for name, source in (("post_z", "post_z"), ("xffn", "norm")):
        value = outputs[name].transpose(1, 0, 2).reshape(expected[source].shape)
        observations[name] = value, expected[source], RULES[name]
    replicas = outputs["ffn_coeff"]
    assert replicas.shape == (80, 8, 24)
    for owner, value in enumerate(replicas):
        observations.update(
            {f"{name}_core_{owner}": tensors for name, tensors in coefficients(value, expected["coefficients"]).items()}
        )
        if owner and not np.array_equal(value, replicas[0]):
            observations[f"ffn_coeff_replica_core_{owner}"] = value, replicas[0]
    return report(case, observations)


# ── Execution ─────────────────────────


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
        layer = self.model.DeepseekV41RMSNorm(len(gamma), RMS_EPS).to("npu:0")
        layer.weight = torch.nn.Parameter(self.tensor(gamma, torch.bfloat16), requires_grad=False)
        return layer(values)

    def hc_pre(self, x, pre, fn, scale, bias):
        torch = self.torch
        from models.deepseek_v4_1.models.modules.op_impls.mhc import hc_pre_ascendc  # noqa: PLC0415

        y, post, comb, next_pre = hc_pre_ascendc(
            x,
            pre,
            self.tensor(fn.reshape(len(fn), -1), torch.float32),
            self.tensor(scale),
            self.tensor(bias),
            4,
            20,
            RMS_EPS,
            HC_EPS,
        )
        return y, torch.cat((next_pre.reshape(-1, 4), post.reshape(-1, 4), comb.reshape(-1, 16)), dim=-1)


def prepare(case):
    inputs = logical_inputs(make_inputs(case))
    return inputs, values(hc_ffn(**inputs)), RULES


def execute(engine, inputs):
    from models.deepseek_v4_1.models.modules.op_impls.mhc import hc_post_ascendc  # noqa: PLC0415

    bf16 = engine.torch.bfloat16
    coeff = inputs["coefficients"]
    post = hc_post_ascendc(
        engine.tensor(inputs["attention"], bf16),
        engine.tensor(inputs["residual"], bf16),
        engine.tensor(coeff[:, 4:8]),
        engine.tensor(coeff[:, 8:].reshape(-1, 4, 4)),
    )
    y, next_coeff = engine.hc_pre(post, engine.tensor(coeff[:, :4]), inputs["fn"], inputs["scale"], inputs["bias"])
    result = dict(
        post_z=engine.host(post), norm=engine.host(engine.rms(y, inputs["gamma"])), coefficients=engine.host(next_coeff)
    )
    return values(result), {}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("case")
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
        engine = Recipes()
        if Path(engine.model.__file__).resolve() != wanted:
            raise RuntimeError(f"production module resolved outside the pin: {engine.model.__file__}")
        with engine.torch.inference_mode():
            actual, pending = execute(engine, logical)
    results = {
        name: measure(actual[name], expected[name], rules[name])
        if name in actual
        else dict(passed=False, reason="missing production observation")
        for name in expected
        if name not in pending
    }
    passed = bool(results) and all(result["passed"] for result in results.values())
    report = dict(
        operator="hc_ffn",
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
