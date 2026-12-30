# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Independent CPU reference and logical comparisons for hc_qa."""

import argparse
import json
import sys
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.attention import recipes_mx_dot
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.cann_hc import hc_pre, recipes_rms_norm
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16, mx_decode, quantize
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.tolerances import (
    HC_BF16,
    HC_COEFFICIENT,
    QKV_BF16,
    RMS_BF16,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.tolerances import measure_tensor as measure

from ...common.golden.recipes import (
    RECIPES_REVISION,
    input_sha256,
    optional_imports,
    recipes_model_namespace,
    revision,
)
from .inputs import make_inputs

HC_PRE_RMS_EPS = 1e-20
STANDALONE_RMS_EPS = 1e-6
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


def gather(views):
    return np.stack([views[owner] for owner in sorted(views)])


def _hc_pre_rms(x, pre, fn, gamma, scale, bias):
    output = hc_pre(x, pre, fn, scale, bias, norm_eps=HC_PRE_RMS_EPS, hc_eps=HC_EPS)
    return dict(output, norm=recipes_rms_norm(output["y"], gamma, eps=STANDALONE_RMS_EPS))


def compute(x, pre, fn, gamma, scale, bias, weight, weight_scale):
    output = _hc_pre_rms(x, pre, fn, gamma, scale, bias)
    codes, scales = quantize(output["norm"], "ocp_e4m3")
    qa = bf16(recipes_mx_dot(mx_decode(codes, scales), mx_decode(weight, weight_scale)))
    return dict(output, qa=qa, q=codes, qscale=scales)


INPUTS = ("x", "pre", "fn", "gamma", "scale", "bias", "weight", "weight_scale")
RULES = dict(
    y=HC_BF16,
    norm=RMS_BF16,
    qa=QKV_BF16,
    pre_mix=HC_COEFFICIENT,
    post_mix=HC_COEFFICIENT,
    residual_mix=HC_COEFFICIENT,
    q=None,
    qscale=None,
)


def logical_inputs(inputs):
    return dict(zip(INPUTS, inputs[0], strict=True))


def observations(values):
    return dict(
        y=values["y"],
        norm=values["norm"],
        qa=values["qa"],
        pre_mix=values["coefficients"][:, :4],
        post_mix=values["coefficients"][:, 4:8],
        residual_mix=values["coefficients"][:, 8:],
        q=values["q"],
        qscale=values["qscale"],
    )


def logical_reference(inputs):
    return compute(**inputs)


def reference(inputs):
    values = logical_reference(logical_inputs(inputs))

    def shards(tensor):
        return tensor.reshape(8, 80, -1).transpose(1, 0, 2)

    return dict(
        y=shards(values["y"]),
        norm=shards(values["norm"]),
        coefficients=np.broadcast_to(values["coefficients"], (80, 8, 24)),
        qa=np.broadcast_to(values["qa"], (80, 8, 1280)),
    )


def check_precision(case, views):
    operands = logical_inputs(make_inputs(case))
    expected = logical_reference(operands)
    compared = {}
    for name in ("y", "norm"):
        logical = gather(views[name]).transpose(1, 0, 2).reshape(expected[name].shape)
        compared[name] = logical, expected[name], RULES[name]
    replicas = views["qa"]
    first_owner = min(replicas)
    for owner, value in sorted(replicas.items()):
        compared[f"qa_core_{owner}"] = value, expected["qa"], RULES["qa"]
        if owner != first_owner and not np.array_equal(value, replicas[first_owner]):
            compared[f"qa_replica_core_{owner}"] = value, replicas[first_owner]
    replicas = views["coefficients"]
    first_owner = min(replicas)
    for owner, value in sorted(replicas.items()):
        compared.update(
            {f"{name}_core_{owner}": tensors for name, tensors in coefficients(value, expected["coefficients"]).items()}
        )
        if owner != first_owner and not np.array_equal(value, replicas[first_owner]):
            compared[f"coefficients_replica_core_{owner}"] = value, replicas[first_owner]
    return report(case, compared)


def check_mx_panels(case, views):
    operands = logical_inputs(make_inputs(case))
    reference_norm = _hc_pre_rms(**{name: operands[name] for name in INPUTS[:6]})["norm"]
    reference_codes, reference_scales = quantize(reference_norm, "ocp_e4m3")
    errors = []
    checked = 0
    for owner, norm in views["norm"].items():
        if not np.isfinite(norm).all():
            errors.append(f"core {owner}: nonfinite BF16 norm")
        codes = reference_codes[:, owner * 64 : (owner + 1) * 64]
        scales = reference_scales[:, owner * 2 : (owner + 1) * 2]
        if case == "boundary" and np.any(norm[0]):
            errors.append(f"core {owner}: the zero input row produced a nonzero norm")
        checks = {
            "q": (views["q"][owner], codes),
            "qscale": (views["qscale"][owner], scales),
        }
        # The code buffer holds the shared A rows followed by four private B panels.
        panel_codes = views["cube_a"][owner].ravel()
        panel_scales = views["cube_as"][owner].ravel()
        activation = panel_codes[: 8 * 128].reshape(8, 128)
        activation_scales = panel_scales.reshape(8, 4)
        checks["activation codes"] = (activation[:, :64], codes)
        checks["activation scales"] = (activation_scales[:, :2], scales)
        weight_padding = panel_codes[8 * 128 :].reshape(4, 128, 32)[:, 64:]
        for name, padding, expected in (
            ("activation code padding", activation[:, 64:], 0),
            ("activation scale padding", activation_scales[:, 2:], 127),
            ("weight code padding", weight_padding, 0),
        ):
            checks[name] = (padding, expected)
        for name, (actual, expected) in checks.items():
            checked += actual.size
            mismatch = actual != expected
            if np.any(mismatch):
                first = tuple(map(int, np.argwhere(mismatch)[0]))
                want = expected[first] if isinstance(expected, np.ndarray) else expected
                errors.append(
                    f"core {owner}: incorrect {name}, {np.count_nonzero(mismatch)} different, "
                    f"first at {first}: actual={actual[first]}, expected={want}"
                )
    return errors, checked


class Recipes:
    rms_norm_eps = STANDALONE_RMS_EPS

    def __init__(self):
        import torch  # noqa: PLC0415
        import torch_npu  # noqa: PLC0415
        import custom_ops  # noqa: F401, PLC0415  # isort: skip
        from models.deepseek_v4_1.models import modeling_deepseek as model  # noqa: PLC0415
        from module.quantization.mxfp8 import MxFp8LinearMethod  # noqa: PLC0415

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
        layer = self.model.DeepseekV41RMSNorm(len(gamma), self.rms_norm_eps).to("npu:0")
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
        from models.deepseek_v4_1.models.modules.op_impls.mhc import hc_pre_ascendc  # noqa: PLC0415

        y, post, comb, next_pre = hc_pre_ascendc(
            x,
            pre,
            self.tensor(fn.reshape(len(fn), -1), torch.float32),
            self.tensor(scale),
            self.tensor(bias),
            4,
            20,
            HC_PRE_RMS_EPS,
            HC_EPS,
        )
        return y, torch.cat((next_pre.reshape(-1, 4), post.reshape(-1, 4), comb.reshape(-1, 16)), dim=-1)


def prepare(case):
    if case not in ("sharded", "boundary"):
        raise ValueError(f"unknown hc_qa case: {case}")
    logical = logical_inputs(make_inputs(case))
    return logical, observations(logical_reference(logical)), RULES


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
    return observations(values), {}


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
        name: measure(actual[name], expected[name], rules[name])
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
