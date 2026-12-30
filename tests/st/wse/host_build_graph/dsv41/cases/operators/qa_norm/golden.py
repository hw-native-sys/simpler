# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Independent CPU reference and logical comparisons for qa_norm."""

import argparse
import json
import sys
from contextlib import ExitStack
from pathlib import Path
from typing import NamedTuple
from unittest.mock import patch

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import quantize, rms_norm

from ...common.golden.recipes import (
    RECIPES_REVISION,
    input_sha256,
    optional_imports,
    recipes_model_namespace,
    revision,
)
from .inputs import make_inputs


class Tolerance(NamedTuple):
    atol: float
    rtol: float
    max_error_ratio: float
    source: str


QKV_BF16 = Tolerance(1e-2, 1 / 128, 0.005, "deepseek_v4_1_flash/qkv_proj_rope.py:compare_qkv_output")
TAIL_BF16 = QKV_BF16._replace(max_error_ratio=0)
CASES = ("fixed_batch", "random", "boundary")


def measure(actual, expected, tolerance=None):
    """Compare one logical tensor and return JSON-serializable evidence."""
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return dict(
            passed=False,
            elements=0,
            reason="shape/dtype mismatch",
            actual=(actual.shape, actual.dtype.str),
            expected=(expected.shape, expected.dtype.str),
        )
    size = int(expected.size)
    if tolerance is None:
        mask = actual != expected
        errors = int(np.count_nonzero(mask))
        first = list(map(int, np.argwhere(mask)[0])) if errors else None
        return dict(passed=errors == 0, elements=size, bad=errors, allowed=0, first=first)
    if not (np.isfinite(actual).all() and np.isfinite(expected).all()):
        return dict(passed=False, elements=size, reason="non-finite values", source=tolerance.source)
    value = actual.astype("f4", copy=False)
    reference = expected.astype("f4", copy=False)
    error = np.abs(value - reference)
    metrics = tolerance._asdict()
    mask = error > tolerance.atol + tolerance.rtol * np.abs(reference)
    allowed = round(tolerance.max_error_ratio * size)
    bad = int(np.count_nonzero(mask))
    reference_norm = float(np.linalg.norm(reference.astype("f8").ravel()))
    error_norm = float(np.linalg.norm(error.astype("f8").ravel()))
    nrms = error_norm / reference_norm if reference_norm else (None if error_norm else 0.0)
    first = list(map(int, np.argwhere(mask)[0])) if bad else None
    return dict(
        passed=bad <= allowed,
        elements=size,
        bad=bad,
        allowed=allowed,
        max_abs=float(error.max(initial=0)),
        nrms=nrms,
        first=first,
        **metrics,
    )


def compute(qa, gamma):
    return rms_norm(qa, gamma)


def mx(values):
    return quantize(values, "ocp_e4m3")


def reference(inputs):
    qr = compute(inputs["qa"], inputs["gamma"])
    codes, scales = mx(qr)
    return dict(qr=qr.reshape(80, 1, 128), qr_codes=codes.reshape(80, 1, 128), qr_scales=scales.reshape(80, 1, 4))


def check_random_rows(actual, expected):
    """Check the tail's effect on the other channels and require an exact zero row."""
    return {
        "qr_tail_row": measure(actual[0], expected[0], TAIL_BF16),
        "qr_zero_row": measure(actual[3], np.zeros_like(expected[3])),
    }


def check_shards(case, views):
    inputs = make_inputs(case)
    expected = reference(inputs)
    outputs = {name: np.stack([parts[b] for b in range(80)]) for name, parts in views.items()}
    errors = []
    for name, values in outputs.items():
        tolerance = QKV_BF16 if name == "qr" and case == "random" else None
        result = measure(values, expected[name], tolerance)
        if not result["passed"]:
            errors.append(f"{name}: {result}")
    qr = outputs["qr"].reshape(8, 1280)
    if case == "random":
        for name, result in check_random_rows(qr, expected["qr"].reshape(8, 1280)).items():
            if not result["passed"]:
                errors.append(f"{name}: {result}")
    codes, scales = mx(qr)
    for name, derived in (("qr_codes", codes), ("qr_scales", scales)):
        if not np.array_equal(outputs[name].reshape(derived.shape), derived):
            errors.append(f"{name} does not encode the published BF16 QR")
    return errors, sum(value.size for value in outputs.values())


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
        layer = self.model.DeepseekV41RMSNorm(len(gamma), 1e-6).to("npu:0")
        layer.weight = torch.nn.Parameter(self.tensor(gamma, torch.bfloat16), requires_grad=False)
        return layer(values)

    def mx(self, values):
        return self.npu.npu_dynamic_mx_quant(values, dst_type=self.torch.float8_e4m3fn)

    def mx_bytes(self, values):
        codes, scales = self.mx(values)
        return codes.view(self.torch.uint8).cpu().numpy(), scales.view(self.torch.uint8).cpu().numpy()


def prepare(case):
    inputs = make_inputs(case)
    qr = compute(inputs["qa"], inputs["gamma"])
    codes, scales = mx(qr)
    qr_tolerance = QKV_BF16 if case == "random" else None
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
    cli.add_argument("case", choices=CASES)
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
        name: measure(actual[name], expected[name], rules[name])
        if name in actual
        else dict(passed=False, reason="missing production observation")
        for name in expected
    }
    if args.case == "random":
        results.update(check_random_rows(actual["qr"], expected["qr"]))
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
