# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Replay the pinned Recipes production operators for window_qkv."""

# Activate the Recipes NPU environment and set the absolute checkout/output paths.
# CASE is one of synthetic, fixed_batch. Choose a new RECIPES_OUT for each case.
# cd "$RECIPES_REPO"  # commit 2239704f489094605cf6db9bf9d5837841754c1c
# ASCEND_RT_VISIBLE_DEVICES=7 PYTHONPATH="$GOLDEN_REPO:$RECIPES_REPO${PYTHONPATH:+:$PYTHONPATH}" \
#   python -m tests.st.wse.host_build_graph.dsv41.cases.window_qkv.recipes "$CASE" \
#   --out "$RECIPES_OUT" --compat-unused-indexer-imports

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np

from . import golden

RECIPES_REVISION = "2239704f489094605cf6db9bf9d5837841754c1c"


class Recipes:
    def __init__(self):
        # isort: off
        import torch  # noqa: PLC0415
        import torch_npu  # noqa: PLC0415
        import custom_ops  # noqa: F401, PLC0415  Register installed production kernels.

        # isort: on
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

    def rope(self, values, cos, sin):
        # Call the same interleaved tail rotation used by Decode Attention.
        shape = (len(cos), 1, 1, -1)
        c, s = (self.tensor(np.repeat(part, 2, axis=-1).reshape(shape), self.torch.bfloat16) for part in (cos, sin))
        context = SimpleNamespace(attention_type="c1a", partial_slice=[448, 512])
        return self.model.Attention.apply_rope(context, values, {"cos_sin": {"comp": (c, s)}})

    def mx(self, values):
        return self.npu.npu_dynamic_mx_quant(values, dst_type=self.torch.float8_e4m3fn)

    def mx_bytes(self, values):
        codes, scales = self.mx(values)
        return codes.view(self.torch.uint8).cpu().numpy(), scales.view(self.torch.uint8).cpu().numpy()

    def linear(self, values, weight, scale, dynamic_scale=None):
        torch = self.torch
        layer = SimpleNamespace(
            weight=self.tensor(weight).view(torch.float8_e4m3fn), weight_scale=self.tensor(scale), bias=None
        )
        method = self.linear_method()
        method.process_weights_after_loading(layer)
        return method.apply(layer, values, bias=None, dynamic_scale=dynamic_scale, out_dtype=torch.bfloat16)


def revision(directory):
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=directory, text=True).strip()


def unused_indexer_metadata(*args, **kwargs):
    raise RuntimeError("window_qkv unexpectedly called indexer metadata generation")


def optional_imports(stack):
    """Allow the single-card image to import classes for unused indexer paths."""
    # Register TorchNPU operators before loading the vendor module.
    import torch_npu  # noqa: F401, PLC0415
    from cann_ops_transformer.ops import ds41  # noqa: PLC0415

    if importlib.util.find_spec("cann_ops_transformer_experimental") is None:
        module = ModuleType("cann_ops_transformer_experimental")
        stack.enter_context(patch.dict(sys.modules, {module.__name__: module}))
    if not hasattr(ds41, "quant_lightning_indexer_metadata"):
        stack.enter_context(
            patch.object(ds41, "quant_lightning_indexer_metadata", unused_indexer_metadata, create=True)
        )


@contextmanager
def recipes_model_namespace():
    """Temporarily free the top-level models namespace for the Recipes checkout."""

    def model_names():
        return [name for name in sys.modules if name == "models" or name.startswith("models.")]

    original = {name: sys.modules.pop(name) for name in model_names()}
    try:
        yield
    finally:
        for name in model_names():
            del sys.modules[name]
        sys.modules.update(original)


def prepare(case):
    with TemporaryDirectory(prefix="window-qkv-") as directory:
        inputs = golden.logical_inputs(golden.make_inputs(case, fixture_dir=directory))
    value = golden.window_qkv(**inputs)
    rules = dict(query=golden.QKV_BF16, kv_projection=golden.QKV_BF16, kv_codes=None, kv_scales=None)
    return inputs, {name: value[name] for name in rules}, rules


def execute(engine, inputs):
    dtype = engine.torch.bfloat16
    qr = engine.tensor(inputs["qr"], dtype)
    hidden = engine.tensor(inputs["hidden"], dtype)
    q = engine.linear(qr, inputs["wqb"], inputs["wqb_scale"]).reshape(len(qr), 64, 512)
    q = engine.rope(q, inputs["cos"], inputs["sin"])
    kv = engine.linear(hidden, inputs["wkv"], inputs["wkv_scale"])
    codes, scales = engine.mx_bytes(hidden)
    return dict(
        query=engine.host(q),
        kv_projection=engine.host(kv),
        kv_codes=codes.reshape(inputs["hidden"].shape),
        kv_scales=scales.reshape(len(hidden), -1)[:, : inputs["hidden"].shape[-1] // 32],
    ), {}


def input_sha256(inputs):
    """Hash names, logical shapes, dtypes and bytes in canonical sorted order."""
    digest = hashlib.sha256()
    for name, array in sorted(inputs.items()):
        array = np.ascontiguousarray(array)
        header = json.dumps([name, array.dtype.str, list(array.shape)], separators=(",", ":"))
        digest.update(header.encode("ascii") + b"\n")
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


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
        operator="window_qkv",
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
