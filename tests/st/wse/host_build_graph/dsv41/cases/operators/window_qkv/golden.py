# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Independent CPU reference and logical comparisons for window_qkv."""

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.attention import window_qkv
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.tolerances import QKV_BF16, Rule
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.tolerances import measure_tensor as measure

from .inputs import make_inputs


def report(case, observations):
    """Return the final_check verdict and emit the per-observation evidence."""
    results = {name: measure(*values) for name, values in observations.items()}
    print(json.dumps(dict(case=case, observations=results), sort_keys=True), flush=True)
    errors = [f"{case} {name}: {result}" for name, result in results.items() if not result["passed"]]
    return errors, sum(result["elements"] for result in results.values())


def gather(views):
    return np.stack([views[owner] for owner in sorted(views)])


# The WSE accumulator is FP32, so use PyPTO's FP32 matmul test rule.
KV_ACCUMULATOR = Rule("allclose", 1e-3, 1e-3, 0.0, source="examples/beginner/matmul.py:FP32 output")


def logical_inputs(inputs):
    options = inputs["options"]
    result = {name: inputs[name] for name in ("qr", "hidden")}
    for prefix, capture, n, k in (("wqb", "projection", 32768, 1280), ("wkv", "kv_projection", 512, 5120)):
        root = Path(options[capture])
        nz = np.fromfile(root / "w_nz.bin", "u1").reshape(n // 32, k, 32)
        scale = np.fromfile(root / "w_scale.bin", "u1").reshape(k // 64, n, 2)
        result[prefix] = nz.transpose(0, 2, 1).reshape(n, k)
        result[prefix + "_scale"] = scale.transpose(1, 0, 2).reshape(n, k // 32)
    for name in ("cos", "sin"):
        result[name] = bf16(np.fromfile(Path(options["rotation"]) / (name + ".bin"), "<f4").reshape(8, 64)[:, ::2])
    return result


def reference(inputs):
    result = window_qkv(**logical_inputs(inputs))
    return dict(
        kv_codes=result["kv_codes"].reshape(8, 40, 128).transpose(1, 0, 2),
        kv_scales=result["kv_scales"].reshape(8, 40, 4).transpose(1, 0, 2),
        query=result["query"].transpose(1, 0, 2),
        kv_sum=np.broadcast_to(result["kv_sum"], (40, 8, 512)),
    )


def check_precision(case, views):
    fixture = TemporaryDirectory(prefix="window-qkv-") if case == "synthetic" else nullcontext()
    with fixture as directory:
        result = window_qkv(**logical_inputs(make_inputs(case, fixture_dir=directory)))
    observations = {"query": (gather(views["query"]).transpose(1, 0, 2), result["query"], QKV_BF16)}
    replicas = views["kv_sum"]
    first_owner = min(replicas)
    for owner, value in sorted(replicas.items()):
        observations[f"kv_sum_core_{owner}"] = value, result["kv_sum"], KV_ACCUMULATOR
        if owner != first_owner and not np.array_equal(value, replicas[first_owner]):
            observations[f"kv_sum_replica_core_{owner}"] = value, replicas[first_owner]
    for name in ("kv_codes", "kv_scales"):
        value = gather(views[name]).transpose(1, 0, 2).reshape(result[name].shape)
        observations[name] = value, result[name]
    return report(case, observations)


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
        inputs = logical_inputs(make_inputs(case, fixture_dir=directory))
    value = window_qkv(**inputs)
    rules = dict(query=QKV_BF16, kv_projection=QKV_BF16, kv_codes=None, kv_scales=None)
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
        name: measure(actual[name], expected[name], rules[name])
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
