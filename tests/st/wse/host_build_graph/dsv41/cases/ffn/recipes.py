# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# ruff: noqa: PLC0415 -- optional vendor packages load only in the original replay paths.
"""Replay the existing FFN shards on the pinned DSv4.1 production operators."""

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import pack_fp4
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.recipes import input_sha256

from . import golden

CHECKPOINT_PARTS = ("w1", "w3", "w2")
RECIPES_REVISION = "2239704f489094605cf6db9bf9d5837841754c1c"


def revision(path):
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=path, text=True).strip()


@contextmanager
def production_namespace(wse):
    existing = {name: module for name, module in sys.modules.items() if name == "models" or name.startswith("models.")}
    for name in existing:
        del sys.modules[name]
    try:
        with patch.object(sys, "path", [entry for entry in sys.path if Path(entry).resolve() != wse]):
            yield
    finally:
        for name in list(sys.modules):
            if name == "models" or name.startswith("models."):
                del sys.modules[name]
        sys.modules.update(existing)


def optional_imports(stack):
    import torch_npu  # noqa: F401  Register TorchNPU before loading the vendor module.
    from cann_ops_transformer.ops import ds41

    def unused_indexer(*args, **kwargs):
        raise RuntimeError("standalone FFN requested indexer metadata")

    if importlib.util.find_spec("cann_ops_transformer_experimental") is None:
        module = ModuleType("cann_ops_transformer_experimental")
        stack.enter_context(patch.dict(sys.modules, {module.__name__: module}))
    if not hasattr(ds41, "quant_lightning_indexer_metadata"):
        stack.enter_context(patch.object(ds41, "quant_lightning_indexer_metadata", unused_indexer, create=True))


def checkpoint_weight(inputs, slot, part):
    """Return logical checkpoint code and E8M0 matrices for the actual fixture."""
    seed = inputs["options"].get("seed", 41112)
    widths = np.diff(16 * (320 * np.arange(37) // 36)) if part == 2 else [64] * 36
    shared = inputs.get("shared_weights")
    if slot == 3 and part != 2 and shared is not None:
        q, s = shared
        columns = slice(part * 2304, (part + 1) * 2304)
        return q[:, columns].T.copy(), s[:, columns].transpose(1, 0, 2).reshape(2304, 160).copy()
    blocks = [
        inputs["expert_weights"](seed, slot, rank, part, int(width), 2304 if part == 2 else 5120)
        for rank, width in enumerate(widths)
    ]
    codes = np.concatenate([q for q, _ in blocks])
    scales = np.concatenate([s for _, s in blocks])
    if slot != 3:
        codes = np.frombuffer(pack_fp4(codes), "u1").reshape(len(codes), -1).copy()
    return codes, scales


def checkpoint_digests(inputs):
    """Hash each expert's logical codes and scales in checkpoint loading order."""
    digests = []
    for slot in range(4):
        row = []
        for part in range(len(CHECKPOINT_PARTS)):
            codes, scales = checkpoint_weight(inputs, slot, part)
            row.append(input_sha256(dict(codes=codes, scales=scales)))
        digests.append(row)
    return digests


def production_config(tokens, *, rms_norm_eps=1e-6):
    from executor.core.config import InferenceConfig
    from models.deepseek_v4_1.models.configuration_deepseek import DeepseekV41Config
    from module.fuse_moe_gmm import FusedMoEGMM
    from module.quantization.mxfp4 import W4A8MxFp4MoEGMMMethod
    from module.quantization.mxfp8 import MxFp8Config

    class ReplayQuantConfig(MxFp8Config):
        def get_quant_method(self, layer, prefix):
            if isinstance(layer, FusedMoEGMM):
                return W4A8MxFp4MoEGMMMethod()
            return super().get_quant_method(layer, prefix)

    quant = ReplayQuantConfig.from_config({"quant_method": "mxfp8", "activation_scheme": "dynamic"})
    quant.gmm_quant_mode = "w4a8mxfloat4"
    config = DeepseekV41Config(
        rms_norm_eps=rms_norm_eps,
        quant_config=quant,
        sliding_window=128,
        index_topk=512,
        hc_mult=4,
        hc_sinkhorn_iters=20,
        hc_eps=1e-6,
        scoring_func="sqrtsoftplus",
        swiglu_limit=10,
    )
    infer = InferenceConfig.from_dict(
        {
            "model_config": {
                "model_name": "deepseek_v4_1",
                "platform_version": "950",
                "dtype": "bfloat16",
                "with_ckpt": True,
                "exe_mode": "eager",
                "enable_weight_nz": True,
                "custom_params": {"kernel_config": {"swiglu": "custom"}},
            },
            "parallel_config": {"world_size": 1},
            "scheduler_config": {"block_size": 128, "batch_size": tokens},
        },
        global_rank=0,
        local_rank=0,
    )
    return config, quant, infer


def load_experts(inputs, config, quant, infer):
    import torch
    from executor.core.config import CommManager
    from models.deepseek_v4_1.models.modeling_deepseek import DeepseekV41SharedExpert
    from module.fuse_moe_gmm import FusedMoEGMM

    experts = FusedMoEGMM(
        num_experts=384,
        hidden_size=5120,
        intermediate_size=2304,
        bias=False,
        quant_config=quant,
        tp_size=1,
        ep_size=128,
        ep_rank=0,
        prefix="replay.experts",
        swiglu_limit=10,
        enable_custom_swiglu=True,
    ).to("npu:0")
    for slot in range(3):
        for part, shard in enumerate(CHECKPOINT_PARTS):
            codes, scales = checkpoint_weight(inputs, slot, part)
            param = "w2" if part == 2 else "w13"
            experts.weight_loader(
                getattr(experts, param + "_weight"),
                torch.from_numpy(codes),
                f"experts.{slot}.{shard}.weight",
                shard,
                slot,
            )
            experts.weight_loader(
                getattr(experts, param + "_weight_scale"),
                torch.from_numpy(scales),
                f"experts.{slot}.{shard}.weight_scale",
                shard,
                slot,
            )
    experts.quant_method.process_weights_after_loading(experts)
    comm = CommManager(infer.parallel_config, infer.model_config.platform_version)
    shared = DeepseekV41SharedExpert(config, infer, comm, is_moe_layer=True, prefix="replay.shared_experts").to("npu:0")
    for part in range(3):
        codes, scales = checkpoint_weight(inputs, 3, part)
        linear = shared.down_proj if part == 2 else shared.gate_up_proj
        shard = () if part == 2 else (part,)
        linear.weight_loader(linear.weight, torch.from_numpy(codes).view(torch.float8_e4m3fn), *shard)
        linear.weight_loader(linear.weight_scale, torch.from_numpy(scales), *shard)
    for linear in (shared.gate_up_proj, shared.down_proj):
        linear.quant_method.process_weights_after_loading(linear, is_transpose=True, is_nz=True)
    return experts, shared


def replay(inputs, experts, shared):
    import torch
    from module.quantization import mxfp4
    from module.quantization.utils.quant_utils import reshape_mx_scale

    def tensor(array):
        return torch.from_numpy(np.ascontiguousarray(array)).to("npu:0")

    output = {}

    def store(slot, codes, scales, value):
        rows = len(value)
        output[slot] = (
            codes.view(torch.uint8).cpu().numpy().reshape(rows, 2304),
            scales.view(torch.uint8).cpu().numpy().reshape(rows, 72),
            value.float().cpu().numpy(),
        )

    routed = inputs["shards"][:3]
    counts = [len(q) for q, _ in routed]
    if sum(counts):
        q = tensor(np.concatenate([q for q, _ in routed])).view(torch.float8_e4m3fn)
        s = reshape_mx_scale(tensor(np.concatenate([s for _, s in routed])))
        captured = []
        swiglu = mxfp4.swiglu_group_quant

        def observe(*args, **kwargs):
            value = swiglu(*args, **kwargs)
            captured.append(value[:2])
            return value

        with patch.object(mxfp4, "swiglu_group_quant", observe):
            result = experts(q, tensor(np.asarray(counts, "i8")), group_list_type=1, pertoken_scale=s)
        ((hq, hs),) = captured
        start = 0
        for slot, count in enumerate(counts):
            if count:
                end = start + count
                store(slot, hq[start:end], hs[start:end], result[start:end])
                start = end
    q, s = inputs["shards"][3]
    if len(q):
        q = tensor(q).view(torch.float8_e4m3fn)
        s = reshape_mx_scale(tensor(s))
        up = shared.gate_up_proj(q, s)
        hq, hs = shared.swiglu_a8float8(up)
        store(3, hq, hs, shared.down_proj(hq, hs))
    return output


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("case", choices=golden.CASES)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--compat-unused-indexer-imports", action="store_true")
    args = cli.parse_args()
    recipes, wse = Path.cwd(), Path(__file__).resolve().parents[7]
    if revision(recipes) != RECIPES_REVISION:
        cli.error(f"run from the Recipes checkout at {RECIPES_REVISION}")
    args.out.mkdir(parents=True, exist_ok=False)
    inputs = golden.make_inputs(args.case)
    digest = hashlib.sha256()
    for slot, (codes, scales) in enumerate(inputs["shards"]):
        for array in (codes, scales, *(a for part in range(3) for a in checkpoint_weight(inputs, slot, part))):
            digest.update(f"{array.shape}:{array.dtype}".encode())
            digest.update(np.ascontiguousarray(array).tobytes())
    with production_namespace(wse), ExitStack() as stack:
        # isort: off
        import torch
        import torch_npu
        import custom_ops  # noqa: F401  Register installed production kernels.
        # isort: on

        if args.compat_unused_indexer_imports:
            optional_imports(stack)
        from models.deepseek_v4_1.models import modeling_deepseek

        if not Path(modeling_deepseek.__file__).resolve().is_relative_to(recipes):
            raise RuntimeError("production model resolved outside the Recipes checkout")
        if torch.npu.device_count() != 1:
            raise RuntimeError("select one physical NPU before replay")
        torch.npu.set_device(0)
        with torch.inference_mode():
            actual = replay(inputs, *load_experts(inputs, *production_config(8)))
    results = {}
    for slot, (q, s) in enumerate(inputs["shards"]):
        if not len(q):
            results[f"slot{slot}_empty"] = {"passed": slot not in actual, "rows": 0}
            continue
        expected = golden.expert_rows(inputs, slot, q, s)
        for kind, value, reference in zip(("codes", "scales", "result"), actual[slot], expected, strict=True):
            results[f"slot{slot}_{kind}"] = golden.measure(value, reference, kind)
    passed = all(result["passed"] for result in results.values())
    report = dict(
        operator="ffn",
        case=args.case,
        recipes_revision=RECIPES_REVISION,
        golden_revision=revision(wse),
        input_sha256=digest.hexdigest(),
        device=torch.npu.get_device_name(0),
        torch=torch.__version__,
        torch_npu=torch_npu.__version__,
        numpy=np.__version__,
        results=results,
        passed=passed,
    )
    text = json.dumps(report, indent=2) + "\n"
    (args.out / "report.json").write_text(text, encoding="utf-8")
    print(text, end="")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
