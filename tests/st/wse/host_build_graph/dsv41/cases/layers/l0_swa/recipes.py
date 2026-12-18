# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# ruff: noqa: PLC0415 -- vendor packages load only for the standalone NPU replay.
"""Compare pinned Recipes A5 operators against the L0/L1 CPU fixtures."""

import argparse
import hashlib
import json
import platform
import sys
from contextlib import ExitStack
from importlib import import_module
from importlib.machinery import ModuleSpec
from importlib.metadata import version
from pathlib import Path
from types import MethodType, ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np

from ...common import layer_outputs
from ...common.golden import attention, layer_math
from ...common.golden.recipes import cann_installation
from ...engram import recipes as engram
from ...ffn import golden as ffn_golden
from ...ffn.recipes import checkpoint_weight
from ...window_qkv import golden as qkv
from ...window_qkv.golden import QKV_BF16, measure
from ...window_qkv.recipes import (
    RECIPES_REVISION,
    input_sha256,
    optional_imports,
    recipes_model_namespace,
    revision,
)
from ...wo_projection import golden as wo
from ...wo_projection.recipes import attn_post
from ..c1_recipes import Recipes, replay_dispatch
from ..c2_recipes import measure_tensor
from . import golden


def _replay_inputs(inputs):
    """Adapt the SWA sample to the CANN replay operands."""
    options = inputs.options
    x, pre, fn, gamma, scale, bias, wqa, wqa_scale = inputs.front[0]
    values = dict(
        x=x,
        pre=pre,
        attn_fn=fn,
        attn_gamma=gamma,
        attn_scale=scale,
        attn_bias=bias,
        wqa=wqa,
        wqa_scale=wqa_scale,
        qr_gamma=inputs.front[1],
    )
    qkv_inputs = qkv.logical_inputs(dict(qr=None, hidden=None, options=options))
    values.update({name: value for name, value in qkv_inputs.items() if value is not None})
    values["kv_gamma"] = attention.read_bf16(Path(options["kv_norm"]) / "gamma.bin", 512)

    cache = Path(options.get("rotated_cache_by_layer", {}).get(str(options["layer"]), options["cache_capture"]))
    values.update(
        window=np.fromfile(cache / "initial.bin", "u1").reshape(256, 544),
        write_slots=np.fromfile(cache / "slots.bin", "<u4"),
        visible=inputs.sliding[0],
        sink=inputs.sliding[1],
    )

    root = Path(options["capture_root"])
    # Read the WSE fixture's NZ storage. The WO helper converts it to logical matrices.
    capture = {
        name: np.memmap(root / path, mode="r", dtype="u1", shape=shape)
        for name, path, shape in (
            ("wa", "D99/w_nz.bin", (8, 32, 4096, 32)),
            ("sa", "D99/w_scale.bin", (8, 64, 1024, 2)),
            ("wb", "D102/w_nz.bin", (160, 8192, 32)),
            ("sb", "D102/w_scale.bin", (128, 5120, 2)),
        )
    }
    values.update(
        {
            name: value
            for name, value in wo.logical_inputs(dict(capture, codes=None, scales=None)).items()
            if value is not None
        }
    )

    native = Path(options["native_root"])
    ffn = native / "ffn-hc-950"
    values.update(
        ffn_fn=np.fromfile(ffn / "fn.bin", "<f4").reshape(24, 4, 5120),
        ffn_scale=np.fromfile(ffn / "scales.bin", "<f4"),
        ffn_bias=np.fromfile(ffn / "base.bin", "<f4"),
        ffn_gamma=attention.read_bf16(native / "norm-a3-D105/gamma.bin", 5120),
        gate=inputs.gate[0],
        gate_bias=inputs.gate[1],
        external=inputs.tensors["ep"].data,
    )
    return values


def _expert_weight_sha256(inputs):
    """Hash generated expert checkpoints in canonical slot and projection order."""
    operands = dict(options={"seed": inputs.options.get("expert_seed", 41112)}, expert_weights=inputs.expert_weights)
    fingerprints = []
    for slot in range(4):
        projections = []
        for part in range(3):
            codes, scales = checkpoint_weight(operands, slot, part)
            projections.append(input_sha256(dict(codes=codes, scales=scales)))
        fingerprints.append(projections)
    return fingerprints


def attention_backend(name, torch, report):
    if name == "torch-op":
        namespace = "torch.ops.cann_ops_transformer.ds41"
        ops = torch.ops.cann_ops_transformer.ds41
        compute, metadata = ops.mixed_quant_sparse_flash_mla, ops.mixed_quant_sparse_flash_mla_metadata
    else:
        import cannbot_dsl  # Register the DSL runtime.

        compute_module = import_module("ops.mixed_quant_sparse_flash_mla")
        metadata_module = import_module("ops.mixed_quant_sparse_flash_mla_metadata")

        namespace = "ops"
        metadata = metadata_module.mixed_quant_sparse_flash_mla_metadata

        def compute(q, **kwargs):
            out = torch.empty_like(q)
            lse = torch.empty(0, device=q.device, dtype=torch.float32)
            compute_module.mixed_quant_sparse_flash_mla(q, **kwargs, out=out, lse=lse)
            return out, lse

        report["dsl_versions"] = {name: version(name) for name in ("cannbotdsl", "cannbot-arena-net-ops")}
        report["dsl_sources"] = [module.__file__ for module in (cannbot_dsl, compute_module, metadata_module)]
    report.update(
        attention_operator=f"{namespace}.mixed_quant_sparse_flash_mla",
        attention_metadata_operator=f"{namespace}.mixed_quant_sparse_flash_mla_metadata",
        window_operator="torch.ops.custom.kv_compress_epilog_v2",
    )
    return compute, metadata


def allow_dsl_imports(stack):
    """The L0 replay cannot call the indexer operations imported by Recipes."""
    from cann_ops_transformer import ops

    if getattr(ops, "ds41", None) is not None:
        return

    def unavailable(*args, **kwargs):
        raise RuntimeError("the L0 DSL replay unexpectedly used a compressed indexer operation")

    ds41 = ModuleType("cann_ops_transformer.ops.ds41")
    for name in (
        "indexer_prologue_k",
        "indexer_prologue_qw",
        "quant_lightning_indexer",
        "quant_sparse_lightning_indexer",
        "quant_lightning_indexer_metadata",
        "quant_sparse_lightning_indexer_metadata",
    ):
        setattr(ds41, name, unavailable)
    stack.enter_context(patch.dict(sys.modules, {ds41.__name__: ds41}))
    stack.enter_context(patch.object(ops, "ds41", ds41, create=True))


def window_attention(engine, query, window, visible, sinks, backend, layer):
    """Call the pinned Decode SWA path with physical fixture slots and identity pages."""
    torch = engine.torch
    visible = np.asarray(visible, dtype="<i4")
    if window.shape[-1] != 544 or window.numel() % (128 * 544):
        raise ValueError("SWA expects complete 128-row pages of 544-byte records")
    cache = window.reshape(-1, 128, 1, 544)
    if np.any(visible < -1) or np.any(visible >= len(cache) * 128):
        raise ValueError("SWA slot outside paged cache")
    ids = np.full_like(visible, -1)
    for row, packed in zip(visible, ids, strict=True):
        valid = row[row >= 0]
        packed[: len(valid)] = valid
    lengths = engine.tensor((ids >= 0).sum(1, dtype=np.int32)[:, None])
    cu = engine.tensor(np.arange(len(query) + 1, dtype="<i4"))
    compute, make_metadata = backend
    metadata = make_metadata(
        ori_topk_length=lengths,
        cmp_topk_length=torch.zeros_like(lengths),
        cu_seqlens_q=cu,
        num_heads_q=query.shape[1],
        num_heads_kv=1,
        head_dim=query.shape[2],
        quant_mode=1,
        layout_q="TND",
        layout_kv="PA_BBND",
        has_ori_kv=True,
        has_cmp_kv=False,
    ).to(query.device)
    attn = engine.model.Attention
    context = SimpleNamespace(
        attention_type="win",
        compress_ratio=0,
        layer_idx=layer,
        enable_multi_streams=False,
        low_latency_tp=False,
        softmax_scale=query.shape[-1] ** -0.5,
        attn_sink=engine.tensor(sinks),
        sparse_attn_ops=compute,
    )
    context.prepare_fa_kwargs = MethodType(attn.prepare_fa_kwargs, context)
    context.select_local_attn_heads = MethodType(attn.select_local_attn_heads, context)
    metadata = dict(
        win_sparse_indices=engine.tensor(ids[:, None, :]),
        win_topk_length=lengths,
        block_table={
            "win_kv": engine.tensor(np.broadcast_to(np.arange(len(cache), dtype="<i4"), (len(query), len(cache))))
        },
        actual_seq_k=engine.tensor(np.maximum(ids.max(axis=1) + 1, 1)),
        cu_seq_lens_q=cu,
        kernel_metadata={"win_metadata": metadata},
        metadata_event=None,
    )
    return attn.sparse_attn(context, query, cache, None, None, metadata, False)


def window_output(engine, fa, fixture):
    cos, sin = (
        engine.tensor(np.repeat(angle, 2, axis=-1).reshape(len(fa), 1, 1, -1), engine.torch.bfloat16)
        for angle in (fixture["cos"], fixture["sin"])
    )
    metadata = {"cos_sin": {"win": (cos, sin), "win_neg_sin": -sin}}
    return attn_post(engine, fa, fixture, attention_type="win", metadata=metadata)


def execute(engine, inputs, fixture, actual, backend):
    from models.deepseek_v4_1.models.modules.op_impls.gate_topk import gate_topk_ascendc
    from models.deepseek_v4_1.models.modules.op_impls.mhc import hc_post_ascendc

    dtype = engine.torch.bfloat16
    f = SimpleNamespace(**fixture)
    x = f.x
    if inputs.engram is not None:
        shards = engram.execute(engine, dict(inputs.engram, x=x))["y"]
        actual["engram_y"] = shards
        x = shards.reshape(len(shards), *x.shape[:2], -1).transpose(1, 2, 0, 3).reshape(x.shape)
    x = engine.tensor(x, dtype)
    y, coeff = engine.hc_pre(x, engine.tensor(f.pre), f.attn_fn, f.attn_scale, f.attn_bias)
    hidden = engine.rms(y, f.attn_gamma)
    qa = engine.linear(hidden, f.wqa, f.wqa_scale)
    qr = engine.rms(qa, f.qr_gamma)
    actual.update(
        attn_coefficients=engine.host(coeff), attn_norm=engine.host(hidden), qa=engine.host(qa), qr=engine.host(qr)
    )

    query = engine.linear(qr, f.wqb, f.wqb_scale).reshape(len(x), 64, 512)
    query = engine.rope(query, f.cos, f.sin)
    kv = engine.linear(hidden, f.wkv, f.wkv_scale)
    actual.update(query=engine.host(query), kv_projection=engine.host(kv))
    kv = engine.rms(kv, f.kv_gamma)
    kv = engine.rope(kv.unsqueeze(1), f.cos, f.sin)
    cache = engine.tensor(f.window).view(engine.torch.float8_e4m3fn)
    engine.model.Attention.update_win_kv(
        SimpleNamespace(head_dim=512), kv, engine.tensor(f.write_slots, engine.torch.int32), cache
    )
    actual["window"] = cache.view(engine.torch.uint8).cpu().numpy()

    fa = window_attention(engine, query, cache, f.visible, f.sink, backend, inputs.options["layer"])
    actual["swa"] = engine.host(fa)
    out = window_output(engine, fa, fixture)
    z = hc_post_ascendc(out, x, coeff[:, 4:8].contiguous(), coeff[:, 8:].reshape(-1, 4, 4).contiguous())
    actual.update(wo=engine.host(out), attn_residual=engine.host(z))

    y, coeff = engine.hc_pre(z, coeff[:, :4].contiguous(), f.ffn_fn, f.ffn_scale, f.ffn_bias)
    hidden = engine.rms(y, f.ffn_gamma)
    actual.update(ffn_coefficients=engine.host(coeff), ffn_norm=engine.host(hidden))
    logits = engine.npu.npu_fused_matmul(hidden, engine.tensor(f.gate.T, dtype), fused_op_type="16cast32")
    router = SimpleNamespace(
        gate=SimpleNamespace(e_score_correction_bias=engine.tensor(f.gate_bias)),
        topk_method="noaux_tc",
        top_k=6,
        scoring_func="sqrtsoftplus",
        routed_scaling_factor=1.5,
    )
    ids, weights, _ = gate_topk_ascendc(router, logits, None)
    fields, mapping, experts = replay_dispatch(engine, inputs, ids.int(), hidden)
    actual.update(fields)
    ids, weights = ids.int().cpu().numpy(), engine.host(weights)
    actual.update(selected=ids, weights=weights[:, None, :])
    final = dict(window=actual["window"], choices=ids, weights=weights, mapping=mapping, expert=experts)
    outputs = layer_math.layer_outputs(inputs, final)
    if inputs.engram is not None:
        outputs["engram_y"] = actual["engram_y"]
    return outputs


def measure_output(name, actual, expected):
    """Compare a replay output. Use the CPU count to split expert rows from padding."""
    reference = expected[name]
    if actual.shape != reference.shape or actual.dtype != reference.dtype:
        return measure(actual, reference)
    if name == "engram_y":
        return measure_tensor(actual, reference)
    if name == "weights" or "_weight_" in name:
        return measure(actual, reference, layer_math.LAYER_WEIGHT_TOL)
    if name.endswith("_result"):
        # The CPU count defines the budget. Compare padding exactly even if the device reports fewer rows.
        count = expected[name.replace("_result", "_count")]
        rows = int(count[0, 0].view("<u8")[0])
        checks = {
            f"{name}/row{row}": ffn_golden.measure(actual[:, row], reference[:, row], "result") for row in range(rows)
        }
        checks[f"{name}/padding"] = ffn_golden.measure(actual[:, rows:], reference[:, rows:], "exact")
        return dict(passed=all(check["passed"] for check in checks.values()), checks=checks)
    return measure(actual, reference)


def report_stages(actual, expected):
    results = {}
    exact = {"window", "selected"}
    for name, value in expected.items():
        if name not in actual:
            results[name] = {"observed": False}
        elif name in exact or name.startswith("slot"):
            results[name] = measure(actual[name], value)
        elif name in ("query", "kv_projection"):
            results[name] = measure(actual[name], value, QKV_BF16)
        elif name == "weights":
            results[name] = measure_output(name, actual[name], expected)
        else:
            value = value.astype("f8")
            delta = actual[name].astype("f8") - value
            norm = float(np.linalg.norm(value.ravel()))
            error = float(np.linalg.norm(delta.ravel()))
            results[name] = dict(
                max_abs=float(np.abs(delta).max()),
                differing=int(np.count_nonzero(delta)),
                elements=value.size,
                nrms=error / norm if norm else None,
            )
    return results


def _run_a5(args, inputs, fixture, actual, report, wse, wanted):
    """Isolate the production namespace, then run with a single visible NPU."""
    cann_root, report["cann"] = cann_installation()
    report.update(cann_root=str(cann_root), swa_backend=args.swa_backend)
    with ExitStack() as stack:
        import torch
        import torch_npu  # noqa: F401  Register the NPU namespace before loading vendor operations.

        stack.enter_context(patch.object(sys, "path", [p for p in sys.path if Path(p).resolve() != wse]))
        stack.enter_context(recipes_model_namespace())
        if args.custom_ops_library:
            library = args.custom_ops_library.resolve(strict=True)
            with library.open("rb") as binary:
                hasher = hashlib.sha256()
                for chunk in iter(lambda: binary.read(1024 * 1024), b""):
                    hasher.update(chunk)
                digest = hasher.hexdigest()
            report["custom_ops_library"] = dict(path=str(library), sha256=digest)
            torch.ops.load_library(str(library))
            # Recipes imports custom_ops for its registration side effect.
            custom_ops = ModuleType("custom_ops")
            custom_ops.__spec__ = ModuleSpec("custom_ops", loader=None)
            stack.enter_context(patch.dict(sys.modules, {"custom_ops": custom_ops}))
        if args.swa_backend == "dsl-wheel":
            backend = attention_backend(args.swa_backend, torch, report)
        if args.compat_unused_indexer_imports:
            if args.swa_backend == "dsl-wheel":
                allow_dsl_imports(stack)
            optional_imports(stack)
        engine = Recipes()
        if Path(engine.model.__file__).resolve() != wanted:
            raise RuntimeError(f"Recipes loaded from {engine.model.__file__} instead of {wanted}")
        if args.swa_backend == "torch-op":
            backend = attention_backend(args.swa_backend, torch, report)
        report.update(
            torch=engine.torch.__version__,
            torch_npu=engine.npu.__version__,
            device=engine.torch.npu.get_device_name(0),
        )
        with engine.torch.inference_mode():
            return execute(engine, inputs, fixture, actual, backend)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--case", choices=("l0_swa", "with_engram"), default="l0_swa")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--compat-unused-indexer-imports", action="store_true")
    cli.add_argument("--swa-backend", choices=("torch-op", "dsl-wheel"), default="torch-op")
    cli.add_argument("--custom-ops-library", type=Path, help="load an already built Recipes Torch extension")
    cli.add_argument("--cpu-only", action="store_true", help="record the independent baseline and fixture digest")
    args = cli.parse_args()
    if args.cpu_only and (args.swa_backend != "torch-op" or args.custom_ops_library):
        cli.error("device backend options require an A5 replay")
    checkout = Path.cwd()
    wse = Path(__file__).resolve().parents[8]
    wanted = checkout / "models/deepseek_v4_1/models/modeling_deepseek.py"
    if not args.cpu_only and (not wanted.is_file() or revision(checkout) != RECIPES_REVISION):
        cli.error(f"run from the Recipes checkout at {RECIPES_REVISION}")
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(
        case=args.case,
        wse_revision=revision(wse),
        recipes_revision=RECIPES_REVISION,
        rms_norm_eps=golden.RMS_NORM_EPS,
        hc_eps=golden.HC_EPS,
        host_machine=platform.machine(),
        numpy=np.__version__,
        production_source=str(wanted) if not args.cpu_only else None,
        mode="cpu_baseline" if args.cpu_only else "recipes_a5",
        reference="cann",
        passed=None if args.cpu_only else False,
    )
    actual, expected = {}, {}
    try:
        inputs = golden.make_inputs(args.case)
        fixture = _replay_inputs(inputs)
        report["input_sha256"] = input_sha256(fixture)
        if inputs.engram is not None:
            report["engram_sha256"] = input_sha256(inputs.engram)
        report["expert_weight_sha256"] = _expert_weight_sha256(inputs)
        report["route_fixture"] = inputs.options["slot_rows"]
        report["window_write_slots"] = fixture["write_slots"].tolist()
        report["window_visible_counts"] = (fixture["visible"] >= 0).sum(1).tolist()
        outputs = golden.reference(inputs, stages=expected)
        report["cpu_sha256"] = input_sha256(outputs)
        if args.cpu_only:
            return 0
        actual_outputs = _run_a5(args, inputs, fixture, actual, report, wse, wanted)
        np.savez(args.out / "a5-outputs.npz", **{**actual_outputs, "window": actual["window"]})
        results = {name: measure_output(name, actual_outputs[name], outputs) for name in outputs if name != "window"}
        report["wse_diagnostic"] = {
            name: layer_outputs.measure(name, actual_outputs[name], value)
            for name, value in outputs.items()
            if name == "weights" or "_weight_" in name or name.endswith("_result")
        }
        results["window"] = measure(actual["window"], expected["window"])
        for name, value in expected.items():
            if name.startswith("slot"):
                results[name] = measure(actual[name], value)
        report["fixture_route_metadata"] = "npu_moe_init_routing_v2 with fixed external EP requests"
        report["results"] = results
        report["passed"] = all(item["passed"] for item in results.values())
        return 0 if report["passed"] else 1
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        if expected:
            np.savez(args.out / "cpu-stages.npz", **expected)
        if actual:
            np.savez(args.out / "a5-stages.npz", **actual)
        if not args.cpu_only:
            report["stages"] = report_stages(actual, expected)
        (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
