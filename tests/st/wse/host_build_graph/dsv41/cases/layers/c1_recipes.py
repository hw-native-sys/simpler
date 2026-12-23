# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# ruff: noqa: PLC0415 -- vendor packages load only for the standalone NPU replay.
"""Execute the fixed C1 layer fixture with the pinned Recipes operators on one A5."""

# Standalone package-backed replay defaults to CANN 9.3.0. The layer replay
# still uses the pinned Recipes mHC pre-mix, packed QLI/QSLI and expert FFN
# entry points and their registered operators. Use the matching Recipes environment.

import argparse
import hashlib
import io
import json
import sys
from contextlib import ExitStack
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.c1_reindex_fa import recipes as reindex
from tests.st.wse.host_build_graph.dsv41.cases.c1_retrieval import recipes as retrieval
from tests.st.wse.host_build_graph.dsv41.cases.common.golden import layer_math
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.cann_hc import RMS_NORM_EPS
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_replay import replay_layer_index
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.k_reference import (
    decode,
    sylvester,
)
from tests.st.wse.host_build_graph.dsv41.cases.ffn import recipes as ffn
from tests.st.wse.host_build_graph.dsv41.cases.hc_qa import recipes as hc
from tests.st.wse.host_build_graph.dsv41.cases.layers import c1_decoder_replay
from tests.st.wse.host_build_graph.dsv41.cases.layers.c1_inputs import expert_inputs
from tests.st.wse.host_build_graph.dsv41.cases.window_qkv import recipes as qkv
from tests.st.wse.host_build_graph.dsv41.cases.wo_projection import golden as wo


class Recipes(qkv.Recipes):
    rms_norm_eps = hc.Recipes.rms_norm_eps
    rms = hc.Recipes.rms
    hc_pre = hc.Recipes.hc_pre

    def rotate_tail(self, values, cs):
        shape = (len(cs), 1, 1, -1)
        cos, sin = (self.tensor(np.repeat(cs[:, :, i], 2, axis=-1).reshape(shape), self.torch.bfloat16) for i in (0, 1))
        options = SimpleNamespace(attention_type="c1a", partial_slice=[values.shape[-1] - 64, values.shape[-1]])
        return self.model.Attention.apply_rope(options, values, {"cos_sin": {"comp": (cos, sin)}})

    def encode_fp4(self, values):
        """Pack the fixture's unsaturated MXFP4 groups with nearest-even code ties."""
        torch = self.torch
        grouped = values.float().reshape(*values.shape[:-1], -1, 32)
        peak = torch.amax(torch.abs(grouped), dim=-1).clamp_min(6 * np.finfo("f4").tiny)
        base = torch.floor(torch.log2(peak))
        above_midpoint = peak > 1.5 * torch.exp2(base)
        exponent = base.to(torch.int32) - 2 + above_midpoint.to(torch.int32)
        reduced = torch.ldexp(grouped, -exponent.unsqueeze(-1))
        # argmin's first match wins, so put all even codes before the odd ones.
        order = np.array([0, 2, 4, 6, 1, 3, 5, 7], "u1")
        levels = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], "f4")
        distances = torch.abs(torch.abs(reduced).unsqueeze(-1) - self.tensor(levels[order]))
        codes = self.tensor(order)[distances.argmin(dim=-1)]
        codes = (codes | (torch.signbit(reduced).to(torch.uint8) << 3)).reshape(values.shape)
        packed = codes[..., ::2] | (codes[..., 1::2] << 4)
        return packed.cpu().numpy(), (exponent + 127).to(torch.uint8).cpu().numpy()


def update_index(engine, inputs, latent, basis):
    torch = engine.torch
    cfg = inputs.options
    split, combined, wk, gamma, cs, history, scales = inputs.index["history"]
    start, ratio = cfg["index_start"], cfg["index_ratio"]
    positions = np.arange(start // ratio, start // ratio + len(latent))
    w = engine.tensor(wk, torch.bfloat16)
    key = engine.rms((latent @ w.T).to(torch.bfloat16), gamma)
    key = engine.rotate_tail(key.unsqueeze(1), cs[: len(latent)]).squeeze(1)
    if basis is not None:
        key = (key.float() @ basis.T / np.sqrt(128.0)).to(torch.bfloat16)
    new_codes, new_scales = engine.encode_fp4(key)
    split_k = np.full((len(split) * 128, 64), 0xA5, "u1")
    split_s = np.full((len(split) * 128, 4), 0xA5, "u1")
    combined_k = np.full((len(combined) * 16, 544), 0xA5, "u1")
    rows = np.concatenate((np.arange(len(history)), positions))
    codes = np.concatenate((history, new_codes))
    scales = np.concatenate((scales, new_scales))
    slots = 128 * split[rows // 128] + rows % 128
    split_k[slots], split_s[slots] = codes, scales
    slots = 128 * combined[rows // 128] + rows % 128
    group, offset = np.divmod(slots, 8)
    combined_k[group[:, None], 64 * offset[:, None] + np.arange(64)] = codes
    combined_k[group[:, None], 512 + 4 * offset[:, None] + np.arange(4)] = scales
    return dict(split_k=split_k, split_s=split_s, combined_k=combined_k)


def select_and_attend(engine, inputs, qr, hidden, query, window):
    from models.deepseek_v4_1.models.modules.compressor import write_compressed_kv

    torch = engine.torch
    cfg = inputs.options
    ratio, start = cfg["index_ratio"], cfg["index_start"]
    _, _, ww, wk, _, gamma, _, cs = inputs.index["operands"]
    weights, scales = (np.concatenate(parts) for parts in zip(*inputs.index["qweights"]))
    q = engine.linear(qr, weights, scales).reshape(len(qr), 32, 128)
    q = engine.rotate_tail(q, cs)
    weight = engine.npu.npu_fused_matmul(hidden, engine.tensor(ww.T, torch.bfloat16), fused_op_type="16cast32") / 64.0
    cache = {}
    basis = None
    if "li_hadamard_transpose" in cfg or cfg.get("index_transform") == "hadamard":
        matrix = decode(cfg["li_hadamard_transpose"]) if "li_hadamard_transpose" in cfg else sylvester().T
        basis = engine.tensor(matrix, torch.float32)
        q = (q.float() @ basis.T / np.sqrt(128.0)).to(torch.bfloat16)
    if cfg["layer"] == 20:
        latent = engine.npu.npu_fused_matmul(hidden, engine.tensor(wk.T, torch.bfloat16), fused_op_type="16cast32").to(
            torch.bfloat16
        )
        latent = engine.rms(latent, gamma)
        cache.update(update_index(engine, inputs, latent, basis))
        pos = np.arange(start // ratio, start // ratio + len(latent))
        table = inputs.attention["table"]
        pool = engine.tensor(inputs.attention["pool"])
        kv = engine.rotate_tail(latent.unsqueeze(1), inputs.index["history"][4][: len(latent)])
        write_compressed_kv(kv, engine.tensor(128 * table[pos // 128] + pos % 128, torch.int32), pool)
        cache["pool"] = pool.cpu().numpy()
    codes, scales = engine.encode_fp4(q)
    packet = np.concatenate((codes.reshape(len(qr), 32, 64), scales), axis=-1)
    shared = dict(
        q=query,
        window=window,
        visible=inputs.attention["visible"],
        sink=inputs.attention["sink"],
        table=inputs.attention["table"],
        start=start,
        ratio=ratio,
    )
    if cfg["layer"] == 20:
        # QLI consumes split physical pages; L24 receives the separately packed pages.
        split = inputs.index["history"][0]
        actual = replay_layer_index(
            engine,
            dict(shared, **cache, split_pages=split, query_codes=packet, scan_weights=engine.host(weight)),
        )
        lengths = actual["candidate_lengths"].reshape(len(qr))
        candidates = actual["candidate_blocks"].reshape(len(qr), -1)
        cache["candidates"] = [np.sort(row[:count]) for row, count in zip(candidates, lengths, strict=True)]
    else:
        incoming = inputs.incoming
        actual, _ = reindex.execute(
            engine,
            dict(
                shared,
                pool=incoming["pool"],
                combined=incoming["combined"][0],
                combined_pages=incoming["combined_pages"],
                query=packet,
                weight=engine.host(weight),
                blocks=[row[:n] for row, n in zip(incoming["candidates"], incoming["lengths"], strict=True)],
            ),
        )
    cache["ids"] = retrieval.selected_ids(actual["selected_ids"], len(qr))
    return cache, actual["attention"]


def execute(engine, inputs, *, index_stage=select_and_attend, observations=None):
    from models.deepseek_v4_1.models.modules.op_impls.gate_topk import gate_topk_ascendc
    from models.deepseek_v4_1.models.modules.op_impls.mhc import hc_post_ascendc

    torch = engine.torch
    cfg = inputs.options
    x, pre, fn, gamma, scale, bias, weight, weight_scale = inputs.front[0]
    x = engine.tensor(x, torch.bfloat16)
    y, coeff = engine.hc_pre(x, engine.tensor(pre), fn, scale, bias)
    hidden = engine.rms(y, gamma)
    qr = engine.rms(engine.linear(hidden, weight, weight_scale), inputs.front[1])
    logical = qkv.golden.logical_inputs(dict(qr=None, hidden=None, options=cfg))
    q = engine.linear(qr, logical["wqb"], logical["wqb_scale"]).reshape(len(x), 64, 512)
    kv = engine.linear(hidden, logical["wkv"], logical["wkv_scale"])
    cos, sin = logical["cos"], logical["sin"]
    q = engine.rope(q, cos, sin)
    gamma = layer_math.read_bf16(Path(cfg["kv_norm"]) / "gamma.bin", 512)
    kv = engine.rope(engine.rms(kv, gamma).unsqueeze(1), cos, sin)
    cache_dir = Path(cfg.get("rotated_cache_by_layer", {}).get(str(cfg["layer"]), cfg["cache_capture"]))
    initial = np.fromfile(cache_dir / "initial.bin", "u1").reshape(256, 544)
    window = engine.tensor(initial).view(torch.float8_e4m3fn)
    slots = np.fromfile(cache_dir / "slots.bin", "<u4")
    engine.model.Attention.update_win_kv(SimpleNamespace(head_dim=512), kv, engine.tensor(slots, torch.int32), window)
    window = window.view(torch.uint8).cpu().numpy()
    data, fa = index_stage(engine, inputs, qr, hidden, engine.host(q), window)

    out = output_projection(engine, fa, cos, sin, attention_type=f"c{cfg['index_ratio']}a")
    if observations is not None:
        observations["attention_out"] = engine.host(out)
    z = hc_post_ascendc(out, x, coeff[:, 4:8].contiguous(), coeff[:, 8:].reshape(-1, 4, 4).contiguous())
    native = Path(cfg["native_root"])
    pre_dir = native / "ffn-hc-950"
    y, _ = engine.hc_pre(
        z,
        coeff[:, :4].contiguous(),
        np.fromfile(pre_dir / "fn.bin", "<f4").reshape(24, 4, 5120),
        np.fromfile(pre_dir / "scales.bin", "<f4"),
        np.fromfile(pre_dir / "base.bin", "<f4"),
    )
    hidden = engine.rms(y, layer_math.read_bf16(native / "norm-a3-D105/gamma.bin", 5120))
    gw, bias = inputs.gate
    logits = engine.npu.npu_fused_matmul(hidden, engine.tensor(gw.T, torch.bfloat16), fused_op_type="16cast32")
    router = SimpleNamespace(
        gate=SimpleNamespace(e_score_correction_bias=engine.tensor(bias)),
        topk_method="noaux_tc",
        top_k=6,
        scoring_func="sqrtsoftplus",
        routed_scaling_factor=1.5,
    )
    ids, weights, _ = gate_topk_ascendc(router, logits, None)
    ids, weights = ids.to(torch.int32).cpu().numpy(), engine.host(weights)
    if cfg["layer"] in (20, 24):
        loaded = ffn.load_experts(expert_inputs(inputs), *ffn.production_config(len(hidden), rms_norm_eps=RMS_NORM_EPS))
        fields, outputs = c1_decoder_replay.dispatch_experts(
            engine, inputs, engine.tensor(ids, torch.int32), hidden, loaded
        )
        mapping = [[(int(rank), int(token)) for rank, token in fields[f"slot{slot}_rows"]] for slot in range(4)]
        expert = [outputs[slot][2] if mapping[slot] else np.empty((0, 5120), "f4") for slot in range(4)]
    else:
        mapping = layer_math.recipes_routes(cfg, ids)
        expert = expert_results(engine, inputs, hidden, mapping)
    data.update(window=window, choices=ids, weights=weights, mapping=mapping, expert=expert)
    return layer_math.layer_outputs(inputs, data)


def output_projection(engine, fa, cos, sin, *, attention_type="c1a"):
    """Run the pinned model's inverse RoPE and output projection for the layer."""
    from module.quantization.utils.quant_utils import reshape_mx_scale

    torch = engine.torch
    weights = wo.logical_inputs(wo.make_inputs("fixed_batch"))
    context = SimpleNamespace(
        attention_type=attention_type,
        partial_slice=[448, 512],
        num_groups_per_rank=8,
        mm_quant_mode="w8a8mxfloat8",
        oproj_tp_size=1,
        attn_tp_size=1,
        low_latency_tp=False,
        wo_a=SimpleNamespace(
            weight=engine.tensor(weights["wa"].transpose(0, 2, 1)).view(torch.float8_e4m3fn),
            weight_scale=reshape_mx_scale(engine.tensor(weights["sa"])).transpose(1, 2).contiguous(),
        ),
        wo_b=lambda hidden: engine.linear(hidden, weights["wb"], weights["sb"]),
    )
    context.apply_rope = MethodType(engine.model.Attention.apply_rope, context)
    cos, sin = (
        engine.tensor(np.repeat(angle, 2, axis=-1).reshape(len(fa), 1, 1, -1), torch.bfloat16) for angle in (cos, sin)
    )
    metadata = {"cos_sin": {"comp": (cos, sin), "comp_neg_sin": -sin}}
    return engine.model.Attention.attn_post(context, engine.tensor(fa, torch.bfloat16), metadata)


def expert_results(engine, inputs, shared, mapping):
    torch = engine.torch
    external = inputs.tensors["ep"].data
    shards = []
    for slot, route in enumerate(mapping):
        if not route:
            shards.append((np.empty((0, 5120), "u1"), np.empty((0, 160), "u1")))
            continue
        x = torch.stack(
            [
                shared[token] if rank == 0 or slot == 3 else engine.tensor(external[rank, token], torch.bfloat16)
                for rank, token in route
            ]
        )
        q, scale = engine.mx_bytes(x)
        shards.append((q.reshape(len(route), 5120), scale.reshape(len(route), 160)))
    operands = dict(
        options={"seed": inputs.options.get("expert_seed", 41112)}, shards=shards, expert_weights=inputs.expert_weights
    )
    experts = ffn.load_experts(operands, *ffn.production_config(len(shared), rms_norm_eps=engine.rms_norm_eps))
    actual = ffn.replay(operands, *experts)
    return [actual[slot][2] if route else np.empty((0, 5120), "f4") for slot, route in enumerate(mapping)]


HANDOFF_OUTPUTS = ("compressed_pool", "compressed_pages", "candidate_blocks", "combined_k", "combined_pages")


def read_predecessor(directory):
    report_path = directory / "report.json"
    report = json.loads(report_path.read_bytes())
    if (report["layer"], report["recipes_revision"], report["passed"]) != ("l20_c1_full", hc.RECIPES_REVISION, True):
        raise ValueError(f"expected a passing L20 A5 report at {report_path}")
    path = directory / "handoff.npz"
    data = path.read_bytes()
    sha256 = hashlib.sha256(data).hexdigest()
    if sha256 != report["handoff_sha256"]:
        raise ValueError(f"L20 A5 handoff digest mismatch: {path}")
    with np.load(io.BytesIO(data), allow_pickle=False) as values:
        rows = values["candidate_blocks"].view("<i4").reshape(8, 2049)
        return dict(
            pool=values["compressed_pool"][0],
            table=values["compressed_pages"].view("<u4").ravel(),
            candidates=rows[:, 1:],
            lengths=rows[:, 0],
            combined=values["combined_k"],
            combined_pages=values["combined_pages"].view("<u4").ravel(),
            provenance=[dict(layer=20, path=str(path.resolve()), sha256=sha256)],
        )


def main(case_name, golden):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("case", nargs="?", choices=[case_name], default=case_name)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--compat-unused-indexer-imports", action="store_true")
    if case_name == "l24_c1_reindex":
        cli.add_argument("--predecessor", type=Path, help="passing L20 A5 replay output directory")
    args = cli.parse_args()
    checkout = Path.cwd().resolve()
    if hc.revision(checkout) != hc.RECIPES_REVISION:
        cli.error(f"run from the Recipes checkout at {hc.RECIPES_REVISION}")
    wse = Path(__file__).resolve().parents[7]
    wanted = checkout / "models/deepseek_v4_1/models/modeling_deepseek.py"
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(
        layer=case_name,
        recipes_revision=hc.RECIPES_REVISION,
        golden_revision=hc.revision(wse),
        production_source=str(wanted),
        passed=False,
    )
    try:
        if getattr(args, "predecessor", None) is None:
            inputs = golden.make_inputs(args.case)
        else:
            inputs = golden.make_inputs(args.case, incoming=read_predecessor(args.predecessor))
        expected = golden.reference(inputs)
        digest = hashlib.sha256()
        for name, value in sorted(expected.items()):
            array = np.ascontiguousarray(value)
            digest.update(json.dumps([name, array.dtype.str, list(array.shape)]).encode("ascii") + b"\n")
            digest.update(array.tobytes())
        report["reference_sha256"] = digest.hexdigest()
        report["predecessor_outputs"] = inputs.incoming.get("provenance", [])
        with ExitStack() as stack:
            stack.enter_context(patch.object(sys, "path", [p for p in sys.path if Path(p).resolve() != wse]))
            stack.enter_context(hc.recipes_model_namespace())
            if args.compat_unused_indexer_imports:
                hc.optional_imports(stack)
            engine = Recipes()
            if Path(engine.model.__file__).resolve() != wanted:
                raise RuntimeError(f"production module resolved outside the pin: {engine.model.__file__}")
            report.update(
                device=engine.torch.npu.get_device_name(0),
                torch=engine.torch.__version__,
                torch_npu=engine.npu.__version__,
            )
            with engine.torch.inference_mode():
                actual = execute(engine, inputs)
        views = {name: dict(enumerate(values)) for name, values in actual.items()}
        results = layer_math.measure_layer_outputs(inputs, views, expected)
        passed = all(result["passed"] for result in results.values())
        if case_name == "l20_c1_full" and passed:
            handoff = args.out / "handoff.npz"
            np.savez(handoff, **{name: actual[name] for name in HANDOFF_OUTPUTS})
            report["handoff_sha256"] = hashlib.sha256(handoff.read_bytes()).hexdigest()
        report.update(results=results, passed=passed)
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        text = json.dumps(report, indent=2) + "\n"
        (args.out / "report.json").write_text(text, encoding="utf-8")
    return 0 if report["passed"] else 1
