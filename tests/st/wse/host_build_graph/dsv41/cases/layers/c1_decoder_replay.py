# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# ruff: noqa: PLC0415 -- vendor packages load only for the standalone NPU replay.
"""Shared production C1 DecoderLayer replay for L24 and L25."""

import subprocess
import types
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden import remote_experts
from tests.st.wse.host_build_graph.dsv41.cases.common.golden import tolerances as rules
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.cann_hc import RMS_NORM_EPS, hc_post
from tests.st.wse.host_build_graph.dsv41.cases.ffn.recipes import (
    checkpoint_weight,
    load_experts,
    production_config,
    replay,
)
from tests.st.wse.host_build_graph.dsv41.cases.gate.recipes import input_sha256, production_dispatch
from tests.st.wse.host_build_graph.dsv41.cases.layers.c1_inputs import expert_inputs

BLOCK = 128


def revision(directory):
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=directory, text=True).strip()


def source_status(directory):
    return subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=directory,
        text=True,
    ).splitlines()


def expert_input_digests(inputs):
    return {
        f"slot{slot}_{name}": input_sha256(dict(zip(("codes", "scales"), checkpoint_weight(inputs, slot, part))))
        for slot in range(4)
        for part, name in enumerate(("w1", "w3", "w2"))
    }


def checkpoint_projections(inputs):
    """Pass logical E4M3/E8M0 checkpoint values to Recipes' own NZ converter."""
    for name, module in (("wqa", "wq_a"), ("wqb", "wq_b"), ("wkv", "wkv"), ("wo_a", "wo_a"), ("wo_b", "wo_b")):
        weight, scale = inputs[name], inputs[f"{name}_scale"]
        yield module, weight.reshape(-1, weight.shape[-1]), scale.reshape(-1, scale.shape[-1])


def run_layer(inputs, sample, *, reindex=None):
    import torch  # noqa: I001 -- register custom operators after torch_npu
    import torch_npu

    import custom_ops  # noqa: F401
    from executor.core.config import CommManager
    from models.deepseek_v4_1.models.modeling_deepseek import (
        DeepseekV41DecoderLayer,
        DeepseekV41ForCausalLM,
        KVCache,
        OpKernel,
    )

    if torch.npu.device_count() != 1:
        raise RuntimeError("set ASCEND_RT_VISIBLE_DEVICES to the assigned physical card")
    torch.npu.set_device(0)
    print("runtime", torch.__version__, torch_npu.__version__, torch.npu.get_device_name(0), flush=True)
    device = torch.device("npu:0")

    def npu(array, dtype=None):
        return torch.from_numpy(np.array(array, copy=True, order="C")).to(device=device, dtype=dtype)

    def parameter(module, name, array, dtype=None):
        value = npu(array, dtype or getattr(module, name).dtype)
        template = getattr(module, name)
        if value.shape != template.shape:
            raise ValueError(f"{name}: fixture {value.shape} != Recipes {template.shape}")
        setattr(module, name, torch.nn.Parameter(value, requires_grad=False))

    layer_id = sample.options["layer"]
    config, quant, infer = production_config(len(inputs["hidden_states"]), rms_norm_eps=RMS_NORM_EPS)
    kernels = ["hc_pre", "hc_post", "gate_topk"]
    if reindex is not None:
        reindex.configure(config, infer)
        kernels.append("indexer_prolog_qw")
    comm = CommManager(infer.parallel_config, infer.model_config.platform_version)
    owner = torch.nn.Module()
    owner.config, owner.infer_config, owner.comm_manager = config, infer, comm
    owner.low_latency_tp, owner.enable_mega_moe, owner.moe_ep_size = False, False, 1
    owner.megamoe_backend, owner.selected_op_kernels = None, {}
    DeepseekV41ForCausalLM.update_op_kernel_dict(owner, kernels)
    print("selected kernels", owner.selected_op_kernels, flush=True)

    old_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with torch.device("meta"):
            layer = DeepseekV41DecoderLayer(
                config, infer, comm, layer_idx=layer_id, global_rank=0, prefix=f"layers.{layer_id}"
            )
    finally:
        torch.set_default_dtype(old_dtype)
    print(f"L{layer_id} DecoderLayer constructed", flush=True)
    owner.layers = torch.nn.ModuleDict({str(layer_id): layer})
    owner.eval()

    for stage in ("attn", "ffn"):
        for suffix in ("fn", "scale", "base"):
            name = f"hc_{stage}_{suffix}"
            array = inputs[name]
            parameter(layer, name, array.reshape(24, -1) if suffix == "fn" else array)
        parameter(getattr(layer, f"{stage}_norm"), "weight", inputs[f"{stage}_gamma"])
    parameter(layer.attn.q_norm, "weight", inputs["qr_gamma"])
    parameter(layer.attn.kv_norm, "weight", inputs["kv_gamma"])
    parameter(layer.attn, "attn_sink", inputs["sink"])
    parameter(layer.ffn.gate, "weight", inputs["gate_weight"])
    parameter(layer.ffn.gate, "e_score_correction_bias", inputs["gate_bias"])

    projections = [(getattr(layer.attn, name), codes, scales) for name, codes, scales in checkpoint_projections(inputs)]
    if reindex is not None:
        indexer = layer.attn.indexer
        parameter(indexer.weights_proj, "weight", inputs["index_ww"])
        projections.append((indexer.wq_b, inputs["index_q_weight"], inputs["index_q_scale"]))

    for module, codes, scales in projections:
        # The checkpoint already contains E4M3 bytes, including signed zero.
        parameter(module, "weight", codes, torch.uint8)
        module.weight = torch.nn.Parameter(module.weight.view(torch.float8_e4m3fn), requires_grad=False)
        parameter(module, "weight_scale", scales)

    # Keep the production postprocessing for loaded projections. MoE weights
    # remain on meta because the replay loads experts separately for the MC2 boundary.
    print("running Recipes weight postprocessing", flush=True)
    with ExitStack() as stack:
        for expert in (layer.ffn.experts, layer.ffn.shared_experts):
            for module in expert.modules():
                if getattr(module, "quant_method", None) is not None:
                    stack.enter_context(patch.object(module, "quant_method", None))
        DeepseekV41ForCausalLM.process_weights_after_loading(owner)

    print("running Recipes Decode forward", flush=True)
    dispatch = moe_dispatcher(npu, torch, torch_npu, config, quant, infer, sample)
    return observe_forward(layer, OpKernel, KVCache, inputs, npu, torch, dispatch, reindex=reindex)


def dispatch_experts(engine, inputs, ids, hidden, loaded):
    """Run the production routing and the experts of one dispatch.

    ``engine`` provides ``torch``, ``npu`` and ``tensor``. ``ids`` are the
    expert IDs of the routing, [token, 6]. ``loaded`` is what ``load_experts``
    returns: the routed experts module and the shared expert module. The
    routing operator quantizes the rows of this rank from ``hidden`` and the
    rows other ranks request from their BF16 values. The result holds the
    fields of ``production_dispatch`` and, for each slot, the output of the
    FFN operator replay.
    """
    requested = [[tuple(key) for key in route] for route in inputs.options["slot_rows"]]
    remote = engine.tensor(inputs.tensors["ep"].data, engine.torch.bfloat16)
    fields = production_dispatch(engine, hidden, ids, remote, requested)
    shards = [(fields[f"slot{slot}_codes"], fields[f"slot{slot}_scales"]) for slot in range(4)]
    return fields, replay(dict(expert_inputs(inputs), shards=shards), *loaded)


HC_POST_SAME_INPUT = "hc_post_same_input"


def hc_post_same_input(actual):
    """The final HC Post of the NPU against the HC Post of the Golden on the same operands.

    ``ffn_output``, ``attn_residual`` and ``ffn_coefficients`` are what the NPU
    handed to its final HC Post and ``layer_output`` is what it returned, all
    from one production replay. With the operands fixed, the rule is the strict
    HC Post check ``HC_POST_SAME_INPUT`` of the shared table: no value may be
    outside the tolerance. A missing observation, a shape or dtype mismatch and
    a non-finite value fail.
    """
    rule = rules.HC_POST_SAME_INPUT

    def result(ok, **fields):
        return {"pass_": bool(ok), "pass": bool(ok), **fields}

    value = actual.get("layer_output")
    if value is None or any(actual.get(key) is None for key in ("ffn_output", "attn_residual", "ffn_coefficients")):
        return result(False, reason="missing observation")
    expected = hc_post(actual["ffn_output"], actual["attn_residual"], actual["ffn_coefficients"])
    if value.shape != expected.shape or value.dtype != expected.dtype:
        return result(False, reason="shape/dtype mismatch")
    if not (np.isfinite(value).all() and np.isfinite(expected).all()):
        return result(False, reason="non-finite values")
    delta = np.abs(value - expected)
    bad = delta > rule.atol + rule.rtol * np.abs(expected)
    failures = np.flatnonzero(bad)
    allowed = round(rule.max_error_ratio * value.size)
    if failures.size:
        index = np.unravel_index(failures[0], value.shape)
        first = dict(index=[int(i) for i in index], actual=float(value[index]), expected=float(expected[index]))
    else:
        first = None
    return result(
        len(failures) <= allowed,
        method="allclose",
        atol=rule.atol,
        rtol=rule.rtol,
        max_error_ratio=rule.max_error_ratio,
        source=rule.source,
        elements=int(value.size),
        different_elements=int(np.count_nonzero(value != expected)),
        out_of_tolerance=int(len(failures)),
        allowed_out_of_tolerance=allowed,
        max_abs=float(delta.max()),
        first_out_of_tolerance=first,
    )


def passed(stages, *, diagnostic=()):
    """True when every check of every formal stage passes.

    ``stages`` maps a stage name to its checks. A check passes with ``pass_``
    or with ``pass``. The stages named in ``diagnostic`` are reported with
    the others but never decide the outcome.
    """
    return all(
        result["pass_"] if "pass_" in result else result["pass"]
        for stage, checks in stages.items()
        if stage not in diagnostic
        for result in checks.values()
    )


def routed_rows(ids, local_rows, rows_by_source, remote_rows):
    """Pack the rows of the six routed experts for one combine.

    ``ids`` are the expert IDs of the routing, [token, 6]. ``local_rows`` holds
    the output rows of the local routed slots and ``rows_by_source`` maps
    (slot, token) to a row of this rank in them. ``remote_rows`` are the
    unweighted rows of the experts of the other ranks,
    [token, expert - 3, hidden]. Returns the packed rows and, for every
    (token, route position), the index of the row of its expert. Every
    position of the routing names an expert, so every index is assigned.
    """
    remote_rows = np.asarray(remote_rows)
    per_rank, hidden = remote_rows.shape[-2:]
    offset = sum(len(chunk) for chunk in local_rows)
    values = np.concatenate([*local_rows, remote_rows.reshape(-1, hidden)])
    row_index = np.empty(ids.shape, "i4")
    for token, route in enumerate(ids):
        for position, slot in enumerate(route):
            if slot < 3:
                row_index[token, position] = rows_by_source[slot, token]
            else:
                row_index[token, position] = offset + token * per_rank + slot - 3
    return values, row_index


def moe_dispatcher(npu, torch, torch_npu, config, quant, infer, sample):
    """Use the production single-card operators at the MC2 boundary."""
    loaded = load_experts(expert_inputs(sample), config, quant, infer)
    engine = types.SimpleNamespace(torch=torch, npu=torch_npu, tensor=npu)

    def dispatch(x, topk_ids, topk_weights, capture):
        fields, outputs = dispatch_experts(engine, sample, topk_ids.to(torch.int32), x, loaded)
        for name, value in fields.items():
            capture(name, npu(value))

        all_rows = []
        rows_by_source = {}
        for slot in range(4):
            rows = fields[f"slot{slot}_rows"]
            hq, hs, value = outputs.get(
                slot, (np.empty((0, 2304), "u1"), np.empty((0, 72), "u1"), np.empty((0, 5120), "f4"))
            )
            for key, array in (("hidden_codes", hq), ("hidden_scales", hs), ("output", value)):
                capture(f"slot{slot}_{key}", npu(array))
            if slot < 3:
                offset = sum(len(chunk) for chunk in all_rows)
                rows_by_source.update({(slot, token): offset + i for i, (rank, token) in enumerate(rows) if rank == 0})
                all_rows.append(value)
            else:
                ordered_shared = np.empty_like(value)
                ordered_shared[rows[:, 1]] = value

        ids = topk_ids.cpu().numpy()
        # The rows of the experts of the other ranks come from the CPU model of the
        # reference. They take part in the same combine as the local rows.
        remote_rows = remote_experts.expert_outputs(
            x.float().cpu().numpy(), ids, expert_inputs(sample)["options"]["seed"]
        )
        # Not an output of the NPU: the unweighted rows of the experts of the
        # other ranks that entered its combine. The same-input diagnostics of
        # the replay read them instead of computing them again.
        capture("remote_rows", npu(remote_rows))
        values, row_index = routed_rows(ids, all_rows, rows_by_source, remote_rows)

        # vLLM-Ascend 59ce1e18, TokenDispatcherWithAllGather.token_combine: pack
        # by expert row, then map each flattened (token, top-k) to its packed row.
        flat_rows = row_index.ravel()
        order = np.argsort(flat_rows, kind="stable")
        restore = np.empty_like(flat_rows)
        restore[order] = np.arange(len(order), dtype=restore.dtype)
        routed = torch_npu.npu_moe_token_unpermute(
            permuted_tokens=npu(values[flat_rows[order]], torch.bfloat16),
            sorted_indices=npu(restore),
            probs=topk_weights.float(),
        )
        capture("routed_output", routed)
        return routed + npu(ordered_shared, torch.bfloat16)

    return dispatch


def decode_cache_lengths(inputs):
    """Resolve per-request lengths for this short-history, ratio-one fixture."""
    window = inputs["window_visible"]
    selected = inputs["selected_positions"]
    lengths = (window >= 0).sum(axis=1, dtype=np.int32)
    if np.any(lengths >= window.shape[1]):
        raise ValueError("a full window requires the original request sequence lengths")
    if not np.array_equal((selected >= 0).sum(axis=1), inputs["selected_counts"]):
        raise ValueError("compressed index padding disagrees with the fixture counts")
    if np.any(selected >= lengths[:, None]):
        raise ValueError("compressed index lies outside the ratio-one history")
    if np.any(lengths == 0) or np.any(lengths > len(inputs["compressed_pages"]) * BLOCK):
        raise ValueError("invalid short-history length for the compressed page table")
    return lengths


def observe_forward(layer, op_kernel, kv_type, inputs, npu, torch, dispatch, *, reindex):
    n = inputs["hidden_states"].shape[0]
    cache = kv_type(layer_idx=layer.attn.layer_idx, source_layer=20)
    cache.win_kv = npu(inputs["window"].reshape(-1, BLOCK, 1, 544)).view(torch.float8_e4m3fn)
    cache.cmp_cache = npu(inputs["compressed_pool"].reshape(-1, BLOCK, 1, 320))
    win_idx = inputs["window_visible"]
    if reindex is None:
        cache.shared_idx = npu(inputs["selected_positions"], torch.int32)
        seq_len = decode_cache_lengths(inputs)
        counts = inputs["selected_counts"]
    else:
        seq_len = inputs["index_visible"]
        counts = reindex.cmp_lengths(inputs)

    win_length = npu((win_idx >= 0).sum(axis=1, dtype=np.int32)[:, None], torch.int32)
    cmp_length = npu(counts.reshape(n, 1), torch.int32)
    cu = npu(np.arange(n + 1), torch.int32)
    cos = npu(np.repeat(inputs["rope_cos"], 2, axis=1).reshape(n, 1, 1, -1), torch.bfloat16)
    sin = npu(np.repeat(inputs["rope_sin"], 2, axis=1).reshape(n, 1, 1, -1), torch.bfloat16)

    tables = torch.ops.cann_ops_transformer.ds41
    kernel_metadata = tables.mixed_quant_sparse_flash_mla_metadata(
        ori_topk_length=win_length,
        cmp_topk_length=cmp_length,
        cu_seqlens_q=cu,
        num_heads_q=64,
        num_heads_kv=1,
        head_dim=512,
        quant_mode=1,
        layout_q="TND",
        layout_kv="PA_BBND",
        has_ori_kv=True,
        has_cmp_kv=True,
    ).to(cache.win_kv.device)

    win_pages = cache.win_kv.shape[0]
    cmp_pages = inputs["compressed_pages"]
    meta = {
        "is_prefill": False,
        "block_table": {
            "win_kv": npu(np.broadcast_to(np.arange(win_pages), (n, win_pages)).copy(), torch.int32),
            "c1a_cmp_kv": npu(np.broadcast_to(cmp_pages, (n, len(cmp_pages))).copy(), torch.int32),
        },
        "cache_slot_mapping": {"win_kv": npu(inputs["window_slots"].astype(np.int32))},
        "cos_sin": {"comp": (cos, sin), "comp_neg_sin": -sin},
        "win_sparse_indices": npu(win_idx[:, None, :]),
        "win_topk_length": win_length,
        "actual_seq_k": npu(seq_len, torch.int32),
        "cu_seq_lens_q": cu,
        "compressed_seq_lens": {"1": npu(seq_len, torch.int32)},
        "cmp_topk_length_by_ratio": {"1": cmp_length},
        "kernel_metadata": {"c1a_metadata": kernel_metadata},
    }

    if reindex is not None:
        reindex.bind(cache, meta, inputs, npu, torch)

    actual = {}

    def capture(key, value):
        actual[key] = value.detach().clone()
        print(f"observed {key}: {tuple(value.shape)} {value.dtype}", flush=True)

    def tap(module, key):
        return module.register_forward_hook(lambda _module, _args, value: capture(key, value))

    def wrap(stack, obj, attribute, observer):
        original = getattr(obj, attribute)

        def observed(*args, **kwargs):
            value = original(*args, **kwargs)
            observer(value, kwargs)
            return value

        stack.enter_context(patch.object(obj, attribute, observed))

    def hc_pre(value, _):
        _, post, comb, pre = value
        key = "attn_coefficients" if "attn_coefficients" not in actual else "ffn_coefficients"
        capture(key, torch.cat((pre.reshape(n, 4), post.reshape(n, 4), comb.reshape(n, 16)), dim=1))
        if key == "ffn_coefficients":
            capture("ffn_pre", pre.reshape(n, 4))

    def hc_post(value, _):
        key = "attn_residual" if "attn_residual" not in actual else "layer_output"
        capture(key, value)

    def gate(value, _):
        capture("selected", value[0].to(torch.int32))
        capture("weights", value[1])

    def observe_dispatch(x, topk_ids, topk_weights, *_args, **_kwargs):
        if not torch.equal(topk_ids, actual["selected"]) or not torch.equal(topk_weights, actual["weights"]):
            raise RuntimeError("MC2 entry arguments differ from the observed router output")
        capture("dispatch_input", x)
        combined = dispatch(x, topk_ids, topk_weights, capture)
        capture("ffn_output", combined)
        return combined

    with ExitStack() as stack:
        for module, key in (
            (layer.attn_norm, "attn_norm"),
            (layer.attn.wq_a, "qa"),
            (layer.attn.q_norm, "qr"),
            (layer.attn, "attention"),
            (layer.ffn_norm, "ffn_norm"),
        ):
            stack.callback(tap(module, key).remove)
        if reindex is not None:
            reindex.observe(stack, wrap, capture, layer, op_kernel, torch)
        wrap(stack, op_kernel, "hc_pre", hc_pre)
        wrap(stack, op_kernel, "hc_post", hc_post)
        wrap(stack, op_kernel, "gate_topk", gate)
        stack.enter_context(patch.object(layer.ffn, "moe_infer_dispatch_combine", observe_dispatch))
        layer(
            npu(inputs["hidden_states"], torch.bfloat16),
            npu(inputs["pre_mix"]),
            attn_metadata=meta,
            is_prefill=False,
            kv_cache=cache,
        )
        if "layer_output" not in actual or "ffn_output" not in actual:
            raise RuntimeError("Decode did not observe dispatch, combine and final hc_post")

    capture("window", cache.win_kv.view(torch.uint8).reshape(-1, 544))
    torch.npu.synchronize()
    observed = {
        key: (value.float() if value.is_floating_point() else value).cpu().numpy() for key, value in actual.items()
    }
    # Record the normalisation epsilon the production layer ran with.
    observed["rms_norm_eps"] = float(layer.attn_norm.variance_epsilon)
    return observed
