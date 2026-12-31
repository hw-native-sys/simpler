# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Prepare the three Draft layers for one verified Target prefix."""

from contextlib import contextmanager
from pathlib import Path

import numpy as np
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, ChipCallable
from simpler.wse import SramBinding

from simpler_setup.kernel_compiler import KernelCompiler

from ...layers.dspark_swa import program as swa
from ...layers.dspark_swa.program import INOUT, INPUT, OUTPUT, QUERIES, ROWS, layout, valid_length
from ...layers.l0_swa.program import checked_children
from ...layers.lm_head import program as head
from ...operators.dspark_projection import program as projection
from ...operators.embedding import program as embedding
from ...operators.embedding.program import VOCAB
from ...operators.ffn import program as ffn
from ...operators.lm_head import program as lm

NOISE = 128799


# ── Program Build ─────────────────────


def build(build_dir):
    """Compile each distinct child once and check signatures before allocating a request."""
    root = Path(build_dir)
    return checked_children(
        [
            projection.child(root / "projection"),
            embedding.child(root / "embedding"),
            *swa.attention_children(build_dir=root / "attention"),
            *swa.moe_children(build_dir=root / "moe"),
            *head.head_children(root / "head", target=False),
        ]
    )


def _compile(root, kernels, signature):
    binary = KernelCompiler("wsesim").compile_orchestration(
        "host_build_graph", str(Path(__file__).parent / "kernels/orchestration/orchestration.cpp"), build_dir=str(root)
    )
    return ChipCallable.build(
        platform="wsesim",
        signature=[*signature, *([D.SCALAR] * 30)],
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=binary,
        children=kernels,
    )


# ── Resource Planning ─────────────────


def _model_size(r):
    per_layer = swa.model_size(r)
    if r < 80:
        up = 522240 if r < 24 else 675840 if r < 60 else 64
        per_layer += (247296 + up + 127) // 128 * 128
    return 3 * per_layer + 20480 * lm.WIDTHS[r] + (1966336 if r < 80 else 0)


def _bind_model(c, plans, experts, weights):
    w, gamma = weights["projection"]
    table = weights["embedding"]
    final, head_w = weights["head"]
    if (
        w.shape != (15360, 5120)
        or gamma.shape != (5120,)
        or final.shape != (5120,)
        or table.shape != (VOCAB, 5120)
        or table.dtype not in (np.float32, np.uint16)
    ):
        raise ValueError("invalid Draft projection, embedding or head shape")
    vocab = iter(lm.weight_payloads(head_w))

    def record(i, r):
        parts = []
        for plan, (moe, _, _) in zip(plans, experts, strict=True):
            parts.append(plan["model"][30 * (r % 4) + r // 4])
            if r < 80:
                parts.extend((moe[r], bytes(-len(moe[r]) % 128)))
        if r < 80:
            parts.extend((projection.weight_payload(w, r), projection.gamma_payload(gamma, r)))
        parts.append(embedding.table_payload(table, r))
        if r < 80:
            parts.append(head.gamma_payload(final, r))
        parts.append(next(vocab))
        return b"".join(parts)

    (model,) = c.add(c.ranks, INPUT, _model_size, data=record)
    return model


def _bind_experts(c, *, diagnostics=False):
    dense = c.ranks[:80]
    c.add(dense, INOUT, 131072, count=3, data=0)
    c.add(dense, INOUT, 65536, count=3, data=0)
    route = c.add(dense, OUTPUT, 232, count=3)
    c.add(dense, OUTPUT, lambda r: 42240 if r < 60 else 64, count=3)
    hidden_down = c.add(dense, OUTPUT, 40064, count=3)
    xmix = c.add(dense, OUTPUT, 4224, count=3)
    tails = []
    for slots, storage, out in zip(route, hidden_down, xmix, strict=True):
        tail = dict(
            selected=tuple(ep.slice(0, 192) for ep in slots),
            x=tuple(ep.slice(0, 4096) for ep in out),
            pre_mix=tuple(ep.slice(4096, 128) for ep in out),
        )
        if diagnostics:
            tail.update(
                dispatch=tuple(ep.slice(192, 40) for ep in slots),
                down=tuple(ep.slice(38016, 2048) for ep in storage),
            )
        tails.append(tail)
    return tails


# ── Request Preparation ───────────────


def prepare(anchor, f, n):
    n = valid_length(n)
    if isinstance(anchor, bool) or not isinstance(anchor, (int, np.integer)) or not 0 <= anchor < VOCAB:
        raise ValueError("invalid next Anchor")
    if f.shape != (ROWS, 15360) or f.dtype != np.float32 or not np.isfinite(f[:n]).all():
        raise ValueError("invalid Target features")
    ids = np.full(ROWS, -1, np.int32)
    ids[0] = anchor
    ids[1:QUERIES] = NOISE
    features = np.zeros_like(f)
    features[:n] = f[:n]
    return ids, features, n, layout(n)


def _bind(batch, block, weights, *, diagnostics=False):
    ids, features, n, rows = block
    params = weights["layers"]
    if tuple(p["attention"]["layer"] for p in params) != (0, 1, 2):
        raise ValueError("expected Draft layers 0, 1 and 2 in order")
    experts = [ffn.draft_inputs(p["moe"]) for p in params]
    plans = [swa.plan_fields(p["attention"], rows, n) for p in params]
    c = swa.Columns(batch)
    r, d = c.ranks, c.ranks[:80]
    (scores,) = c.add(c.owners, OUTPUT, lambda o: 16 * lm.WIDTHS[4 * (o % 30) + o // 30])
    logits = tuple(scores[30 * (j % 4) + j // 4] for j in range(120))
    c.add(d, INOUT, 16384, data=0)
    c.add(r, INOUT, 24576, data=0)
    c.add(r, INOUT, 196608, data=0)
    attention = swa.bind_attention(c, plans)
    tails = _bind_experts(c, diagnostics=diagnostics)
    (context,) = c.add(d, OUTPUT, 1024)
    c.add(r, OUTPUT, 4096)
    c.add(r, OUTPUT, 128)
    (h,) = c.add(d, OUTPUT, 1024)
    (z,) = c.add(d, OUTPUT, 1024)
    swa.bind_delivery(c, 3)
    c.add(d, INPUT, 245760, data=lm.encode_bf16(features))
    c.add(d, INPUT, 5280, count=3, data=lambda i, j: experts[i][1])

    def returns(i, j):
        remote = params[i]["moe"]["remote"]
        return lm.encode_bf16(remote[:, :, 64 * j : 64 * j + 64]) + experts[i][2].tobytes()

    remote = c.add(d, INPUT, 3168, count=3, data=returns)
    swa.bind_request(c, plans)
    model = _bind_model(c, plans, experts, weights)
    for value in (*lm.physical_core_words(r), n, *ids[:QUERIES], 0):
        c.args.add_scalar(int(value))
    for i, tail in enumerate(tails):
        moe = params[i]["moe"]
        tail.update(local=moe["local_expert"], _ids=experts[i][2], remote=tuple(ep.slice(0, 3072) for ep in remote[i]))
        c.args.add_scalar(tail["local"])
        c.args.add_scalar(len(moe["external"][0]))
        for name in ("gate_w", "up_w", "down_w"):
            tail[name] = []
        for j, ep in enumerate(model[:80]):
            size = len(experts[i][0][j])
            stride = swa.model_size(j) + (size + 127) // 128 * 128
            start = i * stride + swa.model_size(j)
            tail["gate_w"].append(ep.slice(start, 16384))
            tail["up_w"].append(ep.slice(start + 16896, size - 247296))
            tail["down_w"].append(ep.slice(start + size - 230400, 230400))
    if c.args.tensor_count() != 4048 or c.args.scalar_count() != 30:
        raise ValueError("invalid Draft signature")
    output = dict(
        logits=logits,
        h=h,
        z=z,
        w=tuple(ep.slice(ep.nbytes - 10240 * lm.WIDTHS[j], 10240 * lm.WIDTHS[j]) for j, ep in enumerate(model)),
    )
    return c, context, list(zip(attention, tails, strict=True)), output


@contextmanager
def deploy(worker, *, build_dir):
    """Register once, keeping the handle until all request batches have retired."""
    root = Path(build_dir)
    swa.require_worker(worker)
    kernels = build(root)
    registration = signature = None
    closed = False
    active = False

    @contextmanager
    def request(block, weights, *, diagnostics=False):
        nonlocal registration, signature, active
        if closed or active:
            raise RuntimeError("Draft deployment unavailable")
        swa.require_worker(worker)
        with SramBinding(worker) as batch:
            c, context, layers, output = _bind(batch, block, weights, diagnostics=diagnostics)
            if registration is None:
                chip = _compile(root, kernels, c.signature)
                registration = swa.DraftRegistration(worker, chip)
                signature = c.layout
            elif signature != c.layout:
                raise ValueError("Draft layout differs from the registered deployment")
        active = True
        try:
            yield batch, registration.handle, c.args, context, layers, output, c.used
        except BaseException:
            swa.close_batch(batch, registration.handle, failed=True)
            raise
        else:
            swa.close_batch(batch, registration.handle)
        finally:
            active = False

    failed = True
    try:
        yield request
        failed = False
    finally:
        closed = True
        if registration is not None and not active:
            registration.retire()
            if registration.error is not None and not failed:
                raise registration.error


# ── Execution ─────────────────────────


def run(request, block, weights, *, config=None, diagnostics=False):
    """Publish only after the final wait and all three preloaded EP sets have been checked."""
    with request(block, weights, diagnostics=diagnostics) as prepared:
        batch, handle, args, c, layers, output, used = prepared
        worker = batch.worker
        run = batch.launch(handle, args, config or CallConfig())
        batch.wait(run, timeout=1200)
        results = []
        for attn, tail in layers:
            result = swa.collect_moe(worker, tail, boundary=diagnostics, observe=diagnostics, summary_only=diagnostics)
            if diagnostics:
                result.update(swa.collect_attention(worker, attn, diagnostics=True))
                result["history_counters"] = np.array(
                    [
                        np.frombuffer(lm.read_bytes(worker, ep.address, 8), "<u4")
                        for ep in attn["history_workspace"][80:]
                    ]
                )
            results.append(result)
        logits, h, z = head.read_draft(worker, output, debug=diagnostics)
        features = np.concatenate(
            [lm.decode_bf16(lm.read_bytes(worker, ep.address, ep.nbytes)).reshape(8, 64) for ep in c], axis=1
        )
        return dict(c=features, layers=results, h=h, z=z, logits=logits, application_bytes=used)
