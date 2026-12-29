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
from simpler.task_interface import CallConfig, ChipCallable, DataType, TaskArgs, TensorArgType

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.fixed_global_regions import quarantined
from ...common.host_binding import (
    decode_bf16,
    physical_core_words,
    preparation,
    read_bytes,
    retire_registrations,
    rollback_batch,
    validate_root_budget,
)
from ...common.topology import DEFAULT_CORE_IDS, cores_for, device_id
from ...layers.dspark_swa import attention, moe
from ...layers.dspark_swa.program import QUERIES, ROWS, layout, valid_length
from ...layers.l0_swa.program import checked_children
from ...layers.lm_head import program as head
from ...operators.dspark_projection import program as projection
from ...operators.embedding import program as embedding
from ...operators.embedding.program import VOCAB

NOISE = 128799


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


def build(build_dir):
    """Compile each distinct child once and check signatures before allocating a request."""
    root = Path(build_dir)
    return checked_children(
        [
            projection.child(root / "projection"),
            embedding.child(root / "embedding"),
            *attention.children(build_dir=root / "attention"),
            *moe.children(build_dir=root / "moe"),
            *head.head_children(root / "head", target=False),
        ]
    )


def _regions(batch, windows, prior, logits):
    """Coalesce adjacent live allocations of the same access class for one synchronous request."""
    owners = {window.identity: core for core, window in windows.items()}
    scores = {ep.tensor().buffer.identity for ep in logits}
    writable = set()
    readers = set()
    for operand, role in batch._roles.items():
        if role is not None:
            (readers if role == "input" else writable).add(operand.tensor.buffer.identity)
    if scores - writable or scores & readers:
        raise ValueError("Draft scores must be full-write outputs")
    inputs = readers - writable
    spans = []
    for key, (buffer, origin, start, reserved) in batch.worker._fixed_allocations.items():
        if key in prior or (key not in readers and key not in writable):
            continue
        core = owners[origin]
        if start < 0 or buffer.nbytes > reserved or start + reserved > windows[core].nbytes:
            raise MemoryError("Draft exceeds application SRAM")
        # Legacy IO frames contain initialized fields and writable results in one allocation.
        direction = D.OUT if key in scores else D.IN if key in inputs else D.INOUT
        spans.append((core, start, start + reserved, start + buffer.nbytes, direction))
    merged = []
    used = dict.fromkeys(windows, 0)
    for core, start, limit, end, direction in sorted(spans):
        if start < used[core]:
            raise ValueError("overlapping Draft allocations")
        if merged and start == used[core] and merged[-1][0] == core and merged[-1][3] == direction:
            start = merged.pop()[1]
        merged.append((core, start, end, direction))
        used[core] = limit
    order = (D.OUT, D.INOUT, D.IN)
    regions = tuple(sorted(merged, key=lambda item: order.index(item[3])))
    return regions, used


def _layout(regions, windows, context, tokens, layers, output):
    """Only offsets, shapes, placement and static child arguments specialize the entry."""
    by_core = {core: [] for core in windows}
    for slot, (core, start, end, _) in enumerate(regions):
        by_core[core].append((slot, start, end))

    def locate(core, offset, size=1):
        for slot, start, end in by_core[core]:
            if start <= offset and offset + size <= end:
                return slot, offset - start
        raise ValueError("Draft operand outside its allocated region")

    def shards(endpoints):
        if len(endpoints) not in (80, 120) or tuple(ep.core for ep in endpoints) != cores_for(len(endpoints), None):
            raise ValueError("invalid Draft placement")
        return tuple(
            (*locate(ep.core, ep.address.base - windows[ep.core].base, ep.nbytes), ep.nbytes) for ep in endpoints
        )

    views = {}
    for key, group in (("projection", context), ("embedding", tokens), ("head", output)):
        for name, endpoints in group.items():
            views[f"{key}_{name}"] = shards(endpoints)
    for field in moe.FIELDS:
        views[field] = tuple(shards(tail[field]) for _, tail in layers)
    static = tuple(attention.layout_signature(attn) for attn, _ in layers)
    return views, static, locate


def _compile(root, children, regions, views, layers, locate):
    def array(values):
        return "{" + ",".join(map(str, values)) + "}"

    def view(shards):
        slots, offsets, lengths = zip(*shards, strict=True)
        return f"shards<{len(shards)}>(root,{array(slots)},{array(offsets)},{array(lengths)})"

    declarations = []
    for name, group in views.items():
        if name in moe.FIELDS:
            parts = ",".join(view(layer) for layer in group)
            declarations.append(f"const std::array {name} = {{{parts}}};")
        else:
            declarations.append(f"const auto {name} = {view(group)};")
    for i, (attn, _) in enumerate(layers):
        attention.generate(attn, root, i, regions=locate)
    (root / "views.inc").write_text("\n".join(declarations) + "\n")
    (root / "regions.inc").write_text(
        "\n".join(
            f"{{{core},{start},{end - start},TensorArgType::{_TAGS[direction].name}}},"
            for core, start, end, direction in regions
        )
        + "\n"
    )
    source = Path(__file__).parent / "kernels/orchestration/orchestration.cpp"
    binary = KernelCompiler("wsesim").compile_orchestration(
        "host_build_graph", str(source), build_dir=str(root), extra_include_dirs=[str(root)]
    )
    return ChipCallable.build(
        platform="wsesim",
        signature=[item[3] for item in regions] + [D.SCALAR] * 30,
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=binary,
        children=children,
    )


_TAGS = {D.OUT: TensorArgType.OUTPUT_EXISTING, D.INOUT: TensorArgType.INOUT, D.IN: TensorArgType.INPUT}


@contextmanager
def deploy(worker, *, build_dir):
    """Register once on the first binding. Rebuild the task graph on every request."""
    device_id(worker)
    root = Path(build_dir)
    kernels = build(root)
    memory = worker.device_memory()
    windows = {core: memory.get_base_addr(coreid=core) for core in DEFAULT_CORE_IDS}
    handle = signature = None
    closed = False

    @contextmanager
    def request(block, weights):
        nonlocal handle, signature
        if closed or quarantined(worker):
            raise RuntimeError("Draft deployment unavailable")
        ids, features, n, rows = block
        params = weights["layers"]
        if tuple(p["attention"]["layer"] for p in params) != (0, 1, 2):
            raise ValueError("expected Draft layers 0, 1 and 2 in order")
        with preparation(worker) as batch:
            prior = set(worker._fixed_allocations)
            # Keep the slot indices adjacent to the immutable weights for Root region coalescing.
            tables = attention.prepare_tables(batch, DEFAULT_CORE_IDS, layers=len(params))
            experts = [moe.prepare_inputs(batch, p["moe"]) for p in params]
            context = projection.prepare(batch, features, n, *weights["projection"])
            tokens = embedding.prepare(batch, weights["embedding"])
            x, mix = tokens["x"][:80], tokens["mix"][:80]
            layers = []
            for p, table, expert in zip(params, tables, experts, strict=True):
                attn = attention.prepare(batch, x, mix, context["c"], n, p["attention"], rows=rows, tables=table)
                tail = moe.prepare(batch, attn["post_z"], attn["xffn"], attn["ffn_coeff"], expert)
                layers.append((attn, tail))
                x, mix = tail["x"], tail["pre_mix"]
            output = head.prepare_draft(batch, *weights["head"])
            regions, used = _regions(batch, windows, prior, output["logits"])
            args = TaskArgs()
            for core, start, end, direction in regions:
                args.add_tensor((windows[core] + start).tensor((end - start,), DataType.UINT8), _TAGS[direction])
            for value in (*physical_core_words(cores_for(120, None)), n, *ids[:QUERIES], 0):
                args.add_scalar(int(value))
            for _, tail in layers:
                args.add_scalar(int(tail["local"]))
                args.add_scalar(int(tail["requests"]))
            validate_root_budget(args, physical_windows=windows, check_direction_order=True)
            views, static, locate = _layout(regions, windows, context, tokens, layers, output)
            current = (regions, views, static)
            if handle is None:
                chip = _compile(root, kernels, regions, views, layers, locate)
                handle = worker.register(chip)
                signature = current
            elif signature != current:
                raise ValueError("Draft layout differs from the registered deployment")
        try:
            yield batch, handle, args, context["c"], layers, output, used
        except BaseException:
            rollback_batch(batch)
            raise
        batch.close()

    try:
        yield request
    finally:
        closed = True
        if handle is not None and not quarantined(worker):
            retire_registrations(worker, (handle,))


def run(request, block, weights, *, config=None, diagnostics=False):
    """Publish only after the final wait and all three preloaded EP sets have been checked."""
    with request(block, weights) as prepared:
        batch, handle, args, c, layers, output, used = prepared
        worker = batch.worker
        run = batch.launch(handle, args, config or CallConfig())
        batch.wait(run, timeout=1200)
        results = []
        for attn, tail in layers:
            result = moe.collect(worker, tail, boundary=diagnostics)
            if diagnostics:
                result.update(attention.collect(worker, attn))
            results.append(result)
        logits, h, z = head.read_draft(worker, output, debug=diagnostics)
        features = np.concatenate(
            [decode_bf16(read_bytes(worker, ep.address, ep.nbytes)).reshape(8, 64) for ep in c], axis=1
        )
        return dict(c=features, layers=results, h=h, z=z, logits=logits, application_bytes=used)
