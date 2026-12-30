# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Check Scan operands, ordered selections and the CPU and Recipes references."""

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden import index_search as retrieval
from tests.st.wse.host_build_graph.dsv41.cases.common.golden import tolerances
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.attention import attend, c1_reuse_attention, make_sample
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.cann_hc import RMS_NORM_EPS
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_projection import fp4_pack
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_search import (
    attention_positions,
    dequant,
    measure_topk,
    ordered_ids,
    position_scores,
    scan_weights,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16, rms_norm
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.recipes import (
    PackageReplay,
    c2_main,
    measure_candidate_blocks,
    replay_layer_index,  # noqa: F401 - public C1 replay API
)
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import LI_GROUPS
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_validation import (
    native_span,
    read,
    tensor_endpoint,
)
from tests.st.wse.host_build_graph.dsv41.cases.operators.retrieval.inputs import C2_CASES, make_inputs

# ── Results ───────────────────────────


def verify_scan_sources(worker, scan):
    """Resolve K/S pairs through the submitted roots and per-server reader records."""
    args = scan.task_args
    (device,) = scan.device_ids
    memory = worker.device_memory()
    rows = int(args.scalar(2))
    assert rows == 128 * len(scan.inputs["history"][0])
    servers = []
    readers = [[] for _ in range(8)]
    for rank in range(8):
        core = (int(args.scalar(3)) >> (8 * rank)) & 255
        window = memory.get_base_addr(coreid=core)
        split = []
        for i, (name, width) in enumerate((("split_k", 64), ("split_s", 4))):
            tensor = args.tensor(8 * i + rank)
            ep = scan.outputs[name]["endpoints"][rank]
            assert (ep.core, ep.device_id, ep.nbytes) == (core, device, rows * width)
            assert native_span(tensor) == (ep.address.base, ep.nbytes)
            split.append(ep.address.base - window.base)
        server = tensor_endpoint(args.tensor(16 + rank), memory, child=0, core=core, device_id=device)
        server = server.slice(server.nbytes - 24576, 24576)
        assert server.nbytes == 24576
        servers.append((core, split, server))
    for (t, stripe), arena in sorted(scan.arenas.items()):
        word = int(args.scalar(4 + 25 * t + stripe))
        rank = word >> 16
        core = word & 255
        slot = (word >> 8) & 15
        assert scan.slots[t][slot] == (0, core) and arena.core == core
        plan = read(worker, arena.slice(0, 128), "<u4", (32,))
        assert tuple(plan[:2]) == (t, stripe)
        assert int(plan[3]) == (scan.inputs["start"] + t + 1) // scan.inputs["ratio"]
        active = bool(int(plan[2]) & 1)
        assert active == ((t, stripe) in scan.cache_sources)
        if not active:
            continue
        server, _, _ = servers[rank]
        assert bool(int(plan[2]) & 128) == (server == core)
        assert int(plan[11]) == rows
        for source, name in zip(scan.cache_sources[t, stripe], ("split_k", "split_s"), strict=True):
            ep = scan.outputs[name]["endpoints"][rank]
            assert (source.base, source.identity) == (ep.address.base, ep.address.identity)
        if core != server:
            offset = arena.address.base - memory.get_base_addr(coreid=core).base
            readers[rank].append((core, offset + 128 + int(plan[17]), offset + 128 + int(plan[18])))
    for (server, split, arena), entries in zip(servers, readers, strict=True):
        if not entries:
            continue
        raw = read(worker, arena, "u1", (-1,)).tobytes()
        assert struct.unpack_from("<3I", raw) == (len(entries), *split)
        for i, (core, codes, scales) in enumerate(entries):
            row = struct.unpack_from("<10I", raw, 64 + 40 * i)
            assert row[:5] == (0, device, server, device, core)
            assert row[7:9] == (codes, scales)
    return 2 * len(scan.cache_sources)


def _c2_comm(control):
    """Compute the communication offset from the independent C2 workspace dimensions."""
    _, stripe, roles, _, _, _, rows, take, count = control[:9]
    merge, root = control[28:30]
    cursor = 128
    if stripe == merge and merge != root:
        cursor += 4 * (count + 1)
    cursor += 2 * rows
    if rows:
        if stripe != merge:
            cursor = (cursor + 3) // 4 * 4 + 6 * take
        cursor = (cursor + 63) // 64 * 64 + 8704
    if roles & 2:
        cursor = (cursor + 3) // 4 * 4 + 6 * control[27]
    if control[25]:
        scratch = {128: 31232, 1024: 40448, 8192: 112128, 16384: 194048}
        cursor = (cursor + 127) // 128 * 128 + scratch[control[25]] + 384
    return (cursor + 127) // 128 * 128


def _workspace_roots(binding, placement):
    cores = tuple(36 * (owner // 30) + owner % 30 for owner in range(120))
    roots = binding.roots["layer_workspace"]
    assert len(roots) == len(cores)
    if placement.slots[0][0] == (0, 143):
        # E2160 holds Core 143 separately. Core 0 still owns the cache server.
        (extra,) = binding.roots["extra_workspace"]
        cores = (*cores, 143)
        roots = (*roots, extra)
    else:
        assert "extra_workspace" not in binding.roots
    assert tuple(binding.layout["layer_workspace"]) == cores
    return zip(cores, roots, strict=True)


def _layer_frames(worker, binding, placement, owner_by_core):
    (device,) = binding.device_ids
    memory = worker.device_memory()
    cache = binding.stages["cache"]
    scan = binding.stages["scan"]
    start = placement.start
    frames, comms, servers, bases = {}, {}, {}, {}
    for core, tensor in _workspace_roots(binding, placement):
        ws = tensor_endpoint(tensor, memory, child=0, core=core, device_id=device)
        bases[core] = memory.get_base_addr(coreid=core).base
        ((_, off, size),) = [row for row in binding.layout["layer_workspace"][core] if row[0] == "scan"]
        frame = ws.slice(off, size)
        raw = read(worker, frame, "u1", (size,)).tobytes()
        if core not in owner_by_core:
            assert core == 0 and size == 24576
            servers[core] = (frame.address.base - bases[core], raw)
            continue
        t, s, roles, visible = struct.unpack_from("<4I", raw)
        assert 0 <= t < 8 and 0 <= s < 15 and (t, s) not in frames
        assert visible == (start + t + 1) // 2
        assert placement.sites[t][s] == (0, core)
        n = (visible + 7) // 8
        a, b = n * s // 15, n * (s + 1) // 15
        rows = min(visible, 8 * b) - 8 * a
        root = scan["selected_positions"][t]
        receivers = scan["headers"][10 * t : 10 * t + 10]
        assert bool(roles & 1) == bool(rows)
        assert placement.slots[t][0] == (0, root.core)
        assert bool(roles & 2) == (placement.merges[t] == (0, core))
        assert bool(roles & 4) == (root.core == core)
        assert bool(roles & 2048) == (core in {h.core for h in receivers})
        gather = any(
            length and site != placement.merges[t]
            for site, length in zip(placement.sites[t], placement.rows[t], strict=True)
        )
        assert bool(roles & 32) == gather and bool(roles & 128) == (core < 8)
        assert bool(roles & 64) == (placement.merges[t] != placement.slots[t][0])
        control = struct.unpack_from("<32I", raw)
        if rows:
            assert control[4:9] == (a, b, rows, min(512, rows), min(512, visible))
            assert control[9:13] == (a // 16, (b + 15) // 16 - a // 16, len(cache["split_table"]) * 128, 0)
            assert binding.stages["index"]["scan_q"][t, s].core == core
            assert binding.stages["index"]["scan_w"][t, s].core == core
        length = size - (24576 if core < 8 else 0)
        comm = length - 16384 if rows or roles & 2048 else 64
        prefix = 0
        if placement.slots[0][0] == (0, 143) or start == 1023:
            comm = _c2_comm(control)
            prefix = 128 if not rows or core >= 8 or not roles & 4 or not roles & 2048 else 0
        base = frame.address.base - bases[core]
        frames[t, s] = (core, base + prefix, control)
        comms[core] = (base + comm, raw[comm : comm + 2176])
        if core < 8:
            servers[core] = (base + length, raw[length:])
    assert len(frames) == 120 and len(servers) == 8
    return frames, comms, servers, bases


def verify_scan(worker, binding, placement):
    """Check actual stripe plans, cache pairs, reader slots and ordered C2 sends."""
    (device,) = binding.device_ids
    cache = binding.stages["cache"]
    scan = binding.stages["scan"]
    start = placement.start
    assert len(cache["split_table"]) == (start + 263) // 256
    owner_by_core = {
        core: owner
        for group, slots in zip(LI_GROUPS, placement.slots, strict=True)
        for owner, (_, core) in zip(group, slots, strict=True)
    }
    frames, comms, servers, bases = _layer_frames(worker, binding, placement, owner_by_core)
    # A cache replica outside the Scan group is excluded when another replica participates.
    available = sorted(servers.keys() & owner_by_core.keys()) or sorted(servers)
    server_by_core = {}
    for core, owner in owner_by_core.items():
        preferred = owner % 8
        server_by_core[core] = preferred if preferred in available else available[owner % len(available)]
    readers = [0] * 8
    deliveries = []
    active = 0
    for t in range(8):
        root = scan["selected_positions"][t]
        heads = {ep.core: ep for ep in scan["headers"][10 * t : 10 * t + 10]}
        live = 4 * (1 + min(512, (start + t + 1) // 2))
        arena = comms[root.core][1][1024:]
        assert struct.unpack_from("<4IQQ", arena) == (9, 0, 0, live, root.address.base, heads[root.core].address.base)
        sends = 0
        for s in range(15):
            core, base, control = frames[t, s]
            comm_off, comm = comms[core]
            if control[2] & 1:
                active += 1
                rank = server_by_core[core]
                assert struct.unpack_from("<I", comm, 576) == (int(core >= 8),)
                if core >= 8:
                    i = readers[rank]
                    readers[rank] += 1
                    srv_off, srv = servers[rank]
                    assert struct.unpack_from("<5I", comm, 580) == (1, device, rank, device, core)
                    assert struct.unpack_from("<10I", srv, 64 + 40 * i) == (
                        0,
                        device,
                        rank,
                        device,
                        core,
                        srv_off + 5376 + 8 * i,
                        srv_off + 6336 + 8 * i,
                        base + control[17],
                        base + control[18],
                        comm_off,
                    )
                    assert struct.unpack_from("<7I", comm, 600) == (
                        srv_off + 4864 + 4 * i,
                        srv_off + 5376 + 8 * i,
                        srv_off + 7296 + 136 * i,
                        srv_off + 6336 + 8 * i,
                        comm_off + 512,
                        comm_off + 320,
                        comm_off,
                    )
            if core not in heads:
                continue
            if core != root.core:
                assert struct.unpack_from("<10I", arena, 52 + 40 * sends) == (
                    0,
                    device,
                    root.core,
                    device,
                    core,
                    1,
                    root.address.base - bases[root.core],
                    heads[core].address.base - bases[core],
                    live,
                    comm_off + 192,
                )
                assert struct.unpack_from("<3I", comm, 1024) == (0, live, comm_off + 192)
                assert struct.unpack_from("<5I", comm, 1056) == (1, device, root.core, device, core)
                sends += 1
            deliveries.append(dict(token=t, mover=(device, core), receiver=(device, core), bytes=live))
        assert sends == 9
    for core, n in enumerate(readers):
        srv = servers[core][1]
        assert struct.unpack_from("<I", srv) == (n,)
        if n:
            assert struct.unpack_from("<2I", srv, 4) == tuple(
                cache[name][core].address.base - bases[core] for name in ("split_k", "split_s")
            )
    expected_readers = [0] * 8
    for sites, rows in zip(placement.sites, placement.rows, strict=True):
        for (_, core), length in zip(sites, rows, strict=True):
            if length and core >= 8:
                expected_readers[server_by_core[core]] += 1
    assert readers == expected_readers
    assert len(deliveries) == 80
    return dict(
        actual_cache_endpoints=2 * active, selection_deliveries=deliveries, launched_scan_cores_per_device=[120]
    )


def logical_inputs(inputs):
    return dict(
        pool=inputs["pool"],
        table=inputs["table"],
        latent=inputs["latent"],
        scan_weights=inputs["scan_weights"],
        query_codes=inputs["query_codes"],
        start=inputs["start"],
        ratio=inputs["ratio"],
        history=inputs["history"],
        index_projection=inputs.get("index_projection"),
    )


def compute_scores(logical, caches, *, bf16_accumulation=False):
    """Independent Recipes FP32 Lightning Indexer scoring: ReLU(K @ Q^T) @ w."""
    split = logical["history"][0]
    q = logical["query_codes"].reshape(8, 32, 68)
    decoded_q = dequant(q[..., :64], q[..., 64:])
    w = logical["scan_weights"]
    per_query = []
    for t in range(8):
        visible = (logical["start"] + t + 1) // logical["ratio"]
        pos = np.arange(visible)
        phys = 128 * split[pos // 128] + pos % 128
        key_val = dequant(caches["split_k"][phys], caches["split_s"][phys])
        qk = key_val @ decoded_q[t].T
        scores = position_scores(qk, w[t]) if bf16_accumulation else np.maximum(qk, np.float32(0.0)) @ w[t]
        per_query.append(scores.astype(np.float32))
    return per_query


class Tolerance(NamedTuple):
    atol: float
    rtol: float
    max_error_ratio: float
    source: str


SPARSE_ATTN = Tolerance(0.003, 0.03, 0.0, "deepseek_v4_1_flash/sparse_attention.py:multirow output")
K_DEQUANT = Tolerance(1e-2, 1 / 128, 0.005, "deepseek_v4_1_flash/indexer.py:k_cache dequant")
FP4_BYTE_MATCH_RATIO = 0.01  # >99% packed-byte match (custom-npu_swiglu_group_quant.md:180)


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


def measure_fp4_bytes(actual, expected, max_error_ratio=FP4_BYTE_MATCH_RATIO):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return dict(
            passed=False,
            elements=0,
            reason="shape/dtype mismatch",
            actual=(actual.shape, actual.dtype.str),
            expected=(expected.shape, expected.dtype.str),
        )
    size = int(expected.size)
    mask = actual != expected
    bad = int(np.count_nonzero(mask))
    allowed = round(max_error_ratio * size)
    first = list(map(int, np.argwhere(mask)[0])) if bad else None
    return dict(
        passed=bad <= allowed,
        elements=size,
        bad=bad,
        allowed=allowed,
        first=first,
        max_error_ratio=max_error_ratio,
        source="custom-npu_swiglu_group_quant.md:fp4 byte match >99%",
    )


def report(case, observations, extra_results=None):
    """Return the final_check verdict and emit the per-observation evidence."""
    results = {name: measure(*values) for name, values in observations.items()}
    if extra_results:
        results.update(extra_results)
    print(json.dumps(dict(case=case, observations=results), sort_keys=True), flush=True)
    errors = [f"{case} {name}: {result}" for name, result in results.items() if not result["passed"]]
    return errors, sum(result["elements"] for result in results.values())


def gather(views):
    return np.stack([views[owner] for owner in sorted(views)])


def compute_caches(logical, *, fused_k=False):
    from tests.st.wse.host_build_graph.dsv41.cases.common.golden.layer_math import (  # noqa: PLC0415
        fused_index_cache,
        updated_cache,
    )

    y, history = logical["latent"], logical["history"]
    if fused_k:
        return fused_index_cache(y, logical["start"], logical["ratio"], logical, history)
    wk, gamma, angles = logical["index_projection"] or history[2:5]
    projected = bf16(y.astype(np.float64) @ wk.astype(np.float64).T)
    key = rms_norm(projected, gamma, eps=1e-20)
    angles = bf16(angles)
    cos, sin = (angles[: len(y), :, i] for i in (0, 1))
    even, odd = key[:, -64::2].copy(), key[:, -63::2].copy()
    key[:, -64::2] = bf16(even * cos - odd * sin)
    key[:, -63::2] = bf16(odd * cos + even * sin)
    return updated_cache(
        y,
        logical["ratio"],
        logical["start"],
        logical["table"],
        logical["pool"],
        history,
        (wk, gamma, angles),
        key_records=fp4_pack(key),
    )


def reference(inputs):
    return {"scan_weights": scan_weights(inputs)}


def check_precision(case, views):
    inputs = make_inputs(case)
    observations = {}
    extra = {}

    if "scan_weights" in views:
        observations["scan_weights"] = gather(views["scan_weights"]), scan_weights(inputs), None
    cache_names = ("compressed_pool", "split_k", "split_s", "combined_k")
    if any(name in views for name in cache_names):
        logical = logical_inputs(inputs)
        caches = compute_caches(logical)
        if "compressed_pool" in views:
            observations["compressed_pool"] = gather(views["compressed_pool"]), caches["pool"][None], None
        split_pages, combined_pages = logical["history"][:2]
        n_new = len(logical["latent"])
        new_pos = np.arange(logical["start"] // logical["ratio"], logical["start"] // logical["ratio"] + n_new)
        new_split_slots = 128 * split_pages[new_pos // 128] + new_pos % 128
        for name in ("split_k", "split_s", "combined_k"):
            if name in views:
                all_views = gather(views[name])
                if name == "split_k":
                    extra["split_k_new_bytes"] = measure_fp4_bytes(
                        all_views[0, new_split_slots], caches["split_k"][new_split_slots]
                    )
                    untouched = np.ones(len(caches["split_k"]), dtype=bool)
                    untouched[new_split_slots] = False
                    if np.any(untouched):
                        observations["split_k_untouched"] = all_views[0, untouched], caches["split_k"][untouched], None
                elif name == "combined_k":
                    new_comb_slots = 128 * combined_pages[new_pos // 128] + new_pos % 128
                    actual_new = np.stack(
                        [all_views[0, s // 8, 64 * (s % 8) : 64 * (s % 8) + 64] for s in new_comb_slots]
                    )
                    expect_new = np.stack(
                        [caches["combined_k"][s // 8, 64 * (s % 8) : 64 * (s % 8) + 64] for s in new_comb_slots]
                    )
                    extra["combined_k_new_bytes"] = measure_fp4_bytes(actual_new, expect_new)
                else:
                    observations[name] = all_views[0], caches[name], None
                for idx in range(1, len(all_views)):
                    if not np.array_equal(all_views[idx], all_views[0]):
                        observations[f"{name}_replica_{idx}"] = all_views[idx], all_views[0], None
        if "split_k" in views and "split_s" in views:
            actual_k = gather(views["split_k"])[0]
            actual_s = gather(views["split_s"])[0]
            observations["split_k_dequant"] = (
                dequant(actual_k[new_split_slots], actual_s[new_split_slots]),
                dequant(caches["split_k"][new_split_slots], caches["split_s"][new_split_slots]),
                K_DEQUANT,
            )

    return report(case, observations, extra)


def check_selection(case, views):
    return selection_reference(make_inputs(case), views)


def selection_reference(inputs, views):
    if inputs["ratio"] == 1:
        return retrieval.check_selection(inputs, views, 1, False, check_attention=False, ordered=True)
    return c2_selection_reference(inputs, views)


def c2_selection_reference(inputs, views):
    errors, count = retrieval.check_selection(
        inputs, views, inputs["ratio"], False, check_attention=False, ordered=True, cutoff_last=True
    )
    if "expected_cutoff_id" in inputs:
        expected = np.arange(512, dtype="<i4")
        expected[-1] = inputs["expected_cutoff_id"]
        for token, members in enumerate(LI_GROUPS):
            selected = views["selected_positions"][members[0]].view("<i4").ravel()
            if selected[0] != len(expected) or not np.array_equal(selected[1:], expected):
                errors.append(f"query {token}: expected IDs 0..510 and {expected[-1]}, got cutoff {selected[-1]}")
    return errors, count


C2_REFERENCE = SimpleNamespace(reference=reference, selection_reference=c2_selection_reference)

# ── Execution ─────────────────────────


def selected_ids(rows, tokens):
    """Positions selected by the production indexer, sorted for the CPU attention reference."""
    result = []
    for row in np.asarray(rows).reshape(tokens, -1):
        positions = row[row >= 0]
        result.append(np.sort(positions).astype("<i4"))
    return result


def prepare(case):
    logical = logical_inputs(make_inputs(case))
    # Sparse attention is a downstream stage in this A5 replay.
    sparse = make_sample("c1")
    logical.update(
        q=(sparse["q"].astype("<u4") << 16).view("<f4"),
        window=sparse["window"],
        visible=sparse["visible"],
        sink=sparse["sink"],
    )
    caches = compute_caches(logical, fused_k=True)
    scores = compute_scores(logical, caches, bf16_accumulation=True)
    ids = []
    padded = np.full((8, 512), -1, "<i4")
    for t, row_scores in enumerate(scores):
        k = min(len(row_scores), 512)
        order = np.lexsort((np.arange(len(row_scores)), -row_scores))[:k]
        order = np.sort(order).astype("<i4")
        ids.append(order)
        padded[t, :k] = order
    attention = c1_reuse_attention(
        logical["q"],
        logical["window"],
        logical["visible"],
        logical["sink"],
        caches["pool"],
        logical["table"],
        ids,
    )
    split_pages = logical["history"][0]
    n_new = len(logical["latent"])
    new_pos = np.arange(logical["start"] // logical["ratio"], logical["start"] // logical["ratio"] + n_new)
    new_slots = 128 * split_pages[new_pos // 128] + new_pos % 128
    k_deq = dequant(caches["split_k"][new_slots], caches["split_s"][new_slots])
    payload = dict(logical, pool=caches["pool"], ids=padded, new_slots=new_slots)
    expected = dict(split_k_dequant=k_deq, attention=attention)
    rules = dict(split_k_dequant=K_DEQUANT, attention=SPARSE_ATTN)
    payload["selection_scores"] = [(row, np.arange(len(row))) for row in scores]
    return payload, expected, rules


def replay_cann(engine, inputs):
    torch = engine.torch
    tokens = len(inputs["q"])
    pages, _, weight, gamma, angles, history, scales = inputs["history"]
    if inputs["index_projection"] is not None:
        weight, gamma, angles = inputs["index_projection"]

    latent = engine.tensor(inputs["latent"], torch.bfloat16)
    weight = engine.tensor(weight, torch.bfloat16)
    projected = engine.npu.npu_fused_matmul(latent, weight.T, fused_op_type="16cast32").to(torch.bfloat16)
    values = projected.float()
    values = (
        (values * (values.square().mean(dim=-1, keepdim=True) + 1e-20).rsqrt() * engine.tensor(gamma))
        .to(torch.bfloat16)
        .float()
    )
    tail = values[:, 64:]
    pair = tail.unflatten(-1, (32, 2))
    cos, sin = engine.tensor(angles[: len(latent)]).unbind(dim=-1)
    left, right = pair.unbind(dim=-1)
    rotated = torch.stack((left * cos - right * sin, right * cos + left * sin), dim=-1)
    key = torch.cat((values[:, :64], rotated.flatten(1)), dim=-1).to(torch.bfloat16)
    new = fp4_pack(engine.host(key), "k")
    k_cache = np.full((len(pages) * 128, 64), 0xA5, "u1")
    k_scale = np.full((len(pages) * 128, 4), 0xA5, "u1")
    pos = np.arange(len(history))
    physical = 128 * pages[pos // 128] + pos % 128
    k_cache[physical], k_scale[physical] = history, scales
    k_cache[inputs["new_slots"]], k_scale[inputs["new_slots"]] = new[:, :64], new[:, 64:]

    q_packet = inputs["query_codes"].reshape(tokens, 32, 68)
    query = engine.tensor(dequant(q_packet[..., :64], q_packet[..., 64:]), torch.bfloat16)
    weights = engine.tensor(inputs["scan_weights"], torch.bfloat16)
    device = dict(device=query.device, dtype=torch.int32)
    ids = torch.full((tokens, 1, 512), -1, **device)
    candidates = torch.full((tokens, 2048), -1, **device)
    counts = np.empty(tokens, dtype="<i4")
    spans = (np.arange(inputs["start"] + 1, inputs["start"] + tokens + 1) // inputs["ratio"]).astype("<i4")
    for token, span in enumerate(spans):
        positions = np.arange(span)
        physical = 128 * pages[positions // 128] + positions % 128
        key = engine.tensor(dequant(k_cache[physical], k_scale[physical]), torch.bfloat16)
        products = engine.npu.npu_fused_matmul(key, query[token].T.contiguous(), fused_op_type="16cast32")
        products = products.to(torch.bfloat16).relu().float()
        # The position path rounds the accumulator to BF16 after each head.
        score = torch.zeros_like(products[:, 0], dtype=torch.bfloat16)
        for head, weight in enumerate(weights[token].float()):
            score = torch.addcmul(score.float(), products[:, head], weight).to(torch.bfloat16)
        count = min(span, ids.shape[-1])
        ids[token, 0, :count] = score.topk(count).indices.to(torch.int32)

        # Incomplete tail blocks are always retained by the candidate selector.
        whole, tail = divmod(span, 8)
        maxima = score[: whole * 8].reshape(whole, 8).amax(dim=-1)
        if tail:
            maxima = torch.cat((maxima, torch.full_like(score[:1], float("inf"))))
        counts[token] = min(len(maxima), candidates.shape[-1])
        candidates[token, : counts[token]] = maxima.topk(int(counts[token])).indices.to(torch.int32)

    value = engine.attention(
        inputs["q"], inputs["window"], inputs["visible"], inputs["sink"], inputs["pool"], inputs["table"], ids, spans
    )
    return dict(
        split_k_dequant=dequant(new[:, :64], new[:, 64:]),
        attention=engine.host(value),
        selected_ids=ids.cpu().numpy(),
        candidate_blocks=candidates.cpu().numpy(),
        candidate_lengths=counts,
    )


def input_sha256(inputs):
    digest = hashlib.sha256()
    for name in ("q", "window", "visible", "sink", "pool", "table", "ids"):
        arr = np.ascontiguousarray(inputs[name])
        digest.update(json.dumps([name, arr.dtype.str, list(arr.shape)], separators=(",", ":")).encode("ascii") + b"\n")
        digest.update(memoryview(arr).cast("B"))
    return digest.hexdigest()


def c1_main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("case")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    engine = PackageReplay()
    logical, expected, rules = prepare(args.case)
    args.out.mkdir(parents=True, exist_ok=False)
    with engine.torch.inference_mode():
        actual = replay_cann(engine, logical)
    ids = actual.pop("selected_ids")
    scored = logical["selection_scores"]
    selection = measure_topk(ids, scored, source="CANN BF16 weighted Top-K by position")
    selected = attention_positions(ids, scored)
    if selected is not None:
        expected["attention"] = c1_reuse_attention(
            logical["q"],
            logical["window"],
            logical["visible"],
            logical["sink"],
            logical["pool"],
            logical["table"],
            selected,
        )
    results = {
        name: measure(actual[name], expected[name], rules[name])
        if name in actual
        else dict(passed=False, reason="missing A5 observation")
        for name in expected
    }
    if selected is None:
        results["attention"] = dict(passed=False, reason="invalid indices supplied to sparse attention")
    results["selected_positions"] = selection
    results["candidate_blocks"] = measure_candidate_blocks(
        actual["candidate_blocks"], actual["candidate_lengths"], scored
    )
    passed = bool(results) and all(result["passed"] for result in results.values())
    report = dict(
        operator="c1_retrieval",
        case=args.case,
        **engine.provenance(Path(__file__).resolve().parents[8]),
        selection_backend="CANN fused_matmul + BF16 weighted reduction + TopK",
        attention_backend="aclnnSparseFlashMla with decoded BF16 cache rows",
        input_sha256=input_sha256(logical),
        results=results,
        pending={},
        passed=passed,
    )
    text = json.dumps(report, indent=2) + "\n"
    (args.out / "report.json").write_text(text, encoding="utf-8")
    print(text, end="")
    return 0 if passed else 1


def prepare_c2(case):
    fixture = make_inputs(case, ratio=2)
    inputs = logical_inputs(fixture)
    sparse = make_sample("c2" if inputs["ratio"] == 2 else "c1")
    inputs.update(
        q=(sparse["q"].astype("<u4") << 16).view("<f4"),
        window=sparse["window"],
        visible=sparse["visible"],
        sink=sparse["sink"],
    )
    caches = fixture["read_only_cache"]
    scores = compute_scores(inputs, caches, bf16_accumulation=True)
    inputs["scored"] = [(row, np.arange(len(row))) for row in scores]
    selected = [ordered_ids(row, positions, 512, threshold_last=True) for row, positions in inputs["scored"]]
    fixed_ids = np.full((len(selected), 512), -1, dtype="<i4")
    for token, positions in enumerate(selected):
        fixed_ids[token, : len(positions)] = positions
    inputs["fixed_ids"] = fixed_ids
    attention = attend(
        inputs["q"],
        inputs["window"],
        inputs["visible"],
        inputs["sink"],
        caches["pool"],
        inputs["table"],
        selected,
        mode="a5_mla",
    )
    return inputs, dict(caches, attention=attention)


def physical_slots(table, positions):
    return 128 * table[positions // 128] + positions % 128


def write_index(engine, latent, history, start, ratio, projection=None):
    """Initialize only historical rows. The fused K operator must append the new rows."""
    from cann_ops_transformer.ops.ds41 import indexer_prologue_k  # noqa: PLC0415
    from models.deepseek_v4_1.models.modules.indexer import Indexer  # noqa: PLC0415

    torch = engine.torch
    split, combined, wk, gamma, cs, codes, scales = history
    if projection is not None:
        wk, gamma, cs = projection
    if len(codes) != start // ratio:
        raise ValueError("history must end at the first new compressed position")
    rows = np.arange(len(codes))
    slots = physical_slots(split, rows)
    k = np.full((len(split) * 128, 64), 0xA5, "u1")
    s = np.full((len(split) * 128, 4), 0xA5, "u1")
    k[slots], s[slots] = codes, scales
    both = np.full((len(combined) * 16, 544), 0xA5, "u1")
    group, off = np.divmod(physical_slots(combined, rows), 8)
    both[group[:, None], 64 * off[:, None] + np.arange(64)] = codes
    both[group[:, None], 512 + 4 * off[:, None] + np.arange(4)] = scales
    k_cache = engine.tensor(k.reshape(-1, 128, 1, 64))
    s_cache = engine.tensor(s.reshape(-1, 128, 1, 4))
    packed = engine.tensor(both.reshape(-1, 16, 1, 544))
    weight = engine.npu.npu_format_cast(engine.tensor(wk, torch.bfloat16).contiguous(), 29)
    context = SimpleNamespace(
        wk=SimpleNamespace(input_size=wk.shape[1], weight=weight),
        k_norm=SimpleNamespace(weight=engine.tensor(gamma, torch.float32)),
        rope_head_dim=64,
        eps=RMS_NORM_EPS,
        indexer_prologue_k_op=indexer_prologue_k,
    )
    cos, sin = (engine.tensor(np.repeat(cs[: len(latent), :, lane], 2, axis=1), torch.float32) for lane in (0, 1))
    pos = len(codes) + np.arange(len(latent))
    for mode, table, cache, scale in ((0, split, k_cache, s_cache), (1, combined, packed, None)):
        idx = engine.tensor(physical_slots(table, pos), torch.int64)
        Indexer.write_prologue_k(
            context, latent, cos, sin, cache, scale, idx, storage_mode=mode, combined_block_size=8 if mode else -1
        )
    return dict(
        split_k=k_cache.cpu().numpy().reshape(k.shape),
        split_s=s_cache.cpu().numpy().reshape(s.shape),
        combined_k=packed.cpu().numpy().reshape(both.shape),
    )


def write_pool(engine, kv, inputs):
    from models.deepseek_v4_1.models.modules.compressor import write_compressed_kv  # noqa: PLC0415

    pos = inputs["start"] // inputs["ratio"] + np.arange(len(kv))
    pool = engine.tensor(inputs["pool"])
    slots = engine.tensor(physical_slots(inputs["table"], pos), engine.torch.int32)
    write_compressed_kv(kv, slots, pool)
    return pool.cpu().numpy()


def execute(engine, inputs):
    latent = engine.tensor(inputs["latent"], engine.torch.bfloat16)
    projection = inputs["index_projection"]
    cache = write_index(engine, latent, inputs["history"], inputs["start"], inputs["ratio"], projection)
    angles = projection[2] if projection is not None else inputs["history"][4]
    kv = engine.rotate_tail(latent.unsqueeze(1), angles[: len(latent)])
    cache["pool"] = write_pool(engine, kv, inputs)
    scan = replay_layer_index(engine, dict(inputs, **cache, split_pages=inputs["history"][0]))
    return dict(cache, **scan)


def measure_c2(inputs, actual, expected):
    results = {
        name: tolerances.measure(
            actual[name], value, tolerances.SPARSE_ATTENTION if name == "attention" else tolerances.EXACT
        )
        for name, value in expected.items()
    }
    scored = inputs["scored"]
    ids = actual["selected_ids"]
    results["selected_positions"] = measure_topk(ids, scored, source="QLI BF16 weighted Top-512")
    if inputs["ratio"] == 1:
        results["candidate_blocks"] = measure_candidate_blocks(
            actual["candidate_blocks"], actual["candidate_lengths"], scored
        )
    return results


def replay_c2():
    return c2_main("c2_retrieval", C2_CASES, prepare_c2, execute, measure_c2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("c1", "c2"))
    parser.add_argument("args", nargs=argparse.REMAINDER)
    options = parser.parse_args()
    sys.argv[1:] = options.args
    raise SystemExit(c1_main() if options.mode == "c1" else replay_c2())
