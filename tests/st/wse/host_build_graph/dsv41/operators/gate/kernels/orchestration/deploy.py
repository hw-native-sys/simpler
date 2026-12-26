# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Bind independent score shards and expert distribution lanes."""

import struct
from collections import Counter

import numpy as np
from simpler.task_interface import DataType

from .....common import collective_reqs as reqs
from .....common.deployment import EXPERT_UP, balanced_expert_placement, require_die
from .....common.role_frames import Frame, reserve

SCORE_NOTIFY_BYTES = 128
SCORE_LANES_BYTES = 80 * 4 + 80 * 32
STAGE3_LANES_BYTES = 1472
SLOT_LANES_BYTES = 1344

FIELDS = (
    "x",
    "source",
    "weight",
    "scores",
    "score_lanes",
    "score_comm",
    "score_notify",
    "bias",
    "scratch",
    "selection",
    "input_plan",
    "input_notify",
    "x_lanes",
    "x_stage",
    "x_notify",
    "selection_peers",
    "full",
    "selected",
    "requests",
    "external_q",
    "external_s",
    "pair",
    "dispatch",
    "dispatch_src",
    "slot_lanes",
    "slot_notify",
)
ROLES = {rank: (slot, lane) for slot, members in enumerate(EXPERT_UP) for lane, rank in enumerate(members)}


def _score_blocks(owners, sources):
    if not sources:
        return tuple(range(80))
    available = set(range(len(owners)))
    blocks = [None] * 80
    for score, source in enumerate(sources):
        rank = owners.index(30 * source.child + source.core)
        if rank in available:
            blocks[score] = rank
            available.remove(rank)
    fallback = iter(sorted(available))
    return tuple(rank if rank is not None else next(fallback) for rank in blocks)


def _dispatch(plan, slot, lane, cap, routes, q, s):
    role = (slot + 1) << 16 | lane << 19
    dispatch_bytes = 8 + cap * 5288
    plan.output("dispatch", dispatch_bytes)
    plan.deferred_input("slot_lanes", SLOT_LANES_BYTES)
    plan.notification("slot_notify", 64)
    if slot == 3 or not lane:
        plan.sizes["full"] = 81920
    if not lane:
        plan.deferred_input("x_lanes", STAGE3_LANES_BYTES)
        # 81920 B ag_dst + 21504 B x_gather_dst + 1024 B dummy src + 1024 B sel scratch
        plan.sizes["x_stage"] = 81920 + 21504 + 1024 + 1024
        plan.notification("x_notify", 128)
    rows = routes[slot]
    if slot == 3:
        # The shared row order is preset and independent of score selection.
        plan.initialize_range("dispatch", 8 * 5120, bytes((cap - 8) * 5120))
        plan.initialize_range(
            "dispatch",
            cap * 5120 + 8 * 160,
            bytes((cap - 8) * 160)
            + (8).to_bytes(8, "little")
            + np.asarray(rows, "<u4").tobytes()
            + bytes((cap - 8) * 8),
        )
        return role
    if lane:
        return role
    plan.sizes["dispatch_src"] = dispatch_bytes
    plan.output("selected", 384)
    plan.output("pair", cap * 8)
    if rows:
        plan.put("requests", np.asarray(rows, "<u4").tobytes())
    remote = [(r, t) for r, t in rows if r]
    if remote:
        for name, data in (("external_q", q), ("external_s", s)):
            plan.put(name, b"".join(data[r, t].tobytes() for r, t in remote))
    return role | len(rows) << 26


def _sources(local, batch, device_ids, pending):
    sources = []
    if isinstance(local, tuple):
        if len(local) != 80:
            raise ValueError("Gate requires eighty X shards")
        for ep in local:
            if ep.device_id != device_ids[ep.child] or ep.nbytes != 1024:
                raise ValueError("Gate X physical mapping or extent")
            sources.append(
                (batch.view if pending else batch.input)(
                    ep.tensor(shapes=(8, 64), dtype=DataType.BFLOAT16),
                    child=ep.child,
                    core=ep.core,
                    address=ep.address if pending else None,
                )
            )
    return sources


def prepare(batch, inputs, device_ids, placement, pending):
    owners = tuple(30 * c + k for c, k, _ in balanced_expert_placement(device_ids, placement=placement))
    routes = inputs["options"]["slot_rows"]
    if len(routes) != 4 or sorted(map(tuple, routes[3])) != [(0, t) for t in range(8)]:
        raise ValueError("expected three routed slots and all eight shared tokens")
    cap = 8 * ((max(map(len, routes[:3])) + 15) // 8)
    q, s = inputs["external_mx"]
    local = inputs["xffn"]
    sources = _sources(local, batch, device_ids, pending)
    scores = _score_blocks(owners, sources)
    outgoing = Counter(
        30 * sources[i].child + sources[i].core
        for i, rank in enumerate(scores)
        if sources and owners[rank] != 30 * sources[i].child + sources[i].core
    )
    plans = tuple(Frame(FIELDS) for _ in owners)
    words = list(owners)
    for rank, plan in enumerate(plans):
        if outgoing:
            plan.deferred_input("input_plan", 12 + 20 * outgoing[owners[rank]])
            plan.notification("input_notify", 64)
        score = scores.index(rank) if rank in scores else 127
        words[rank] |= score << 8
        if score < 80:
            col = slice(64 * score, 64 * (score + 1))
            if sources:
                if owners[rank] != 30 * sources[score].child + sources[score].core:
                    plan.sizes["x"] = 1024
                else:
                    plan.table("source", 1)
            else:
                plan.put("x", local[:, col].tobytes())
            plan.put("weight", inputs["weights"][col].tobytes())
            plan.sizes["scores"] = 12288
            ar_scr, _ = reqs.allreduce_requirements(80, score, 24576, 8)
            plan.sizes["score_comm"] = 49152 + ar_scr
            plan.deferred_input("score_lanes", SCORE_LANES_BYTES)
            plan.notification("score_notify", SCORE_NOTIFY_BYTES)
            plan.deferred_input("x_lanes", STAGE3_LANES_BYTES)
            if "x_stage" not in plan.sizes:
                # Non-root score cores need at most 16 KiB gather(21, 1024) relay scratch + 1 KiB sel scratch.
                plan.sizes["x_stage"] = 16384 + 1024
            plan.notification("x_notify", 128)
            if score < 8:
                plan.put("bias", inputs["bias"])
                plan.sizes["scratch"] = 6464
                plan.output("selection", 48)
        if rank in ROLES:
            words[rank] |= _dispatch(plan, *ROLES[rank], cap, routes, q, s)
    result, static = reserve(batch, device_ids, owners, plans)
    _tables(batch, device_ids, owners, plans, scores, sources, cap)
    static.retain(result["cleanup"])
    result.update(capacity=cap, words=words, scores=scores, external_rows=len(q), sources=sources)
    return result


def _tables(batch, device_ids, owners, plans, scores, sources, cap):  # noqa: PLR0912, PLR0915
    memories = require_die(batch.worker, device_ids)
    device_order = {device: idx for idx, device in enumerate(sorted(device_ids))}

    def core_rank(child, core):
        return device_order[device_ids[child]] * 30 + core

    def sram_off(child, core, address):
        return address.base - memories[child].get_base_addr(coreid=core).base

    score_plans = [plans[r] for r in scores]
    transfers = []
    x_entries = []
    for i, plan in enumerate(score_plans):
        child, core = divmod(owners[scores[i]], 30)
        if sources and "x" not in plan.sizes:
            plan.peers("source", [sources[i]])
            x_addr = sources[i].address
        else:
            x_ep = plan.endpoint("x")
            x_addr = x_ep.address
            if sources:
                transfers.append(
                    (sources[i].child, sources[i].core, sources[i].address, 0, child, core, x_ep.address, 0, 1024)
                )
        x_entries.append((child, core, x_addr))

    def pack_120(xfer_list, notify_map):
        all_slots = [(c, k) for c in range(4) for k in range(30)]
        ordered = sorted(all_slots, key=lambda s: (device_ids[s[0]], s[1]))
        ranks = {s: i for i, s in enumerate(ordered)}
        bases = {(c, k): memories[c].get_base_addr(coreid=k).base for c, k in all_slots}
        sends = {s: [] for s in all_slots}
        incoming = dict.fromkeys(all_slots, 0)
        for sc, sk, src_a, delta, dc, dk, dst_a, off, sz in xfer_list:
            if not sz:
                continue
            src, dst = (sc, sk), (dc, dk)
            cnt = notify_map[dst].base - bases[dst] if src != dst else 0
            if src != dst:
                incoming[dst] += sz
            sends[src].append((ranks[dst], src_a.base - bases[src] + delta, dst_a.base - bases[dst] + off, sz, cnt))
        res = {}
        for s in all_slots:
            no = notify_map[s].base - bases[s] if incoming[s] else 0
            res[s] = struct.pack("<III", len(sends[s]), no, incoming[s]) + b"".join(
                struct.pack("<5I", *x) for x in sends[s]
            )
        return res

    if transfers:
        notify_addrs = {divmod(owners[r], 30): plans[r].endpoint("input_notify").address for r in range(len(plans))}
        plan_bytes = pack_120(transfers, notify_addrs)
        for owner, plan in zip(owners, plans, strict=True):
            plan.write_input("input_plan", plan_bytes[divmod(owner, 30)].ljust(plan.sizes["input_plan"], b"\0"))

    all_slots = [(c, k) for c in range(4) for k in range(30)]
    all_ordered = sorted(all_slots, key=lambda s: (device_ids[s[0]], s[1]))
    pe0_by_site = {s: 4 * i for i, s in enumerate(all_ordered)}

    def pe0_rank(r):
        return pe0_by_site[divmod(owners[r], 30)]

    def field_off(r, name):
        c, k = divmod(owners[r], 30)
        return sram_off(c, k, plans[r].endpoint(name).address)

    # Stage 2: wse::allreduce<double>(80, SUM, 24576 B) across the 80 score cores.
    ar_idx = struct.pack("<80I", *(pe0_rank(r) for r in scores))
    ar_bufs = []
    for i, r in enumerate(scores):
        sc_off = field_off(r, "score_comm")
        ar_scr, ar_cnt = reqs.allreduce_requirements(80, i, 24576, 8)
        ar_bufs.append(
            reqs.pack_buffer(
                sc_off + 24576,
                24576,
                sc_off,
                24576,
                sc_off + 49152 if ar_scr else 0,
                ar_scr,
                field_off(r, "score_notify") if ar_cnt else 0,
                ar_cnt,
            )
        )
    ar_payload = ar_idx + b"".join(ar_bufs)
    for r in scores:
        plans[r].write_input("score_lanes", ar_payload)

    # Stage 3: 4x gather(20 or 21, 1024 B) -> allgather(4, 20480 B) for X;
    # gather(8, 48 B) -> broadcast(3 or 4, 384 B) for Selection.
    roots = [members[0] for members in EXPERT_UP]
    dev_roots = {}
    for root in roots:
        dev_roots[owners[root] // 30] = root
    if len(dev_roots) != 4:
        raise ValueError("Gate requires one slot root per Device")
    scores_by_dev = [[] for _ in range(4)]
    for i, r in enumerate(scores):
        scores_by_dev[owners[r] // 30].append((i, r))
    if any(len(row) != 20 for row in scores_by_dev):
        raise ValueError("Gate requires twenty score cores per Device")

    x_addr_by_rank = {scores[i]: x_entries[i][2] for i in range(80)}
    xg_groups = {}
    xg_score_order = []
    xg_blobs = {}
    for c in range(4):
        droot = dev_roots[c]
        dev_list = scores_by_dev[c]
        dev_ranks_only = [r for _, r in dev_list]
        if droot in dev_ranks_only:
            pos = dev_ranks_only.index(droot)
            ordered_dev = [dev_list[pos]] + [item for idx, item in enumerate(dev_list) if idx != pos]
            members_g = [r for _, r in ordered_dev]
            xg_score_order.extend(i for i, _ in ordered_dev)
            has_dummy = False
        else:
            ordered_dev = dev_list
            members_g = [droot, *(r for _, r in ordered_dev)]
            xg_score_order.extend(i for i, _ in ordered_dev)
            has_dummy = True
        n_g = len(members_g)
        xg_groups[c] = (members_g, has_dummy)
        idx_b = struct.pack("<21I", *([pe0_rank(r) for r in members_g] + [0] * (21 - n_g)))
        bufs_b = []
        for g_r, r in enumerate(members_g):
            rc, rk = divmod(owners[r], 30)
            xs_off = field_off(r, "x_stage")
            g_scr, g_cnt = reqs.gather_requirements(n_g, g_r, 1024)
            if g_r == 0:
                src_off = xs_off + 81920 + 21504 if has_dummy else sram_off(rc, rk, x_addr_by_rank[r])
                dst_off = xs_off + 81920
                dst_bytes = n_g * 1024
                scr_off = 0
            else:
                src_off = sram_off(rc, rk, x_addr_by_rank[r])
                dst_off = 0
                dst_bytes = 0
                scr_off = xs_off if g_scr else 0
            bufs_b.append(
                reqs.pack_buffer(
                    src_off,
                    1024,
                    dst_off,
                    dst_bytes,
                    scr_off,
                    g_scr,
                    field_off(r, "x_notify") if g_cnt else 0,
                    g_cnt,
                )
            )
        while len(bufs_b) < 21:
            bufs_b.append(bytes(32))
        xg_blobs[c] = (n_g, idx_b + b"".join(bufs_b))

    x_score_map_bytes = bytes(xg_score_order)
    ag_roots = [dev_roots[c] for c in range(4)]
    xag_blob = struct.pack("<4I", *(pe0_rank(r) for r in ag_roots)) + b"".join(
        reqs.pack_buffer(
            field_off(r, "x_stage") + 81920 + (1024 if xg_groups[c][1] else 0),
            20480,
            field_off(r, "x_stage"),
            81920,
            0,
            0,
            field_off(r, "x_notify") + 48,
            2,
        )
        for c, r in enumerate(ag_roots)
    )

    sel_ranks = list(scores[:8])
    routed_roots = list(roots[:3])
    sel_hub = next((r for r in routed_roots if r in sel_ranks), sel_ranks[0])
    hub_tok = sel_ranks.index(sel_hub)
    sg_order = [sel_hub] + [r for r in sel_ranks if r != sel_hub]
    sg_tok_map = bytes([hub_tok] + [t for t in range(8) if t != hub_tok])
    sel_ws_rel = {r: (81920 + 21504 + 1024 if r in roots else 16384) for r in sorted(set(scores) | set(roots))}

    sg_idx = struct.pack("<8I", *(pe0_rank(r) for r in sg_order))
    sg_bufs = []
    for g_r, r in enumerate(sg_order):
        xs_off = field_off(r, "x_stage")
        g_scr, g_cnt = reqs.gather_requirements(8, g_r, 48)
        sw = sel_ws_rel[r]
        sg_bufs.append(
            reqs.pack_buffer(
                field_off(r, "selection"),
                48,
                xs_off + sw if g_r == 0 else 0,
                384 if g_r == 0 else 0,
                xs_off + sw if g_scr else 0,
                g_scr,
                field_off(r, "x_notify") + 64 if g_cnt else 0,
                g_cnt,
            )
        )
    sg_blob = sg_idx + b"".join(sg_bufs)

    sb_order = [sel_hub] + [r for r in routed_roots if r != sel_hub]
    sb_n = len(sb_order)
    sb_idx = struct.pack("<4I", *([pe0_rank(r) for r in sb_order] + [0] * (4 - sb_n)))
    sb_bufs = []
    for b_r, r in enumerate(sb_order):
        xs_off = field_off(r, "x_stage")
        sw = sel_ws_rel[r]
        if b_r == 0:
            dst_off = field_off(r, "selected") if r in routed_roots else xs_off + sw
            sb_bufs.append(reqs.pack_buffer(xs_off + sw + 384, 384, dst_off, 384, 0, 0, 0, 0))
        else:
            sb_bufs.append(
                reqs.pack_buffer(0, 0, field_off(r, "selected"), 384, 0, 0, field_off(r, "x_notify") + 96, 1)
            )
    while len(sb_bufs) < 4:
        sb_bufs.append(bytes(32))
    sb_blob = sb_idx + b"".join(sb_bufs)

    for rank in sorted(set(scores) | set(roots)):
        p = plans[rank]
        c_dev = owners[rank] // 30
        n_g, xg_blob = xg_blobs[c_dev]
        in_xg = 1 if rank in xg_groups[c_dev][0] else 0
        is_sr = 1 if rank in roots else 0
        in_sg = 1 if rank in sel_ranks else 0
        is_sh = 1 if rank == sel_hub else 0
        in_sb = 1 if rank in sb_order else 0
        xs_frame_off = p.endpoint("x_stage").address.base - p.endpoint("x_stage").address.base + p.offsets["x_stage"]
        sw = sel_ws_rel[rank]
        hdr = (
            struct.pack(
                "<9I",
                in_xg,
                n_g if in_xg else 0,
                is_sr,
                in_sg,
                is_sh,
                in_sb,
                sb_n if in_sb else 0,
                xs_frame_off + sw if is_sh else 0,
                xs_frame_off + sw + 384 if is_sh else 0,
            )
            + (x_score_map_bytes if is_sr else bytes(80))
            + (sg_tok_map if is_sh else bytes(8))
            + (xg_blob if in_xg else bytes(84 + 672))
            + (xag_blob if is_sr else bytes(16 + 128))
            + (sg_blob if in_sg else bytes(32 + 256))
            + (sb_blob if in_sb else bytes(16 + 128))
        )
        p.write_input("x_lanes", hdr.ljust(p.sizes["x_lanes"], b"\0"))

    # Stage 4: 4 concurrent wse::broadcast(24 or 36) across the 4 disjoint EXPERT_UP slots.
    for slot, members in enumerate(EXPERT_UP):
        root = members[0]
        n_m = len(members)
        payload_bytes = 8 + cap * 5288 if slot < 3 else 81920
        idx_b = struct.pack("<36I", *([pe0_rank(r) for r in members] + [0] * (36 - n_m)))
        bufs_b = []
        for b_r, r in enumerate(members):
            if b_r == 0:
                src_off = field_off(r, "dispatch_src" if slot < 3 else "full")
                dst_off = field_off(r, "dispatch" if slot < 3 else "x_stage")
                bufs_b.append(reqs.pack_buffer(src_off, payload_bytes, dst_off, payload_bytes, 0, 0, 0, 0))
            else:
                dst_off = field_off(r, "dispatch" if slot < 3 else "full")
                bufs_b.append(reqs.pack_buffer(0, 0, dst_off, payload_bytes, 0, 0, field_off(r, "slot_notify"), 1))
        while len(bufs_b) < 36:
            bufs_b.append(bytes(32))
        slot_blob = struct.pack("<2I", n_m, payload_bytes) + idx_b + b"".join(bufs_b)
        for r in members:
            p = plans[r]
            p.write_input("slot_lanes", slot_blob.ljust(p.sizes["slot_lanes"], b"\0"))
