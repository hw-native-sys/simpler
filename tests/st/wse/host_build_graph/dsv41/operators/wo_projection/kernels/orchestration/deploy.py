# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Bind local WO projections, resident activations and ordered partials."""

import struct
from collections import Counter

from simpler.task_interface import DataType

from .....common import collective_reqs as reqs
from .....common.deployment import (
    FrameInputs,
    allocate_frames,
    core_lists,
    require_die,
)
from . import layout as L


def _resident(batch, sources, devices):
    fields = []
    for name, width in (("codes", 4096), ("scales", 128)):
        endpoints = sources[name]["endpoints"]
        pending = sources[name].get("operands")
        if len(endpoints) != 64 or (pending is not None and len(pending) != 64):
            raise ValueError("WO requires all 64 replicated owners")
        views = []
        for endpoint in endpoints:
            if endpoint.device_id != devices[endpoint.child] or endpoint.nbytes != 8 * width:
                raise ValueError(f"invalid WO {name} endpoint")
            if pending is None:
                view = batch.input(endpoint.tensor(shapes=(8, width)), child=endpoint.child, core=endpoint.core)
            else:
                view = pending[len(views)]
                if (
                    view.tensor.buffer.identity != endpoint.address.identity
                    or view.base != endpoint.address.base
                    or view.nbytes != endpoint.nbytes
                    or (view.child, view.core) != (endpoint.child, endpoint.core)
                    or not view.contiguous
                    or tuple(view.tensor.shapes) != (8, width)
                    or view.tensor.dtype != DataType.UINT8.value
                ):
                    raise ValueError("WO pending source differs from endpoint")
                batch.indirect_input(view)
            views.append(view)
        fields.append(views)
    pairs = list(zip(*fields, strict=True))
    if any((a.child, a.core) != (b.child, b.core) for a, b in pairs):
        raise ValueError("WO codes and scales must have matching owners")
    return pairs


def _assign(slots, pairs):
    """Permute projections to match producer owners while keeping the reduction slots fixed."""
    if not pairs:
        return (*range(64), *([None] * 16))
    owners = {(a.child, a.core): r for r, (a, _) in enumerate(pairs)}
    if len(owners) != 64:
        raise ValueError("WO requires distinct producer owners")
    assigned = [None] * len(slots)
    vacant = []
    for child in range(4):
        # Every local pair saves the same 33,792 bytes. All 20 reduction owners are eligible.
        local = range(child, len(slots), 4)
        selected = sorted(local, key=lambda i: slots[i] not in owners)[:16]
        for slot in selected:
            if slots[slot] in owners:
                assigned[slot] = owners[slots[slot]]
            else:
                vacant.append(slot)
    for slot, rank in zip(vacant, sorted(set(range(64)) - set(assigned)), strict=True):
        assigned[slot] = rank
    return tuple(assigned)


def _partial_tables(memories, devices, slots, comm_bases, arena_bases, projections, exchange):
    """V8: reduce_scatter(64, 2560 B) -> BF16 -> 16x intra-Device gather(4, 1280 B) -> scatter(5, 1024 B)."""
    members = [(c, k) for c in range(4) for k in range(30)] if exchange else slots
    ordered = sorted(members, key=lambda slot: (devices[slot[0]], slot[1]))
    pe0 = [ordered.index(slot) * 4 for slot in slots]
    if sorted(p for p in projections if p is not None) != list(range(64)):
        raise ValueError("Each WO partial must have exactly one source")
    win_bases = [memories[c].get_base_addr(coreid=k).base for c, k in slots]
    comm_offs = [addr.base - wb for addr, wb in zip(comm_bases, win_bases, strict=True)]
    out_offs = [addr.base - wb for addr, wb in zip(arena_bases, win_bases, strict=True)]

    # Partition each Device's 20 cores (16 proj + 4 non-proj) into 4 disjoint 5-core groups: 4 proj + 1 non-proj.
    groups = []
    rank_group = {}
    for c in range(4):
        dev_proj = [r for r in range(c, 80, 4) if projections[r] is not None]
        dev_non = [r for r in range(c, 80, 4) if projections[r] is None]
        assert len(dev_proj) == 16 and len(dev_non) == 4
        for g in range(4):
            grp_id = 4 * c + g
            p4 = dev_proj[4 * g : 4 * (g + 1)]
            o5 = [*p4, dev_non[g]]
            groups.append((p4, o5))
            for pos, r in enumerate(o5):
                rank_group[r] = (grp_id, pos)

    # Order reduce_scatter canonically by per-device logical projection rank so FP32 sums are placement-invariant.
    rs_order = [projections.index(k) for c in range(4) for k in range(c, 64, 4)]
    rs_rank_of = {r: idx for idx, r in enumerate(rs_order)}
    rs_group_out_bytes = bytes(r for _, o5 in groups for r in o5)
    rs_dest_bytes = bytes(rs_rank_of[r] for p4, _ in groups for r in p4)
    rs_idx_bytes = struct.pack("<64I", *(pe0[r] for r in rs_order))
    rs_bufs = []
    for rs_r, r in enumerate(rs_order):
        co = comm_offs[r]
        rs_scr, rs_cnt = reqs.reduce_scatter_requirements(64, rs_r, L.RS_BLOCK_BYTES, 8)
        rs_bufs.append(
            reqs.pack_buffer(
                co + L.RS_SRC,
                64 * L.RS_BLOCK_BYTES,
                co + L.RS_DST,
                L.RS_BLOCK_BYTES,
                co + L.RS_SCRATCH,
                rs_scr,
                co + L.COMM_NOTIFY,
                rs_cnt,
            )
        )
    rs_blob = rs_idx_bytes + b"".join(rs_bufs)

    gather_blobs = []
    scatter_blobs = []
    for p4, o5 in groups:
        g_idx = struct.pack("<4I", *(pe0[r] for r in p4))
        g_bufs = []
        for g_r, r in enumerate(p4):
            co = comm_offs[r]
            g_scr, g_cnt = reqs.gather_requirements(4, g_r, 1280)
            g_bufs.append(
                reqs.pack_buffer(
                    co + L.BF16_SHARD,
                    1280,
                    co + L.GATHER_DST if g_r == 0 else 0,
                    5120 if g_r == 0 else 0,
                    co + L.GATHER_SCRATCH if g_scr else 0,
                    g_scr,
                    co + L.COMM_NOTIFY + 64 if g_cnt else 0,
                    g_cnt,
                )
            )
        gather_blobs.append(g_idx + b"".join(g_bufs))

        s_idx = struct.pack("<5I", *(pe0[r] for r in o5))
        s_bufs = []
        for s_r, r in enumerate(o5):
            co = comm_offs[r]
            s_scr, s_cnt = reqs.scatter_requirements(5, s_r, 1024)
            s_bufs.append(
                reqs.pack_buffer(
                    co + L.SCATTER_SRC if s_r == 0 else 0,
                    5120 if s_r == 0 else 0,
                    out_offs[r],
                    1024,
                    co + L.SCATTER_SCRATCH if s_scr else 0,
                    s_scr,
                    co + L.COMM_NOTIFY + 96 if s_cnt else 0,
                    s_cnt,
                )
            )
        scatter_blobs.append(s_idx + b"".join(s_bufs))

    for rank in range(80):
        grp_id, pos = rank_group[rank]
        is_proj = 1 if projections[rank] is not None else 0
        is_hub = 1 if pos == 0 else 0
        rs_r = rs_rank_of.get(rank, 0)
        payload = (
            struct.pack("<4I", is_proj, is_hub, rs_r, 0)
            + rs_group_out_bytes
            + rs_dest_bytes
            + rs_blob
            + gather_blobs[grp_id]
            + scatter_blobs[grp_id]
        )
        yield payload.ljust(L.TABLE_BYTES, b"\0")


def prepare(batch, weights, activations, *, device_ids, placement=None, sources=None):  # noqa: PLR0912
    worker = batch.worker
    rows = core_lists(placement, 20)
    slots = tuple((child, rows[child][block]) for block in range(20) for child in range(4))
    memories = require_die(worker, device_ids)
    for memory, device in zip(memories, device_ids, strict=True):
        if memory.get_base_addr(coreid=0).identity != memory.get_base_addr(coreid=0, deviceid=device).identity:
            raise ValueError("WO deployment requires Worker Device order")
    pairs = _resident(batch, sources, device_ids) if sources is not None else ()
    projections = _assign(slots, pairs)
    remote = {
        i
        for i, r in enumerate(projections)
        if pairs and r is not None and (pairs[r][0].child, pairs[r][0].core) != slots[i]
    }
    writable = [
        (L.PARTIAL if r is None else L.SCRATCH + (L.ACTIVATION if i in remote else 0)) + L.COMM_BYTES
        for i, r in enumerate(projections)
    ]
    payload = L.WEIGHT_BYTES + (0 if pairs else L.ACTIVATION)
    sizes = [
        length + L.TABLE_BYTES + (payload if projection is not None else 0)
        for projection, length in zip(projections, writable, strict=True)
    ]
    windows, cleanup = allocate_frames(batch, memories, rows, tuple(tuple(sizes[c::4]) for c in range(4)))
    initial = FrameInputs(batch)
    tables, operands, arenas, outputs, comm_bases, transfers = [], [], [], [], [], []
    for rank, (child, core) in enumerate(slots):
        address = windows[child][rank // 4]

        def field(offset, shape, dtype=DataType.UINT8, *, base=address, c=child, k=core):
            start = base + offset
            return batch.view(start.tensor(shape, dtype), address=start, child=c, core=k)

        length = writable[rank]
        comm_base = length - L.COMM_BYTES
        comm_bases.append(address + comm_base)
        arenas.append(address.tensor((length,), DataType.UINT8))
        outputs.append(field(L.OUT, (8, 64), DataType.BFLOAT16))
        batch.output(outputs[-1])
        batch.workspace(field(comm_base, (L.COMM_NOTIFY,)))
        batch.workspace(field(comm_base + L.COMM_NOTIFY, (L.COMM_NOTIFY_BYTES,)), data=0)
        tables.append(field(length, (L.TABLE_BYTES,)))
        projection = projections[rank]
        if projection is None:
            operands.append(None)
            continue
        partial = field(L.PARTIAL, (8, 5120), DataType.FLOAT32)
        batch.workspace(partial)
        cursor = length + L.TABLE_BYTES
        values = []
        for name, shape in L.WEIGHTS:
            view = field(cursor, shape)
            initial.write(view, weights[name][projection].tobytes())
            values.append(view.tensor)
            cursor += view.nbytes
        if pairs:
            activation = tuple(v.tensor for v in pairs[projection])
            if rank in remote:
                batch.workspace(field(L.SCRATCH, (L.ACTIVATION,)))
                src_codes, src_scales = pairs[projection]
                transfers.append(
                    (src_codes.child, src_codes.core, src_codes.address, 0, child, core, address, L.SCRATCH, 32768)
                )
                transfers.append(
                    (
                        src_scales.child,
                        src_scales.core,
                        src_scales.address,
                        0,
                        child,
                        core,
                        address,
                        L.SCRATCH + 32768,
                        1024,
                    )
                )
        else:
            activation = []
            for data in activations:
                shard = data[projection // 8]
                view = field(cursor, shard.shape)
                initial.write(view, shard.tobytes())
                activation.append(view.tensor)
                cursor += view.nbytes
        if cursor != sizes[rank]:
            raise ValueError("WO frame layout mismatch")
        operands.append((*activation, *values))
    arena_bases = [windows[child][rank // 4] for rank, (child, _) in enumerate(slots)]
    plans_by_rank = _partial_tables(memories, device_ids, slots, comm_bases, arena_bases, projections, bool(remote))
    for table, data in zip(tables, plans_by_rank, strict=True):
        initial.write(table, data)
    initial.retain(cleanup)
    if remote:
        all_slots = tuple((c, k) for c in range(4) for k in range(30))
        all_ordered = sorted(all_slots, key=lambda s: (device_ids[s[0]], s[1]))
        all_ranks = {s: i for i, s in enumerate(all_ordered)}
        all_bases = {(c, k): memories[c].get_base_addr(coreid=k).base for c, k in all_slots}
        outgoing = Counter((t[0], t[1]) for t in transfers if t[-1])
        lengths = {s: (12 + 20 * outgoing[s] + 63) & ~63 for s in all_slots}
        plan_rows = tuple(tuple(range(30)) for _ in range(4))
        plan_sizes = tuple(tuple(lengths[c, k] + 64 for k in range(30)) for c in range(4))
        plan_wins, plan_cleanup = allocate_frames(batch, memories, plan_rows, plan_sizes)
        addrs = {(c, k): plan_wins[c][k] for c in range(4) for k in range(30)}
        notify = {s: addrs[s] + lengths[s] for s in all_slots}
        in_sends = {s: [] for s in all_slots}
        in_bytes = dict.fromkeys(all_slots, 0)
        for sc, sk, src_a, delta, dc, dk, dst_a, off, sz in transfers:
            if not sz:
                continue
            src, dst = (sc, sk), (dc, dk)
            cnt = notify[dst].base - all_bases[dst] if src != dst else 0
            if src != dst:
                in_bytes[dst] += sz
            in_sends[src].append(
                (all_ranks[dst], src_a.base - all_bases[src] + delta, dst_a.base - all_bases[dst] + off, sz, cnt)
            )
        plan_init = FrameInputs(batch)
        plans = []
        for c in range(4):
            plans.append([])
            for k in range(30):
                s = (c, k)
                n, a, cnt_a = lengths[s], addrs[s], notify[s]
                no = cnt_a.base - all_bases[s] if in_bytes[s] else 0
                payload = struct.pack("<III", len(in_sends[s]), no, in_bytes[s]) + b"".join(
                    struct.pack("<5I", *x) for x in in_sends[s]
                )
                plan_init.write(
                    batch.view(a.tensor((n,), DataType.UINT8), address=a, child=c, core=k), payload.ljust(n, b"\0")
                )
                batch.workspace(batch.view(cnt_a.tensor((64,), DataType.UINT8), address=cnt_a, child=c, core=k), data=0)
                plans[c].append(a.tensor((n + 64,), DataType.UINT8))
        plan_init.retain(plan_cleanup)
        cleanup.callback(plan_cleanup.pop_all().close)
    else:
        # Standalone ChipCallable has a fixed signature. Reuse each Core's local immutable table where available.
        local_tables = [{core: tables[4 * block + c].tensor for block, core in enumerate(rows[c])} for c in range(4)]
        plans = [[local_tables[c].get(core, tables[c].tensor) for core in range(30)] for c in range(4)]
    return dict(
        worker=worker,
        batch=batch,
        cleanup=cleanup,
        device_ids=tuple(device_ids),
        cores=rows,
        placement=slots,
        outputs=outputs,
        projections=projections,
        exchange=bool(remote),
        windows=windows,
        arenas=arenas,
        tables=tuple(t.tensor for t in tables),
        plans=plans,
        operands=operands,
    )
