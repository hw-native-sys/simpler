# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Bind local FFN weights, activation replicas and slot collectives."""

import struct
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass, field

import numpy as np
from simpler.task_interface import DataType, TaskArgs, TensorArgType

from .....common import collective_reqs as reqs
from .....common import fixed_global_regions as storage
from .....common.deployment import (
    EXPERT_UP,
    FrameInputs,
    allocate_frames,
    balanced_expert_placement,
    require_die,
)
from .....common.peer_binding import ENDPOINT_BYTES, prepare_sram_peers
from .....common.role_frames import Frame, reserve
from .....common.tensor_transfer import Endpoint

DOWN_GROUPS = tuple((root,) + tuple(block for block in range(80) if block != root) for root in (0, 30, 60)) + (
    (90,) + tuple(block for block in range(80, 120) if block != 90),
)
DOWN_WIDTHS = (64, 64, 64, 128)


LOCAL_TOKENS = 8


FIELDS = (
    "gate_w",
    "gate_s",
    "up_w",
    "up_s",
    "hidden",
    "input_plan",
    "input_notify",
    "up_stage_q",
    "up_stage_s",
    "up_notify_q",
    "up_notify_s",
    "up_lanes_q",
    "up_lanes_s",
) + tuple(
    f"{slot}_{key}"
    for slot in range(4)
    for key in (
        "input",
        "source",
        "q",
        "s",
        "w",
        "ws",
        "local",
        "output",
        "packed",
        "fanout_lanes",
        "fanout_notify",
        "pub_lanes",
        "pub_scratch",
        "pub_stage",
        "pub_notify",
    )
)


def _gather_subtree(rank, count):
    if rank == 0:
        return count
    lowbit = rank & -rank
    return min(lowbit, count - rank)


def _gather_children(rank, count):
    c = 0
    while (1 << c) < count and (rank & ((1 << (c + 1)) - 1)) == 0 and (rank ^ (1 << c)) < count:
        c += 1
    return c


def _fanout_groups(slot, down):
    up = EXPERT_UP[slot]
    up_set = set(up)
    others = [r for r in down if r not in up_set]
    # Only the intersection has both a gathered Up packet and a local Down layout.
    roots = [rank for rank in up if rank in down]
    groups = []
    for index, root in enumerate(roots):
        children = others[index :: len(roots)]
        if children:
            if len(children) > 3:
                raise ValueError("FFN fanout exceeds three remote consumers")
            groups.append((root, *children))
    return groups


def _weights(payload):
    cursor = 0
    matrices = []
    for slot in range(4):
        pack = 1 if slot == 3 else 2
        fields = []
        for rows, cols in ((5120, 2304), (5120, 2304), (2304, 5120)):
            size = rows * cols // pack
            fields.append(np.frombuffer(payload, "u1", size, cursor).reshape(rows, cols // pack))
            cursor += size
            size = rows * cols // 32
            fields.append(np.frombuffer(payload, "u1", size, cursor).reshape(cols, rows // 32))
            cursor += size
        matrices.append(fields)
    if cursor != len(payload):
        raise ValueError("FFN weight encoding")
    return matrices


def _activation(plan, slot, inputs, cap, up, packed, owner, sources, pending, batch):
    name = f"{slot}_input"
    size = (cap * 5280 if up else 0) + 8 + (cap * 8 if packed else 0)
    gate = inputs.get("gate")
    if gate is None:
        q, s = inputs["shards"][slot]
        count = len(q)
        if count > cap or len(s) != count or packed:
            raise ValueError("FFN shard capacity or missing Gate origins")
        payload = np.asarray([count], "<u8").tobytes()
        if up:
            payload = (
                np.asarray(q, "u1").tobytes().ljust(cap * 5120, b"\0")
                + np.asarray(s, "u1").tobytes().ljust(cap * 160, b"\0")
                + payload
            )
        if len(payload) != size:
            raise ValueError("FFN activation encoding")
        plan.put(name, payload)
        return False
    members = EXPERT_UP[slot]
    rank = next((r for r in members if gate["owners"][r] == owner), members[0])
    ep = gate["plans"][rank].endpoint("dispatch").slice(0 if up else cap * 5280, size)
    sources[slot] = (batch.view if pending else batch.input)(
        ep.tensor(), child=ep.child, core=ep.core, address=ep.address if pending else None
    )
    if gate["owners"][rank] != owner:
        plan.sizes[name] = size
        return True
    plan.table(f"{slot}_source", 1)
    return False


def _reserve_down(plan, slot, capacity, keep):
    width = DOWN_WIDTHS[slot]
    plan.output(f"{slot}_q", capacity * 2304)
    plan.output(f"{slot}_s", capacity * 72)
    if keep:
        plan.output(f"{slot}_local", capacity * width * 2)
    else:
        plan.sizes[f"{slot}_local"] = capacity * width * 2
    if keep:
        plan.output(f"{slot}_packed", LOCAL_TOKENS * width * 2)


def _write_ffn_tables(  # noqa: PLR0912, PLR0913, PLR0915
    batch, device_ids, owners, plans, sources, capacity, pub_orders, fanout_by_slot, has_inputs, aligned_meta, keep
):
    memories = require_die(batch.worker, device_ids)
    device_order = {device: idx for idx, device in enumerate(sorted(device_ids))}

    def core_rank(child, core):
        return device_order[device_ids[child]] * 30 + core

    def sram_off(child, core, address):
        return address.base - memories[child].get_base_addr(coreid=core).base

    def indices(members, pe=0):
        return struct.pack(f"<{len(members)}I", *(4 * core_rank(*divmod(owners[r], 30)) + pe for r in members))

    def offset(rank, field):
        return sram_off(*divmod(owners[rank], 30), plans[rank].endpoint(field).address)

    transfers = []
    for rank, (plan, views) in enumerate(zip(plans, sources, strict=True)):
        dst_child, dst_core = divmod(owners[rank], 30)
        for slot, view in views.items():
            if f"{slot}_input" in plan.sizes:
                dst_ep = plan.endpoint(f"{slot}_input")
                transfers.append(
                    (view.child, view.core, view.address, 0, dst_child, dst_core, dst_ep.address, 0, dst_ep.nbytes)
                )
            else:
                plan.peers(f"{slot}_source", [view])
    if has_inputs and aligned_meta:
        meta_bytes = 8 + (capacity * 8 if keep else 0)
        r_block = reqs.align_up(3 * meta_bytes, 64)
        r_roots = [EXPERT_UP[sl][0] for sl in range(3)]
        s_root = EXPERT_UP[3][0]
        r_order = [r_roots[0]] + [r for r in range(80) if r != r_roots[0]]
        s_order = [s_root] + [r for r in range(80, 120) if r != s_root]

        rg_indices = indices(r_roots, 0)
        rg_bufs = []
        for sl, r in enumerate(r_roots):
            src_view = sources[r][sl]
            src_off = sram_off(src_view.child, src_view.core, src_view.address) + capacity * 5280
            _, cnt = reqs.gather_requirements(3, sl, meta_bytes)
            dst_off = offset(r, "input_notify") + 128 + r_block if sl == 0 else 0
            dst_bytes = 3 * meta_bytes if sl == 0 else 0
            rg_bufs.append(
                reqs.pack_buffer(
                    src_off, meta_bytes, dst_off, dst_bytes, 0, 0, offset(r, "input_notify") if cnt else 0, cnt
                )
            )

        rb_indices = indices(r_order, 0)
        rb_bufs = []
        for l_rank, r in enumerate(r_order):
            _, cnt = reqs.broadcast_requirements(80, l_rank, 3 * meta_bytes)
            src_off = offset(r, "input_notify") + 128 + r_block if l_rank == 0 else 0
            src_bytes = 3 * meta_bytes if l_rank == 0 else 0
            dst_off = offset(r, "input_notify") + 128
            rb_bufs.append(
                reqs.pack_buffer(
                    src_off,
                    src_bytes,
                    dst_off,
                    3 * meta_bytes,
                    0,
                    0,
                    offset(r, "input_notify") + 32 if cnt else 0,
                    cnt,
                )
            )

        sb_indices = indices(s_order, 0)
        sb_bufs = []
        for l_rank, r in enumerate(s_order):
            _, cnt = reqs.broadcast_requirements(40, l_rank, meta_bytes)
            if l_rank == 0:
                src_view = sources[r][3]
                src_off = sram_off(src_view.child, src_view.core, src_view.address) + capacity * 5280
                src_bytes = meta_bytes
                dst_off = offset(r, "input_notify") + 128
            else:
                src_off, src_bytes = 0, 0
                dst_off = offset(r, "3_input") if "3_input" in plans[r].sizes else offset(r, "input_notify") + 128
            sb_bufs.append(
                reqs.pack_buffer(
                    src_off, src_bytes, dst_off, meta_bytes, 0, 0, offset(r, "input_notify") + 48 if cnt else 0, cnt
                )
            )

        shared_tables = rg_indices + b"".join(rg_bufs) + rb_indices + b"".join(rb_bufs) + sb_indices + b"".join(sb_bufs)
        for rank, plan in enumerate(plans):
            in_rg = int(rank in r_roots)
            in_rb = int(rank < 80)
            in_sb = int(rank >= 80)
            r_copy_mask = 0
            slot_in_off = [0, 0, 0, 0]
            for sl in range(3):
                if f"{sl}_input" in plan.sizes:
                    r_copy_mask |= 1 << sl
                    slot_in_off[sl] = plan.offsets[f"{sl}_input"]
            r_dst_off = plan.offsets["input_notify"] + 128 if in_rb else 0
            header = struct.pack("<12I", 1, meta_bytes, in_rg, in_rb, in_sb, r_copy_mask, 0, r_dst_off, *slot_in_off)
            plan.write_input("input_plan", header + shared_tables)
    elif has_inputs:
        all_slots = [(c, k) for c in range(4) for k in range(30)]
        ordered = sorted(all_slots, key=lambda s: (device_ids[s[0]], s[1]))
        all_ranks = {s: i for i, s in enumerate(ordered)}
        all_bases = {(c, k): memories[c].get_base_addr(coreid=k).base for c, k in all_slots}
        notify_addrs = {divmod(owners[r], 30): plans[r].endpoint("input_notify").address for r in range(len(plans))}
        in_sends = {s: [] for s in all_slots}
        in_bytes = dict.fromkeys(all_slots, 0)
        for sc, sk, src_a, delta, dc, dk, dst_a, off, sz in transfers:
            if not sz:
                continue
            src, dst = (sc, sk), (dc, dk)
            cnt = notify_addrs[dst].base - all_bases[dst] if src != dst else 0
            if src != dst:
                in_bytes[dst] += sz
            in_sends[src].append(
                (all_ranks[dst], src_a.base - all_bases[src] + delta, dst_a.base - all_bases[dst] + off, sz, cnt)
            )
        for owner, plan in zip(owners, plans, strict=True):
            s = divmod(owner, 30)
            no = notify_addrs[s].base - all_bases[s] if in_bytes[s] else 0
            payload = struct.pack("<4I", 0, len(in_sends[s]), no, in_bytes[s]) + b"".join(
                struct.pack("<5I", *x) for x in in_sends[s]
            )
            plan.write_input("input_plan", payload.ljust(plan.sizes["input_plan"], b"\0"))

    for slot, (up, (down, pub_order), fanouts) in enumerate(zip(EXPERT_UP, pub_orders, fanout_by_slot, strict=True)):
        up_width = 2304 // len(up)
        for name, width, start in (("q", up_width, 0), ("s", up_width // 32, capacity * up_width)):
            size = capacity * width
            table = indices(up, 0) + b"".join(
                struct.pack(
                    "<8I",
                    offset(r, "hidden") + start,
                    size,
                    offset(r, f"up_stage_{name}"),
                    len(up) * size,
                    0,
                    0,
                    offset(r, f"up_notify_{name}"),
                    (len(up) - 1).bit_length(),
                )
                for r in up
            )
            for r in up:
                plans[r].write_input(f"up_lanes_{name}", table)

        q_cap = capacity * 2304
        s_cap = capacity * 72
        for members in fanouts:
            q_bufs = []
            s_bufs = []
            for idx, r in enumerate(members):
                _, cnt = reqs.broadcast_requirements(len(members), idx, q_cap)
                if idx == 0:
                    q_bufs.append(
                        reqs.pack_buffer(offset(r, f"{slot}_q"), q_cap, offset(r, "up_stage_q"), q_cap, 0, 0, 0, 0)
                    )
                    s_bufs.append(
                        reqs.pack_buffer(offset(r, f"{slot}_s"), s_cap, offset(r, "up_stage_s"), s_cap, 0, 0, 0, 0)
                    )
                else:
                    n_off = offset(r, f"{slot}_fanout_notify")
                    q_bufs.append(reqs.pack_buffer(0, 0, offset(r, f"{slot}_q"), q_cap, 0, 0, n_off, cnt))
                    s_bufs.append(reqs.pack_buffer(0, 0, offset(r, f"{slot}_s"), s_cap, 0, 0, n_off + 8, cnt))
            payload_fanout = struct.pack("<I", len(members)) + indices(members) + b"".join(q_bufs) + b"".join(s_bufs)
            for r in members:
                plans[r].write_input(f"{slot}_fanout_lanes", payload_fanout)

        pub_width = DOWN_WIDTHS[slot] * 2
        pub_cap = capacity * pub_width
        pub_bufs = []
        for idx, r in enumerate(pub_order):
            scr, cnt = reqs.gather_requirements(len(down), idx, pub_cap)
            dst_off = offset(r, f"{slot}_pub_stage") if idx == 0 else 0
            dst_bytes = len(down) * pub_cap if idx == 0 else 0
            scr_off = offset(r, f"{slot}_pub_scratch") if scr else 0
            n_off = offset(r, f"{slot}_pub_notify") if cnt else 0
            pub_bufs.append(
                reqs.pack_buffer(offset(r, f"{slot}_local"), pub_cap, dst_off, dst_bytes, scr_off, scr, n_off, cnt)
            )
        columns = struct.pack(f"<{len(down)}I", *(down.index(r) for r in pub_order))
        pub_payload = indices(pub_order) + b"".join(pub_bufs) + columns
        for r in down:
            plans[r].write_input(f"{slot}_pub_lanes", pub_payload)


def _plan_ffn_slot(slot, up, group, matrices, plans, state, inputs, cfg, batch):
    words, sources, owners, remote_state = state
    capacity, keep, pending = cfg
    down = sorted(group) if keep else group
    pack = 1 if slot == 3 else 2
    gw, gs, uw, us, dw, ds = matrices[slot]
    root = group[0]
    root_idx = down.index(root)
    pub_order = tuple(down[(root_idx + k) % len(down)] for k in range(len(down)))
    fanouts = _fanout_groups(slot, down)
    for rank in sorted(set(up) | set(down)):
        plan = plans[rank]
        if _activation(
            plan, slot, inputs, capacity, rank in up, keep and rank in down, owners[rank], sources[rank], pending, batch
        ):
            src_view = sources[rank][slot]
            remote_state[30 * src_view.child + src_view.core] += 1
        if rank in up:
            words[rank] |= (slot + 1) << 8
            width = 2304 // len(up)
            first = up.index(rank) * width
            for key, w, s in (("gate", gw, gs), ("up", uw, us)):
                plan.put(key + "_w", w[:, first // pack : (first + width) // pack].tobytes())
                plan.put(key + "_s", s[first : first + width].tobytes())
            plan.sizes["hidden"] = capacity * (width + width // 32)
            plan.sizes["up_stage_q"] = capacity * 2304
            plan.sizes["up_stage_s"] = capacity * 72
            plan.notification("up_notify_q", 64)
            plan.notification("up_notify_s", 64)
            plan.deferred_input("up_lanes_q", len(up) * 36)
            plan.deferred_input("up_lanes_s", len(up) * 36)
        if rank in down:
            width = DOWN_WIDTHS[slot]
            first = down.index(rank) * width
            plan.put(f"{slot}_w", dw[:, first // pack : (first + width) // pack].tobytes())
            plan.put(f"{slot}_ws", ds[first : first + width].tobytes())
            _reserve_down(plan, slot, capacity, keep)
            plan.deferred_input(f"{slot}_pub_lanes", len(down) * 40)
            plan.notification(f"{slot}_pub_notify", 64)
    for idx, rank in enumerate(pub_order):
        scr, _ = reqs.gather_requirements(len(down), idx, capacity * DOWN_WIDTHS[slot] * 2)
        if scr:
            plans[rank].sizes[f"{slot}_pub_scratch"] = scr
    for members in fanouts:
        for rank in members:
            plans[rank].deferred_input(f"{slot}_fanout_lanes", 4 + len(members) * 68)
            plans[rank].notification(f"{slot}_fanout_notify", 64)
    plans[root].output(f"{slot}_output", capacity * 10240)
    plans[root].sizes[f"{slot}_pub_stage"] = capacity * 10240
    if inputs.get("gate") is None or slot == 3:
        rows = 8 if inputs.get("gate") is not None else len(inputs["shards"][slot][0])
        for rank in down:
            for key, width in (("q", 2304), ("s", 72)):
                plans[rank].initialize_range(f"{slot}_{key}", rows * width, bytes((capacity - rows) * width))
        plans[root].initialize_range(f"{slot}_output", rows * 10240, bytes((capacity - rows) * 10240))
    return (down, pub_order), fanouts


def prepare(batch, inputs, payload, capacity, device_ids, placement, pending):
    if type(capacity) is not int or capacity <= 0 or capacity % 8:
        raise ValueError("FFN requires positive multiple-of-eight capacity")
    if inputs.get("gate") is not None and tuple(device_ids) != inputs["gate"]["device_ids"]:
        raise ValueError("Gate belongs to another Device mapping")
    owners = tuple(
        30 * c + k
        for c, k, _ in balanced_expert_placement(
            device_ids, placement=placement, remapped=inputs.get("options", {}).get("remapped", False)
        )
    )
    keep = bool(inputs.get("keep_down_shards", False))
    matrices = _weights(payload)
    plans = tuple(Frame(FIELDS) for _ in owners)
    sources = [{} for _ in owners]
    words = list(owners)
    remote_state = Counter()
    fanout_by_slot, pub_orders = [], []
    for slot, (up, group) in enumerate(zip(EXPERT_UP, DOWN_GROUPS, strict=True)):
        pub_info, fanouts = _plan_ffn_slot(
            slot,
            up,
            group,
            matrices,
            plans,
            (words, sources, owners, remote_state),
            inputs,
            (capacity, keep, pending),
            batch,
        )
        pub_orders.append(pub_info)
        fanout_by_slot.append(fanouts)
    gate = inputs.get("gate")
    aligned_meta = (
        gate is not None and bool(remote_state) and all(gate["owners"][r] == owners[r] for up in EXPERT_UP for r in up)
    )
    if remote_state:
        if aligned_meta:
            meta_bytes = 8 + (capacity * 8 if keep else 0)
            r_block = reqs.align_up(3 * meta_bytes, 64)
            s_block = reqs.align_up(meta_bytes, 64)
            r_root0 = EXPERT_UP[0][0]
            for rank, plan in enumerate(plans):
                plan.deferred_input("input_plan", 4476)
                if rank == r_root0:
                    plan.notification("input_notify", 128 + 2 * r_block)
                elif rank < 80:
                    plan.notification("input_notify", 128 + r_block)
                else:
                    plan.notification("input_notify", 128 + s_block)
        else:
            for owner, plan in zip(owners, plans, strict=True):
                plan.deferred_input("input_plan", 16 + 20 * remote_state[owner])
                plan.notification("input_notify", 64)
    result, static = reserve(batch, device_ids, owners, plans)
    _write_ffn_tables(
        batch,
        device_ids,
        owners,
        plans,
        sources,
        capacity,
        pub_orders,
        fanout_by_slot,
        bool(remote_state),
        aligned_meta,
        keep,
    )
    static.retain(result["cleanup"])
    result.update(capacity=capacity, keep_down_shards=keep, words=words, sources=sources)
    return result


HIDDEN_OWNERS = 80
WIDTH = 64
X_BYTES = LOCAL_TOKENS * 4 * WIDTH * 2
MIX_BYTES = LOCAL_TOKENS * 4 * 4
REMOTE_BYTES = LOCAL_TOKENS * 3 * WIDTH * 2
COEFFICIENT_SCRATCH = 4 * 24 * 4
SHARED_SCRATCH = LOCAL_TOKENS * WIDTH * 2
COMBINE_FRAME_BYTES = X_BYTES + MIX_BYTES + SHARED_SCRATCH
TABLE_BYTES = (4 + LOCAL_TOKENS + 3) * ENDPOINT_BYTES


@dataclass
class CombineBinding:
    batch: object
    arguments: tuple
    outputs: dict
    cleanup: ExitStack
    image: storage.Image
    writes: tuple
    original: tuple = field(init=False, repr=False)

    def _signature(self):
        return (
            self.batch,
            tuple(storage.arguments(args) for args in self.arguments),
            tuple(self.outputs.items()),
            self.image,
            self.writes,
        )

    def __post_init__(self):
        self.original = self._signature()

    def validate(self):
        if self.original != self._signature():
            raise ValueError("Combine arguments or output owners changed after preparation")
        self.image.require(self.batch.worker, 0)
        storage.preflight(self.batch.worker, self.writes)


def _combine_sources(experts, routes, mixed, devices):
    def checked(name, endpoints, count, size):
        if len(endpoints) != count or any(
            not isinstance(ep, Endpoint) or ep.nbytes != size or ep.device_id != devices[ep.child] for ep in endpoints
        ):
            raise ValueError(f"invalid Combine owner or extent for {name}")
        return endpoints

    packed = [
        checked(
            f"packed slot {i}", experts[f"slot{i}_result"], HIDDEN_OWNERS * WIDTH // stride, LOCAL_TOKENS * stride * 2
        )
        for i, stride in enumerate(DOWN_WIDTHS)
    ]
    selection = checked("selection", routes["selection"], LOCAL_TOKENS, 48)
    roots = checked("selection replicas", routes["selection_replicas"], 3, LOCAL_TOKENS * 48)
    post_z = checked("post_z", mixed["post_z"], HIDDEN_OWNERS, X_BYTES)
    coefficients = checked("ffn_coeff", mixed["ffn_coeff"], HIDDEN_OWNERS, LOCAL_TOKENS * 24 * 4)
    selected = {(ep.child, ep.core): ep for ep in roots}
    local_coeff = {(ep.child, ep.core): ep for ep in coefficients}
    if len(selected) != len(roots) or len(local_coeff) != HIDDEN_OWNERS:
        raise ValueError("duplicate Combine replica owner")

    sources = []
    for rank in range(HIDDEN_OWNERS):
        site = rank % 4, rank // 4
        # Gate roots gather all eight tokens. HC FFN finalizes identical AllReduce coefficients on every HC site.
        records = tuple(
            ep if site == (ep.child, ep.core) or site not in selected else selected[site].slice(48 * t, 48)
            for t, ep in enumerate(selection)
        )
        rows = tuple(slot[rank * WIDTH // stride] for slot, stride in zip(packed, DOWN_WIDTHS, strict=True))
        sources.append((*rows, *records, post_z[rank], local_coeff.get(site, coefficients[rank])))
    return sources


def _view(batch, ep, shape=None, dtype=DataType.UINT8, *, borrowed=False):
    operand = (batch.input if borrowed else batch.view)(
        ep.tensor(shapes=shape, dtype=dtype), child=ep.child, core=ep.core, address=None if borrowed else ep.address
    )
    if operand.device != ep.device_id:
        raise ValueError("Combine Device differs from actual Worker mapping")
    return operand


def _ep_inputs(batch, remote, devices):
    if len(remote) != HIDDEN_OWNERS:
        raise ValueError("Combine requires 80 EP return shards")
    if all(isinstance(shard, bytes) and len(shard) == REMOTE_BYTES for shard in remote):
        return None
    views = []
    for ep in remote:
        if not isinstance(ep, Endpoint) or ep.nbytes != REMOTE_BYTES or ep.device_id != devices[ep.child]:
            raise ValueError("invalid Combine EP return endpoint")
        views.append(_view(batch, ep, (LOCAL_TOKENS, 3, WIDTH), DataType.BFLOAT16, borrowed=True))
        image = storage.Image(batch.worker, (storage.region("Combine EP return", ep.address, ep.nbytes),))
        batch.callback(image.close)
        image.retain(batch.worker, batch)
    return views


def _combine_landing_plans(sources, ep_inputs):
    def align64(n):
        return (n + 63) & ~63

    landing_plans, lengths, sel_offsets = [], [], []
    for rank, fields in enumerate(sources):
        site = rank % 4, rank // 4
        cursor = align64(X_BYTES + MIX_BYTES)
        slots = []
        sel_off = None
        for index, ep in enumerate(fields):
            if 4 <= index < 4 + LOCAL_TOKENS:
                if sel_off is None:
                    sel_off = cursor
                    cursor = align64(cursor + LOCAL_TOKENS * 48)
                slots.append((sel_off + (index - 4) * 48, 48))
            elif (ep.child, ep.core) == site:
                slots.append(None)
            else:
                size = LOCAL_TOKENS * WIDTH * 2 if index == 3 else ep.nbytes
                slots.append((cursor, size))
                cursor = align64(cursor + size)
        if ep_inputs is not None and (ep_inputs[rank].child, ep_inputs[rank].core) != site:
            slots.append((cursor, REMOTE_BYTES))
            cursor = align64(cursor + REMOTE_BYTES)
        else:
            slots.append(None)
        landing_plans.append(slots)
        lengths.append(cursor)
        sel_offsets.append(sel_off)
    return landing_plans, lengths, sel_offsets


def bind_combine(batch, experts, routes, mixed, remote, device_ids, group_id):  # noqa: PLR0912, PLR0915
    if type(group_id) is not int or group_id not in range(8):
        raise ValueError("Combine requires a valid full-die Group")
    devices = tuple(device_ids)
    memories = require_die(batch.worker, devices)
    sources = _combine_sources(experts, routes, mixed, devices)
    ep_inputs = _ep_inputs(batch, remote, devices)
    landing_plans, lengths, sel_offsets = _combine_landing_plans(sources, ep_inputs)
    sizes = [n + TABLE_BYTES + (REMOTE_BYTES if ep_inputs is None else 0) for n in lengths]
    windows, cleanup = allocate_frames(
        batch, memories, [range(HIDDEN_OWNERS // 4)] * 4, [sizes[child::4] for child in range(4)]
    )
    calls = tuple(TaskArgs() for _ in devices)
    outputs = {"x": [], "pre_mix": []}
    stable, writes, transfers = [], [], []
    sel_dst_addrs = {}
    for rank, (fields, landings, sel_off) in enumerate(zip(sources, landing_plans, sel_offsets, strict=True)):
        child, core = rank % 4, rank // 4
        address = windows[child][core]
        sel_dst_addrs[child, core] = address + sel_off
        arena = Endpoint(address, sizes[rank], child, core, devices[child])
        frame = _view(batch, arena.slice(0, lengths[rank]))
        batch.output(frame)
        writes.append(storage.region("Combine frame", address, frame.nbytes))
        outputs["x"].append(arena.slice(0, X_BYTES))
        outputs["pre_mix"].append(arena.slice(X_BYTES, MIX_BYTES))
        local_views = []
        for idx, (ep, slot) in enumerate(zip(fields, landings[:-1], strict=True)):
            if slot is None:
                shape = (
                    (LOCAL_TOKENS, DOWN_WIDTHS[idx])
                    if idx < 4
                    else (
                        None
                        if idx < 4 + LOCAL_TOKENS
                        else ((LOCAL_TOKENS, 4, WIDTH) if idx == 12 else (LOCAL_TOKENS, 24))
                    )
                )
                dtype = (
                    DataType.BFLOAT16 if idx < 4 or idx == 12 else (DataType.UINT8 if idx < 12 else DataType.FLOAT32)
                )
                local_views.append(_view(batch, ep, shape, dtype))
            else:
                off, nbytes = slot
                if 4 <= idx < 4 + LOCAL_TOKENS:
                    pass
                elif idx == 3:
                    # Each pair of hidden owners shares a [tokens, 2 * WIDTH] BF16 source.
                    stride = WIDTH * 2
                    for token in range(LOCAL_TOKENS):
                        start = (2 * token + rank % 2) * stride
                        transfers.append(
                            (ep.child, ep.core, ep.address, start, child, core, address, off + token * stride, stride)
                        )
                else:
                    transfers.append((ep.child, ep.core, ep.address, 0, child, core, address, off, nbytes))
                local_views.append(_view(batch, arena.slice(off, nbytes)))
        if ep_inputs is None:
            ep = arena.slice(frame.nbytes, REMOTE_BYTES)
            expert = _view(batch, ep, (LOCAL_TOKENS, 3, WIDTH), DataType.BFLOAT16)
            batch.input(expert, data=remote[rank])
        elif landings[-1] is None:
            expert = ep_inputs[rank]
        else:
            off, nbytes = landings[-1]
            # Borrowed operands omit the writable address. The original endpoint retains its SRAM base.
            src_ep = remote[rank]
            transfers.append((src_ep.child, src_ep.core, src_ep.address, 0, child, core, address, off, nbytes))
            expert = _view(batch, arena.slice(off, nbytes))
        local_views.append(expert)
        table = _view(batch, arena.slice(arena.nbytes - TABLE_BYTES, TABLE_BYTES))
        peers = prepare_sram_peers(batch, name="Combine", sources=tuple(local_views), targets=(table,))
        stable.append(storage.region("Combine static", address + frame.nbytes, arena.nbytes - frame.nbytes))
        calls[child].add_tensor(frame.tensor, TensorArgType.INOUT)
        calls[child].add_tensor(peers.endpoints[0], TensorArgType.INPUT)

    all_slots = tuple((c, k) for c in range(4) for k in range(30))
    all_ordered = sorted(all_slots, key=lambda s: (devices[s[0]], s[1]))
    all_ranks = {s: i for i, s in enumerate(all_ordered)}
    all_bases = {(c, k): memories[c].get_base_addr(coreid=k).base for c, k in all_slots}

    sel_root_ep = routes["selection_replicas"][0]
    sel_root_site = (sel_root_ep.child, sel_root_ep.core)
    hidden_sites = [(rank % 4, rank // 4) for rank in range(HIDDEN_OWNERS)]
    if sel_root_site in sel_dst_addrs:
        bcast_sites = [sel_root_site] + [s for s in hidden_sites if s != sel_root_site]
    else:
        bcast_sites = [sel_root_site, *hidden_sites]
    bcast_set = set(bcast_sites)
    sel_plan_bytes = reqs.align_up(8 + 81 * 4 + 81 * 32, 64)

    outgoing = Counter((t[0], t[1]) for t in transfers if t[-1])
    a2a_lengths = {s: reqs.align_up(16 + 20 * outgoing[s], 64) for s in all_slots}
    plan_lengths = {s: a2a_lengths[s] + (sel_plan_bytes if s in bcast_set else 0) for s in all_slots}
    ws_lengths = {
        s: 64 + (64 if s in bcast_set else 0) + (384 if s == sel_root_site and s not in sel_dst_addrs else 0)
        for s in all_slots
    }
    plan_rows = tuple(tuple(range(30)) for _ in range(4))
    plan_sizes = tuple(tuple(plan_lengths[c, k] + ws_lengths[c, k] for k in range(30)) for c in range(4))
    plan_wins, plan_cleanup = allocate_frames(batch, memories, plan_rows, plan_sizes)
    addrs = {(c, k): plan_wins[c][k] for c in range(4) for k in range(30)}
    notify = {s: addrs[s] + plan_lengths[s] for s in all_slots}
    c_sends = {s: [] for s in all_slots}
    c_bytes = dict.fromkeys(all_slots, 0)
    for sc, sk, src_a, delta, dc, dk, dst_a, off, sz in transfers:
        if not sz:
            continue
        src, dst = (sc, sk), (dc, dk)
        cnt = notify[dst].base - all_bases[dst] if src != dst else 0
        if src != dst:
            c_bytes[dst] += sz
        c_sends[src].append(
            (all_ranks[dst], src_a.base - all_bases[src] + delta, dst_a.base - all_bases[dst] + off, sz, cnt)
        )

    bcast_n = len(bcast_sites)
    bcast_indices = [4 * all_ranks[s] for s in bcast_sites] + [0] * (81 - bcast_n)
    bcast_bufs = []
    for idx, s in enumerate(bcast_sites):
        _, cnt = reqs.broadcast_requirements(bcast_n, idx, LOCAL_TOKENS * 48)
        if idx == 0:
            src_off = sel_root_ep.address.base - all_bases[s]
            src_bytes = LOCAL_TOKENS * 48
            if s in sel_dst_addrs:
                dst_off = sel_dst_addrs[s].base - all_bases[s]
            else:
                dst_off = (notify[s] + 128).base - all_bases[s]
            n_off = 0
        else:
            src_off, src_bytes = 0, 0
            dst_off = sel_dst_addrs[s].base - all_bases[s]
            n_off = (notify[s] + 64).base - all_bases[s]
        bcast_bufs.append(reqs.pack_buffer(src_off, src_bytes, dst_off, LOCAL_TOKENS * 48, 0, 0, n_off, cnt))
    bcast_bufs.extend([bytes(32)] * (81 - bcast_n))
    sel_bcast_payload = (struct.pack("<2I81I", 1, bcast_n, *bcast_indices) + b"".join(bcast_bufs)).ljust(
        sel_plan_bytes, b"\0"
    )

    plan_init = FrameInputs(batch)
    plans = []
    for c in range(4):
        plans.append([])
        for k in range(30):
            s = (c, k)
            n, ws, a, cnt_a = plan_lengths[s], ws_lengths[s], addrs[s], notify[s]
            no = cnt_a.base - all_bases[s] if c_bytes[s] else 0
            sel_off = a2a_lengths[s] if s in bcast_set else 0
            a2a_part = (
                struct.pack("<4I", len(c_sends[s]), no, c_bytes[s], sel_off)
                + b"".join(struct.pack("<5I", *x) for x in c_sends[s])
            ).ljust(a2a_lengths[s], b"\0")
            payload = a2a_part + (sel_bcast_payload if s in bcast_set else b"")
            plan_init.write(batch.view(a.tensor((n,), DataType.UINT8), address=a, child=c, core=k), payload)
            batch.workspace(batch.view(cnt_a.tensor((ws,), DataType.UINT8), address=cnt_a, child=c, core=k), data=0)
            plans[c].append(a.tensor((n + ws,), DataType.UINT8))
    plan_init.retain(plan_cleanup)
    cleanup.callback(plan_cleanup.pop_all().close)
    for child, args in enumerate(calls):
        for plan in plans[child]:
            args.add_tensor(plan, TensorArgType.INPUT)
        for scalar in (child, *devices, group_id):
            args.add_scalar(scalar)
    image = storage.Image(batch.worker, stable, batch=batch)
    storage.activate_batch(batch, (image,))
    return CombineBinding(batch, calls, {k: tuple(v) for k, v in outputs.items()}, cleanup, image, tuple(writes))
