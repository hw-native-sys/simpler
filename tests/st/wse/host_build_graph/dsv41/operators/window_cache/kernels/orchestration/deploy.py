# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Bind native cache sources and reserve pending SRAM windows."""

import struct

import numpy as np
from simpler.task_interface import DataType, TaskArgs, TensorArgType

from .....common import collective_reqs as reqs
from .....common.deployment import (
    FA_GROUPS,
    FrameInputs,
    allocate_frames,
    core_lists,
    pack_core_list,
    require_die,
)
from .....common.host_binding import tensor_endpoint as endpoint
from .layout import ARENA_BYTES, FIELDS, WINDOW_BYTES

SPECS = {
    "kv_sum": ((8, 512), DataType.FLOAT32),
    "rotation": ((8, 32, 2), DataType.FLOAT32),
    "gamma": ((512,), DataType.BFLOAT16),
    "slots": ((8,), DataType.UINT32),
    "window": ((256, 544), DataType.UINT8),
}


def _sources(batch, inputs, placement):
    resident = {}
    sizes = ARENA_BYTES
    for name in ("kv_sum", "rotation"):
        value = inputs[name]
        if not isinstance(value, dict):
            sizes += inputs[name].nbytes
            continue
        shape, dtype = SPECS[name]
        for rank in range(32):
            child = rank % 4
            core = placement[child][rank // 4]
            if "operands" in value:
                operand = value["operands"][child][core]
                batch.indirect_input(operand)
            else:
                source = (
                    value["windows"][child][core]
                    if "windows" in value
                    else value["endpoints"][rank].tensor(shapes=shape, dtype=dtype)
                )
                operand = batch.input(source, child=child, core=core)
            if (operand.child, operand.core, tuple(operand.tensor.shapes), DataType(operand.tensor.dtype)) != (
                child,
                core,
                shape,
                dtype,
            ) or not operand.contiguous:
                raise ValueError("cache requires local contiguous KV and rotation replicas")
            resident[name, rank] = operand.tensor
    return resident, sizes


def prepare(batch, inputs, *, device_ids, cores, group_id, rms_epsilon):  # noqa: PLR0912, PLR0915
    worker = batch.worker
    devices = tuple(device_ids)
    memories = require_die(worker, devices)
    placement = core_lists(cores, 8, first_core=20)
    if type(group_id) is not int or not 0 <= group_id < 8:
        raise ValueError("cache Group ID must be in [0, 8)")
    epsilon = np.float32(rms_epsilon)
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("cache RMS epsilon must be finite and positive")
    resident, sizes = _sources(batch, inputs, placement)
    frames, cleanup = allocate_frames(batch, memories, placement, sizes)
    static = FrameInputs(batch)
    allocations = tuple(dict(zip(row, frame, strict=True)) for row, frame in zip(placement, frames, strict=True))
    bound = [dict(kv_sum=[], rotation=[], gamma=[]) for _ in devices]
    shards = []
    for rank in range(32):
        child = rank % 4
        core = placement[child][rank // 4]
        base = allocations[child][core]
        shard = batch.view(base.tensor((136,), DataType.UINT8), address=base, child=child, core=core)
        batch.output(shard)
        shards.append(shard)
        cursor = ARENA_BYTES
        for name in bound[child]:
            if (name, rank) in resident:
                bound[child][name].append(resident[name, rank])
                continue
            data = inputs[name]
            start = base + cursor
            if name == "gamma":
                data = data[128 * child : 128 * (child + 1)]
                start = base + FIELDS["gamma"][0]
            else:
                cursor += data.nbytes
            tensor = start.tensor(data.shape, SPECS[name][1])
            static.write(batch.view(tensor, address=start, child=child, core=core), data.tobytes())
            bound[child][name].append(tensor)
    receivers = tuple(tuple(core for core in range(30) if core % 3 != 2) for _ in devices)
    replicas, release = allocate_frames(batch, memories, receivers, WINDOW_BYTES)
    cleanup.callback(release.pop_all().close)
    windows = [{} for _ in devices]
    # Every reader shares this exact initial image and ordered update stream.
    initial = inputs["window"].tobytes()
    updates_bytes = inputs["slots"].tobytes()
    written = np.frombuffer(updates_bytes, "<u4").tolist()
    updates = sorted(set(written))
    for child, row in enumerate(receivers):
        for core, base in zip(row, replicas[child], strict=True):
            windows[child][core] = batch.view(
                base.tensor((256, 544), DataType.UINT8), address=base, child=child, core=core
            )
            first = 0
            for last in (*updates, 256):
                if last > first:
                    start = base + first * 544
                    target = batch.view(
                        start.tensor((last - first, 544), DataType.UINT8), address=start, child=child, core=core
                    )
                    static.write(target, initial[first * 544 : last * 544])
                if last < 256:
                    start = base + last * 544
                    batch.output(
                        batch.view(start.tensor((544,), DataType.UINT8), address=start, child=child, core=core)
                    )
                first = last + 1
    static.retain(cleanup)
    # K221: 4x gather(8, 136 B) -> allgather(4, 1088 B) -> 4x broadcast(20 or 21, 4352 B)
    slots = tuple((c, k) for c in range(4) for k in range(30))
    ordered = sorted(slots, key=lambda s: (devices[s[0]], s[1]))
    pe0 = {s: 4 * i for i, s in enumerate(ordered)}
    win_bases = {(c, k): memories[c].get_base_addr(coreid=k).base for c, k in slots}
    dedup_writes = [(t, written[t]) for t in range(8) if written[t] not in written[t + 1 :]]

    gather_groups = {}
    gather_tok_maps = {}
    reps = {}
    bcast_groups = {}
    for c in range(4):
        fa_list = [(c, k) for k in receivers[c]]
        fa_set = set(fa_list)
        writers_c = [(c, placement[c][t], t) for t in range(8)]
        rep_idx = next((idx for idx, w in enumerate(writers_c) if (w[0], w[1]) in fa_set), 0)
        ordered_w = [writers_c[rep_idx]] + [w for idx, w in enumerate(writers_c) if idx != rep_idx]
        gather_groups[c] = [(w[0], w[1]) for w in ordered_w]
        gather_tok_maps[c] = bytes(w[2] for w in ordered_w)
        rep = (ordered_w[0][0], ordered_w[0][1])
        reps[c] = rep
        if rep in fa_set:
            bcast_groups[c] = [rep] + [s for s in fa_list if s != rep]
        else:
            bcast_groups[c] = [rep, *fa_list]

    site_gather = {s: (c, r_idx) for c, members in gather_groups.items() for r_idx, s in enumerate(members)}
    site_rep = {rep: c for c, rep in reps.items()}
    site_bcast = {s: (c, b_rank) for c, members in bcast_groups.items() for b_rank, s in enumerate(members)}

    header_bytes = reqs.align_up(1280, 64)
    ws_layout = {}
    notify_layout = {}
    total_sizes = {}
    for s in slots:
        ws_cursor = header_bytes
        gd_rel = ag_src_rel = ag_dst_rel = b_src_rel = b_dst_rel = g_scr_rel = g_scr_bytes = 0
        g_cnt = ag_cnt = b_cnt = 0
        if s in site_gather:
            _, g_rank = site_gather[s]
            g_scr_bytes, g_cnt = reqs.gather_requirements(8, g_rank, 136)
            if g_scr_bytes:
                g_scr_rel = ws_cursor
                ws_cursor = reqs.align_up(ws_cursor + g_scr_bytes, 64)
        if s in site_rep:
            gd_rel = ws_cursor
            ws_cursor = reqs.align_up(ws_cursor + 1088, 64)
            ag_src_rel = ws_cursor
            ws_cursor = reqs.align_up(ws_cursor + 1088, 64)
            ag_dst_rel = ws_cursor
            ws_cursor = reqs.align_up(ws_cursor + 4352, 64)
            b_src_rel = ws_cursor
            ws_cursor = reqs.align_up(ws_cursor + 4352, 64)
            b_dst_rel = ag_dst_rel
            _, ag_cnt = reqs.allgather_requirements(4, site_rep[s], 1088)
        elif s in site_bcast:
            b_dst_rel = ws_cursor
            ws_cursor = reqs.align_up(ws_cursor + 4352, 64)
        if s in site_bcast:
            c_b, b_rank = site_bcast[s]
            _, b_cnt = reqs.broadcast_requirements(len(bcast_groups[c_b]), b_rank, 4352)
        ws_len = ws_cursor - header_bytes
        n_cursor = ws_cursor
        g_n_rel = ag_n_rel = b_n_rel = 0
        if g_cnt:
            g_n_rel = n_cursor
            n_cursor = reqs.align_up(n_cursor + reqs.counter_bytes(g_cnt), 64)
        if ag_cnt:
            ag_n_rel = n_cursor
            n_cursor = reqs.align_up(n_cursor + reqs.counter_bytes(ag_cnt), 64)
        if b_cnt:
            b_n_rel = n_cursor
            n_cursor = reqs.align_up(n_cursor + reqs.counter_bytes(b_cnt), 64)
        n_len = n_cursor - ws_cursor
        ws_layout[s] = (gd_rel, ag_src_rel, ag_dst_rel, b_src_rel, b_dst_rel, g_scr_rel, g_scr_bytes, ws_len)
        notify_layout[s] = (g_n_rel, g_cnt, ag_n_rel, ag_cnt, b_n_rel, b_cnt, ws_cursor, n_len)
        total_sizes[s] = n_cursor

    plan_rows = tuple(tuple(range(30)) for _ in range(4))
    plan_sizes = tuple(tuple(total_sizes[c, k] for k in range(30)) for c in range(4))
    plan_wins, plan_cleanup = allocate_frames(batch, memories, plan_rows, plan_sizes)
    addrs = {(c, k): plan_wins[c][k] for c in range(4) for k in range(30)}

    gather_packed = {}
    for c, members in gather_groups.items():
        idx_b = struct.pack("<8I", *(pe0[m] for m in members))
        bufs_b = []
        for g_rank, m in enumerate(members):
            mc, mk = m
            wb = win_bases[m]
            pb = addrs[m].base - wb
            t_idx = gather_tok_maps[c][g_rank]
            src_off = shards[4 * t_idx + c].address.base - wb
            gd_rel, _, _, _, _, g_scr_rel, g_scr_bytes, _ = ws_layout[m]
            g_n_rel, g_cnt, _, _, _, _, _, _ = notify_layout[m]
            bufs_b.append(
                reqs.pack_buffer(
                    src_off,
                    136,
                    pb + gd_rel if g_rank == 0 else 0,
                    1088 if g_rank == 0 else 0,
                    pb + g_scr_rel if g_scr_bytes else 0,
                    g_scr_bytes,
                    pb + g_n_rel if g_cnt else 0,
                    g_cnt,
                )
            )
        gather_packed[c] = idx_b + b"".join(bufs_b)

    rep_list = [reps[c] for c in range(4)]
    ag_packed = struct.pack("<4I", *(pe0[m] for m in rep_list)) + b"".join(
        reqs.pack_buffer(
            addrs[m].base - win_bases[m] + ws_layout[m][1],
            1088,
            addrs[m].base - win_bases[m] + ws_layout[m][2],
            4352,
            0,
            0,
            addrs[m].base - win_bases[m] + notify_layout[m][2],
            notify_layout[m][3],
        )
        for m in rep_list
    )

    bcast_packed = {}
    for c, members in bcast_groups.items():
        padded_idx = [pe0[m] for m in members] + [0] * (21 - len(members))
        idx_b = struct.pack("<21I", *padded_idx)
        bufs_b = []
        for b_rank, m in enumerate(members):
            wb = win_bases[m]
            pb = addrs[m].base - wb
            _, _, _, b_src_rel, b_dst_rel, _, _, _ = ws_layout[m]
            _, _, _, _, b_n_rel, b_cnt, _, _ = notify_layout[m]
            bufs_b.append(
                reqs.pack_buffer(
                    pb + b_src_rel if b_rank == 0 else 0,
                    4352 if b_rank == 0 else 0,
                    pb + b_dst_rel,
                    4352,
                    0,
                    0,
                    pb + b_n_rel if b_cnt else 0,
                    b_cnt,
                )
            )
        while len(bufs_b) < 21:
            bufs_b.append(bytes(32))
        bcast_packed[c] = (len(members), idx_b + b"".join(bufs_b))

    w_tok_bytes = bytes([t for t, _ in dedup_writes] + [0] * (8 - len(dedup_writes)))
    w_slot_bytes = struct.pack("<8H", *([sl for _, sl in dedup_writes] + [0] * (8 - len(dedup_writes))))
    plan_init = FrameInputs(batch)
    plans = []
    for c in range(4):
        plans.append([])
        for k in range(30):
            s = (c, k)
            a = addrs[s]
            gd_rel, ag_src_rel, ag_dst_rel, b_src_rel, b_dst_rel, _, _, ws_len = ws_layout[s]
            _, _, _, _, _, _, n_start, n_len = notify_layout[s]
            in_g = 1 if s in site_gather else 0
            is_r = 1 if s in site_rep else 0
            in_b = 1 if s in site_bcast else 0
            b_size = bcast_packed[c][0] if in_b else 0
            is_fa = k in windows[c]
            w_cnt = len(dedup_writes) if is_fa else 0
            w_addr = windows[c][k].address.base if is_fa else 0
            g_map = gather_tok_maps[c] if is_r else bytes(8)
            g_blob = gather_packed[c] if in_g else bytes(288)
            ag_blob = ag_packed if is_r else bytes(144)
            b_blob = bcast_packed[c][1] if in_b else bytes(756)
            header = (
                struct.pack(
                    "<10IQ",
                    in_g,
                    is_r,
                    in_b,
                    b_size,
                    gd_rel,
                    ag_src_rel,
                    ag_dst_rel,
                    b_src_rel,
                    b_dst_rel,
                    w_cnt,
                    w_addr,
                )
                + g_map
                + (w_tok_bytes if is_fa else bytes(8))
                + (w_slot_bytes if is_fa else bytes(16))
                + g_blob
                + ag_blob
                + b_blob
            )
            plan_init.write(
                batch.view(a.tensor((header_bytes,), DataType.UINT8), address=a, child=c, core=k),
                header.ljust(header_bytes, b"\0"),
            )
            if ws_len:
                ws_a = a + header_bytes
                batch.workspace(batch.view(ws_a.tensor((ws_len,), DataType.UINT8), address=ws_a, child=c, core=k))
            if n_len:
                n_a = a + n_start
                batch.workspace(batch.view(n_a.tensor((n_len,), DataType.UINT8), address=n_a, child=c, core=k), data=0)
            plans[c].append(a.tensor((total_sizes[s],), DataType.UINT8))
    plan_init.retain(plan_cleanup)
    cleanup.callback(plan_cleanup.pop_all().close)
    outputs = {}
    for name, views, rows, layout in (
        ("shard", [{s.core: s for s in shards[c::4]} for c in range(4)], placement, "cache_rank_4local_plus_child"),
        ("window", windows, receivers, "fa_source_owner_order"),
    ):
        outputs[name] = dict(
            windows=tuple({core: v.tensor for core, v in row.items()} for row in views),
            operands=views,
            cores=rows,
            device_ids=devices,
            layout=layout,
            pending=True,
        )
    outputs["window"]["image"] = (initial, updates_bytes)
    return Binding(
        worker=worker,
        batch=batch,
        cleanup=cleanup,
        allocations=allocations,
        inputs=bound,
        outputs=outputs,
        plans=plans,
        tables=tuple(t for row in plans for t in row),
        device_ids=devices,
        cores=placement,
        group_id=group_id,
        rms_epsilon_bits=epsilon.view("<u4").item(),
    )


class Binding(dict):
    @property
    def input_endpoints(self):
        return {
            name: {
                4 * i + child: endpoint(
                    t,
                    self["worker"].device_memory(worker_id=child),
                    child=child,
                    core=self["cores"][child][i],
                    device_id=self["device_ids"][child],
                )
                for child, row in enumerate(self["inputs"])
                for i, t in enumerate(row[name])
            }
            for name in self["inputs"][0]
        }

    @property
    def output_endpoints(self):
        result = {}
        for name, descriptor in self["outputs"].items():
            if name == "window":
                locations = ((owner, owner // 30, owner % 30) for owner in sorted({x for g in FA_GROUPS for x in g}))
            else:
                locations = ((rank, rank % 4, descriptor["cores"][rank % 4][rank // 4]) for rank in range(32))
            result[name] = {
                rank: endpoint(
                    descriptor["windows"][child][core],
                    memory=self["worker"].device_memory(worker_id=child),
                    child=child,
                    core=core,
                    device_id=self["device_ids"][child],
                )
                for rank, child, core in locations
            }
        return result

    @property
    def outputs(self):
        return self.output_endpoints

    @property
    def inputs(self):
        return self.input_endpoints


def arguments(binding, child):
    args = TaskArgs()
    for name in ("shard", "window"):
        for tensor in binding["outputs"][name]["windows"][child].values():
            args.add_tensor(tensor, TensorArgType.INOUT)
    for values in binding["inputs"][child].values():
        for tensor in values:
            args.add_tensor(tensor, TensorArgType.INPUT)
    for tensor in binding["plans"][child]:
        args.add_tensor(tensor, TensorArgType.INOUT)
    for value in (child, binding["rms_epsilon_bits"], binding["group_id"], *binding["device_ids"]):
        args.add_scalar(value)
    for row in binding["cores"]:
        for value in pack_core_list(row):
            args.add_scalar(value)
    for dependency in binding.get("dependencies", ()):
        args.add_dep(dependency)
    return args
