# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Bind the shared HC, QA, query, KV and window-cache subgraphs."""

import struct
from collections import Counter
from collections.abc import Mapping

from simpler.task_interface import DataType, TaskArgs, TaskHandle, TensorArgType
from simpler.worker import RunHandle

from .....common import collective_reqs as reqs
from .....common.deployment import (
    FA_GROUPS,
    FrameInputs,
    allocate_frames,
    core_lists,
    pack_core_list,
    require_die,
)
from .....common.host_binding import tensor_endpoint
from .....common.orchestration.native_arguments import NativeBindings
from .....common.tensor_transfer import Endpoint
from ....hc_qa.kernels.orchestration import deploy as hc_qa
from ....qa_norm.kernels.orchestration import deploy as qa_norm
from ....window_cache.kernels.orchestration import deploy as window_cache
from ....window_qkv.kernels.orchestration import deploy as window_qkv
from ....window_qkv.kernels.orchestration.layout import FIELDS


def norm_source(norm, ready):
    """Describe rank-ordered resident normalized hidden shards for Indexer weights.

    ``norm`` maps each original logical owner to its native Endpoint in original
    rank order. ``ready`` is the actual producer RunHandle or native TaskHandle;
    binding the descriptor neither waits for completion nor moves any payload.
    """
    if not isinstance(ready, (RunHandle, TaskHandle)):
        raise TypeError("normalized hidden source requires an actual RunHandle or native TaskHandle")
    if not isinstance(norm, Mapping) or norm.keys() != set(range(80)):
        raise ValueError("normalized hidden source requires eighty rank-ordered Endpoint shards")
    shards = []
    for owner in range(80):
        endpoint = norm[owner]
        if not isinstance(endpoint, Endpoint) or endpoint.nbytes < 8 * 128 or endpoint.address.base % 2:
            raise ValueError("normalized hidden source requires bounded BF16 [8,64] Endpoint shards")
        shards.append(dict(owner=owner, column=64 * owner, shape=[8, 64], endpoint=endpoint, row_stride_bytes=128))
    return dict(shape=[8, 5120], dtype="bf16", shards=shards, completion=ready)


def qr_source(codes, scales, ready):
    """Publish paired Endpoint owners in token, then K128 order.

    Both mappings are keyed by logical rank, independent of physical placement
    and insertion order.
    """
    if not isinstance(ready, (RunHandle, TaskHandle)):
        raise TypeError("QR source requires an actual RunHandle or native TaskHandle")
    if (
        not isinstance(codes, Mapping)
        or not isinstance(scales, Mapping)
        or codes.keys() != scales.keys()
        or len(codes) % 10
        or not 10 <= len(codes) <= 80
        or codes.keys() != set(range(len(codes)))
        or any(type(rank) is not int for rank in codes)
    ):
        raise ValueError("QR needs ten paired K128 shards per token")
    tokens = len(codes) // 10
    shards = []
    for rank in range(len(codes)):
        code, scale = codes[rank], scales[rank]
        if (
            not isinstance(code, Endpoint)
            or not isinstance(scale, Endpoint)
            or code.nbytes != 128
            or scale.nbytes != 4
            or (code.child, code.core, code.device_id) != (scale.child, scale.core, scale.device_id)
        ):
            raise ValueError("QR requires paired 128-byte payload and 4-byte scale Endpoints on each owner")
        shards.append(dict(owner=rank, row=rank // 10, column=128 * (rank % 10), payload=code, scale=scale))
    return dict(shape=[tokens, 1280], scale_shape=[tokens, 40], shards=shards, ready_after_task=ready)


def _delivery_arguments(binding, child, kind):
    args = TaskArgs()
    targets, plans = binding["delivery"][kind]
    for tensor in targets[child::4]:
        args.add_tensor(tensor, TensorArgType.INOUT)
    for tensor in plans[child]:
        args.add_tensor(tensor, TensorArgType.INPUT)
    group = binding["group_ids"][0 if kind == "qr" else 1]
    for value in (child, group, *binding["device_ids"]):
        args.add_scalar(value)
    rows = binding["qr_cores"] if kind == "qr" else ()
    if kind == "hidden":
        rows = (binding["qa"]["cores"][child], binding["qkv"]["kv_cores"][child])
    for row in rows:
        for word in pack_core_list(row):
            args.add_scalar(word)
    return args


def prepare(  # noqa: PLR0915
    batch,
    inputs,
    *,
    device_ids=(0, 1, 2, 3),
    group_ids=(2, 4, 7),
    rms_epsilon=1e-20,
    window_rms_epsilon=1e-20,
    qa_cores=None,
    query_cores=None,
    kv_cores=None,
):
    """Prepare original MLA dependencies and native pending delivery storage."""
    worker = batch.worker
    inputs = vars(inputs) if not isinstance(inputs, dict) else inputs
    qa_cores = core_lists(qa_cores, 20)
    kv_cores = core_lists(kv_cores, 10, first_core=20)
    if any(set(qa) & set(kv) for qa, kv in zip(qa_cores, kv_cores, strict=True)):
        raise ValueError("MLA QA normalization and KV projection require disjoint Core groups")
    query_cores = core_lists(tuple(row[:16] for row in qa_cores) if query_cores is None else query_cores, 16)
    if any(not set(query) <= set(qa) for query, qa in zip(query_cores, qa_cores, strict=True)):
        raise ValueError("Query receivers must be in the QA cohort")
    qr_cores = tuple(
        query + tuple(core for core in qa if core not in query) for query, qa in zip(query_cores, qa_cores, strict=True)
    )
    front, qr_gamma = inputs["hc"], inputs["qa_gamma"]
    hc = hc_qa.prepare(
        batch,
        front,
        device_ids=device_ids,
        rms_epsilon=rms_epsilon,
        cores=qa_cores,
        group_id=group_ids[0],
        pending_x=inputs["pending_x"],
    )
    hc["dependencies"] = tuple(inputs.get("dependencies", ()))
    qa = qa_norm.prepare(
        batch,
        dict(qa=hc["outputs"]["qa"], gamma=qr_gamma),
        device_ids=device_ids,
        publish_bf16=False,
        cores=hc["cores"],
    )
    qkv = window_qkv.prepare(
        batch,
        inputs["qkv"],
        device_ids=device_ids,
        query_cores=query_cores,
        kv_cores=kv_cores,
        group_id=group_ids[2],
        compensated=bool(inputs.get("compensated_wq_b", False)),
    )
    cache = window_cache.prepare(
        batch,
        dict(
            inputs["cache"],
            kv_sum=qkv["outputs"]["kv_sum"],
            rotation=qkv["outputs"]["kv_rotation"],
        ),
        device_ids=device_ids,
        group_id=group_ids[1],
        rms_epsilon=window_rms_epsilon,
        cores=tuple(row[:8] for row in qkv["kv_cores"]),
    )
    memories = require_die(worker, device_ids)
    cleanup = hc["cleanup"]
    for child in (qa, qkv, cache):
        cleanup.callback(child["cleanup"].pop_all().close)
    receivers = cache["outputs"]["window"]["cores"]
    compact_frames, release = allocate_frames(batch, memories, receivers, 32768)
    cleanup.callback(release.pop_all().close)
    compact_views = [{} for _ in device_ids]
    for child, row in enumerate(receivers):
        for core, address in zip(row, compact_frames[child], strict=True):
            target = batch.view(address.tensor((32, 512), DataType.BFLOAT16), child=child, core=core, address=address)
            batch.output(target)
            compact_views[child][core] = target
    compact = dict(
        windows=tuple({core: v.tensor for core, v in row.items()} for row in compact_views),
        operands=compact_views,
        cores=receivers,
        device_ids=tuple(device_ids),
        layout="fa_source_owner_order",
        pending=True,
    )

    def _pack_plans(transfers, *, group_slots=None, plan_rows=None):
        slots = tuple(group_slots) if group_slots is not None else tuple((c, k) for c in range(4) for k in range(30))
        rows = plan_rows if plan_rows is not None else tuple(tuple(k for c, k in slots if c == i) for i in range(4))
        ordered = sorted(slots, key=lambda s: (device_ids[s[0]], s[1]))
        ranks = {s: i for i, s in enumerate(ordered)}
        bases = {(c, k): memories[c].get_base_addr(coreid=k).base for c, k in slots}
        outgoing = Counter((t[0], t[1]) for t in transfers if t[-1])
        lengths = {s: (12 + 20 * outgoing[s] + 63) & ~63 for s in slots}
        sizes = tuple(tuple(lengths[c, k] + 64 for k in row) for c, row in enumerate(rows))
        wins, rel = allocate_frames(batch, memories, rows, sizes)
        addrs = {(c, k): a for c, row in enumerate(rows) for k, a in zip(row, wins[c], strict=True)}
        notify = {s: addrs[s] + lengths[s] for s in slots}
        sends = {s: [] for s in slots}
        incoming = dict.fromkeys(slots, 0)
        for sc, sk, src_a, delta, dc, dk, dst_a, off, sz in transfers:
            if not sz:
                continue
            src, dst = (sc, sk), (dc, dk)
            cnt = notify[dst].base - bases[dst] if src != dst else 0
            if src != dst:
                incoming[dst] += sz
            sends[src].append((ranks[dst], src_a.base - bases[src] + delta, dst_a.base - bases[dst] + off, sz, cnt))
        init = FrameInputs(batch)
        plans = []
        for c, row in enumerate(rows):
            plans.append([])
            for k in row:
                s = (c, k)
                n, a, cnt_a = lengths[s], addrs[s], notify[s]
                no = cnt_a.base - bases[s] if incoming[s] else 0
                payload = struct.pack("<III", len(sends[s]), no, incoming[s]) + b"".join(
                    struct.pack("<5I", *x) for x in sends[s]
                )
                init.write(
                    batch.view(a.tensor((n,), DataType.UINT8), address=a, child=c, core=k), payload.ljust(n, b"\0")
                )
                batch.workspace(batch.view(cnt_a.tensor((64,), DataType.UINT8), address=cnt_a, child=c, core=k), data=0)
                plans[c].append(a.tensor((n + 64,), DataType.UINT8))
        init.retain(rel)
        return plans, rel

    def build_deliveries():  # noqa: PLR0912, PLR0915
        delivery = {}

        def ranked(rows, windows):
            return [windows[r % 4][rows[r % 4][r // 4]] for r in range(4 * len(rows[0]))]

        query_rows = qkv["query_cores"]

        hidden_transfers = [
            (
                (2 * r + shard) % 4,
                qa_cores[(2 * r + shard) % 4][(2 * r + shard) // 4],
                hc["allocations"][(2 * r + shard) % 4][qa_cores[(2 * r + shard) % 4][(2 * r + shard) // 4]]
                + hc_qa.FIELDS["norm"][0],
                0,
                r % 4,
                kv_cores[r % 4][r // 4],
                qkv["activations"]["hidden"][r].address,
                shard * 1024,
                1024,
            )
            for r in range(40)
            for shard in range(2)
        ]
        hidden_plans, release = _pack_plans(
            hidden_transfers,
            plan_rows=tuple(qa_cores[c] + kv_cores[c] for c in range(4)),
        )
        cleanup.callback(release.pop_all().close)
        delivery["hidden"] = ([x.tensor for x in qkv["activations"]["hidden"]], hidden_plans)

        qr_slots = [(c, k) for c in range(4) for k in qr_cores[c]]
        qr_ordered = sorted(qr_slots, key=lambda s: (device_ids[s[0]], s[1]))
        qr_pe0 = {s: 4 * i for i, s in enumerate(qr_ordered)}
        qr_win_bases = {(c, k): memories[c].get_base_addr(coreid=k).base for c, k in qr_slots}
        qa_sites = [(s % 4, qa_cores[s % 4][s // 4]) for s in range(80)]
        query_sites = [(r % 4, query_rows[r % 4][r // 4]) for r in range(64)]
        root_site = query_sites[0]
        root_qa_rank = qa_sites.index(root_site)
        gather_order_qa = [root_qa_rank] + [s for s in range(80) if s != root_qa_rank]
        gather_sites = [qa_sites[s] for s in gather_order_qa]
        bcast_sites = [root_site] + [s for s in query_sites if s != root_site]
        qr_header_bytes = reqs.align_up(5280, 64)

        qr_ws_layout = {}
        qr_notify_layout = {}
        qr_total_sizes = {}
        for s in qr_slots:
            g_rank = gather_sites.index(s)
            g_scratch, g_cnt = reqs.gather_requirements(80, g_rank, 132)
            in_bcast = s in bcast_sites
            b_rank = bcast_sites.index(s) if in_bcast else -1
            b_scratch, b_cnt = reqs.broadcast_requirements(64, b_rank, 10560) if in_bcast else (0, 0)
            ws_cursor = qr_header_bytes
            g_dst_rel = b_src_rel = g_scr_rel = 0
            if g_rank == 0:
                g_dst_rel = ws_cursor
                ws_cursor = reqs.align_up(ws_cursor + 10560, 64)
                b_src_rel = ws_cursor
                ws_cursor = reqs.align_up(ws_cursor + 10560, 64)
            if g_scratch:
                g_scr_rel = ws_cursor
                ws_cursor = reqs.align_up(ws_cursor + g_scratch, 64)
            ws_len = ws_cursor - qr_header_bytes
            n_cursor = ws_cursor
            g_n_rel = b_n_rel = 0
            if g_cnt:
                g_n_rel = n_cursor
                n_cursor = reqs.align_up(n_cursor + reqs.counter_bytes(g_cnt), 64)
            if b_cnt:
                b_n_rel = n_cursor
                n_cursor = reqs.align_up(n_cursor + reqs.counter_bytes(b_cnt), 64)
            n_len = n_cursor - ws_cursor
            qr_ws_layout[s] = (g_dst_rel, b_src_rel, g_scr_rel, g_scratch, ws_len)
            qr_notify_layout[s] = (g_n_rel, g_cnt, b_n_rel, b_cnt, ws_cursor, n_len)
            qr_total_sizes[s] = n_cursor

        qr_plan_sizes = tuple(tuple(qr_total_sizes[c, k] for k in row) for c, row in enumerate(qr_cores))
        qr_plan_wins, release = allocate_frames(batch, memories, qr_cores, qr_plan_sizes)
        cleanup.callback(release.pop_all().close)
        qr_plan_addrs = {(c, k): a for c, row in enumerate(qr_cores) for k, a in zip(row, qr_plan_wins[c], strict=True)}
        gather_indices_bytes = struct.pack("<80I", *(qr_pe0[s] for s in gather_sites))
        gather_bufs = []
        for g_rank, s in enumerate(gather_sites):
            sc, sk = s
            wb = qr_win_bases[s]
            pb = qr_plan_addrs[s].base - wb
            src_off = (qa["allocations"][sc][sk] + qa_norm.FIELDS["qr_codes"][0]).base - wb
            g_dst_rel, _, g_scr_rel, g_scr_bytes, _ = qr_ws_layout[s]
            g_n_rel, g_cnt, _, _, _, _ = qr_notify_layout[s]
            gather_bufs.append(
                reqs.pack_buffer(
                    src_off,
                    132,
                    pb + g_dst_rel if g_rank == 0 else 0,
                    10560 if g_rank == 0 else 0,
                    pb + g_scr_rel if g_scr_bytes else 0,
                    g_scr_bytes,
                    pb + g_n_rel if g_cnt else 0,
                    g_cnt,
                )
            )
        gather_bufs_bytes = b"".join(gather_bufs)
        bcast_indices_bytes = struct.pack("<64I", *(qr_pe0[s] for s in bcast_sites))
        bcast_bufs = []
        for b_rank, s in enumerate(bcast_sites):
            dc, dk = s
            wb = qr_win_bases[s]
            pb = qr_plan_addrs[s].base - wb
            dst_off = qkv["allocations"][dc][dk].base - wb
            _, b_src_rel, _, _, _ = qr_ws_layout[s]
            _, _, b_n_rel, b_cnt, _, _ = qr_notify_layout[s]
            bcast_bufs.append(
                reqs.pack_buffer(
                    pb + b_src_rel if b_rank == 0 else 0,
                    10560 if b_rank == 0 else 0,
                    dst_off,
                    10560,
                    0,
                    0,
                    pb + b_n_rel if b_cnt else 0,
                    b_cnt,
                )
            )
        bcast_bufs_bytes = b"".join(bcast_bufs)
        gather_map_bytes = bytes(gather_order_qa)

        qr_init = FrameInputs(batch)
        qr_plans = []
        for c, row in enumerate(qr_cores):
            qr_plans.append([])
            for k in row:
                s = (c, k)
                a = qr_plan_addrs[s]
                g_dst_rel, b_src_rel, _, _, ws_len = qr_ws_layout[s]
                _, _, _, _, n_start, n_len = qr_notify_layout[s]
                header = (
                    struct.pack(
                        "<4I",
                        1 if s == root_site else 0,
                        1 if s in bcast_sites else 0,
                        g_dst_rel,
                        b_src_rel,
                    )
                    + gather_map_bytes
                    + gather_indices_bytes
                    + gather_bufs_bytes
                    + bcast_indices_bytes
                    + bcast_bufs_bytes
                )
                qr_init.write(
                    batch.view(a.tensor((qr_header_bytes,), DataType.UINT8), address=a, child=c, core=k),
                    header.ljust(qr_header_bytes, b"\0"),
                )
                if ws_len:
                    ws_a = a + qr_header_bytes
                    batch.workspace(batch.view(ws_a.tensor((ws_len,), DataType.UINT8), address=ws_a, child=c, core=k))
                if n_len:
                    n_a = a + n_start
                    batch.workspace(
                        batch.view(n_a.tensor((n_len,), DataType.UINT8), address=n_a, child=c, core=k), data=0
                    )
                qr_plans[c].append(a.tensor((qr_total_sizes[s],), DataType.UINT8))
        qr_init.retain(release)
        delivery["qr"] = (
            [base.tensor((10560,), DataType.UINT8) for base in ranked(query_rows, qkv["allocations"])],
            qr_plans,
        )

        # K216: 16x gather(4, 8192 B) -> 2x alltoall(8, 4096 B) -> 16x broadcast(5 or 6, 32768 B)
        q_slots = tuple((c, k) for c in range(4) for k in range(30))
        q_ordered = sorted(q_slots, key=lambda s: (device_ids[s[0]], s[1]))
        q_pe0 = {s: 4 * i for i, s in enumerate(q_ordered)}
        q_win_bases = {(c, k): memories[c].get_base_addr(coreid=k).base for c, k in q_slots}
        fa_groups_by_dt = {}
        for dc, row in enumerate(receivers):
            for dk in row:
                owner = 30 * dc + dk
                token = 2 * dc + (owner % 6) // 3
                domain = dk % 3
                fa_groups_by_dt.setdefault((domain, token), []).append((dc, dk))

        gather_groups = {}
        gather_local_heads = {}
        reps = {}
        for domain in range(2):
            for c in range(4):
                for g in range(2):
                    token = 2 * c + g
                    members = [(c, query_rows[c][8 * domain + 4 * g + j], 4 * (4 * g + j) + c) for j in range(4)]
                    fa_set = set(fa_groups_by_dt[domain, token])
                    rep_idx = next((idx for idx, m in enumerate(members) if (m[0], m[1]) in fa_set), 0)
                    ordered_m = [members[rep_idx]] + [m for idx, m in enumerate(members) if idx != rep_idx]
                    gather_groups[domain, token] = [(m[0], m[1]) for m in ordered_m]
                    gather_local_heads[domain, token] = [m[2] for m in ordered_m]
                    reps[domain, token] = (ordered_m[0][0], ordered_m[0][1])

        domain_head_maps = {
            domain: bytes(h for src_rep in range(8) for h in gather_local_heads[domain, src_rep]) for domain in range(2)
        }
        bcast_groups = {}
        for c in range(4):
            for k_idx, (domain, g) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
                token = 2 * c + g
                rep = reps[domain, token]
                fa_list = fa_groups_by_dt[domain, token]
                if rep in fa_list:
                    bcast_groups[c, k_idx] = (domain, token, [rep] + [s for s in fa_list if s != rep], True)
                else:
                    bcast_groups[c, k_idx] = (domain, token, [rep, *fa_list], False)

        site_gather = {}
        for key, members in gather_groups.items():
            for r_idx, s in enumerate(members):
                site_gather[s] = (key, r_idx)
        site_rep = {rep: (domain, token) for (domain, token), rep in reps.items()}
        site_bcast = {s: [] for s in q_slots}
        for (c, k_idx), (domain, token, members, rep_is_fa) in bcast_groups.items():
            for b_rank, s in enumerate(members):
                site_bcast[s].append((k_idx, domain, token, b_rank, rep_is_fa))

        q_header_bytes = reqs.align_up(1368, 64)
        q_ws_layout = {}
        q_notify_layout = {}
        q_total_sizes = {}
        for s in q_slots:
            ws_cursor = q_header_bytes
            gd_rel = as_rel = ad_rel = g_scr_rel = g_scr_bytes = 0
            g_cnt = a2a_cnt = 0
            if s in site_gather:
                _, g_rank = site_gather[s]
                g_scr_bytes, g_cnt = reqs.gather_requirements(4, g_rank, 8192)
                if g_scr_bytes:
                    g_scr_rel = ws_cursor
                    ws_cursor = reqs.align_up(ws_cursor + g_scr_bytes, 64)
            if s in site_rep:
                gd_rel = ws_cursor
                ws_cursor = reqs.align_up(ws_cursor + 32768, 64)
                as_rel = ws_cursor
                ws_cursor = reqs.align_up(ws_cursor + 32768, 64)
                ad_rel = ws_cursor
                ws_cursor = reqs.align_up(ws_cursor + 32768, 64)
                _, a2a_cnt = reqs.alltoall_requirements(8, site_rep[s][1], 4096)
            ws_len = ws_cursor - q_header_bytes
            n_cursor = ws_cursor
            g_n_rel = a2a_n_rel = 0
            if g_cnt:
                g_n_rel = n_cursor
                n_cursor = reqs.align_up(n_cursor + reqs.counter_bytes(g_cnt), 64)
            if a2a_cnt:
                a2a_n_rel = n_cursor
                n_cursor = reqs.align_up(n_cursor + reqs.counter_bytes(a2a_cnt), 64)
            b_n_rels = {}
            for k_idx, _, _, b_rank, _ in site_bcast[s]:
                _, b_cnt = reqs.broadcast_requirements(len(bcast_groups[s[0], k_idx][2]), b_rank, 32768)
                if b_cnt:
                    b_n_rels[k_idx] = (n_cursor, b_cnt)
                    n_cursor = reqs.align_up(n_cursor + reqs.counter_bytes(b_cnt), 64)
                else:
                    b_n_rels[k_idx] = (0, 0)
            n_len = n_cursor - ws_cursor
            q_ws_layout[s] = (gd_rel, as_rel, ad_rel, g_scr_rel, g_scr_bytes, ws_len)
            q_notify_layout[s] = (g_n_rel, g_cnt, a2a_n_rel, a2a_cnt, b_n_rels, ws_cursor, n_len)
            q_total_sizes[s] = n_cursor

        q_plan_rows = tuple(tuple(range(30)) for _ in range(4))
        q_plan_sizes = tuple(tuple(q_total_sizes[c, k] for k in range(30)) for c in range(4))
        q_plan_wins, release = allocate_frames(batch, memories, q_plan_rows, q_plan_sizes)
        cleanup.callback(release.pop_all().close)
        q_plan_addrs = {(c, k): q_plan_wins[c][k] for c in range(4) for k in range(30)}

        gather_packed = {}
        for key, members in gather_groups.items():
            idx_b = struct.pack("<4I", *(q_pe0[m] for m in members))
            bufs_b = []
            for g_rank, m in enumerate(members):
                mc, mk = m
                wb = q_win_bases[m]
                pb = q_plan_addrs[m].base - wb
                src_off = (qkv["allocations"][mc][mk] + FIELDS["query"][0]).base - wb
                gd_rel, _, _, g_scr_rel, g_scr_bytes, _ = q_ws_layout[m]
                g_n_rel, g_cnt, _, _, _, _, _ = q_notify_layout[m]
                bufs_b.append(
                    reqs.pack_buffer(
                        src_off,
                        8192,
                        pb + gd_rel if g_rank == 0 else 0,
                        32768 if g_rank == 0 else 0,
                        pb + g_scr_rel if g_scr_bytes else 0,
                        g_scr_bytes,
                        pb + g_n_rel if g_cnt else 0,
                        g_cnt,
                    )
                )
            gather_packed[key] = idx_b + b"".join(bufs_b)

        a2a_packed = {}
        for domain in range(2):
            members = [reps[domain, t] for t in range(8)]
            idx_b = struct.pack("<8I", *(q_pe0[m] for m in members))
            bufs_b = []
            for m in members:
                wb = q_win_bases[m]
                pb = q_plan_addrs[m].base - wb
                _, as_rel, ad_rel, _, _, _ = q_ws_layout[m]
                _, _, a2a_n_rel, a2a_cnt, _, _, _ = q_notify_layout[m]
                bufs_b.append(
                    reqs.pack_buffer(
                        pb + as_rel,
                        32768,
                        pb + ad_rel,
                        32768,
                        0,
                        0,
                        pb + a2a_n_rel if a2a_cnt else 0,
                        a2a_cnt,
                    )
                )
            a2a_packed[domain] = idx_b + b"".join(bufs_b)

        bcast_packed = {}
        for (c, k_idx), (domain, token, members, rep_is_fa) in bcast_groups.items():
            padded_idx = [q_pe0[m] for m in members] + [0] * (6 - len(members))
            idx_b = struct.pack("<6I", *padded_idx)
            bufs_b = []
            for b_rank, m in enumerate(members):
                mc, mk = m
                wb = q_win_bases[m]
                pb = q_plan_addrs[m].base - wb
                gd_rel, as_rel, _, _, _, _ = q_ws_layout[m]
                b_n_rel, b_cnt = q_notify_layout[m][4][k_idx]
                if b_rank == 0:
                    dst_off = compact_views[mc][mk].address.base - wb if rep_is_fa else pb + as_rel
                    bufs_b.append(reqs.pack_buffer(pb + gd_rel, 32768, dst_off, 32768, 0, 0, 0, 0))
                else:
                    dst_off = compact_views[mc][mk].address.base - wb
                    bufs_b.append(reqs.pack_buffer(0, 0, dst_off, 32768, 0, 0, pb + b_n_rel, b_cnt))
            while len(bufs_b) < 6:
                bufs_b.append(bytes(32))
            bcast_packed[c, k_idx] = (len(members), idx_b + b"".join(bufs_b))

        q_init = FrameInputs(batch)
        query_plans = []
        for c in range(4):
            query_plans.append([])
            for k in range(30):
                s = (c, k)
                a = q_plan_addrs[s]
                gd_rel, as_rel, ad_rel, _, _, ws_len = q_ws_layout[s]
                _, _, _, _, _, n_start, n_len = q_notify_layout[s]
                in_g = 1 if s in site_gather else 0
                is_r = 1 if s in site_rep else 0
                b_mask = 0
                b_sizes = [0, 0, 0, 0]
                b_descs = [bytes(216)] * 4
                for k_idx, _, _, _, _ in site_bcast[s]:
                    b_mask |= 1 << k_idx
                    b_sizes[k_idx], b_descs[k_idx] = bcast_packed[c, k_idx]
                hmap = domain_head_maps[site_rep[s][0]] if is_r else bytes(32)
                g_blob = gather_packed[site_gather[s][0]] if in_g else bytes(144)
                a2a_blob = a2a_packed[site_rep[s][0]] if is_r else bytes(288)
                header = (
                    struct.pack("<6I4I", in_g, is_r, gd_rel, as_rel, ad_rel, b_mask, *b_sizes)
                    + hmap
                    + g_blob
                    + a2a_blob
                    + b"".join(b_descs)
                )
                q_init.write(
                    batch.view(a.tensor((q_header_bytes,), DataType.UINT8), address=a, child=c, core=k),
                    header.ljust(q_header_bytes, b"\0"),
                )
                if ws_len:
                    ws_a = a + q_header_bytes
                    batch.workspace(batch.view(ws_a.tensor((ws_len,), DataType.UINT8), address=ws_a, child=c, core=k))
                if n_len:
                    n_a = a + n_start
                    batch.workspace(
                        batch.view(n_a.tensor((n_len,), DataType.UINT8), address=n_a, child=c, core=k), data=0
                    )
                query_plans[c].append(a.tensor((q_total_sizes[s],), DataType.UINT8))
        q_init.retain(release)
        delivery["query"] = (ranked(receivers, compact["windows"]), query_plans)
        return delivery

    delivery = build_deliveries()
    result = Binding(
        worker=worker,
        batch=batch,
        cleanup=cleanup,
        hc=hc,
        qa=qa,
        qr_cores=qr_cores,
        qkv=qkv,
        cache=cache,
        device_ids=tuple(device_ids),
        group_ids=tuple(group_ids),
        delivery=delivery,
        dependencies=tuple(inputs.get("dependencies", ())),
    )
    result["outputs"] = dict(
        hc["outputs"],
        query=compact,
        window=cache["outputs"]["window"],
        rotation=dict(endpoints=tuple(qkv["rotations"]), host=inputs["qkv"]["rotation"]),
        projected_query=qkv["outputs"]["query"],
        qr_codes=qa["outputs"]["qr_codes"],
        qr_scales=qa["outputs"]["qr_scales"],
        kv_shards=cache["outputs"]["shard"],
        hc_frames=dict(
            windows=hc["windows"],
            cores=hc["cores"],
            device_ids=tuple(device_ids),
            layout="hc_rank_4local_plus_child",
            pending=True,
        ),
        front_offsets=dict(residual=0, coefficients=hc_qa.FIELDS["coefficients"][0]),
    )
    for name, shape in (("qr_input", (8, 1280)), ("qr_scales", (8, 40))):
        operands = [{} for _ in device_ids]
        for rank, operand in enumerate(qkv["activations"][name]):
            child = rank % 4
            core = qkv["query_cores"][child][rank // 4]
            start = operand.address
            operands[child][core] = batch.view(
                start.tensor(shape, DataType.UINT8), child=child, core=core, address=start
            )
        result["outputs"][name] = dict(
            windows=tuple({core: v.tensor for core, v in row.items()} for row in operands),
            operands=tuple(operands),
            cores=qkv["query_cores"],
            device_ids=tuple(device_ids),
            layout="qkv_rank_4local_plus_child",
            pending=True,
        )
    result["outputs"]["qa_scales"] = qa["outputs"]["qr_scales"]
    result["hc_frames"] = result["outputs"]["hc_frames"]
    result["front_offsets"] = result["outputs"]["front_offsets"]
    native = NativeBindings(worker, device_ids)
    for name, child_deployment, binding in (
        ("hc", hc_qa, hc),
        ("qa", qa_norm, qa),
        ("qkv", window_qkv, qkv),
        ("cache", window_cache, cache),
    ):
        native.add(name, [child_deployment.arguments(binding, child) for child in range(4)])
    for kind in ("hidden", "qr", "query"):
        native.add(kind, [_delivery_arguments(result, child, kind) for child in range(4)])
    result["bindings"] = native
    return result


class Binding(dict):
    """Expose pending fields and ordinary root launch to existing compound callers."""

    @property
    def front(self):
        return self["hc"]

    @property
    def qa(self):
        return self["qa"]

    @property
    def qkv(self):
        return self["qkv"]

    @property
    def cache(self):
        return self["cache"]

    @property
    def compensated(self):
        return self["qkv"]["compensated"]

    @property
    def outputs(self):
        if not hasattr(self, "_output_endpoints"):
            self._output_endpoints = {
                name: {
                    owner: tensor_endpoint(
                        record["tensor"],
                        self["worker"].device_memory(worker_id=record["child"]),
                        child=record["child"],
                        core=record["core"],
                        device_id=record["device_id"],
                    )
                    for owner, record in records.items()
                }
                for name, records in output_bindings(self).items()
            }
        return self._output_endpoints


def output_bindings(binding):
    """Expose original logical owner order and actual physical descriptors."""
    result = {}
    descriptors = dict(binding["qkv"]["outputs"], **binding["outputs"])
    descriptors["rotation"] = binding["qkv"]["outputs"]["rotation"]
    for name, descriptor in descriptors.items():
        if not isinstance(descriptor, dict) or "windows" not in descriptor or name == "hc_frames":
            continue
        if name in ("query", "window"):
            locations = ((owner, owner // 30, owner % 30) for owner in sorted({x for g in FA_GROUPS for x in g}))
        else:
            count = {
                "projected_query": 64,
                "rotation": 64,
                "qr_input": 64,
                "qr_scales": 64,
                "kv_shards": 32,
                "kv_rotation": 32,
                "kv_codes": 40,
                "kv_scales": 40,
                "kv_sum": 40,
            }.get(name, 80)
            locations = ((rank, rank % 4, descriptor["cores"][rank % 4][rank // 4]) for rank in range(count))
        result[name] = {
            owner: dict(
                tensor=descriptor["windows"][child][core],
                child=child,
                core=core,
                device_id=binding["device_ids"][child],
            )
            for owner, child, core in locations
        }
    return result
