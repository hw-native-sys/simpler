# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Local receiver tables for one ordered, same-domain SRAM exchange."""

import struct
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CoreCallable, DataType, TaskArgs, TensorArgType

from simpler_setup.kernel_compiler import KernelCompiler

from . import collective_reqs as reqs
from . import fixed_global_regions as storage
from .deployment import allocate_frames, core_lists, require_die
from .tensor_transfer import Endpoint, reject_source_destination_overlaps


def build_core(platform="wsesim", *, build_dir, pto_isa_root=None):
    Path(build_dir).mkdir(parents=True, exist_ok=True)
    compiler = KernelCompiler(platform)
    return CoreCallable.build(
        signature=[D.IN] + [D.SCALAR] * 4,
        binary=compiler.compile_incore(
            str(Path(__file__).with_suffix(".cpp")),
            core_type="",
            build_dir=str(build_dir),
            pto_isa_root=pto_isa_root,
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        ),
    )


def operand(batch, endpoint):
    view = batch.view(endpoint.tensor(), address=endpoint.address, child=endpoint.child, core=endpoint.core)
    if view.device != endpoint.device_id:
        raise ValueError("Indexer endpoint Device differs from its actual child")
    return view


@dataclass(frozen=True)
class Exchange:
    rows: tuple
    kernel: int
    group: int
    transfers: tuple
    tables: tuple
    targets: tuple
    arguments: tuple

    @property
    def members(self):
        return sum(map(len, self.rows))


def _layout(transfers, devices, members):
    locations = set()
    receivers = defaultdict(list)
    sources, targets = [], []
    for record in transfers:
        if len(record) != len(transfers[0]) or len(record) not in (2, 3):
            raise ValueError("Indexer exchange requires uniform one- or two-destination records")
        src, dst = record[:2]
        place = dst.child, dst.core
        for i, ep in enumerate(record):
            if not isinstance(ep, Endpoint) or ep.device_id != devices[ep.child] or ep.nbytes != src.nbytes:
                raise ValueError("Indexer exchange requires equal bounded SRAM endpoints")
            if i and (ep.child, ep.core) != place:
                raise ValueError("Indexer multicast destinations must share the receiving Core")
            locations.add((ep.child, ep.core))
            (targets if i else sources).append(ep)
        receivers[place].append(record)
    reject_source_destination_overlaps(((e, 0, e.nbytes) for e in sources), ((e, 0, e.nbytes) for e in targets))
    active = locations if members is None else set(members)
    if members is not None and len(active) != len(members):
        raise ValueError("duplicate Indexer synchronization participant")
    if not locations <= active:
        raise ValueError("Indexer synchronization is missing a source or target")
    rows = tuple(tuple(sorted(k for d, k in active if d == c)) for c in range(4))
    if sum(map(len, rows)) != len(active):
        raise ValueError("invalid Indexer synchronization child")
    return core_lists(rows, tuple(map(len, rows))), receivers, tuple(targets)


def prepare(batch, moves, *, device_ids, kernel, group, members=None):  # noqa: PLR0912, PLR0915
    """Each record has a source and one or two equally sized, exact receiver slices."""
    devices = tuple(device_ids)
    transfers = tuple(tuple(record) for record in moves)
    if not transfers:
        return None
    if type(kernel) is not int or not 0 <= kernel <= 0x7FFFFFFF or type(group) is not int or not 0 <= group < 8:
        raise ValueError("invalid Indexer exchange kernel or Group")
    rows, receivers, targets = _layout(transfers, devices, members)
    n = len(transfers[0])
    memories = require_die(batch.worker, devices)
    writers = tuple(storage.region("exchange", dst.address, dst.nbytes) for dst in targets)
    storage.preflight(batch.worker, writers, disjoint=True)
    views = {}

    def view(ep):
        key = ep.address.identity, ep.address.base, ep.nbytes
        if key not in views:
            views[key] = operand(batch, ep)
        return views[key]

    for dst in targets:
        batch.workspace(view(dst))

    primary = []
    local_copies = defaultdict(list)
    for record in transfers:
        src, dst1 = record[0], record[1]
        primary.append((src.child, src.core, src.address, 0, dst1.child, dst1.core, dst1.address, 0, src.nbytes))
        if n == 3:
            dst2 = record[2]
            local_copies[dst1.child, dst1.core].append((dst1.address.base, dst2.address.base, src.nbytes))

    tables = []
    slots = tuple((c, k) for c in range(4) for k in range(30))
    ordered = sorted(slots, key=lambda s: (devices[s[0]], s[1]))
    ranks = {s: i for i, s in enumerate(ordered)}
    pe0 = {s: 4 * i for i, s in enumerate(ordered)}
    bases = {(c, k): memories[c].get_base_addr(coreid=k).base for c, k in slots}
    plan_rows = tuple(tuple(range(30)) for _ in range(4))

    # Detect static same-data 1-to-N broadcast (2 <= N <= 16) with distinct destinations.
    use_bcast = False
    if len(primary) >= 2:
        src_keys = {(t[0], t[1], t[2].base, t[8]) for t in primary}
        dst_sites = [(t[4], t[5]) for t in primary]
        if len(src_keys) == 1 and len(set(dst_sites)) == len(dst_sites):
            src_site = (primary[0][0], primary[0][1])
            bcast_n = len(dst_sites) if src_site in dst_sites else len(dst_sites) + 1
            if 2 <= bcast_n <= 16:
                use_bcast = True

    if use_bcast:
        src_site = (primary[0][0], primary[0][1])
        src_addr = primary[0][2]
        payload_bytes = primary[0][8]
        dst_by_site = {(t[4], t[5]): t[6] for t in primary}
        src_is_dst = src_site in dst_by_site
        bcast_members = [src_site] + [s for s in dst_by_site if s != src_site]
        bcast_n = len(bcast_members)
        hdr_len = reqs.align_up(592, 64)
        ws_lens = {s: (reqs.align_up(payload_bytes, 64) if (s == src_site and not src_is_dst) else 0) for s in slots}
        plan_sizes = tuple(tuple(hdr_len + ws_lens[c, k] + 64 for k in range(30)) for c in range(4))
        plan_wins, _ = allocate_frames(batch, memories, plan_rows, plan_sizes)
        addrs = {(c, k): plan_wins[c][k] for c in range(4) for k in range(30)}
        idx_b = struct.pack("<16I", *([pe0[m] for m in bcast_members] + [0] * (16 - bcast_n)))
        bufs_b = []
        for b_rank, m in enumerate(bcast_members):
            wb = bases[m]
            pb = addrs[m].base - wb
            _, b_cnt = reqs.broadcast_requirements(bcast_n, b_rank, payload_bytes)
            if b_rank == 0:
                dst_off = dst_by_site[m].base - wb if src_is_dst else pb + hdr_len
                bufs_b.append(reqs.pack_buffer(src_addr.base - wb, payload_bytes, dst_off, payload_bytes, 0, 0, 0, 0))
            else:
                bufs_b.append(
                    reqs.pack_buffer(
                        0, 0, dst_by_site[m].base - wb, payload_bytes, 0, 0, pb + hdr_len + ws_lens[m], b_cnt
                    )
                )
        while len(bufs_b) < 16:
            bufs_b.append(bytes(32))
        bcast_blob = idx_b + b"".join(bufs_b)
        plans = []
        for c in range(4):
            plans.append([])
            for k in range(30):
                s = (c, k)
                a = addrs[s]
                in_b = 1 if s in bcast_members else 0
                hdr = struct.pack("<4I", 1, in_b, bcast_n if in_b else 0, payload_bytes if in_b else 0) + (
                    bcast_blob if in_b else bytes(64 + 512)
                )
                tables.append(Endpoint(a, hdr_len, c, k, devices[c]))
                batch.input(
                    batch.view(a.tensor((hdr_len,), DataType.UINT8), address=a, child=c, core=k),
                    data=hdr.ljust(hdr_len, b"\0"),
                )
                if ws_lens[s]:
                    wa = a + hdr_len
                    batch.workspace(batch.view(wa.tensor((ws_lens[s],), DataType.UINT8), address=wa, child=c, core=k))
                cnt_a = a + hdr_len + ws_lens[s]
                batch.workspace(batch.view(cnt_a.tensor((64,), DataType.UINT8), address=cnt_a, child=c, core=k), data=0)
                plans[c].append(a.tensor((hdr_len + ws_lens[s] + 64,), DataType.UINT8))
    else:
        outgoing = Counter((t[0], t[1]) for t in primary if t[-1])
        lengths = {s: (16 + 20 * outgoing[s] + 63) & ~63 for s in slots}
        plan_sizes = tuple(tuple(lengths[c, k] + 64 for k in range(30)) for c in range(4))
        plan_wins, _ = allocate_frames(batch, memories, plan_rows, plan_sizes)
        addrs = {(c, k): plan_wins[c][k] for c in range(4) for k in range(30)}
        notify = {s: addrs[s] + lengths[s] for s in slots}
        sends = {s: [] for s in slots}
        incoming = dict.fromkeys(slots, 0)
        for sc, sk, src_a, delta, dc, dk, dst_a, off, sz in primary:
            if not sz:
                continue
            src, dst = (sc, sk), (dc, dk)
            cnt = notify[dst].base - bases[dst] if src != dst else 0
            if src != dst:
                incoming[dst] += sz
            sends[src].append((ranks[dst], src_a.base - bases[src] + delta, dst_a.base - bases[dst] + off, sz, cnt))
        plans = []
        for c in range(4):
            plans.append([])
            for k in range(30):
                s = (c, k)
                plen, a, cnt_a = lengths[s], addrs[s], notify[s]
                no = cnt_a.base - bases[s] if incoming[s] else 0
                payload = struct.pack("<4I", 0, len(sends[s]), no, incoming[s]) + b"".join(
                    struct.pack("<5I", *x) for x in sends[s]
                )
                tables.append(Endpoint(a, plen, c, k, devices[c]))
                batch.input(
                    batch.view(a.tensor((plen,), DataType.UINT8), address=a, child=c, core=k),
                    data=payload.ljust(plen, b"\0"),
                )
                batch.workspace(batch.view(cnt_a.tensor((64,), DataType.UINT8), address=cnt_a, child=c, core=k), data=0)
                plans[c].append(a.tensor((plen + 64,), DataType.UINT8))
    copy_cores = tuple(tuple(sorted(k for c, k in local_copies if c == child)) for child in range(4))
    copy_sizes = tuple(tuple(24 * len(local_copies[child, k]) for k in row) for child, row in enumerate(copy_cores))
    copy_allocs, _ = (
        allocate_frames(batch, memories, copy_cores, copy_sizes) if any(copy_cores) else (((), (), (), ()), None)
    )

    args = []
    for c in range(4):
        task = TaskArgs()
        for plan in plans[c]:
            task.add_tensor(plan, TensorArgType.INPUT)
        mask = 0
        for k, addr, size in zip(copy_cores[c], copy_allocs[c], copy_sizes[c], strict=True):
            mask |= 1 << k
            table = Endpoint(addr, size, c, k, devices[c])
            tables.append(table)
            payload = b"".join(struct.pack("<QQII", s, d, nb, 0) for s, d, nb in local_copies[c, k])
            batch.input(view(table), data=payload)
            task.add_tensor(table.tensor(), TensorArgType.INPUT)
        # rows constrain endpoints on the Host. The launch always covers the full die.
        for word in (kernel, group, n, mask, *devices):
            task.add_scalar(word)
        args.append(task)
    return Exchange(rows, kernel, group, transfers, tuple(tables), writers, tuple(args))
