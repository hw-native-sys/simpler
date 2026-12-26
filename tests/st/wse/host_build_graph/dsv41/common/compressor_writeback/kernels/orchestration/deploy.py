# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Compose compression, K projection, cache replication, probes and optional scoring in one batch."""

import struct
from contextlib import ExitStack
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
from simpler.task_interface import DataType, TaskArgs, TensorArgType

from .....operators.c1_compressor.kernels.orchestration import deploy as c1
from .....operators.c2_compressor.kernels.orchestration import deploy as c2
from .....operators.k.kernels.orchestration import deploy as key
from .....operators.retrieval.kernels.orchestration import deploy as retrieval
from .....operators.retrieval.kernels.orchestration.layout import partition
from .... import collective_reqs as reqs
from .... import fixed_global_regions as storage
from .... import host_binding, indexer_qw, indexer_runtime
from ....deployment import LI_GROUPS, FrameInputs, allocate_frames, require_die
from ....index_cache_binding import index_target_spans
from ....orchestration.native_arguments import NativeBindings
from ....tensor_transfer import Endpoint
from .cache import Cache


@dataclass(frozen=True)
class Probe:
    start: int
    rows: int
    targets: tuple
    writers: dict
    result: Endpoint
    arguments: tuple
    image: storage.Image


def _address(batch, memories, devices, site, size):
    child, core = site
    rows = tuple((core,) if i == child else () for i in range(4))
    allocations, _ = allocate_frames(batch, memories, rows, size)
    return Endpoint(allocations[child][0], size, child, core, devices[child])


def _view(batch, endpoint):
    return batch.view(endpoint.tensor(), child=endpoint.child, core=endpoint.core, address=endpoint.address)


def _pages(table, start, rows):
    return int(table[start // 128]) | int(table[(start + rows - 1) // 128]) << 32


def _probe_plans(batch, memories, devices, by_site, producer, records, spans, result, site):  # noqa: PLR0912, PLR0915
    rows = producer.rows
    slots = tuple((c, k) for c in range(4) for k in range(30))
    ordered = sorted(slots, key=lambda s: (devices[s[0]], s[1]))
    pe0 = {s: 4 * i for i, s in enumerate(ordered)}
    win_bases = {(c, k): memories[c].get_base_addr(coreid=k).base for c, k in slots}
    plan_rows = tuple(tuple(range(30)) for _ in range(4))
    metadata = []

    # Phase 1: on-demand wse::broadcast(8 or 9, 68 * rows B)
    writers = {}
    bcast_members = []
    rec_site = (records.child, records.core)
    bcast_payload = 68 * rows
    if not producer.targets:
        cache_sites = sorted(by_site)
        for here in cache_sites:
            if here == rec_site:
                writers[here] = records
            else:
                landing = _address(batch, memories, devices, here, bcast_payload)
                batch.workspace(_view(batch, landing))
                writers[here] = landing
        if rec_site in by_site:
            bcast_members = [rec_site] + [s for s in cache_sites if s != rec_site]
        else:
            bcast_members = [rec_site, *cache_sites]

    p1_hdr = reqs.align_up(340, 64)
    p1_ws_len = {}
    p1_n_len = {}
    p1_total = {}
    for s in slots:
        ws = reqs.align_up(bcast_payload, 64) if bcast_members and s == rec_site else 0
        _, cnt = (
            reqs.broadcast_requirements(len(bcast_members), bcast_members.index(s), bcast_payload)
            if s in bcast_members
            else (0, 0)
        )
        n_len = reqs.align_up(reqs.counter_bytes(cnt), 64) if cnt else 0
        p1_ws_len[s] = ws
        p1_n_len[s] = n_len
        p1_total[s] = p1_hdr + ws + n_len
    p1_wins, p1_rel = allocate_frames(
        batch, memories, plan_rows, tuple(tuple(p1_total[c, k] for k in range(30)) for c in range(4))
    )
    p1_addrs = {(c, k): p1_wins[c][k] for c in range(4) for k in range(30)}

    if bcast_members:
        p1_idx = struct.pack("<9I", *([pe0[m] for m in bcast_members] + [0] * (9 - len(bcast_members))))
        p1_bufs = []
        for b_rank, m in enumerate(bcast_members):
            wb = win_bases[m]
            pb = p1_addrs[m].base - wb
            _, b_cnt = reqs.broadcast_requirements(len(bcast_members), b_rank, bcast_payload)
            if b_rank == 0:
                p1_bufs.append(
                    reqs.pack_buffer(records.address.base - wb, bcast_payload, pb + p1_hdr, bcast_payload, 0, 0, 0, 0)
                )
            else:
                p1_bufs.append(
                    reqs.pack_buffer(0, 0, writers[m].address.base - wb, bcast_payload, 0, 0, pb + p1_hdr, b_cnt)
                )
        while len(p1_bufs) < 9:
            p1_bufs.append(bytes(32))
        p1_blob = p1_idx + b"".join(p1_bufs)
    else:
        p1_blob = bytes(36 + 288)

    p1_init = FrameInputs(batch)
    plan1 = []
    for c in range(4):
        plan1.append([])
        for k in range(30):
            s = (c, k)
            a = p1_addrs[s]
            in_b = 1 if s in bcast_members else 0
            hdr = struct.pack("<4I", in_b, len(bcast_members) if in_b else 0, bcast_payload if in_b else 0, 0) + (
                p1_blob if in_b else bytes(324)
            )
            metadata.append(Endpoint(a, p1_hdr, c, k, devices[c]))
            p1_init.write(
                batch.view(a.tensor((p1_hdr,), DataType.UINT8), address=a, child=c, core=k), hdr.ljust(p1_hdr, b"\0")
            )
            if p1_ws_len[s]:
                wa = a + p1_hdr
                batch.workspace(batch.view(wa.tensor((p1_ws_len[s],), DataType.UINT8), address=wa, child=c, core=k))
            if p1_n_len[s]:
                na = a + p1_hdr + p1_ws_len[s]
                batch.workspace(
                    batch.view(na.tensor((p1_n_len[s],), DataType.UINT8), address=na, child=c, core=k), data=0
                )
            plan1[c].append(a.tensor((p1_total[s],), DataType.UINT8))
    p1_init.retain(p1_rel)

    # Phase 2: local pack 4 slices (64+4+64+4 = 136 B) -> wse::gather(8 or 9, 136 B) -> Probe unpack
    replica_info = {}
    replica_sites = []
    for replica in range(8):
        slices = [spans[-1][4 * replica + i] for i in range(4)]
        r_site = (slices[0].child, slices[0].core)
        replica_sites.append(r_site)
        replica_info[r_site] = (replica, [ep.address.base for ep in slices], [ep.nbytes for ep in slices])
    if site in replica_info:
        gather_members = [site] + [s for s in replica_sites if s != site]
    else:
        gather_members = [site, *replica_sites]
    gather_n = len(gather_members)
    replica_map = bytes(
        [replica_info[m][0] if m in replica_info else 0xFF for m in gather_members] + [0xFF] * (9 - gather_n)
    )

    p2_hdr = reqs.align_up(416, 64)
    p2_ws = {}
    p2_notify = {}
    p2_total = {}
    for s in slots:
        cursor = p2_hdr
        pack_rel = gd_rel = g_scr_rel = g_scr_bytes = 0
        g_cnt = 0
        if s in gather_members:
            g_rank = gather_members.index(s)
            pack_rel = cursor
            cursor = reqs.align_up(cursor + 136, 64)
            if g_rank == 0:
                gd_rel = cursor
                cursor = reqs.align_up(cursor + gather_n * 136, 64)
            g_scr_bytes, g_cnt = reqs.gather_requirements(gather_n, g_rank, 136)
            if g_scr_bytes:
                g_scr_rel = cursor
                cursor = reqs.align_up(cursor + g_scr_bytes, 64)
        ws_len = cursor - p2_hdr
        n_len = reqs.align_up(reqs.counter_bytes(g_cnt), 64) if g_cnt else 0
        p2_ws[s] = (pack_rel, gd_rel, g_scr_rel, g_scr_bytes, ws_len)
        p2_notify[s] = (cursor, g_cnt, n_len)
        p2_total[s] = cursor + n_len
    p2_wins, p2_rel = allocate_frames(
        batch, memories, plan_rows, tuple(tuple(p2_total[c, k] for k in range(30)) for c in range(4))
    )
    p2_addrs = {(c, k): p2_wins[c][k] for c in range(4) for k in range(30)}

    p2_idx = struct.pack("<9I", *([pe0[m] for m in gather_members] + [0] * (9 - gather_n)))
    p2_bufs = []
    for g_rank, m in enumerate(gather_members):
        wb = win_bases[m]
        pb = p2_addrs[m].base - wb
        pack_rel, gd_rel, g_scr_rel, g_scr_bytes, _ = p2_ws[m]
        n_rel, g_cnt, _ = p2_notify[m]
        p2_bufs.append(
            reqs.pack_buffer(
                pb + pack_rel,
                136,
                pb + gd_rel if g_rank == 0 else 0,
                gather_n * 136 if g_rank == 0 else 0,
                pb + g_scr_rel if g_scr_bytes else 0,
                g_scr_bytes,
                pb + n_rel if g_cnt else 0,
                g_cnt,
            )
        )
    while len(p2_bufs) < 9:
        p2_bufs.append(bytes(32))
    p2_blob = p2_idx + b"".join(p2_bufs)

    p2_init = FrameInputs(batch)
    plan2 = []
    for c in range(4):
        plan2.append([])
        for k in range(30):
            s = (c, k)
            a = p2_addrs[s]
            in_g = 1 if s in gather_members else 0
            is_probe = 1 if s == site else 0
            is_rep = 1 if s in replica_info else 0
            pack_rel, gd_rel, _, _, ws_len = p2_ws[s]
            n_rel, _, n_len = p2_notify[s]
            sl_addrs = replica_info[s][1] if is_rep else [0, 0, 0, 0]
            sl_bytes = replica_info[s][2] if is_rep else [0, 0, 0, 0]
            hdr = (
                struct.pack(
                    "<10I5Q",
                    in_g,
                    is_probe,
                    is_rep,
                    gather_n if in_g else 0,
                    pack_rel,
                    gd_rel,
                    *sl_bytes,
                    *sl_addrs,
                    result.address.base if is_probe else 0,
                )
                + (replica_map if is_probe else bytes(9))
                + bytes(3)
                + (p2_blob if in_g else bytes(324))
            )
            metadata.append(Endpoint(a, p2_hdr, c, k, devices[c]))
            p2_init.write(
                batch.view(a.tensor((p2_hdr,), DataType.UINT8), address=a, child=c, core=k), hdr.ljust(p2_hdr, b"\0")
            )
            if ws_len:
                wa = a + p2_hdr
                batch.workspace(batch.view(wa.tensor((ws_len,), DataType.UINT8), address=wa, child=c, core=k))
            if n_len:
                na = a + n_rel
                batch.workspace(batch.view(na.tensor((n_len,), DataType.UINT8), address=na, child=c, core=k), data=0)
            plan2[c].append(a.tensor((p2_total[s],), DataType.UINT8))
    p2_init.retain(p2_rel)
    return writers, plan1, plan2, metadata


def _probe(batch, memories, cache, producer, start, site):
    index, devices = cache.index, cache.devices
    rows = producer.rows
    spans = index_target_spans(batch.worker, index, start, rows)
    if len(spans) != rows or any(len(part) != 32 for part in spans):
        raise ValueError("one cache probe must read the eight full split and combined replicas")
    if producer.targets and producer.targets != spans:
        raise ValueError("K and the cache reader disagree on the physical slots")
    records = producer.outputs["records"]
    result = _address(batch, memories, devices, site, 16 * 68)
    batch.output(_view(batch, result))
    by_site = {x: owner for owner, x in index["split_k"]["owner_placement"].items()}
    if len(by_site) != 8:
        raise ValueError("K records require eight distinct cache owners")
    writers, plan1, plan2, metadata = _probe_plans(
        batch, memories, devices, by_site, producer, records, spans, result, site
    )
    tasks = []
    for child in range(4):
        task = TaskArgs()
        mask = local = 0
        for core in range(30):
            here = child, core
            if here in writers:
                mask |= 1 << core
                if here == (records.child, records.core):
                    local |= 1 << core
                task.add_tensor(writers[here].tensor(), TensorArgType.INPUT)
                for name in ("split_k", "split_s", "combined_k"):
                    task.add_tensor(index[name]["pending"][by_site[here]].tensor, TensorArgType.INOUT)
            if here == site:
                task.add_tensor(result.tensor(), TensorArgType.INOUT)
        for p in (*plan1[child], *plan2[child]):
            task.add_tensor(p, TensorArgType.INPUT)
        for value in (
            child,
            *devices,
            0 if producer.targets else rows,
            start % 128,
            _pages(index["split_table"], start, rows),
            _pages(index["combined_table"], start, rows),
            mask,
            local,
            site[1] if child == site[0] else 30,
        ):
            task.add_scalar(value)
        tasks.append(task)
    image = indexer_runtime.read_image(batch, operands=metadata)
    return Probe(start, rows, spans, writers, result, tuple(tasks), image)


def _prepare_scan(batch, inputs, scope, cache):
    devices = cache.devices
    start = inputs["batches"][0]["start"]
    qw = indexer_qw.prepare_host(
        batch, inputs["query"], fused_q=True, device_ids=devices, scope_owners=scope, group_ids=(3, 4)
    )
    slots = tuple(tuple(divmod(scope[owner], 30) for owner in group) for group in LI_GROUPS)
    rows = tuple(tuple(f.rows for f in partition((start + t + 1) // 2)) for t in range(8))
    layout = SimpleNamespace(
        start=start,
        slots=slots,
        sites=slots,
        rows=rows,
        merges=tuple(row[0] for row in slots),
        cache_sites=frozenset(cache.index["split_k"]["owner_placement"].values()),
    )

    def active(views):
        return {name: {k: v for k, v in views[name].items() if rows[k[0]][k[1]]} for name in ("scan_q", "scan_weights")}

    projection = retrieval.Projection(batch, layout, active(qw.scan_operands))
    parameters = dict(
        active(qw.scan_inputs),
        query_rows=1,
        ratio=2,
        start=start,
        scope_owners=scope,
        main_cache=cache.main,
        index_cache=cache.index,
        observe_scores=True,
    )
    planned = retrieval.plan_scan(
        batch.worker, parameters, mode=retrieval.RetrievalMode.C2, device_ids=devices, projection=projection
    )
    return qw, retrieval.prepare(batch, planned)


def _keys(batch, inputs, cache, rows, members, owner, cores):
    stages = []
    # K132 writes all eight replicas in place or K62 publishes the complete set before probing.
    replicas = set(cache.index["split_k"]["owner_placement"].values())
    in_place = rows == 4 and replicas == {(0, core) for core in cores}
    for data in inputs["batches"]:
        if rows == 8:
            values = {name: value for name, value in inputs["k"].items() if name != "x"}
        else:
            values = key.index_key_arguments(
                (*inputs["key_parameters"], data["rotation"]), indexer_qw.index_transform_operand({}), rows=rows
            )
        if "latent" in inputs:
            values["x"] = indexer_qw.bf16(inputs["latent"])
        else:
            values["prefix_rows"] = rows
        if in_place:
            values["index_cache"] = cache.index
            values["publish_delay_iters"] = inputs.get("publish_delay_iters", 0)
        start = data["start"] // (8 // rows)
        values.update(start=start, kernel_id=132, group_id=0, k_members=members, k_owner=owner, observe_input=True)
        stages.append(key.prepare(batch, values, device_ids=cache.devices, placement=(cores, (), (), ())))
    return tuple(stages)


def _compress(batch, inputs, cache, rows, scope, keys):
    if "latent" in inputs:
        return None
    batches = inputs["batches"]
    rotation = np.concatenate([b["rotation"] for b in batches])
    targets = tuple(v for k in keys for v in k.prefix)
    values = dict(start=batches[0]["start"], main_cache=cache.main)
    if rows == 8:
        values.update(batches=tuple(b["x"] for b in batches), wk=inputs["wk"], gamma=inputs["gamma"], rotation=rotation)
        return c1.prepare(batch, values, device_ids=cache.devices, targets=targets)
    values["x"] = batches[0]["x"]
    if len(batches) == 2:
        values["following"] = batches[1]["x"]
    slots = {owner: i for i, owner in enumerate(sorted(scope[:80]))}
    members = tuple(slots[owner] for owner in scope[:80])
    values.update(inputs["compressor"], main_rotation=rotation)
    return c2.prepare(batch, values, device_ids=cache.devices, members=members, targets=targets)


def check_disjoint(memories, devices, normalized, destinations):
    """Packed K inputs and all K scratch are disjoint from the observable normalized rows."""
    host_binding.validate(
        memories,
        devices,
        live=[(f"normalized[{r}]", source) for r, source in enumerate(normalized)],
        writes=[(f"K[{i}]", target) for i, target in enumerate(destinations)],
    )


def _check_compression(compressor, keys, memories, devices):
    if compressor is None:
        if any(k.prefix for k in keys):
            raise ValueError("a direct K input must not claim a pending compression")
        return
    compressor.validate()
    for n, stage in enumerate(keys):
        prefix = f"k_prefix{n}" if stage.rows == 8 else ("latent", "following")[n]
        for r, target in enumerate(stage.prefix):
            src = compressor.fields[r, prefix]
            if (
                (src.child, src.core, src.device_id, src.nbytes)
                != (target.child, target.core, target.device, target.nbytes)
                or src.address.identity != target.address.identity
                or src.address.base != target.base
            ):
                raise ValueError("K must consume the ordered prefix of its actual compressor")
        if stage.rows == 8:
            normalized = tuple(compressor.fields[r, f"row{n}"] for r in range(8))
            check_disjoint(memories, devices, normalized, (*stage.frames, *stage.outputs["input_k64"]))


def _seal(batch, cache, compressor, keys, probes, qw, scan):
    native = NativeBindings(batch.worker, cache.devices)
    if compressor is not None:
        native.bind_home(batch, cache.main["pool"]["home_tensors"], writer_children=(0,))
    native.bind_operands(batch, cache.operands())
    empty = tuple(TaskArgs() for _ in range(4))
    native.add("compressor", compressor.arguments if compressor is not None else empty)
    for i, prefix in enumerate(("", "next_")):
        native.add(prefix + "key", (keys[i].arguments, *empty[1:]) if i < len(keys) else empty)
        native.add(prefix + "probe", probes[i].arguments if i < len(probes) else empty)
    for name in ("idx_weights", "idx_qb", "idx_post"):
        native.add(name, qw.arguments[name] if qw is not None else empty)
    native.add("scan", scan.task_args if scan is not None else empty)
    return native, native.seal(batch, reader_children=() if compressor is not None else None)


@dataclass
class Binding:
    batch: object
    cache: Cache
    compressor: object
    keys: tuple
    probes: tuple
    projection: object
    scan: object
    bindings: NativeBindings
    tasks: tuple
    handle: object = None
    registration: object = None
    completion: object = None
    images: tuple = field(init=False)
    readers: ExitStack = field(init=False, default_factory=ExitStack)

    def __post_init__(self):
        self.images = self._inputs()
        self.batch.callback(self.readers.close)

    def _inputs(self):
        projected = () if self.projection is None else (self.projection.image, self.projection.delivery.image)
        return tuple(stage.image for stage in (*self.keys, *self.probes)) + projected

    def validate(self):
        if self.handle is not self.registration or self.completion is not self.cache.run:
            raise ValueError("cache registration or completion no longer belongs to this invocation")
        if self.images != self._inputs():
            raise ValueError("cache writeback inputs changed after preparation")
        for probe in self.probes:
            probe.image.require(self.batch.worker, 0)
        devices = self.cache.devices
        self.bindings.require_live(self.batch, self.tasks)
        self.cache.validate()
        _check_compression(self.compressor, self.keys, self.bindings.memories, devices)
        for stage in self.keys:
            stage.validate()
        if self.scan is not None:
            self.projection.validate()
            self.scan.validate()


def prepare(batch, inputs, *, device_ids, rows, scope, replicas, probe, k_members, k_owner):
    devices = tuple(device_ids)
    memories = require_die(batch.worker, devices)
    if (
        rows not in (4, 8)
        or len(scope) != 120
        or any(type(o) is not int for o in scope)
        or set(scope) != set(range(120))
    ):
        raise ValueError("cache writeback requires a permutation of the 120 physical owners")
    if len(inputs["batches"]) not in (1, 2) or len(k_members) != 8 or k_owner not in k_members:
        raise ValueError("cache writeback requires one or two batches and eight ordered K members")
    start = inputs["batches"][0]["start"]
    if any(batch_input["start"] != start + 8 * i for i, batch_input in enumerate(inputs["batches"])):
        raise ValueError("cache updates must describe successive token positions")
    sites = {block: divmod(scope[block], 30) for block in replicas}
    cores = list(range(8))
    if rows == 8:
        # A local replica can read the original K records on their own producer Core.
        owner = k_members.index(k_owner)
        local = next((core for child, core in sites.values() if not child and core < 20), None)
        if local is not None:
            if local in cores:
                cores[cores.index(local)] = cores[owner]
            cores[owner] = local
    main_sites = {r: (0, cores[r]) for r in range(rows)}
    cache = Cache(
        batch,
        inputs,
        devices,
        main_sites,
        sites,
        main_writer="latent" not in inputs,
        pool_offset=0x100000 if rows == 8 else 0,
    )
    keys = _keys(batch, inputs, cache, rows, k_members, k_owner, tuple(cores))
    compressor = _compress(batch, inputs, cache, rows, scope, keys)
    _check_compression(compressor, keys, memories, devices)
    probes = tuple(
        _probe(batch, memories, cache, stage, data["start"] // (8 // rows), divmod(scope[probe], 30))
        for stage, data in zip(keys, inputs["batches"], strict=True)
    )
    cache.declare(compressor, probes)
    projection, scan = _prepare_scan(batch, inputs, scope, cache) if "query" in inputs else (None, None)
    native, tasks = _seal(batch, cache, compressor, keys, probes, projection, scan)
    result = Binding(batch, cache, compressor, keys, probes, projection, scan, native, tasks)
    result.validate()
    return result
