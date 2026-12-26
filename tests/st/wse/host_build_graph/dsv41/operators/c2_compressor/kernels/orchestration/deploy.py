# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Bind the complete C2 projection and its local or distributed output receivers."""

import struct
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass, field
from typing import TypedDict

import numpy as np
from simpler.buffer import FixedMemoryAddress
from simpler.task_interface import DataType, TaskArgs, TensorArgType
from simpler.worker import RunHandle, Worker
from simpler.wse import SramBinding

from .....common import collective_reqs as reqs
from .....common import compressor_binding, peer_binding
from .....common import fixed_global_regions as storage
from .....common.c1_cache import cache_slots, main_updates
from .....common.deployment import FrameInputs, allocate_frames, pack_core_list, require_die
from .....common.host_binding import encode_bf16
from .....common.tensor_transfer import Endpoint
from . import layout as L

BLOCKS = 20
SCALARS = 23
DIRECT_SCALARS = SCALARS + 1 + BLOCKS


def _plan_role(role, site, rank, activations, *, odd, main, targets, input_plan_sizes):  # noqa: PLR0912
    f = L.Frame(role)
    batches = len(activations)
    pool = role.pool != L.MISSING
    ar_scratch, _ = reqs.allreduce_requirements(L.RANKS, rank, L.RESULT_BYTES, 4)
    # C2Collectives struct size: 80*4 + 2*80*32 + 12 + 8 + 4*4 + 2*4*32 + 8*4 + 2*8*32 = 6276 B
    f.reserve("lanes", 6336)
    comm_size = L.RESULT_BYTES + ar_scratch
    if role.pool == 0:
        comm_size = reqs.align_up(comm_size, 64) + 8192
    elif role.pool != L.MISSING:
        g_scr, _ = reqs.gather_requirements(4, role.pool, 1024)
        if g_scr:
            comm_size = reqs.align_up(comm_size, 64) + g_scr
    if role.latent != L.MISSING and role.pool != 0:
        # Worst-case scatter(8, 512) relay scratch is 2048 B.
        comm_size = reqs.align_up(comm_size, 64) + 2048
    f.reserve("comm", comm_size)
    f.reserve("notify", 384)
    for b, n in enumerate(input_plan_sizes):
        if n:
            f.reserve(f"input_plan{b}", n)
            f.reserve(f"input_notify{b}", 64)
    if pool:
        f.reserve("gamma", 2048)
        if role.pool == 0 and odd:
            f.reserve("carry", 4096)
            f.reserve("next_carry", 4096 if batches > 1 else 0)
        if main:
            f.reserve("rotation", 256 * batches)
            f.reserve("rotated", 128)
        f.reserve("normalized", 1024)
    if role.latent != L.MISSING:
        if not targets:
            f.reserve("latent", 1024)
        elif batches == 2:
            f.reserve("next_prefix", 40)
    gathers = 0
    for n, parts in enumerate(activations):
        if parts:
            src, stride = parts[rank]
            if (src.child, src.core) != site or stride != 128:
                gathers |= 1 << n
    if gathers:
        f.reserve("scratch", 1024 * batches)
    for n, parts in enumerate(activations):
        if not parts:
            f.reserve(f"x{n}", 1024)
    return f, gathers


class _Output(TypedDict):
    worker: Worker
    memory: str
    device_ids: tuple[int, ...]
    owners: tuple[int, ...]
    endpoints: dict[int, Endpoint]
    addresses: dict[int, FixedMemoryAddress]
    shape: tuple[int, int]
    dtype: str
    nbytes: int
    completion: RunHandle


class ResidentOutput(_Output, total=False):
    backing_bytes: int
    publication: "Publication"


def _residency(worker, devices, owners, endpoints, *, latent, completion) -> ResidentOutput:
    return ResidentOutput(
        worker=worker,
        memory="sram",
        device_ids=devices,
        owners=tuple(owners),
        endpoints=dict(zip(owners, endpoints, strict=True)),
        addresses={o: e.address for o, e in zip(owners, endpoints, strict=True)},
        shape=(4 if latent else 2, 64),
        dtype="bf16" if latent else "fp32",
        nbytes=endpoints[0].nbytes,
        completion=completion,
    )


def _writer_mask(roles, ranks, main):
    return sum((1 << i) for i, r in enumerate(ranks) if main and roles[r].pool != L.MISSING)


@dataclass(frozen=True, eq=False)
class Publication:
    """One ordered output of the confirmed standalone producer."""

    producer: object
    field: str
    completion: RunHandle
    generation: storage.Image
    owners: tuple
    endpoints: tuple

    def require(self, worker, field, source):
        self.generation.require(worker, 1)
        producer = self.producer
        if (
            producer.worker is not worker
            or producer._output_run is None
            or producer._output_run[0] is not self.completion
            or producer.metadata.get("completion") is not self.completion
            or producer._output_run[1][field] is not self.generation
            or self.field != field
            or source.get("completion") is not self.completion
            or not self.completion.finalized
            or tuple(source["device_ids"]) != producer.device_ids
            or tuple(source["owners"]) != self.owners
            or set(source.get("addresses", ())) != set(self.owners)
        ):
            raise ValueError("C2 publication differs from its producer, completion or ordered owners")
        for rank, (owner, e) in enumerate(zip(self.owners, self.endpoints, strict=True)):
            if (
                source["endpoints"][owner] is not e
                or source["addresses"][owner] is not e.address
                or producer.fields[rank, field] is not e
                or self.generation.regions[rank] != storage.region(field, e.address, 512)
            ):
                raise ValueError("C2 publication changed its ordered SRAM endpoints")


@dataclass
class Binding:
    batch: SramBinding
    device_ids: tuple
    placement: tuple
    ranks: tuple
    roles: tuple
    frames: tuple
    fields: dict
    options: dict
    arguments: tuple
    writer_masks: tuple
    indirect: tuple
    source_bindings: tuple
    cache: object
    pool_updates: tuple
    writes: tuple
    image: storage.Image = field(init=False)
    norm_publications: tuple = ()
    metadata: dict = field(default_factory=dict)
    delivery: tuple = ()
    original: tuple = field(init=False, repr=False)

    @property
    def worker(self):
        return self.batch.worker

    def _signature(self):
        return (
            self.worker,
            self.batch,
            self.device_ids,
            self.placement,
            self.ranks,
            self.roles,
            self.frames,
            tuple(self.fields.items()),
            tuple(self.options.items()),
            tuple(storage.arguments(t) for t in self.arguments),
            tuple((c, storage.arguments(t)) for c, t in self.indirect),
            self.writer_masks,
            self.source_bindings,
            self.delivery,
            self.norm_publications,
            id(self.cache),
            self._pool_signature(),
            self.image,
            self.pool_updates,
            self.writes,
        )

    def _pool_signature(self):
        if self.cache is None:
            return ()
        pool = self.cache["pool"]
        return (
            id(pool),
            tuple(pool["owners"]),
            tuple(pool["owner_placement"].items()),
            tuple(pool["addresses"].items()),
            tuple(pool["tensors"].items()),
            tuple(pool["home_tensors"]),
            tuple(pool["shape"]),
            pool["dtype"],
            pool["nbytes"],
            pool["global_offset"],
        )

    def validate(self):
        for c, (args, ranks) in enumerate(zip(self.arguments, self.ranks, strict=True)):
            mask = _writer_mask(self.roles, ranks, self.options["main"])
            last = args.scalar(SCALARS - 1)
            if (
                (last >> 16) != mask
                or mask != self.writer_masks[c]
                or last & 0xC000
                or (args.scalar(SCALARS - 2) | args.scalar(SCALARS - 3)) >> 63
            ):
                raise ValueError("invalid C2 writer mask or reserved rank bits")
        if self._signature() != self.original:
            raise ValueError("compressor changed its prepared operands")
        self.image.require(self.worker, 0)
        for publication in self.norm_publications:
            publication.require(self.worker)
        if self.cache is not None:
            expected = main_updates(
                self.worker,
                self.cache,
                self.device_ids,
                self.options["start"] // 2,
                4 * self.options["batches"],
                batch=self.batch,
            )
            if expected != self.pool_updates:
                raise ValueError("compressor pool publication changed after preparation")

    def resident_outputs(self, completion):
        if completion is None or completion is not self.metadata.get("completion"):
            raise ValueError("C2 requires its actual producing completion")
        return dict(latent_k64=self.output("latent", completion), c2_state=self.output("state", completion))

    def output(self, field, completion, *, owners=None):
        eps = tuple(self.fields[i, field] for i in range(8))
        latent = field == "latent"
        owners = self.options["owners"] if owners is None else owners
        value = _residency(self.worker, self.device_ids, owners, eps, latent=latent, completion=completion)
        if latent:
            value["backing_bytes"] = eps[0].nbytes
        return value


def _bind_prefixes(task, binding, operands, child, targets):
    if binding.options["batches"] == 2:
        for r in binding.ranks[child]:
            task.add_tensor(operands[1, r], TensorArgType.INPUT)
    if not child:
        for target in targets[:8]:
            task.add_tensor(target.tensor, TensorArgType.INOUT)
        task.add_tensor(binding.cache["pool"]["home_tensors"][0], TensorArgType.INOUT)


def _arguments(binding, operands, targets, group):
    tasks = []
    indirect = []
    masks = []
    rows = [pack_core_list(binding.placement[r][1] for r in row) for row in binding.ranks]
    for child, ranks in enumerate(binding.ranks):
        task = TaskArgs()
        held = TaskArgs()
        masks.append(_writer_mask(binding.roles, ranks, binding.options["main"]))
        for r in ranks:
            frame = binding.frames[r]
            end = min(
                (
                    binding.fields[r, name].address.base - frame.address.base
                    for name in ("x0", "x1", "source0", "source1")
                    if (r, name) in binding.fields
                ),
                default=frame.nbytes,
            )
            task.add_tensor(frame.slice(0, end).tensor(), TensorArgType.INOUT)
            task.add_tensor(operands[0, r], TensorArgType.INPUT)
        if targets:
            _bind_prefixes(task, binding, operands, child, targets)
        packed = [0, 0, masks[-1] << 16]
        for i, r in enumerate(ranks):
            packed[i // 9] |= r << (7 * (i % 9))
        for scalar in (
            child,
            group,
            binding.options["start"],
            binding.options["batches"],
            *binding.device_ids,
            *(word for row in rows for word in row),
            *packed,
        ):
            task.add_scalar(scalar)
        if not targets:
            home = 0
            if masks[-1]:
                tensor = binding.cache["pool"]["home_tensors"][child]
                home = storage.native_span(tensor)[0]
                held.add_tensor(tensor, TensorArgType.INOUT)
            task.add_scalar(home)
            for r in ranks:
                following = operands.get((1, r))
                task.add_scalar(0 if following is None else storage.native_span(following)[0])
            if held.tensor_count():
                indirect.append((child, held))
        tasks.append(task)
    binding.arguments = tuple(tasks)
    binding.indirect = tuple(indirect)
    binding.writer_masks = tuple(masks)


def _bind_rank(fields, inputs, rotation, slots, r, plan, gathers, write, *, paired):
    role = plan.role
    selected = [0, 0]
    if role.pool != L.MISSING:
        write(fields[r, "gamma"], np.asarray(inputs["gamma"], "<f4").reshape(512).tobytes())
        if (r, "carry") in fields:
            write(fields[r, "carry"], np.asarray(inputs["state"], "<f4").reshape(2, 512).tobytes())
        if rotation is not None:
            write(fields[r, "rotation"], rotation[role.pool :: 4].tobytes())
            for b, pos in enumerate(slots[role.pool :: 4]):
                selected[b] = int(pos)
    write(fields[r, "header"], plan.header(selected, gathers, paired=paired))
    for name in ("wk", "wg"):
        write(fields[r, name], encode_bf16(np.asarray(inputs[name])[:, r * 64 : (r + 1) * 64].T))


def _activation(binding, source, n, r, gathers, view, write):
    parts = binding.source_bindings[n]
    if not parts:
        e = binding.fields[r, f"x{n}"]
        return write(e, encode_bf16(np.asarray(source)[:, r * 64 : (r + 1) * 64]), activation=True)
    e, _ = parts[r]
    if isinstance(source, dict):
        x = view(e, activation=True)
        binding.batch.input(x)
    else:
        x = source[r]
    if gathers & (1 << n):
        return view(binding.fields[r, "scratch"].slice(n * 1024, 1024), activation=True)
    return x


def _needed_fragments(role, odd, final):
    """Deduplicate the even final pool's left token and its state observation."""
    needed = set()
    if role.pool != L.MISSING:
        tokens = list(range(max(0, 2 * role.pool - odd), 2 * role.pool + 2 - odd))
        if odd and role.pool == 0 and not final:
            tokens.append(7)
        for token in tokens:
            for kind in range(2):
                for chunk in range(4):
                    for pe in range(4):
                        needed.add(((kind * 8 + token) * 4 + chunk, pe))
    if final and role.state != L.MISSING:
        for kind in range(2):
            for chunk in range(2):
                needed.add(((kind * 8 + 6 + odd) * 4 + (role.state % 2) * 2 + chunk, role.state // 2))
    return sorted(needed)


def _pack_phase(memories, devices, slots, transfers, notify_addrs, *, with_mode=False):
    ordered = sorted(slots, key=lambda s: (devices[s[0]], s[1]))
    ranks = {s: i for i, s in enumerate(ordered)}
    bases = {(c, k): memories[c].get_base_addr(coreid=k).base for c, k in slots}
    sends = {s: [] for s in slots}
    incoming = dict.fromkeys(slots, 0)
    for sc, sk, src_a, delta, dc, dk, dst_a, off, sz in transfers:
        if not sz:
            continue
        src, dst = (sc, sk), (dc, dk)
        cnt = notify_addrs[dst].base - bases[dst] if src != dst else 0
        if src != dst:
            incoming[dst] += sz
        sends[src].append((ranks[dst], src_a.base - bases[src] + delta, dst_a.base - bases[dst] + off, sz, cnt))
    result = {}
    for s in slots:
        no = notify_addrs[s].base - bases[s] if incoming[s] else 0
        header = (
            struct.pack("<4I", 0, len(sends[s]), no, incoming[s])
            if with_mode
            else struct.pack("<3I", len(sends[s]), no, incoming[s])
        )
        result[s] = header + b"".join(struct.pack("<5I", *x) for x in sends[s])
    return result


def _populate_collectives(binding, memories, plans, sources, targets, write):  # noqa: PLR0912
    fields = binding.fields
    ordered = sorted(binding.placement, key=lambda s: (binding.device_ids[s[0]], s[1]))
    pe0 = {s: 4 * i for i, s in enumerate(ordered)}
    win_bases = {(c, k): memories[c].get_base_addr(coreid=k).base for c, k in binding.placement}
    batches = len(sources)

    ar_indices = struct.pack("<80I", *(pe0[binding.placement[r]] for r in range(L.RANKS)))
    ar_bufs_by_batch = []
    for b in range(2):
        bufs = []
        for r in range(L.RANKS):
            if b < batches:
                s = binding.placement[r]
                wb = win_bases[s]
                src_off = fields[r, "kg"].address.base - wb
                comm_off = fields[r, "comm"].address.base - wb
                notify_off = fields[r, "notify"].address.base - wb + b * 128
                ar_scratch, ar_cnt = reqs.allreduce_requirements(L.RANKS, r, L.RESULT_BYTES, 4)
                bufs.append(
                    reqs.pack_buffer(
                        src_off,
                        L.RESULT_BYTES,
                        comm_off,
                        L.RESULT_BYTES,
                        comm_off + L.RESULT_BYTES if ar_scratch else 0,
                        ar_scratch,
                        notify_off if ar_cnt else 0,
                        ar_cnt,
                    )
                )
            else:
                bufs.append(bytes(32))
        ar_bufs_by_batch.append(b"".join(bufs))

    pool_ranks = [None] * 4
    latent_ranks = [None] * 8
    for r, role in enumerate(binding.roles):
        if role.pool != L.MISSING:
            pool_ranks[role.pool] = r
        if role.latent != L.MISSING:
            latent_ranks[role.latent] = r
    hub = pool_ranks[0]
    scatter_order = [hub] + [r for r in latent_ranks if r != hub]
    scatter_cols = [binding.roles[r].latent for r in scatter_order]

    # Compute exact sub-offsets inside comm for gather/scatter workspace on each rank.
    k64_offsets = {}
    for r in range(L.RANKS):
        role = binding.roles[r]
        ar_scratch, _ = reqs.allreduce_requirements(L.RANKS, r, L.RESULT_BYTES, 4)
        cursor = reqs.align_up(L.RESULT_BYTES + ar_scratch, 64)
        gd_off = ss_off = g_scr_off = s_scr_off = 0
        if r == hub:
            gd_off = cursor
            ss_off = cursor + 4096
            cursor += 8192
        elif role.pool != L.MISSING:
            g_scr, _ = reqs.gather_requirements(4, role.pool, 1024)
            if g_scr:
                g_scr_off = cursor
                cursor = reqs.align_up(cursor + g_scr, 64)
        if role.latent != L.MISSING and r != hub:
            s_scr, _ = reqs.scatter_requirements(8, scatter_order.index(r), 512)
            if s_scr:
                s_scr_off = cursor
                cursor = reqs.align_up(cursor + s_scr, 64)
        k64_offsets[r] = (gd_off, ss_off, g_scr_off, s_scr_off)

    gather_indices = struct.pack("<4I", *(pe0[binding.placement[r]] for r in pool_ranks))
    gather_bufs_by_batch = []
    for b in range(2):
        bufs = []
        for p_rank, r in enumerate(pool_ranks):
            if b < batches:
                s = binding.placement[r]
                wb = win_bases[s]
                comm_off = fields[r, "comm"].address.base - wb
                src_off = fields[r, "normalized"].address.base - wb
                gd_off, _, g_scr_off, _ = k64_offsets[r]
                g_scr, g_cnt = reqs.gather_requirements(4, p_rank, 1024)
                notify_off = fields[r, "notify"].address.base - wb + 256 + b * 32
                bufs.append(
                    reqs.pack_buffer(
                        src_off,
                        1024,
                        comm_off + gd_off if p_rank == 0 else 0,
                        4096 if p_rank == 0 else 0,
                        comm_off + g_scr_off if g_scr else 0,
                        g_scr,
                        notify_off if g_cnt else 0,
                        g_cnt,
                    )
                )
            else:
                bufs.append(bytes(32))
        gather_bufs_by_batch.append(b"".join(bufs))

    scatter_indices = struct.pack("<8I", *(pe0[binding.placement[r]] for r in scatter_order))
    scatter_bufs_by_batch = []
    for b in range(2):
        bufs = []
        for s_rank, r in enumerate(scatter_order):
            if b < batches:
                s = binding.placement[r]
                wb = win_bases[s]
                comm_off = fields[r, "comm"].address.base - wb
                _, ss_off, _, s_scr_off = k64_offsets[r]
                col = scatter_cols[s_rank]
                dst_ep = targets[b * 8 + col] if targets else fields[r, "latent"]
                dst_off = dst_ep.address.base - wb
                s_scr, s_cnt = reqs.scatter_requirements(8, s_rank, 512)
                notify_off = fields[r, "notify"].address.base - wb + 320 + b * 32
                bufs.append(
                    reqs.pack_buffer(
                        comm_off + ss_off if s_rank == 0 else 0,
                        4096 if s_rank == 0 else 0,
                        dst_off,
                        512,
                        comm_off + s_scr_off if s_scr else 0,
                        s_scr,
                        notify_off if s_cnt else 0,
                        s_cnt,
                    )
                )
            else:
                bufs.append(bytes(32))
        scatter_bufs_by_batch.append(b"".join(bufs))

    scatter_cols_bytes = bytes(scatter_cols)
    for r in range(L.RANKS):
        comm_rel = plans[r][0].offset("comm")
        gd_off, ss_off, _, _ = k64_offsets[r]
        hub_hdr = (
            struct.pack(
                "<3I", 1 if r == hub else 0, comm_rel + gd_off if r == hub else 0, comm_rel + ss_off if r == hub else 0
            )
            + scatter_cols_bytes
        )
        payload = (
            ar_indices
            + ar_bufs_by_batch[0]
            + ar_bufs_by_batch[1]
            + hub_hdr
            + gather_indices
            + gather_bufs_by_batch[0]
            + gather_bufs_by_batch[1]
            + scatter_indices
            + scatter_bufs_by_batch[0]
            + scatter_bufs_by_batch[1]
        )
        table = fields[r, "lanes"]
        write(table, payload.ljust(table.nbytes, b"\x00"))

    _input_plans(binding, memories, plans, sources, write)


def _input_plans(binding, memories, plans, sources, write):
    fields = binding.fields
    external = binding.options["external_senders"]
    combined = []
    for b in range(len(sources)):
        if not external and (0, f"input_plan{b}") not in fields:
            continue
        transfers = []
        for r, (_, gathers) in enumerate(plans):
            if not (gathers & (1 << b)):
                continue
            src_ep, stride = binding.source_bindings[b][r]
            dst_ep = fields[r, "scratch"]
            if stride == 128:
                transfers.append(
                    (
                        src_ep.child,
                        src_ep.core,
                        src_ep.address,
                        0,
                        dst_ep.child,
                        dst_ep.core,
                        dst_ep.address,
                        1024 * b,
                        1024,
                    )
                )
            else:
                for row in range(8):
                    transfers.append(
                        (
                            src_ep.child,
                            src_ep.core,
                            src_ep.address,
                            row * stride,
                            dst_ep.child,
                            dst_ep.core,
                            dst_ep.address,
                            b * 1024 + row * 128,
                            128,
                        )
                    )
        if external:
            combined.extend(transfers)
            continue
        notify_addrs = {binding.placement[r]: fields[r, f"input_notify{b}"].address for r in range(80)}
        payload = _pack_phase(memories, binding.device_ids, binding.placement, transfers, notify_addrs)
        for r in range(80):
            target = fields[r, f"input_plan{b}"]
            write(target, payload[binding.placement[r]].ljust(target.nbytes, b"\x00"))

    if external:
        slots = tuple((c, k) for c in range(4) for k in range(30))
        outgoing = Counter((t[0], t[1]) for t in combined if t[-1])
        lengths = {s: (16 + 20 * outgoing[s] + 63) & ~63 for s in slots}
        rows = tuple(tuple(range(30)) for _ in range(4))
        sizes = tuple(tuple(lengths[c, k] + 64 for k in range(30)) for c in range(4))
        wins, rel = allocate_frames(binding.batch, memories, rows, sizes)
        addrs = {(c, k): wins[c][k] for c in range(4) for k in range(30)}
        notify = {s: addrs[s] + lengths[s] for s in slots}
        payloads = _pack_phase(memories, binding.device_ids, slots, combined, notify, with_mode=True)
        init = FrameInputs(binding.batch)
        tables = []
        for c in range(4):
            row_t = []
            for k in range(30):
                n, a, cnt = lengths[c, k], addrs[c, k], notify[c, k]
                init.write(
                    binding.batch.view(a.tensor((n,), DataType.UINT8), address=a, child=c, core=k),
                    payloads[c, k].ljust(n, b"\0"),
                )
                binding.batch.workspace(
                    binding.batch.view(cnt.tensor((64,), DataType.UINT8), address=cnt, child=c, core=k), data=0
                )
                row_t.append(a.tensor((n + 64,), DataType.UINT8))
            tables.append(tuple(row_t))
        init.retain(rel)
        binding.delivery = tuple(tables)


def _populate(binding, memories, plans, inputs, sources, targets, rotation, slots):
    batch, fields = binding.batch, binding.fields
    writes, static = [], []
    operands = {}

    def view(e, *, activation=False):
        tensor = e.tensor(shapes=(8, 64), dtype=DataType.BFLOAT16) if activation else e.tensor()
        return batch.view(tensor, child=e.child, core=e.core, address=e.address)

    def write(e, data, *, activation=False):
        target = view(e, activation=activation)
        batch.input(target, data=data)
        static.append(storage.region("C2 static", e.address, e.nbytes))
        return target

    def table(name, src, dst):
        peer_binding.prepare_sram_peers(batch, name=name, sources=src, targets=tuple(view(e) for e in dst))
        static.extend(storage.region(name, e.address, len(src) * peer_binding.ENDPOINT_BYTES) for e in dst)

    for r, ((plan, gathers), frame) in enumerate(zip(plans, binding.frames, strict=True)):
        for name, (at, size) in plan.fields.items():
            fields[r, name] = frame.slice(at, size)
        role = plan.role
        if role.state != L.MISSING:
            fields[role.state, "state"] = frame.slice(role.state_offset(binding.options["start"] & 1), 512)
        if targets and role.latent != L.MISSING:
            v = targets[role.latent]
            fields[role.latent, "latent"] = Endpoint(v.address, v.nbytes, v.child, v.core, v.device)
            if "next_prefix" in plan.fields:
                second = targets[8 + role.latent]
                fields[role.latent, "following"] = Endpoint(
                    second.address, second.nbytes, second.child, second.core, second.device
                )
                table("C2 second K prefix", (second,), (fields[r, "next_prefix"],))
        for name in ("kg", "comm", "inbox", "next_carry", "rotated", "normalized", "scratch", "latent"):
            if name not in plan.fields:
                continue
            e = fields[r, name].slice(0, 512) if name == "latent" else fields[r, name]
            writes.append(storage.region(name, e.address, e.nbytes))
            batch.output(view(e))
        for name in ("notify", "input_notify0", "input_notify1"):
            if name in plan.fields:
                e = fields[r, name]
                writes.append(storage.region(name, e.address, e.nbytes))
                batch.workspace(view(e), data=0)
        _bind_rank(fields, inputs, rotation, slots, r, plan, gathers, write, paired=bool(targets) and len(sources) == 2)
        for n, source in enumerate(sources):
            x = _activation(binding, source, n, r, gathers, view, write)
            if n and not targets:
                binding.batch.indirect_input(x)
            operands[n, r] = x.tensor

    _populate_collectives(binding, memories, plans, sources, targets, write)
    binding.writes = tuple(writes)
    binding.image = storage.Image(binding.worker, static, batch=batch)
    storage.activate_batch(batch, (binding.image,))
    return operands


def _validate_projection(inputs, sources, devices, batch, targets):
    start = inputs["start"]
    if inputs.get("ratio", 2) != 2:
        raise ValueError("C2 projection requires ratio=2")
    if type(start) is not int or not 0 <= start <= 131072 - 8 * len(sources):
        raise ValueError("invalid C2 cache range")
    if targets:
        sites = compressor_binding.prefixes(batch, targets, devices, 4, len(sources))
        if sites != tuple((0, r) for r in range(8)):
            raise ValueError("C2 K64 prefixes must use child zero Cores 0 through 7")
        if inputs.get("main_cache") is None or any(isinstance(source, dict) for source in sources):
            raise ValueError("C2 requires a main cache and Host or same-graph HC activations")
    if np.asarray(inputs["gamma"]).shape != (512,) or (start & 1 and np.asarray(inputs["state"]).shape != (2, 512)):
        raise ValueError("C2 projection requires gamma[512] and carry[2,512]")
    for name in ("wk", "wg"):
        if np.asarray(inputs[name]).shape != (512, 5120):
            raise ValueError("C2 projection requires [512,5120] weights")
    return start


def activations(inputs):
    sources = [inputs["norm"] if "norm" in inputs else inputs["x"]]
    if "following" in inputs:
        sources.append(inputs["following"])
    return sources


def prepare(
    batch,
    inputs,
    *,
    device_ids=(0, 1, 2, 3),
    placement=None,
    members=None,
    arena_offset=None,
    targets=(),
    group_id=3,
    binding_type=Binding,
):
    """Plan every field before the outer owner initializes the shared SRAM batch."""
    if (arena_offset is None) != bool(targets):
        raise ValueError("composed C2 requires the actual eight K input receivers per batch")
    worker = batch.worker
    devices = tuple(device_ids)
    members = tuple(range(80)) if members is None else tuple(members)
    sites, ranks = compressor_binding.positions(members, placement)
    sources = activations(inputs)
    bindings = tuple(compressor_binding.activation(source, worker, batch) for source in sources)
    publications = tuple(src["publication"] for src in sources if isinstance(src, dict))
    if publications:
        held = ExitStack()
        batch.callback(held.close)
        for publication in dict.fromkeys(publications):
            if not publication.completion.finalized:
                raise ValueError("HC norm completion not finalized")
            publication.generation.retain(worker, held)
    memories = require_die(worker, devices)
    start = _validate_projection(inputs, sources, devices, batch, targets)
    cache = inputs.get("main_cache")
    rotation = None
    pool_updates = slots = ()
    if cache is not None:
        pool = cache["pool"]
        if pool.get("memory") != "global":
            raise ValueError("C2 main pool must bind native external GM")
        rows = 4 * len(sources)
        rotation = np.asarray(inputs["main_rotation"], "<f4")
        if rotation.shape != (rows, 32, 2):
            raise ValueError("main_rotation shape")
        pool_updates = main_updates(worker, cache, devices, start // 2, rows, batch=batch)
        slots = cache_slots(cache["table"], pool["shape"][0], start // 2, rows)
    roles = L.roles(sites, targets[:8], odd=start & 1, batches=len(sources))
    input_plan_sizes = []
    for b, parts in enumerate(bindings):
        if not parts:
            input_plan_sizes.append(0)
            continue
        outgoing = {}
        for r, site in enumerate(sites):
            src, stride = parts[r]
            if (src.child, src.core) == site and stride == 128:
                continue
            count = 1 if stride == 128 else 8
            key = src.child, src.core
            outgoing[key] = outgoing.get(key, 0) + count
        input_plan_sizes.append(12 + 20 * max(outgoing.values()) if outgoing else 0)
    external = any((ep.child, ep.core) not in sites for parts in bindings for ep, _ in parts)
    if external:
        input_plan_sizes = [0] * len(sources)
    plans = [
        _plan_role(
            role,
            sites[i],
            i,
            bindings,
            odd=start & 1,
            main=cache is not None,
            targets=targets,
            input_plan_sizes=input_plan_sizes,
        )
        for i, role in enumerate(roles)
    ]
    if targets and any(gathers for _, gathers in plans):
        raise ValueError("composed C2 requires each pending HC activation on its physical projection Core")
    frames = compressor_binding.frames(
        worker,
        memories,
        devices,
        sites,
        ranks,
        [p.size for p, _ in plans],
        batch if targets else None,
        arena_offset,
        bindings,
    )
    options = dict(
        external_senders=external, batches=len(sources), owners=members[:8], start=start, main=cache is not None
    )
    binding = binding_type(
        batch,
        devices,
        sites,
        ranks,
        roles,
        frames,
        {},
        options,
        (),
        (),
        (),
        bindings,
        cache,
        pool_updates,
        (),
        norm_publications=publications,
    )
    operands = _populate(binding, memories, plans, inputs, sources, targets, rotation, slots)
    _arguments(binding, operands, targets, group_id)
    binding.original = binding._signature()
    binding.validate()
    return binding
