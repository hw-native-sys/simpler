# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Bind the complete C2 projection and its local or distributed output receivers."""

from contextlib import ExitStack
from dataclasses import dataclass, field
from typing import TypedDict

import numpy as np
from simpler.buffer import FixedMemoryAddress
from simpler.task_interface import DataType, TaskArgs, TensorArgType
from simpler.worker import RunHandle, Worker
from simpler.wse import SramBinding

from .....common import compressor_binding, peer_binding
from .....common import fixed_global_regions as storage
from .....common.c1_cache import cache_slots, main_updates
from .....common.deployment import pack_core_list, require_die
from .....common.host_binding import encode_bf16
from .....common.tensor_transfer import Endpoint
from . import layout as L

BLOCKS = 20
SCALARS = 23
DIRECT_SCALARS = SCALARS + 1 + BLOCKS


def _plan_role(role, site, rank, activations, *, odd, main, targets):
    f = L.Frame(role)
    pool = role.pool != L.MISSING
    f.reserve("table", 3200 if role.reducer != L.MISSING else 0)
    f.reserve("routes", len(role.routes))
    if pool:
        f.reserve("gamma", 2048)
        if role.pool == 0 and odd:
            f.reserve("carry", 4096)
            f.reserve("next_carry", 4096 if len(activations) > 1 else 0)
        if main:
            f.reserve("rotation", 256 * len(activations))
            f.reserve("rotated", 128)
        f.reserve("normalized", 896)
    if role.latent != L.MISSING:
        f.reserve("latent_table", 40 * (4 - int(pool)))
        if not targets:
            f.reserve("latent", 1024)
        elif len(activations) == 2:
            f.reserve("next_prefix", 40)
    gathers = 0
    for n, parts in enumerate(activations):
        if parts:
            src, stride = parts[rank]
            if (src.child, src.core) != site or stride != 128:
                gathers |= 1 << n
    if gathers:
        f.reserve("scratch", 1024)
    for n, parts in enumerate(activations):
        if not parts:
            f.reserve(f"x{n}", 1024)
        elif gathers & (1 << n):
            f.reserve(f"source{n}", 8 * 40)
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
    if role.routes:
        write(fields[r, "routes"], role.routes)
    for name in ("wk", "wg"):
        write(fields[r, name], encode_bf16(np.asarray(inputs[name])[:, r * 64 : (r + 1) * 64].T))


def _activation(binding, source, n, r, gathers, view, write, table):
    parts = binding.source_bindings[n]
    if not parts:
        e = binding.fields[r, f"x{n}"]
        return write(e, encode_bf16(np.asarray(source)[:, r * 64 : (r + 1) * 64]), activation=True)
    e, stride = parts[r]
    if isinstance(source, dict):
        x = view(e, activation=True)
        binding.batch.input(x)
    else:
        x = source[r]
    if gathers & (1 << n):
        dst = binding.fields[r, f"source{n}"]
        table("C2 hidden", [view(e.slice(row * stride, 128)) for row in range(8)], (dst,))
        return view(dst)
    return x


def _populate(binding, plans, inputs, sources, targets, rotation, slots):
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
        for name in ("kg", "next_carry", "rotated", "normalized", "scratch", "latent"):
            if name not in plan.fields:
                continue
            e = fields[r, name]
            if name == "latent":
                e = e.slice(0, 512)
            writes.append(storage.region(name, e.address, e.nbytes))
            batch.output(view(e))
        _bind_rank(fields, inputs, rotation, slots, r, plan, gathers, write, paired=bool(targets) and len(sources) == 2)
        for n, source in enumerate(sources):
            x = _activation(binding, source, n, r, gathers, view, write, table)
            if n and not targets:
                binding.batch.indirect_input(x)
            operands[n, r] = x.tensor
    table(
        "C2 partial", [view(fields[i, "kg"]) for i in range(80)], [ep for (_, n), ep in fields.items() if n == "table"]
    )
    pools = sorted((role.pool, r) for r, role in enumerate(binding.roles) if role.pool != L.MISSING)
    for r, role in enumerate(binding.roles):
        if role.latent == L.MISSING:
            continue
        src = []
        for _, producer in pools:
            if producer != r:
                ordinal = role.latent - int(role.latent > binding.roles[producer].latent)
                src.append(view(fields[producer, "normalized"].slice(128 * ordinal, 128)))
        table("C2 latent", src, (fields[r, "latent_table"],))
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
    plans = [
        _plan_role(role, sites[i], i, bindings, odd=start & 1, main=cache is not None, targets=targets)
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
    options = dict(batches=len(sources), owners=members[:8], start=start, main=cache is not None)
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
    operands = _populate(binding, plans, inputs, sources, targets, rotation, slots)
    _arguments(binding, operands, targets, group_id)
    binding.original = binding._signature()
    binding.validate()
    return binding
