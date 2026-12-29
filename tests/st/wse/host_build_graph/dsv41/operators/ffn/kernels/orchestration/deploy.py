# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Bind local FFN weights, activation replicas and slot collectives."""

from contextlib import ExitStack
from dataclasses import dataclass, field

import numpy as np
from simpler.task_interface import DataType, TaskArgs, TensorArgType

from .....common import fixed_global_regions as storage
from .....common.deployment import EXPERT_UP, allocate_frames, expert_owners
from .....common.peer_binding import ENDPOINT_BYTES, prepare_sram_peers
from .....common.role_frames import Frame, reserve
from .....common.tensor_transfer import Endpoint
from .....common.topology import device_id, interleaved_owner, physical_core_id

DOWN_GROUPS = tuple((root,) + tuple(block for block in range(80) if block != root) for root in (0, 30, 60)) + (
    (90,) + tuple(block for block in range(80, 120) if block != 90),
)
DOWN_WIDTHS = (64, 64, 64, 128)


LOCAL_TOKENS = 8


FIELDS = ("gate_w", "gate_s", "up_w", "up_s", "hidden", "workspace") + tuple(
    f"{slot}_{key}"
    for slot in range(4)
    for key in ("input", "source", "q", "s", "w", "ws", "local", "output", "packed")
)


def weight_matrices(payload, *, slots=range(4)):
    cursor = 0
    matrices = []
    for slot in slots:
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


def _activation(plan, slot, inputs, cap, role, owner, owner_set, sources, pending, batch):
    up, packed = role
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
        return
    members = EXPERT_UP[slot]
    rank = next((r for r in members if gate["owners"][r] == owner), None)
    if rank is None:
        rank = next((r for r in members if gate["owners"][r] in owner_set), members[0])
    ep = gate["plans"][rank].endpoint("dispatch").slice(0 if up else cap * 5280, size)
    sources[slot] = (batch.view if pending else batch.input)(
        ep.tensor(), child=ep.child, core=ep.core, address=ep.address if pending else None
    )
    plan.table(f"{slot}_source", 1)
    if gate["owners"][rank] != owner:
        plan.sizes[name] = size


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


def prepare(batch, inputs, payload, capacity, device_ids, placement, pending):
    devices = (device_id(batch.worker, device_ids),)
    if type(capacity) is not int or capacity <= 0 or capacity % 8:
        raise ValueError("FFN requires positive multiple-of-eight capacity")
    if inputs.get("gate") is not None and devices != inputs["gate"]["device_ids"]:
        raise ValueError("Gate belongs to another Device mapping")
    owners = expert_owners(placement=placement, remapped=inputs.get("options", {}).get("remapped", False))
    owner_set = set(owners)
    keep = bool(inputs.get("keep_down_shards", False))
    matrices = weight_matrices(payload)
    plans = tuple(Frame(FIELDS) for _ in owners)
    sources = [{} for _ in owners]
    words = list(owners)
    for slot, (up, group) in enumerate(zip(EXPERT_UP, DOWN_GROUPS, strict=True)):
        down = sorted(group) if keep else group
        pack = 1 if slot == 3 else 2
        gw, gs, uw, us, dw, ds = matrices[slot]
        for rank in sorted(set(up) | set(down)):
            plan = plans[rank]
            _activation(
                plan,
                slot,
                inputs,
                capacity,
                (rank in up, keep and rank in down),
                owners[rank],
                owner_set,
                sources[rank],
                pending,
                batch,
            )
            if rank in up:
                words[rank] |= (slot + 1) << 8
                width = 2304 // len(up)
                first = up.index(rank) * width
                for key, w, s in (("gate", gw, gs), ("up", uw, us)):
                    plan.put(key + "_w", w[:, first // pack : (first + width) // pack].tobytes())
                    plan.put(key + "_s", s[first : first + width].tobytes())
                plan.sizes["hidden"] = capacity * (width + width // 32)
            if rank in down:
                width = DOWN_WIDTHS[slot]
                first = down.index(rank) * width
                plan.put(f"{slot}_w", dw[:, first // pack : (first + width) // pack].tobytes())
                plan.put(f"{slot}_ws", ds[first : first + width].tobytes())
                _reserve_down(plan, slot, capacity, keep)
        plans[group[0]].output(f"{slot}_output", capacity * 10240)
        # Only routed slots supplied by Gate can change valid length during execution.
        if inputs.get("gate") is None or slot == 3:
            rows = 8 if inputs.get("gate") is not None else len(inputs["shards"][slot][0])
            for rank in down:
                for key, width in (("q", 2304), ("s", 72)):
                    plans[rank].initialize_range(f"{slot}_{key}", rows * width, bytes((capacity - rows) * width))
            plans[group[0]].initialize_range(f"{slot}_output", rows * 10240, bytes((capacity - rows) * 10240))
    for rank, plan in enumerate(plans):
        is_root = rank in (0, 30, 60, 90)
        plan.output("workspace", 21504 + (10240 if is_root else 5120) * capacity)
    result, static = reserve(batch, devices, owners, plans)
    for plan, views in zip(plans, sources, strict=True):
        for slot, view in views.items():
            plan.peers(f"{slot}_source", [view])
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
    arguments: TaskArgs
    outputs: dict
    cleanup: ExitStack
    image: storage.Image
    writes: tuple
    participants: tuple
    original: tuple = field(init=False, repr=False)

    def _signature(self):
        return (
            self.batch,
            storage.arguments(self.arguments),
            tuple(self.outputs.items()),
            self.image,
            self.writes,
            self.participants,
        )

    def __post_init__(self):
        self.original = self._signature()

    def validate(self):
        if self.original != self._signature():
            raise ValueError("Combine arguments or output owners changed after preparation")
        self.image.require(self.batch.worker, 0)
        storage.preflight(self.batch.worker, self.writes)


def _combine_sources(experts, routes, mixed, devices, sites):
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
    for rank, site in enumerate(sites):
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


def _source_views(batch, sources):
    for ep, width in zip(sources[:4], DOWN_WIDTHS, strict=True):
        yield _view(batch, ep, (LOCAL_TOKENS, width), DataType.BFLOAT16)
    for ep in sources[4 : 4 + LOCAL_TOKENS]:
        yield _view(batch, ep)
    yield _view(batch, sources[-2], (LOCAL_TOKENS, 4, WIDTH), DataType.BFLOAT16)
    yield _view(batch, sources[-1], (LOCAL_TOKENS, 24), DataType.FLOAT32)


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


def bind_combine(batch, experts, routes, mixed, remote, device_ids, group_id):
    if type(group_id) is not int or group_id not in range(8):
        raise ValueError("Combine requires the dense HC QA Group")
    devices = (device_id(batch.worker, device_ids),)
    sites = [(0, physical_core_id(interleaved_owner(r))) for r in range(HIDDEN_OWNERS)]
    sources = _combine_sources(experts, routes, mixed, devices, sites)
    ep_inputs = _ep_inputs(batch, remote, devices)
    lengths = [
        COMBINE_FRAME_BYTES + (0 if (fields[-1].child, fields[-1].core) == site else COEFFICIENT_SCRATCH)
        for fields, site in zip(sources, sites, strict=True)
    ]
    sizes = [n + TABLE_BYTES + (REMOTE_BYTES if ep_inputs is None else 0) for n in lengths]
    addresses, cleanup = allocate_frames(batch, tuple(core for _, core in sites), sizes)
    stage = TaskArgs()
    outputs = {"x": [], "pre_mix": []}
    stable, writes = [], []
    for rank, fields in enumerate(sources):
        child, core = sites[rank]
        address = addresses[rank]
        arena = Endpoint(address, sizes[rank], child, core, devices[child])
        frame = _view(batch, arena.slice(0, lengths[rank]))
        batch.output(frame)
        writes.append(storage.region("Combine frame", address, frame.nbytes))
        outputs["x"].append(arena.slice(0, X_BYTES))
        outputs["pre_mix"].append(arena.slice(X_BYTES, MIX_BYTES))
        if ep_inputs is None:
            ep = arena.slice(frame.nbytes, REMOTE_BYTES)
            expert = _view(batch, ep, (LOCAL_TOKENS, 3, WIDTH), DataType.BFLOAT16)
            batch.input(expert, data=remote[rank])
        else:
            expert = ep_inputs[rank]
        table = _view(batch, arena.slice(arena.nbytes - TABLE_BYTES, TABLE_BYTES))
        peers = prepare_sram_peers(
            batch, name="Combine", sources=(*_source_views(batch, fields), expert), targets=(table,)
        )
        stable.append(storage.region("Combine static", address + frame.nbytes, arena.nbytes - frame.nbytes))
        stage.add_tensor(frame.tensor, TensorArgType.INOUT)
        stage.add_tensor(peers.endpoints[0], TensorArgType.INPUT)
    # Keep output views stable; only the 80 hidden owners hold Combine arenas.
    participants = tuple(core for _, core in sites)
    arenas, release = allocate_frames(batch, participants, (32768,) * len(participants))
    cleanup.callback(release.close)
    for core, base in zip(participants, arenas, strict=True):
        view = _view(batch, Endpoint(base, 32768, 0, core, devices[0]))
        batch.workspace(view)
        stage.add_tensor(view.tensor, TensorArgType.INOUT)
    stage.add_scalar(group_id)
    image = storage.Image(batch.worker, stable, batch=batch)
    storage.activate_batch(batch, (image,))
    return CombineBinding(
        batch, stage, {k: tuple(v) for k, v in outputs.items()}, cleanup, image, tuple(writes), participants
    )
