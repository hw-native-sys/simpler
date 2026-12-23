# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Prepare HC rank-local inputs and the statistics AllReduce."""

from simpler.task_interface import DataType as DT

from .....common.deployment import (
    FrameInputs,
    allocate_frames,
    collective_table,
    place_blocks,
    require_die,
)
from .....common.tensor_transfer import Endpoint
from . import layout as L

FIELDS = (
    ("residual", 4096, (8, 4, 64), DT.BFLOAT16),
    ("attention", 1024, (8, 64), DT.BFLOAT16),
    ("coeff", 768, (8, 24), DT.FLOAT32),
)
OUTPUTS = (("post_z", L.Z, 4096), ("xffn", L.NORM, 1024), ("ffn_coeff", L.FFN_COEFF, 768))


def _sources(batch, inputs, devices, pending):
    resident = {}
    for name, size, shape, dtype in FIELDS:
        values = inputs[name]
        if not isinstance(values, tuple):
            continue
        if len(values) != 80:
            raise ValueError(f"HC {name} requires 80 shards")
        views = []
        for ep in values:
            if ep.device_id != devices[ep.child] or ep.nbytes != size:
                raise ValueError(f"HC {name} has incorrect owner or size")
            tensor = ep.tensor(shapes=shape, dtype=dtype)
            view = (batch.view if pending else batch.input)(
                tensor, child=ep.child, core=ep.core, address=ep.address if pending else None
            )
            if view.device != ep.device_id:
                raise ValueError("HC source Device mapping differs from Worker")
            views.append(view)
        resident[name] = views
    return resident


def _initialize(initial, address, slot, device, rank, inputs, resident, mask):
    batch = initial.batch
    child, core = slot

    def region(offset, count):
        start = address + offset
        return batch.view(start.tensor((count,), DT.UINT8), address=start, child=child, core=core)

    col = slice(rank * 64, rank * 64 + 64)
    for start, payload in (
        (L.FN, inputs["fn"][:, col, :].tobytes()),
        (L.SCALE, inputs["scale"]),
        (L.BIAS, inputs["bias"]),
        (L.GAMMA, inputs["gamma"][col].tobytes()),
    ):
        initial.write(region(start, len(payload)), payload)
    batch.output(region(L.Z, L.TABLE - L.Z))
    batch.workspace(region(L.PARTIAL, L.NOTIFY - L.PARTIAL))
    batch.counters(region(L.NOTIFY, L.INPUTS - L.NOTIFY))
    remote = sum(size for index, (_, size, _, _) in enumerate(FIELDS) if mask & (1 << index))
    if remote:
        batch.workspace(region(L.INPUTS, remote))
    arena = region(0, L.INPUTS + remote)
    if arena.device != device:
        raise ValueError("HC destination Device mapping differs from Worker")
    cursor = arena.nbytes
    operands = []
    for name, size, shape, dtype in FIELDS:
        if name in resident:
            value = resident[name][rank].tensor
        else:
            payload = inputs[name] if name == "coeff" else inputs[name][..., col].tobytes()
            initial.write(region(cursor, size), payload)
            value = (address + cursor).tensor(shape, dtype)
            cursor += size
        operands.append(value)
    return (arena.tensor, *operands), region(0, cursor).tensor, region(L.TABLE, L.PARTIAL - L.TABLE)


def prepare(batch, inputs, *, device_ids, owners, placement, pending):
    owners = tuple(range(80)) if owners is None else tuple(owners)
    if len(owners) != 80 or len(set(owners)) != 80 or any(type(o) is not int or o not in range(120) for o in owners):
        raise ValueError("HC FFN requires 80 distinct owners within the 120-Core die")
    slots = place_blocks(((owner % 4, owner // 4) for owner in owners), placement)
    ranks = tuple(tuple(r for r, (owner, _) in enumerate(slots) if owner == child) for child in range(4))
    rows = tuple(tuple(slots[r][1] for r in local) for local in ranks)
    if any(len(row) != 20 for row in rows):
        raise ValueError("HC FFN requires 20 owners on each Device")
    memories = require_die(batch.worker, device_ids)
    resident = _sources(batch, inputs, device_ids, pending)
    masks, sizes = [], []
    for rank, slot in enumerate(slots):
        mask, size = 0, L.INPUTS
        for index, (name, count, _, _) in enumerate(FIELDS):
            if name in resident:
                source = resident[name][rank]
                if (source.child, source.core) == slot:
                    continue
                window = memories[slot[0]].get_base_addr(deviceid=source.device, coreid=source.core)
                if window.identity != source.window.identity or window.base != source.window.base:
                    raise ValueError("HC peer activation is inaccessible")
                mask |= 1 << index
            size += count
        masks.append(mask)
        sizes.append(size)
    windows, cleanup = allocate_frames(batch, memories, rows, tuple(tuple(sizes[r] for r in local) for local in ranks))
    initial = FrameInputs(batch)
    by_child = tuple(map(iter, windows))
    addresses = tuple(next(by_child[child]) for child, _ in slots)
    plans = [
        _initialize(initial, address, slot, device_ids[slot[0]], rank, inputs, resident, masks[rank])
        for rank, (address, slot) in enumerate(zip(addresses, slots, strict=True))
    ]
    blocks, frames, tables = zip(*plans, strict=True)
    members = sorted(slots, key=lambda slot: (device_ids[slot[0]], slot[1]))

    def buffers(pe):
        return collective_table(
            memories,
            slots,
            addresses,
            members,
            pe,
            lambda base: (
                base + L.PARTIAL + 512 * pe,
                512,
                base + L.PARTIAL + 2048 + 512 * pe,
                512,
                base + L.PARTIAL + 4096 + 1024 * pe,
                1024,
                base + L.NOTIFY + 4 * 13 * pe,
                13,
            ),
        )

    data = b"".join(buffers(pe) for pe in range(4))
    for table in tables:
        initial.write(table, data)
    initial.retain(cleanup)
    outputs = {
        name: tuple(
            Endpoint(address + offset, size, child, core, device_ids[child])
            for address, (child, core) in zip(addresses, slots, strict=True)
        )
        for name, offset, size in OUTPUTS
    }
    return dict(
        worker=batch.worker,
        batch=batch,
        cleanup=cleanup,
        cores=rows,
        placement=slots,
        owners=tuple(30 * child + core for child, core in slots),
        sources=tuple(view.tensor for views in resident.values() for view in views),
        device_ids=tuple(device_ids),
        masks=tuple(masks),
        ranks=ranks,
        blocks=blocks,
        rank_frames=frames,
        outputs=outputs,
        resident=resident,
        pending={
            name: dict(frames=frames, offset=offset, nbytes=size, placement=slots) for name, offset, size in OUTPUTS
        },
    )
