# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Bind local WO projections, resident activations and ordered partials."""

from simpler.task_interface import DataType

from .....common.deployment import FrameInputs, allocate_frames, core_lists, require_die
from .....common.peer_binding import prepare_sram_peers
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


def prepare(batch, weights, activations, *, device_ids, placement=None, sources=None):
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
        L.PARTIAL if r is None else L.SCRATCH + (L.ACTIVATION if i in remote else 0) for i, r in enumerate(projections)
    ]
    payload = L.WEIGHT_BYTES + (0 if pairs else L.ACTIVATION)
    sizes = [
        length + L.TABLE_BYTES + (payload if projection is not None else 0)
        for projection, length in zip(projections, writable, strict=True)
    ]
    windows, cleanup = allocate_frames(batch, memories, rows, tuple(tuple(sizes[c::4]) for c in range(4)))
    initial = FrameInputs(batch)
    partials, tables, operands, arenas, outputs = [None] * 64, [], [], [], []
    for rank, (child, core) in enumerate(slots):
        address = windows[child][rank // 4]

        def field(offset, shape, dtype=DataType.UINT8, *, base=address, c=child, k=core):
            start = base + offset
            return batch.view(start.tensor(shape, dtype), address=start, child=c, core=k)

        length = writable[rank]
        arenas.append(address.tensor((length,), DataType.UINT8))
        outputs.append(field(L.OUT, (8, 64), DataType.BFLOAT16))
        batch.output(outputs[-1])
        tables.append(field(length, (L.TABLE_BYTES,)))
        projection = projections[rank]
        if projection is None:
            operands.append(None)
            continue
        partial = field(L.PARTIAL, (8, 5120), DataType.FLOAT32)
        batch.workspace(partial)
        partials[projection] = partial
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
    directory = prepare_sram_peers(batch, name="WO partials", sources=partials, targets=tables)
    initial.retain(cleanup, tables)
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
        tables=directory.endpoints,
        operands=operands,
    )
