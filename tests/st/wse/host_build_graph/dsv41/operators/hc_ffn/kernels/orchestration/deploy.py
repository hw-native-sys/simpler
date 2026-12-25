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

from .....common.deployment import FrameInputs, allocate_frames
from .....common.tensor_transfer import Endpoint
from .....common.topology import device_id, interleaved_owner, physical_core_id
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


def _initialize(initial, address, slot, device, rank, inputs, resident, *, inline_workspace=False):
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

    batch.output(region(L.Z, L.FRAME_BYTES - L.Z))
    arena = region(0, L.FRAME_BYTES)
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
    workspace = None
    if inline_workspace:
        ws_start = (cursor + L.WORKSPACE_ALIGNMENT - 1) // L.WORKSPACE_ALIGNMENT * L.WORKSPACE_ALIGNMENT
        ws_size = L.STANDALONE_WORKSPACE_BYTES
        ws_addr = address + ws_start
        workspace = batch.view(ws_addr.tensor((ws_size,), DT.UINT8), address=ws_addr, child=child, core=core)
        # Reset only the deployment marker. C++ initializes the used prefix on first launch.
        batch.workspace(ws_addr.tensor((1,), DT.UINT8), address=ws_addr, data=0, child=child, core=core)
        rest = ws_addr + 1
        batch.workspace(rest.tensor((ws_size - 1,), DT.UINT8), address=rest, child=child, core=core)
        cursor = ws_start + ws_size
    return (arena.tensor, *operands), region(0, cursor).tensor, workspace


def prepare(batch, inputs, *, device_ids, owners, placement, pending):
    device = device_id(batch.worker, device_ids)
    devices = (device,)
    owners = tuple(range(80)) if owners is None else tuple(owners)
    if len(owners) != 80 or len(set(owners)) != 80 or any(type(o) is not int or o not in range(120) for o in owners):
        raise ValueError("HC FFN requires 80 distinct owners within the 120-Core die")
    slots = tuple((0, physical_core_id(interleaved_owner(owner), placement)) for owner in owners)
    memories = (batch.worker.device_memory(),)
    rows = tuple(tuple(slots[r][1] for r in range(first, first + 20)) for first in range(0, 80, 20))
    resident = _sources(batch, inputs, devices, pending)
    masks, sizes = [], []
    for rank, slot in enumerate(slots):
        mask, size = 0, L.FRAME_BYTES
        for index, (name, count, _, _) in enumerate(FIELDS):
            if name in resident:
                source = resident[name][rank]
                if (source.child, source.core) == slot:
                    continue
                window = memories[slot[0]].get_base_addr(deviceid=source.device, coreid=source.core)
                if window.identity != source.window.identity or window.base != source.window.base:
                    raise ValueError("HC peer activation is inaccessible")
                mask |= 1 << index
            else:
                size += count
        if not pending:
            size = (
                size + L.WORKSPACE_ALIGNMENT - 1
            ) // L.WORKSPACE_ALIGNMENT * L.WORKSPACE_ALIGNMENT + L.STANDALONE_WORKSPACE_BYTES
        masks.append(mask)
        sizes.append(size)
    addresses, cleanup = allocate_frames(batch, tuple(core for _, core in slots), sizes)
    initial = FrameInputs(batch)
    plans = [
        _initialize(initial, address, slot, device, rank, inputs, resident, inline_workspace=not pending)
        for rank, (address, slot) in enumerate(zip(addresses, slots, strict=True))
    ]
    blocks, frames, workspaces = zip(*plans, strict=True)
    initial.retain(cleanup)
    outputs = {
        name: tuple(
            Endpoint(address + offset, size, child, core, device)
            for address, (child, core) in zip(addresses, slots, strict=True)
        )
        for name, offset, size in OUTPUTS
    }
    result = dict(
        frame_bytes=L.FRAME_BYTES,
        worker=batch.worker,
        batch=batch,
        cleanup=cleanup,
        cores=rows,
        placement=slots,
        owners=tuple(core for child, core in slots),
        sources=tuple(view.tensor for views in resident.values() for view in views),
        device_ids=devices,
        masks=tuple(masks),
        workspace_cores=slots,
        blocks=blocks,
        rank_frames=frames,
        outputs=outputs,
        resident=resident,
        pending={
            name: dict(frames=frames, offset=offset, nbytes=size, placement=slots) for name, offset, size in OUTPUTS
        },
    )
    if not pending:
        result["workspace"] = dict(zip(slots, workspaces, strict=True))
    return result
