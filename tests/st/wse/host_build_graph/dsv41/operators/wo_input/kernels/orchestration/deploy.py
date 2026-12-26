# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Bind the 64 head owners and their local packet and gathered output storage."""

from math import prod

from simpler.task_interface import DataType, get_element_size
from simpler.wse import SramOperand

from .....common.deployment import FrameInputs, allocate_frames
from .....common.fixed_global_regions import native_span
from .....common.tensor_transfer import Endpoint
from .....common.topology import CORES, device_id, physical_core_id, region_owner
from . import layout as L


def _source(batch, value, shape, dtype, devices, windows):
    if isinstance(value, SramOperand):
        batch.indirect_input(value)
        view = value
    elif isinstance(value, Endpoint):
        if value.device_id != devices[value.child] or value.nbytes != prod(shape) * get_element_size(dtype):
            raise ValueError("WO input endpoint owner or length mismatch")
        view = batch.input(value.address.tensor(shape, dtype), child=value.child, core=value.core)
    else:
        start, size = native_span(value)
        for child, core, window in windows:
            if window.base <= start and start + size <= window.base + window.nbytes:
                view = batch.input(value, child=child, core=core)
                break
        else:
            raise ValueError("WO input requires resident SRAM")
    if tuple(view.tensor.shapes) != shape or view.tensor.dtype != dtype.value or not view.contiguous:
        raise ValueError(f"expected contiguous {dtype} {shape}")
    return view


def prepare(batch, *, device_ids, placement, sources, heads, replicas, coefficients):
    device = device_id(batch.worker, device_ids)
    devices = (device,)
    cores = tuple(physical_core_id(owner, placement) for owner in range(CORES))
    memory = batch.worker.device_memory()
    physical = tuple((0, core, memory.get_base_addr(coreid=core)) for core in cores)
    for _, core, window in physical:
        if memory.get_base_addr(coreid=core, deviceid=device).identity != window.identity:
            raise ValueError("physical Device differs from the Worker's selected Device")
    if len(sources) not in (0, 1, 16) or (not replicas and coefficients is None):
        raise ValueError("expected complete attention or 16 roots and at least one rotation source")
    shape = (16, 32, 512) if len(sources) == 1 else (32, 512)
    attention = tuple(_source(batch, v, shape, DataType.BFLOAT16, devices, physical) for v in sources)
    rotation = tuple(_source(batch, v, (8, 32, 2), DataType.FLOAT32, devices, physical) for v in replicas)
    local = {}
    for view in rotation:
        existing = local.setdefault((view.child, view.core), view)
        if existing.base != view.base or existing.tensor.buffer != view.tensor.buffer:
            raise ValueError("conflicting rotation replicas on one Core")
    active = tuple(cores[region_owner(index // 16, index % 16)] for index in range(64))
    sizes = tuple(
        L.FRAME_BYTES + (2048 if coefficients is not None and (0, core) not in local else 0) for core in active
    )
    windows, cleanup = allocate_frames(batch, active, sizes)
    initial = FrameInputs(batch)
    ordered = tuple(
        (0, cores[region_owner(reticle, block)])
        for start in (0, 8)
        for reticle in range(4)
        for block in range(start, start + 8)
    ) + tuple((0, cores[region_owner(reticle, block)]) for block in range(16, 30) for reticle in range(4))
    tables = [None] * 64
    remote = 0
    outputs = dict(codes=[], scales=[])
    operands = dict(codes=[], scales=[])
    for rank in range(64):
        half, rem = divmod(rank, 32)
        reticle, local_col = divmod(rem, 8)
        index = 16 * reticle + 8 * half + local_col
        core = active[index]
        address = windows[index]
        owner = dict(child=0, core=core)
        if heads is not None:
            view = batch.view(address.tensor((8, 512), DataType.BFLOAT16), address=address, **owner)
            initial.write(view, heads[rank])
        # Resident heads are gathered into the input portion of the I/O frame.
        writable = L.CODES if heads is not None else L.HEADS
        output = address + writable
        batch.output(batch.view(output.tensor((L.FRAME_BYTES - writable,), DataType.UINT8), address=output, **owner))
        table = local.get((0, core))
        if table is None and coefficients is not None:
            target = address + L.FRAME_BYTES
            table = batch.view(target.tensor((8, 32, 2), DataType.FLOAT32), address=target, **owner)
            initial.write(table, coefficients)
        if table is None:
            table = rotation[rank % len(rotation)]
            remote |= 1 << index
        tables[index] = table
        for name, offset, size in (("codes", L.CODES, 32768), ("scales", L.SCALES, 1024)):
            target = address + offset
            operands[name].append(batch.view(target.tensor((8, size // 8), DataType.UINT8), address=target, **owner))
            outputs[name].append(Endpoint(address + offset, size, 0, core, device))
    initial.retain(cleanup)
    return dict(
        frame_bytes=L.FRAME_BYTES,
        workspace_cores=tuple((0, core) for core in active),
        worker=batch.worker,
        batch=batch,
        cleanup=cleanup,
        device_ids=devices,
        cores=active,
        placement=ordered,
        windows=windows,
        attention=attention,
        rotation=tuple(tables),
        remote=remote,
        operands={name: tuple(values) for name, values in operands.items()},
        outputs={name: tuple(values) for name, values in outputs.items()},
    )
