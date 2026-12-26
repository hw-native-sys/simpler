# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Bind complete native HC operands and reserve pending physical storage."""

import struct

import numpy as np
from simpler.task_interface import DataType, TaskArgs, TensorArgType

from .....common.deployment import (
    FrameInputs,
    allocate_frames,
    core_lists,
    pack_core_list,
    require_device_order,
    require_die,
)
from .....common.host_binding import resident_dependencies
from .....common.host_binding import tensor_endpoint as endpoint
from .....common.tensor_transfer import Endpoint
from .layout import (
    ARENA_BYTES,
    COMM_DST,
    COMM_NOTIFY,
    COMM_NOTIFY_BYTES,
    COMM_SCRATCH,
    COMM_SCRATCH_BYTES,
    COMM_SRC,
    FIELDS,
    FRAME_BYTES,
    INPUT_NOTIFY_OFFSET,
    PACKED_NOTIFY_OFFSET,
    REDUCTION_TABLE_BYTES,
    STAT_NOTIFY_OFFSET,
    TABLE_BYTES,
)

OPERANDS = ("x", "pre_mix", "fn", "gamma", "scales", "base", "wqa", "wscale")
SPECS = {
    "x": ((8, 4, 5120), DataType.BFLOAT16, (8, 4, 64)),
    "pre_mix": ((8, 4), DataType.FLOAT32, (8, 4)),
    "fn": ((4, 5120, 48), DataType.UINT16, (4, 64, 48)),
    "gamma": ((5120,), DataType.BFLOAT16, (64,)),
    "scales": ((3,), DataType.FLOAT32, (3,)),
    "base": ((24,), DataType.FLOAT32, (24,)),
    "wqa": ((40, 5120, 32), DataType.UINT8, (40, 64, 32)),
    "wscale": ((1280, 160), DataType.UINT8, (1280, 2)),
}
OUTPUTS = {
    "x": ((8, 4, 64), DataType.BFLOAT16),
    "y": ((8, 64), DataType.BFLOAT16),
    "norm": ((8, 64), DataType.BFLOAT16),
    "q": ((8, 64), DataType.UINT8),
    "qscale": ((8, 2), DataType.UINT8),
    "coefficients": ((8, 24), DataType.FLOAT32),
    "qa": ((8, 1280), DataType.BFLOAT16),
    "cube_a": ((17408,), DataType.UINT8),
    "cube_as": ((32,), DataType.UINT8),
}


def _sources(batch, inputs, devices):
    resident = resident_endpoints(inputs)
    sources = {}
    for name, endpoints in resident.items():
        if any(e.device_id != devices[e.child] for e in endpoints):
            raise ValueError(f"HC {name} source Device differs from its Worker child")
        _, dtype, shard = SPECS[name]
        sources[name] = [
            batch.input(e.tensor(shapes=shard, dtype=dtype), child=e.child, core=e.core) for e in endpoints
        ]
    return sources


def _group(cores, rms_epsilon, group_id, inputs, pending_x):
    if pending_x and inputs["x"] is not None:
        raise ValueError("pending HC residual cannot also name a source")
    if not np.isfinite(rms_epsilon) or rms_epsilon <= 0:
        raise ValueError("HC RMS epsilon must be finite and positive")
    if type(group_id) is not int or group_id not in range(8):
        raise ValueError("invalid HC Group")
    return core_lists(cores, 20)


def _register_results(batch, view):
    for name in ("y", "norm", "packed", "q", "qscale", "coefficients", "qa", "scratch"):
        register = batch.output if name in OUTPUTS else batch.workspace
        register(view(*FIELDS[name]))


def _tables(memories, devices, slots, bases, sources):
    members = sorted(slots, key=lambda slot: (devices[slot[0]], slot[1]))
    indices = struct.pack("<80I", *(4 * members.index(slot) for slot in slots))
    win_bases = [memories[c].get_base_addr(coreid=k).base for c, k in slots]
    rel_bases = [addr.base - wb for addr, wb in zip(bases, win_bases, strict=True)]
    stat_bufs = b"".join(
        struct.pack(
            "<8I",
            rb + COMM_SRC,
            2048,
            rb + COMM_DST,
            2048,
            rb + COMM_SCRATCH,
            4064,
            rb + COMM_NOTIFY + STAT_NOTIFY_OFFSET,
            13,
        )
        for rb in rel_bases
    )
    packed_bufs = b"".join(
        struct.pack(
            "<8I",
            rb + COMM_SRC,
            81920,
            rb + COMM_DST,
            81920,
            rb + COMM_SCRATCH,
            COMM_SCRATCH_BYTES,
            rb + COMM_NOTIFY + PACKED_NOTIFY_OFFSET,
            13,
        )
        for rb in rel_bases
    )
    ranks = {slot: rank for rank, slot in enumerate(slots)}
    sends = [[] for _ in slots]
    incoming = [0] * len(slots)
    masks = [0] * len(slots)
    for dst, ((child, core), rb) in enumerate(zip(slots, rel_bases, strict=True)):
        dst_notify = rb + COMM_NOTIFY + INPUT_NOTIFY_OFFSET
        for bit, name in enumerate(("x", "pre_mix")):
            if name not in sources:
                continue
            source = sources[name][dst]
            src = ranks.get((source.child, source.core))
            if src is None:
                raise ValueError("HC resident input source must belong to the active HC group")
            if src == dst:
                continue
            offset, size = FIELDS[name]
            src_off = source.base - win_bases[src]
            sends[src].append((dst, src_off, rb + offset, size, dst_notify))
            incoming[dst] += size
            masks[dst] |= 1 << bit
    capacity = TABLE_BYTES - REDUCTION_TABLE_BYTES
    for rank, rb in enumerate(rel_bases):
        notify_off = rb + COMM_NOTIFY + INPUT_NOTIFY_OFFSET if incoming[rank] else 0
        plan = struct.pack("<III", len(sends[rank]), notify_off, incoming[rank]) + b"".join(
            struct.pack("<5I", *s) for s in sends[rank]
        )
        payload = struct.pack("<I", masks[rank]) + plan
        yield indices + stat_bufs + packed_bufs + payload.ljust(capacity, b"\0")


def prepare(batch, inputs, *, device_ids, cores, rms_epsilon, group_id, pending_x=False):
    devices = require_device_order(batch.worker, device_ids)
    rows = _group(cores, rms_epsilon, group_id, inputs, pending_x)
    memories = require_die(batch.worker, devices)
    sources = _sources(batch, inputs, devices)
    frames, cleanup = allocate_frames(batch, memories, rows, FRAME_BYTES + TABLE_BYTES)
    initial = FrameInputs(batch)
    allocations = [dict(zip(row, frame, strict=True)) for row, frame in zip(rows, frames, strict=True)]
    tables, slots, bases = [], [], []
    mask = int("x" in sources) + 2 * int("pre_mix" in sources)
    operands = []
    for rank in range(80):
        child = rank % 4
        core = rows[child][rank // 4]
        address = allocations[child][core]

        def view(offset, length, base=address, c=child, k=core):
            start = base + offset
            return batch.view(start.tensor((length,), DataType.UINT8), address=start, child=c, core=k)

        slots.append((child, core))
        bases.append(address)
        tables.append(view(FRAME_BYTES, TABLE_BYTES))
        batch.workspace(view(ARENA_BYTES, COMM_NOTIFY - ARENA_BYTES))
        batch.workspace(view(COMM_NOTIFY, COMM_NOTIFY_BYTES), data=0)
        col = slice(64 * rank, 64 * (rank + 1))
        pair = slice(2 * rank, 2 * rank + 2)
        fields = []
        for name in OPERANDS:
            target = view(*FIELDS[name])
            if pending_x and name == "x":
                batch.output(target)
                fields.append(target.tensor)
                continue
            if name in sources:
                batch.output(target)
                fields.append(sources[name][rank].tensor)
                continue
            data = inputs[name]
            if data.shape != SPECS[name][0]:
                raise ValueError(f"HC {name} has invalid shape")
            if name == "x":
                data = data[:, :, col]
            elif name == "gamma":
                data = data[col]
            elif name == "wqa":
                # The tenth panel per PE is part of the observable Cube input.
                panels = np.pad(data[:, col].reshape(4, 10, 64, 32), ((0, 0), (0, 0), (0, 64), (0, 0)))
                initial.write(view(FIELDS["cube_a"][0] + 1024, 16384), panels[:, 9].tobytes())
                data = panels[:, :9]
            elif name == "fn":
                data = data[:, col]
            elif name == "wscale":
                data = np.pad(data[:, pair], ((0, 0), (0, 2)), constant_values=127)
            initial.write(target, data.tobytes())
            if name in ("x", "pre_mix"):
                fields.append(target.tensor)
        operands.append(fields)
        _register_results(batch, view)
        for token in range(8):
            for name, stride, width, pad in (
                ("cube_a", 128, 64, 0),
                ("cube_as", 4, 2, 127),
            ):
                offset = FIELDS[name][0] + token * stride
                batch.output(view(offset, width))
                initial.write(view(offset + width, stride - width), bytes([pad]) * (stride - width))
        batch.workspace(view(*FIELDS["statistics"]))
    for table, data in zip(tables, _tables(memories, devices, slots, bases, sources), strict=True):
        initial.write(table, data)
    initial.retain(cleanup)
    outputs = {
        name: dict(
            windows=tuple(
                {core: (base + FIELDS[name][0]).tensor(shape, dtype) for core, base in row.items()}
                for row in allocations
            ),
            cores=rows,
            device_ids=devices,
            layout="hc_rank_4local_plus_child",
            pending=True,
        )
        for name, (shape, dtype) in OUTPUTS.items()
    }
    return Binding(
        worker=batch.worker,
        batch=batch,
        cleanup=cleanup,
        cores=rows,
        allocations=allocations,
        windows=tuple(
            {core: base.tensor((FRAME_BYTES,), DataType.UINT8) for core, base in row.items()} for row in allocations
        ),
        tables=tuple(t.tensor for t in tables),
        outputs=outputs,
        operands=operands,
        mask=mask,
        device_ids=devices,
        rms_epsilon=rms_epsilon,
        group_id=group_id,
    )


def resident_endpoints(inputs):
    """Resolve HC input shards independently of the Host operands."""
    sources = {}
    for name in ("x", "pre_mix"):
        descriptor = inputs[name]
        if not isinstance(descriptor, dict):
            continue
        fields = {"endpoints", "completion"}
        if name == "x" and descriptor.get("host_initialized") is True and descriptor.get("completion") is None:
            fields.add("host_initialized")
        if set(descriptor) != fields:
            raise ValueError(f"resident HC {name} requires endpoints and a completion descriptor")
        endpoints = descriptor["endpoints"]
        if not isinstance(endpoints, tuple) or len(endpoints) != 80:
            raise ValueError(f"resident HC {name} requires eighty rank-ordered Endpoint objects")
        if any(not isinstance(endpoint, Endpoint) or endpoint.nbytes != FIELDS[name][1] for endpoint in endpoints):
            raise ValueError(f"resident HC {name} endpoint extent differs from its source shard")
        sources[name] = endpoints
    return sources


def bind_resident_inputs(inputs):
    sources = resident_endpoints(inputs)
    # A synchronous Host upload for an all-masked residual has no producer task.
    producers = {name: inputs[name] for name in sources if "host_initialized" not in inputs[name]}
    return sources, resident_dependencies(producers)


class Binding(dict):
    """Pending native fields with explicit Endpoint views for existing consumers."""

    @property
    def arenas(self):
        return tuple(self["allocations"][rank % 4][self["cores"][rank % 4][rank // 4]] for rank in range(80))

    @property
    def cores(self):
        return self["cores"]

    @property
    def input_endpoints(self):
        names = OPERANDS
        return {
            name: {
                rank: endpoint(
                    (self.arenas[rank] + FIELDS[name][0]).tensor((FIELDS[name][1],), DataType.UINT8),
                    memory=self["worker"].device_memory(worker_id=rank % 4),
                    child=rank % 4,
                    core=self["cores"][rank % 4][rank // 4],
                    device_id=self["device_ids"][rank % 4],
                )
                for rank in range(80)
            }
            for name in names
        }

    @property
    def output_endpoints(self):
        return {
            name: {
                rank: endpoint(
                    descriptor["windows"][rank % 4][descriptor["cores"][rank % 4][rank // 4]],
                    memory=self["worker"].device_memory(worker_id=rank % 4),
                    child=rank % 4,
                    core=descriptor["cores"][rank % 4][rank // 4],
                    device_id=self["device_ids"][rank % 4],
                )
                for rank in range(80)
            }
            for name, descriptor in self["outputs"].items()
        }

    @property
    def outputs(self):
        return self.output_endpoints

    @property
    def inputs(self):
        return self.input_endpoints


def arguments(binding, child):
    args = TaskArgs()
    for core in binding["cores"][child]:
        args.add_tensor(binding["windows"][child][core], TensorArgType.INOUT)
    for table in binding["tables"][child::4]:
        args.add_tensor(table, TensorArgType.INPUT)
    for fields in binding["operands"][child::4]:
        for value in fields:
            args.add_tensor(value, TensorArgType.INPUT)
    args.add_scalar(child)
    args.add_scalar(np.asarray(binding["rms_epsilon"], dtype="<f4").view("<u4").item())
    args.add_scalar(binding["mask"])
    for device in binding["device_ids"]:
        args.add_scalar(device)
    for row in binding["cores"]:
        for word in pack_core_list(row):
            args.add_scalar(word)
    args.add_scalar(binding["group_id"])
    for dependency in binding.get("dependencies", ()):
        args.add_dep(dependency)
    return args
