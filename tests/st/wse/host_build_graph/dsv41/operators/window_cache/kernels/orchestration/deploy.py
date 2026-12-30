# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Bind native cache sources and reserve pending SRAM windows."""

import numpy as np
from simpler.task_interface import DataType, TaskArgs, TensorArgType

from .....common.deployment import FA_GROUPS, FrameInputs, allocate_frames
from .....common.host_binding import physical_core_words
from .....common.host_binding import tensor_endpoint as endpoint
from .....common.topology import device_id, physical_core_id, region_owner
from .layout import ARENA_BYTES, FIELDS, WINDOW_BYTES

SPECS = {
    "kv_sum": ((8, 512), DataType.FLOAT32),
    "rotation": ((8, 32, 2), DataType.FLOAT32),
    "gamma": ((512,), DataType.BFLOAT16),
    "slots": ((8,), DataType.UINT32),
    "window": ((256, 544), DataType.UINT8),
}


def _sources(batch, inputs, placement):
    resident = {}
    sizes = ARENA_BYTES
    for name in ("kv_sum", "rotation"):
        value = inputs[name]
        if not isinstance(value, dict):
            sizes += inputs[name].nbytes
            continue
        shape, dtype = SPECS[name]
        for rank in range(32):
            shard = rank % 4
            child = 0
            core = placement[shard][rank // 4]
            if "operands" in value:
                operand = value["operands"][child][core]
                batch.indirect_input(operand)
            else:
                source = (
                    value["windows"][child][core]
                    if "windows" in value
                    else value["endpoints"][rank].tensor(shapes=shape, dtype=dtype)
                )
                operand = batch.input(source, child=child, core=core)
            if (operand.child, operand.core, tuple(operand.tensor.shapes), DataType(operand.tensor.dtype)) != (
                child,
                core,
                shape,
                dtype,
            ) or not operand.contiguous:
                raise ValueError("cache requires local contiguous KV and rotation replicas")
            resident[name, rank] = operand.tensor
    return resident, sizes


def check_valid_rows(valid_rows):
    if type(valid_rows) is not int or not 1 <= valid_rows <= 8:
        raise ValueError("cache valid_rows must be in [1, 8]")


def validate_slots(slots, valid_rows):
    check_valid_rows(valid_rows)
    if (
        slots.shape != (8,)
        or slots.dtype.kind not in "iu"
        or np.any(slots[:valid_rows] < 0)
        or np.any(slots[:valid_rows] >= 256)
    ):
        raise ValueError("cache requires eight integer slots with valid prefix entries in [0,256)")


def prepare(batch, inputs, *, device_ids, cores, group_id, rms_epsilon, compute_cores=None, valid_rows=8):
    validate_slots(inputs["slots"], valid_rows)
    worker = batch.worker
    devices = (device_id(worker, device_ids),)
    selected = tuple(tuple(physical_core_id(region_owner(shard, k), cores) for k in range(30)) for shard in range(4))
    placement = tuple(row[20:28] for row in selected) if compute_cores is None else compute_cores
    if type(group_id) is not int or not 0 <= group_id < 8:
        raise ValueError("cache Group ID must be in [0, 8)")
    epsilon = np.float32(rms_epsilon)
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("cache RMS epsilon must be finite and positive")
    resident, sizes = _sources(batch, inputs, placement)

    def allocate(rows, size):
        flat, cleanup = allocate_frames(batch, tuple(c for row in rows for c in row), size)
        count = len(rows[0])
        return tuple(flat[i : i + count] for i in range(0, len(flat), count)), cleanup

    frames, cleanup = allocate(placement, sizes)
    static = FrameInputs(batch)
    allocations = tuple(dict(zip(row, frame, strict=True)) for row, frame in zip(placement, frames, strict=True))
    bound = [dict(kv_sum=[], rotation=[], gamma=[]) for _ in placement]
    shards = []
    for rank in range(32):
        shard = rank % 4
        child = 0
        core = placement[shard][rank // 4]
        base = allocations[shard][core]
        shard_view = batch.view(base.tensor((136,), DataType.UINT8), address=base, child=child, core=core)
        batch.output(shard_view)
        shards.append(shard_view)
        cursor = ARENA_BYTES
        for name in bound[shard]:
            if (name, rank) in resident:
                bound[shard][name].append(resident[name, rank])
                continue
            data = inputs[name]
            start = base + cursor
            if name == "gamma":
                data = data[128 * shard : 128 * (shard + 1)]
                start = base + FIELDS["gamma"][0]
            else:
                cursor += data.nbytes
            tensor = start.tensor(data.shape, SPECS[name][1])
            static.write(batch.view(tensor, address=start, child=child, core=core), data.tobytes())
            bound[shard][name].append(tensor)
    receivers = tuple(tuple(row[i] for i in range(30) if i % 3 != 2) for row in selected)
    shared = inputs.get("shared_window")
    if shared is not None and shared["cores"] != receivers:
        raise ValueError("history and query must share all window owners")
    slots = []
    windows = [{} for _ in receivers]
    initial = inputs["window"].tobytes()
    updates_bytes = inputs["slots"].astype("<u4", copy=False).tobytes()
    slot_storage = inputs.get("slot_storage")
    size = (0 if shared is not None else WINDOW_BYTES) + (0 if slot_storage is not None else 32)
    if size:
        replicas, release = allocate(receivers, size)
        cleanup.callback(release.pop_all().close)
    for shard, row in enumerate(receivers):
        for index, core in enumerate(row):
            slot_offset = 0 if shared is not None else WINDOW_BYTES
            slot = slot_storage[core] if slot_storage is not None else replicas[shard][index] + slot_offset
            slots.append(slot.tensor((8,), DataType.UINT32))
            static.write(batch.view(slots[-1], address=slot, child=0, core=core), updates_bytes)
            if shared is None:
                start = replicas[shard][index]
                window = batch.output(
                    start.tensor((256, 544), DataType.UINT8), address=start, child=0, core=core, data=initial
                )
            else:
                window = shared["operands"][shard][core]
                batch.indirect_input(window)
            windows[shard][core] = window
    static.retain(cleanup)
    members = tuple(core for row in selected for core in row)
    memory = worker.device_memory()
    buffers = memory.alloc_local(members, shape=(24576,), dtype=DataType.UINT8)
    cleanup.callback(memory.free_local, buffers)
    workspace = {
        core: batch.workspace(base.tensor((base.nbytes,), DataType.UINT8), child=0, core=core, address=base, data=0)
        for core, base in zip(members, buffers, strict=True)
    }
    outputs = {}
    for name, views, rows, layout in (
        ("shard", [{s.core: s for s in shards[c::4]} for c in range(4)], placement, "cache_rank_4local_plus_child"),
        ("window", windows, receivers, "fa_source_owner_order"),
    ):
        outputs[name] = dict(
            windows=tuple({core: v.tensor for core, v in row.items()} for row in views),
            operands=views,
            cores=rows,
            device_ids=devices,
            layout=layout,
            pending=True,
        )
    outputs["window"]["image"] = (initial, updates_bytes)
    return Binding(
        worker=worker,
        batch=batch,
        cleanup=cleanup,
        allocations=allocations,
        inputs=bound,
        outputs=outputs,
        slots=slots,
        workspace=workspace,
        arenas=(
            *(address.tensor((136,), DataType.UINT8) for row in frames for address in row),
            *(view.tensor for row in windows for view in row.values()),
            *(view.tensor for view in workspace.values()),
        ),
        device_ids=devices,
        cores=placement,
        selected_cores=selected,
        resident=resident,
        group_id=group_id,
        valid_rows=valid_rows,
        rms_epsilon_bits=epsilon.view("<u4").item(),
    )


class Binding(dict):
    @property
    def input_endpoints(self):
        return {
            name: {
                4 * i + shard: endpoint(
                    t,
                    self["worker"].device_memory(worker_id=(0)),
                    child=(0),
                    core=self["cores"][shard][i],
                    device_id=self["device_ids"][(0)],
                )
                for shard, row in enumerate(self["inputs"])
                for i, t in enumerate(row[name])
            }
            for name in self["inputs"][0]
        }

    @property
    def output_endpoints(self):
        result = {}
        for name, descriptor in self["outputs"].items():
            if name == "window":
                locations = (
                    (owner, owner // 30, self["selected_cores"][owner // 30][owner % 30])
                    for owner in sorted({x for g in FA_GROUPS for x in g})
                )
            else:
                locations = ((rank, rank % 4, descriptor["cores"][rank % 4][rank // 4]) for rank in range(32))
            result[name] = {
                rank: endpoint(
                    descriptor["windows"][child][core],
                    memory=self["worker"].device_memory(worker_id=(0)),
                    child=(0),
                    core=core,
                    device_id=self["device_ids"][(0)],
                )
                for rank, child, core in locations
            }
        return result

    @property
    def outputs(self):
        return self.output_endpoints

    @property
    def inputs(self):
        return self.input_endpoints


def arguments(binding):
    """Build native Chip arguments for Window Cache."""
    args = TaskArgs()
    for tensor in binding["arenas"]:
        args.add_tensor(tensor, TensorArgType.INOUT)
    for field in binding["inputs"][0]:
        for shard in range(4):
            for tensor in binding["inputs"][shard][field]:
                args.add_tensor(tensor, TensorArgType.INPUT)
    for tensor in binding["slots"]:
        args.add_tensor(tensor, TensorArgType.INPUT)
    selected = tuple(core for row in binding["selected_cores"] for core in row)
    compute = tuple(core for row in binding["cores"] for core in row)
    for scalar in (
        binding["rms_epsilon_bits"],
        binding["group_id"],
        *physical_core_words(selected),
        *physical_core_words(compute),
        binding["valid_rows"],
    ):
        args.add_scalar(scalar)
    return args
