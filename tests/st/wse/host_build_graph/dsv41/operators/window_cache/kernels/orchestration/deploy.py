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

from .....common.deployment import FA_GROUPS, FrameInputs, allocate_frames, core_lists, pack_core_list, require_die
from .....common.host_binding import tensor_endpoint as endpoint
from .....common.peer_binding import prepare_sram_peers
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
            child = rank % 4
            core = placement[child][rank // 4]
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


def prepare(batch, inputs, *, device_ids, cores, group_id, rms_epsilon):
    worker = batch.worker
    devices = tuple(device_ids)
    memories = require_die(worker, devices)
    placement = core_lists(cores, 8, first_core=20)
    if type(group_id) is not int or not 0 <= group_id < 8:
        raise ValueError("cache Group ID must be in [0, 8)")
    epsilon = np.float32(rms_epsilon)
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("cache RMS epsilon must be finite and positive")
    resident, sizes = _sources(batch, inputs, placement)
    frames, cleanup = allocate_frames(batch, memories, placement, sizes)
    static = FrameInputs(batch)
    allocations = tuple(dict(zip(row, frame, strict=True)) for row, frame in zip(placement, frames, strict=True))
    bound = [dict(kv_sum=[], rotation=[], gamma=[]) for _ in devices]
    shards = []
    for rank in range(32):
        child = rank % 4
        core = placement[child][rank // 4]
        base = allocations[child][core]
        shard = batch.view(base.tensor((136,), DataType.UINT8), address=base, child=child, core=core)
        batch.output(shard)
        shards.append(shard)
        cursor = ARENA_BYTES
        for name in bound[child]:
            if (name, rank) in resident:
                bound[child][name].append(resident[name, rank])
                continue
            data = inputs[name]
            start = base + cursor
            if name == "gamma":
                data = data[128 * child : 128 * (child + 1)]
                start = base + FIELDS["gamma"][0]
            else:
                cursor += data.nbytes
            tensor = start.tensor(data.shape, SPECS[name][1])
            static.write(batch.view(tensor, address=start, child=child, core=core), data.tobytes())
            bound[child][name].append(tensor)
    receivers = tuple(tuple(core for core in range(30) if core % 3 != 2) for _ in devices)
    replicas, release = allocate_frames(batch, memories, receivers, WINDOW_BYTES + 32 + 1280)
    cleanup.callback(release.pop_all().close)
    windows = [{} for _ in devices]
    tables, slots = [], []
    # Every reader shares this exact initial image and ordered update stream.
    initial = inputs["window"].tobytes()
    updates_bytes = inputs["slots"].tobytes()
    updates = sorted(set(np.frombuffer(updates_bytes, "<u4").tolist()))
    for child, row in enumerate(receivers):
        for core, base in zip(row, replicas[child], strict=True):
            windows[child][core] = batch.view(
                base.tensor((256, 544), DataType.UINT8), address=base, child=child, core=core
            )
            first = 0
            for last in (*updates, 256):
                if last > first:
                    start = base + first * 544
                    target = batch.view(
                        start.tensor((last - first, 544), DataType.UINT8), address=start, child=child, core=core
                    )
                    static.write(target, initial[first * 544 : last * 544])
                if last < 256:
                    start = base + last * 544
                    batch.output(
                        batch.view(start.tensor((544,), DataType.UINT8), address=start, child=child, core=core)
                    )
                first = last + 1
            start = base + WINDOW_BYTES
            slots.append(start.tensor((8,), DataType.UINT32))
            static.write(batch.view(slots[-1], address=start, child=child, core=core), updates_bytes)
            start = start + 32
            tables.append(batch.view(start.tensor((1280,), DataType.UINT8), address=start, child=child, core=core))
    peers = prepare_sram_peers(batch, name="cache", sources=shards, targets=tables)
    static.retain(cleanup, tables)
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
        tables=peers.endpoints,
        device_ids=devices,
        cores=placement,
        group_id=group_id,
        rms_epsilon_bits=epsilon.view("<u4").item(),
    )


class Binding(dict):
    @property
    def input_endpoints(self):
        return {
            name: {
                4 * i + child: endpoint(
                    t,
                    self["worker"].device_memory(worker_id=child),
                    child=child,
                    core=self["cores"][child][i],
                    device_id=self["device_ids"][child],
                )
                for child, row in enumerate(self["inputs"])
                for i, t in enumerate(row[name])
            }
            for name in self["inputs"][0]
        }

    @property
    def output_endpoints(self):
        result = {}
        for name, descriptor in self["outputs"].items():
            if name == "window":
                locations = ((owner, owner // 30, owner % 30) for owner in sorted({x for g in FA_GROUPS for x in g}))
            else:
                locations = ((rank, rank % 4, descriptor["cores"][rank % 4][rank // 4]) for rank in range(32))
            result[name] = {
                rank: endpoint(
                    descriptor["windows"][child][core],
                    memory=self["worker"].device_memory(worker_id=child),
                    child=child,
                    core=core,
                    device_id=self["device_ids"][child],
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


def arguments(binding, child):
    args = TaskArgs()
    for name in ("shard", "window"):
        for tensor in binding["outputs"][name]["windows"][child].values():
            args.add_tensor(tensor, TensorArgType.INOUT)
    for values in binding["inputs"][child].values():
        for tensor in values:
            args.add_tensor(tensor, TensorArgType.INPUT)
    for name in ("slots", "tables"):
        for tensor in binding[name][20 * child : 20 * (child + 1)]:
            args.add_tensor(tensor, TensorArgType.INPUT)
    for value in (child, binding["rms_epsilon_bits"], binding["group_id"], *binding["device_ids"]):
        args.add_scalar(value)
    for row in binding["cores"]:
        for value in pack_core_list(row):
            args.add_scalar(value)
    for dependency in binding.get("dependencies", ()):
        args.add_dep(dependency)
    return args
