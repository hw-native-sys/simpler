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
from simpler.task_interface import DataType, TensorArgType

from .....common.deployment import FA_GROUPS, FrameInputs, allocate_frames
from .....common.host_binding import physical_core_words
from .....common.host_binding import tensor_endpoint as endpoint
from .....common.orchestration.native_arguments import StageViews
from .....common.peer_binding import prepare_sram_peers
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


def prepare(batch, inputs, *, device_ids, cores, group_id, rms_epsilon, compute_cores=None):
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
    replicas, release = allocate(receivers, WINDOW_BYTES + 32 + 1280)
    cleanup.callback(release.pop_all().close)
    windows = [{} for _ in receivers]
    tables, slots = [], []
    # Every reader shares this exact initial image and ordered update stream.
    initial = inputs["window"].tobytes()
    updates_bytes = inputs["slots"].tobytes()
    updates = sorted(set(np.frombuffer(updates_bytes, "<u4").tolist()))
    for shard, row in enumerate(receivers):
        child = 0
        for core, base in zip(row, replicas[shard], strict=True):
            windows[shard][core] = batch.view(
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
        compute_frames=tuple(address.tensor((sizes,), DataType.UINT8) for row in frames for address in row),
        receiver_frames=tuple(
            address.tensor((WINDOW_BYTES + 32 + 1280,), DataType.UINT8) for row in replicas for address in row
        ),
        allocations=allocations,
        inputs=bound,
        outputs=outputs,
        slots=slots,
        tables=peers.endpoints,
        device_ids=devices,
        cores=placement,
        selected_cores=selected,
        resident=resident,
        group_id=group_id,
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


def stage_views(binding):
    """Build one flat L2 stage view blueprint for Window Cache."""
    args = StageViews()
    for name in ("shard", "window"):
        for shard in range(4):
            for tensor in binding["outputs"][name]["windows"][shard].values():
                args.add_tensor(tensor, TensorArgType.INOUT)
    for field in binding["inputs"][0]:
        for shard in range(4):
            for tensor in binding["inputs"][shard][field]:
                args.add_tensor(tensor, TensorArgType.INPUT)
    for name in ("slots", "tables"):
        for tensor in binding[name]:
            args.add_tensor(tensor, TensorArgType.INPUT)
    selected = tuple(core for row in binding["selected_cores"] for core in row)
    baseline = tuple(physical_core_id(owner) for owner in range(120))
    compute = tuple(core for row in binding["cores"] for core in row)
    default_compute = tuple(core for row in binding["selected_cores"] for core in row[20:28])
    if compute != default_compute:
        words = (*physical_core_words(selected), *physical_core_words(compute))
    else:
        words = () if selected == baseline else physical_core_words(selected)
    args.add_scalar(binding["rms_epsilon_bits"], binding["group_id"], *words)
    return args


def arguments(binding):
    return stage_views(binding)
