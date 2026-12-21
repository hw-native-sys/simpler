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
from simpler.task_interface import DataType, TaskArgs, Tensor, TensorArgType

from .....common.deployment import FA_GROUPS, core_lists, pack_core_list, require_die
from .....common.host_binding import tensor_endpoint as endpoint
from .layout import ARENA_BYTES, FIELDS

SPECS = {
    "kv_sum": ((8, 512), DataType.FLOAT32),
    "rotation": ((8, 32, 2), DataType.FLOAT32),
    "gamma": ((512,), DataType.BFLOAT16),
    "slots": ((8,), DataType.UINT32),
    "window": ((256, 544), DataType.UINT8),
}


def _bind_inputs(memories, devices, inputs, source_cores):
    bound = []
    for child, memory in enumerate(memories):
        actual = memory.get_base_addr(coreid=0)
        declared = memory.get_base_addr(coreid=0, deviceid=devices[child])
        if actual.identity != declared.identity or actual.base != declared.base:
            raise ValueError("Device IDs differ from the Worker's physical windows")
        row = {}
        for name, (shape, dtype) in SPECS.items():
            value = inputs[name]
            if name in ("kv_sum", "rotation") and isinstance(value, dict):
                replicas = value.get("shards")
                if replicas is None:
                    replicas = tuple(
                        value["windows"][rank % 4][source_cores[rank % 4][rank // 4]] for rank in range(32)
                    )
                if len(replicas) != 32:
                    raise ValueError(f"cache requires exactly 32 resident {name} descriptors")
                row[name] = tuple(
                    memory.bind_input(tensor, shape=shape, dtype=dtype, strides=tensor.strides) for tensor in replicas
                )
            else:
                if not isinstance(value, Tensor):
                    raise TypeError(f"cache prepare requires native {name}")
                if value.strides[-1] != 1:
                    raise ValueError(f"cache {name} requires a contiguous innermost axis")
                row[name] = memory.bind_input(value, shape=shape, dtype=dtype, strides=value.strides)
        bound.append(row)
    return bound


def prepare(worker, inputs, *, device_ids=(0, 1, 2, 3), cores=None, group_id=4, rms_epsilon=1e-6):
    """Bind existing native inputs without writing, registering or launching."""
    devices = tuple(device_ids)
    memories = require_die(worker, devices)
    placement = core_lists(cores, 8, first_core=20)
    if type(group_id) is not int or not 0 <= group_id < 8:
        raise ValueError("cache Group ID must be in [0, 8)")
    epsilon = np.float32(rms_epsilon)
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("cache RMS epsilon must be finite and positive")
    distributed = isinstance(inputs["kv_sum"], dict)
    source = inputs["kv_sum"]
    if distributed and "shards" not in source:
        if source.get("layout") != "qkv_rank_4local_plus_child" or tuple(source["device_ids"]) != devices:
            raise ValueError("cache needs the actual QKV rank directory")
        source_cores = core_lists(source["cores"], 10, first_core=20)
        if any(tuple(src[:8]) != dst for src, dst in zip(source_cores, placement, strict=True)):
            raise ValueError("pending cache KV sources must share their producer Device and Core")
    else:
        source_cores = core_lists(None, 10, first_core=20)
    distributed_rotation = isinstance(inputs["rotation"], dict)
    if distributed_rotation and "shards" not in inputs["rotation"]:
        rotation = inputs["rotation"]
        if (
            rotation.get("layout") != "qkv_rank_4local_plus_child"
            or tuple(rotation["device_ids"]) != devices
            or rotation["cores"] != source_cores
        ):
            raise ValueError("cache rotation must retain the actual QKV physical source directory")
    bound = _bind_inputs(memories, devices, inputs, source_cores)
    allocations = []
    try:
        for memory in memories:
            allocations.append(memory.alloc_local(range(30), shape=(ARENA_BYTES + 32 * 8,), dtype=DataType.UINT8))
    except Exception:
        for memory, addresses in zip(memories, allocations):
            memory.free_local(addresses)
        raise
    windows = tuple(
        tuple(address.tensor((ARENA_BYTES + 32 * 8,), DataType.UINT8) for address in row) for row in allocations
    )
    outputs = {}
    for name, shape, dtype in (
        ("shard", (136,), DataType.UINT8),
        ("window", (256, 544), DataType.UINT8),
    ):
        outputs[name] = dict(
            windows=tuple(
                tuple((address + FIELDS[name][0]).tensor(shape, dtype) for address in row) for row in allocations
            ),
            cores=placement,
            device_ids=devices,
            layout="cache_rank_4local_plus_child" if name == "shard" else "fa_source_owner_order",
            pending=True,
        )
    return Binding(
        worker=worker,
        device_ids=devices,
        cores=placement,
        group_id=group_id,
        distributed_kv=distributed,
        distributed_rotation=distributed_rotation,
        inputs=tuple(bound),
        windows=windows,
        allocations=tuple(allocations),
        outputs=outputs,
        rms_epsilon_bits=epsilon.view(np.uint32).item(),
    )


class Binding(dict):
    """Pending native fields with explicit Endpoint views for existing consumers."""

    @property
    def input_endpoints(self):
        result = {}
        for name in ("kv_sum", "rotation", "gamma"):
            fields = {}
            for rank in range(32):
                child = rank % 4
                core = self["cores"][child][rank // 4]
                tensor = (self["allocations"][child][core] + FIELDS[name][0]).tensor((FIELDS[name][1],), DataType.UINT8)
                if name in ("kv_sum", "rotation") and isinstance(self["inputs"][child][name], tuple):
                    tensor = self["inputs"][child][name][rank]
                fields[rank] = endpoint(
                    tensor,
                    self["worker"].device_memory(worker_id=child),
                    child=child,
                    core=core,
                    device_id=self["device_ids"][child],
                )
            result[name] = fields
        return result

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

    @property
    def next_global_offset(self):
        return self["next_global_offset"]


def arguments(binding, child):
    """Route actual physical SRAM windows and complete input descriptors."""
    args = TaskArgs()
    for row in binding["windows"]:
        for window in row:
            args.add_tensor(window, TensorArgType.INOUT)
    for name in SPECS:
        value = binding["inputs"][child][name]
        for tensor in value if isinstance(value, tuple) else (value,):
            args.add_tensor(tensor, TensorArgType.INPUT)
    for value in (child, binding["rms_epsilon_bits"], binding["group_id"], *binding["device_ids"]):
        args.add_scalar(value)
    for row in binding["cores"]:
        for value in pack_core_list(row):
            args.add_scalar(value)
    args.add_scalar(int(binding["distributed_kv"]))
    args.add_scalar(int(binding["distributed_rotation"]))
    for dependency in binding.get("dependencies", ()):
        args.add_dep(dependency)
    return args
