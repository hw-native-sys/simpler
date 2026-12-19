# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Bind complete native HC operands and reserve pending physical storage."""

import numpy as np
from simpler.task_interface import DataType, TaskArgs, Tensor, TensorArgType

from .....common.deployment import core_lists, pack_core_list, require_die
from .....common.fixed_global_regions import claim, native_span
from .....common.host_binding import resident_dependencies
from .....common.host_binding import tensor_endpoint as endpoint
from .....common.tensor_transfer import Endpoint
from .layout import ARENA_BYTES, FIELDS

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


def prepare(worker, inputs, *, device_ids=(0, 1, 2, 3), global_offset=0, cores=None, rms_epsilon=1e-6, group_id=0):
    """Protect source identity, reserve capacity, and return unwritten outputs."""

    if type(global_offset) is not int or global_offset < 0 or global_offset % 64:
        raise ValueError("HC global_offset must be nonnegative and aligned to 64 bytes")
    if type(group_id) is not int or not 0 <= group_id < 8:
        raise ValueError("HC group_id must be an integer from zero through seven")
    epsilon = float(np.float32(rms_epsilon))
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("HC RMS epsilon must be finite and positive")
    devices = tuple(device_ids)
    memories = require_die(worker, devices)
    for child, memory in enumerate(memories):
        actual = memory.get_base_addr(coreid=0)
        declared = memory.get_base_addr(coreid=0, deviceid=devices[child])
        if actual.identity != declared.identity or actual.base != declared.base:
            raise ValueError("physical Device IDs differ from the Worker's actual child windows")
    placement = core_lists(cores, 20)
    mask, bound = 0, []
    # Complete descriptors are protected before private SRAM reservation.
    for child, memory in enumerate(memories):
        fields = {}
        for index, name in enumerate(OPERANDS):
            shape, dtype, shard_shape = SPECS[name]
            value = inputs[name]
            if isinstance(value, dict):
                if set(value) != {"shards"} or len(value["shards"]) != 80:
                    raise ValueError(f"HC {name} requires eighty ordered native shard descriptors")
                mask |= 1 << index
                fields[name] = tuple(
                    memory.bind_input(tensor, shape=shard_shape, dtype=dtype, strides=tensor.strides)
                    for tensor in value["shards"][child::4]
                )
            elif isinstance(value, Tensor):
                fields[name] = (memory.bind_input(value, shape=shape, dtype=dtype, strides=value.strides),)
            else:
                raise TypeError(f"HC prepare binds native {name}; Host uploads belong to program.prepare")
        bound.append(fields)
    allocations = []
    try:
        for memory in memories:
            allocations.append(memory.alloc_local(range(30), shape=(ARENA_BYTES,), dtype=DataType.UINT8))
        home = memories[0].get_base_addr(memory="global")
        table_address = home + global_offset
        table = table_address.tensor((80 * 40,), DataType.UINT8)
        live = []
        for name in OPERANDS:
            value = inputs[name]
            tensors = value["shards"] if isinstance(value, dict) else (value,)
            live.extend(
                (f"HC native {name} descriptor {index}", *native_span(tensor)) for index, tensor in enumerate(tensors)
            )
        claim(worker, [("HC native endpoint table", table_address.base, 80 * 40)], live=live)
        tables = tuple(memory.bind_input(table, shape=(80 * 40,), dtype=DataType.UINT8) for memory in memories)
    except Exception:
        for memory, addresses in zip(memories, allocations):
            memory.free_local(addresses)
        raise
    windows = tuple(tuple(address.tensor((ARENA_BYTES,), DataType.UINT8) for address in row) for row in allocations)
    outputs = {
        name: dict(
            windows=tuple(
                tuple((address + FIELDS[name][0]).tensor(shape, dtype) for address in row) for row in allocations
            ),
            cores=placement,
            device_ids=devices,
            layout="hc_rank_4local_plus_child",
            pending=True,
        )
        for name, (shape, dtype) in OUTPUTS.items()
    }
    return Binding(
        worker=worker,
        device_ids=devices,
        cores=placement,
        allocations=tuple(allocations),
        windows=windows,
        inputs=tuple(bound),
        mask=mask,
        tables=tables,
        outputs=outputs,
        rms_epsilon=epsilon,
        group_id=group_id,
        next_global_offset=global_offset + 80 * 40,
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

    @property
    def next_global_offset(self):
        return self["next_global_offset"]


def arguments(binding, child):
    """Route physical windows and complete operands to one native Device call."""

    args = TaskArgs()
    for window in binding["windows"][child]:
        args.add_tensor(window, TensorArgType.INOUT)
    for name in OPERANDS:
        for tensor in binding["inputs"][child][name]:
            args.add_tensor(tensor, TensorArgType.INPUT)
    args.add_tensor(binding["tables"][child], TensorArgType.INOUT)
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
