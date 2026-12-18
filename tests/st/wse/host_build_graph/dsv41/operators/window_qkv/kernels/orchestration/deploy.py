# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Reserve native Q/KV frames while retaining complete input identities."""

from simpler.task_interface import DataType, TaskArgs, Tensor, TensorArgType

from .....common.deployment import core_lists, pack_core_list, require_die
from .....common.host_binding import tensor_endpoint as endpoint
from .layout import ARENA_BYTES, FIELDS

SPECS = {
    "qr_input": ((8, 1280), DataType.UINT8),
    "qr_scales": ((8, 40), DataType.UINT8),
    "wq": ((1280, 32768), DataType.UINT8),
    "sq": ((32768, 40), DataType.UINT8),
    "rotation": ((8, 32, 2), DataType.FLOAT32),
    "hidden": ((80, 8, 64), DataType.BFLOAT16),
    "wkv": ((5120, 512), DataType.UINT8),
    "skv": ((512, 160), DataType.UINT8),
}


def prepare(  # noqa: PLR0912
    worker,
    inputs,
    *,
    device_ids=(0, 1, 2, 3),
    query_cores=None,
    kv_cores=None,
    group_id=5,
    compensated=False,
):
    devices = tuple(device_ids)
    memories = require_die(worker, devices)
    query = core_lists(query_cores, 16)
    kv = core_lists(kv_cores, 10, first_core=20)
    if any(set(q) & set(k) for q, k in zip(query, kv, strict=True)):
        raise ValueError("Q and KV must use disjoint physical Cores")
    if type(group_id) is not int or not 0 <= group_id < 8:
        raise ValueError("QKV Group ID must be in [0, 8)")
    bound = []
    for child, memory in enumerate(memories):
        actual, declared = memory.get_base_addr(coreid=0), memory.get_base_addr(coreid=0, deviceid=devices[child])
        if actual.identity != declared.identity or actual.base != declared.base:
            raise ValueError("QKV physical Device mapping differs from the Worker")
        row = {}
        for name, (shape, dtype) in SPECS.items():
            if name not in inputs and name in ("qr_input", "qr_scales", "hidden"):
                continue
            value = inputs[name]
            if isinstance(value, dict):
                if name not in ("qr_input", "qr_scales", "hidden") or tuple(value.get("device_ids", ())) != devices:
                    raise ValueError("QKV source directory must retain producer Device identities")
                shard_shape = (2, 8, 64) if name == "hidden" else shape
                row[name] = tuple(
                    memory.bind_input(tensor, shape=shard_shape, dtype=dtype, strides=tensor.strides)
                    for tensor in value["windows"][child]
                )
                if len(row[name]) != 30:
                    raise ValueError("QKV source directory requires thirty physical views per Device")
                continue
            if not isinstance(value, Tensor) or value.strides[-1] != 1:
                raise TypeError(f"QKV {name} must be a native Tensor with contiguous innermost axis")
            row[name] = memory.bind_input(value, shape=shape, dtype=dtype, strides=value.strides)
        bound.append(row)
    allocations = []
    try:
        for memory in memories:
            allocations.append(memory.alloc_local(range(30), shape=(ARENA_BYTES + 32768,), dtype=DataType.UINT8))
    except Exception:
        for memory, row in zip(memories, allocations):
            memory.free_local(row)
        raise
    windows = tuple(
        tuple(address.tensor((ARENA_BYTES + 32768,), DataType.UINT8) for address in row) for row in allocations
    )
    for child, memory in enumerate(memories):
        for name in ("qr_input", "qr_scales", "hidden"):
            if name in bound[child]:
                continue
            shape, dtype = SPECS[name]
            shape = (2, 8, 64) if name == "hidden" else shape
            bound[child][name] = tuple(
                memory.bind_input((address + FIELDS[name][0]).tensor(shape, dtype), shape=shape, dtype=dtype)
                for address in allocations[child]
            )
    mask = sum(1 << index for index, name in enumerate(SPECS) if isinstance(bound[0][name], tuple))
    outputs = {}
    for name, shape, dtype, cores in (
        ("query", (8, 512), DataType.BFLOAT16, query),
        ("rotation", (8, 32, 2), DataType.FLOAT32, query),
        ("kv_rotation", (8, 32, 2), DataType.FLOAT32, kv),
        ("kv_sum", (8, 512), DataType.FLOAT32, kv),
        ("kv_codes", (8, 128), DataType.UINT8, kv),
        ("kv_scales", (8, 4), DataType.UINT8, kv),
    ):
        outputs[name] = dict(
            windows=tuple(
                tuple((address + FIELDS[name][0]).tensor(shape, dtype) for address in row) for row in allocations
            ),
            cores=cores,
            device_ids=devices,
            layout="qkv_rank_4local_plus_child",
            pending=True,
        )
    return Binding(
        worker=worker,
        inputs=tuple(bound),
        windows=windows,
        allocations=tuple(allocations),
        outputs=outputs,
        query_cores=query,
        kv_cores=kv,
        device_ids=devices,
        group_id=group_id,
        compensated=bool(compensated),
        mask=mask,
    )


class Binding(dict):
    """Pending native fields with explicit Endpoint views for existing consumers."""

    @property
    def query_cores(self):
        return self["query_cores"]

    @property
    def kv_cores(self):
        return self["kv_cores"]

    def _arenas(self, cores, count, start, end):
        return tuple(
            endpoint(
                (self["allocations"][rank % 4][cores[rank % 4][rank // 4]] + start).tensor(
                    (end - start,), DataType.UINT8
                ),
                memory=self["worker"].device_memory(worker_id=rank % 4),
                child=rank % 4,
                core=cores[rank % 4][rank // 4],
                device_id=self["device_ids"][rank % 4],
            )
            for rank in range(count)
        )

    @property
    def query_arenas(self):
        return self._arenas(self.query_cores, 64, 0, FIELDS["hidden"][0])

    @property
    def kv_arenas(self):
        return self._arenas(self.kv_cores, 40, FIELDS["hidden"][0], ARENA_BYTES)

    @property
    def input_endpoints(self):
        return {
            name: {
                rank: self.kv_arenas[rank].slice(FIELDS[name][0] - FIELDS["hidden"][0], FIELDS[name][1])
                if name == "hidden"
                else self.query_arenas[rank].slice(*FIELDS[name])
                for rank in range(40 if name == "hidden" else 64)
            }
            for name in ("hidden", "qr_input", "qr_scales")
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
                for rank in range(64 if name in ("query", "rotation") else 32 if name == "kv_rotation" else 40)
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
    args = TaskArgs()
    for row in binding["windows"]:
        for window in row:
            args.add_tensor(window, TensorArgType.INOUT)
    for name in SPECS:
        values = binding["inputs"][child][name]
        for tensor in values if isinstance(values, tuple) else (values,):
            args.add_tensor(tensor, TensorArgType.INPUT)
    for value in (child, binding["group_id"], int(binding["compensated"]), *binding["device_ids"]):
        args.add_scalar(value)
    for row in binding["query_cores"]:
        for value in pack_core_list(row):
            args.add_scalar(value)
    for row in binding["kv_cores"]:
        for value in pack_core_list(row):
            args.add_scalar(value)
    args.add_scalar(binding["mask"])
    return args
