# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Reserve native QA normalization outputs without launching or uploading."""

from simpler.task_interface import DataType, TaskArgs, Tensor, TensorArgType

from .....common.deployment import core_lists, pack_core_list, require_die
from .....common.host_binding import tensor_endpoint as endpoint
from .layout import ARENA_BYTES, FIELDS


def prepare(worker, inputs, *, device_ids=(0, 1, 2, 3), cores=None, token_count=8, publish_bf16=True):
    """Bind a complete QA or a physical directory of pending QA replicas."""
    if type(token_count) is not int or not 1 <= token_count <= 8:
        raise ValueError("QA normalization requires one to eight tokens")
    if type(publish_bf16) is not bool:
        raise TypeError("publish_bf16 must be bool")
    devices = tuple(device_ids)
    memories = require_die(worker, devices)
    for child, memory in enumerate(memories):
        actual = memory.get_base_addr(coreid=0)
        declared = memory.get_base_addr(coreid=0, deviceid=devices[child])
        if actual.identity != declared.identity or actual.base != declared.base:
            raise ValueError("physical Device IDs differ from the Worker's actual child windows")
    counts = tuple(len(range(child, 10 * token_count, 4)) for child in range(4))
    placement = core_lists(cores, counts)
    qa, gamma = inputs["qa"], inputs["gamma"]
    if not isinstance(gamma, Tensor):
        raise TypeError("QA gamma must be a complete native Tensor")
    distributed = isinstance(qa, dict)
    if distributed and (qa.get("layout") != "hc_rank_4local_plus_child" or tuple(qa["device_ids"]) != devices):
        raise ValueError("pending QA needs the producer's physical Device/Core directory")
    if not distributed and not isinstance(qa, Tensor):
        raise TypeError("QA must be complete native storage or a pending physical directory")
    source_cores = core_lists(qa["cores"], counts) if distributed else core_lists(None, 20)
    bound = []
    for child, memory in enumerate(memories):
        replicas = qa["windows"][child] if distributed else (qa,)
        if distributed and len(replicas) != 30:
            raise ValueError("pending QA must contain thirty real windows per Device")
        bound.append(
            dict(
                qa=tuple(
                    memory.bind_input(value, shape=(8, 1280), dtype=DataType.BFLOAT16, strides=value.strides)
                    for value in replicas
                ),
                gamma=memory.bind_input(gamma, shape=(1280,), dtype=DataType.BFLOAT16, strides=gamma.strides),
            )
        )
    allocations = []
    try:
        for memory in memories:
            allocations.append(memory.alloc_local(range(30), shape=(ARENA_BYTES,), dtype=DataType.UINT8))
    except Exception:
        for memory, addresses in zip(memories, allocations):
            memory.free_local(addresses)
        raise
    windows = tuple(tuple(address.tensor((ARENA_BYTES,), DataType.UINT8) for address in row) for row in allocations)
    specs = {
        "qr": ((1, 128), DataType.BFLOAT16),
        "qr_codes": ((1, 128), DataType.UINT8),
        "qr_scales": ((1, 4), DataType.UINT8),
    }
    outputs = {
        name: dict(
            windows=tuple(
                tuple((address + FIELDS[name][0]).tensor(shape, dtype) for address in row) for row in allocations
            ),
            cores=placement,
            device_ids=devices,
            token_count=token_count,
            layout="token_then_k128",
            pending=True,
        )
        for name, (shape, dtype) in specs.items()
        if name != "qr" or publish_bf16
    }
    return Binding(
        worker=worker,
        device_ids=devices,
        cores=placement,
        source_cores=source_cores,
        allocations=tuple(allocations),
        windows=windows,
        inputs=tuple(bound),
        outputs=outputs,
        distributed=distributed,
        token_count=token_count,
        publish_bf16=publish_bf16,
    )


class Binding(dict):
    """Pending native fields with explicit Endpoint views for existing consumers."""

    @property
    def arenas(self):
        return tuple(
            self["allocations"][rank % 4][self["cores"][rank % 4][rank // 4]]
            for rank in range(10 * self["token_count"])
        )

    @property
    def cores(self):
        return self["cores"]

    @property
    def input_endpoints(self):
        result = {"qa": {}, "gamma": {}}
        for rank in range(10 * self["token_count"]):
            child = rank % 4
            core = self["cores"][child][rank // 4]
            for name, endpoints in result.items():
                core = self["cores"][child][rank // 4]
                if name == "qa" and self["distributed"]:
                    core = self["source_cores"][child][rank // 4]
                    tensor = self["inputs"][child]["qa"][core]
                else:
                    tensor = (self.arenas[rank] + FIELDS[name][0]).tensor((FIELDS[name][1],), DataType.UINT8)
                endpoints[rank] = endpoint(
                    tensor,
                    self["worker"].device_memory(worker_id=child),
                    child=child,
                    core=core,
                    device_id=self["device_ids"][child],
                )
        return result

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
                for rank in range(10 * self["token_count"])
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
    for tensor in binding["windows"][child]:
        args.add_tensor(tensor, TensorArgType.INOUT)
    for tensor in binding["inputs"][child]["qa"]:
        args.add_tensor(tensor, TensorArgType.INPUT)
    args.add_tensor(binding["inputs"][child]["gamma"], TensorArgType.INPUT)
    for scalar in (child, int(binding["publish_bf16"]), binding["token_count"], int(binding["distributed"])):
        args.add_scalar(scalar)
    for row in (binding["cores"][child], binding["source_cores"][child]):
        for word in pack_core_list(row):
            args.add_scalar(word)
    return args
