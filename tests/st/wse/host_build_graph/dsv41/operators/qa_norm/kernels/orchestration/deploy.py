# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Reserve native QA normalization outputs without launching or uploading."""

from simpler.task_interface import DataType, TaskArgs, TensorArgType

from .....common.deployment import FrameInputs, allocate_frames, core_lists, pack_core_list, require_die
from .....common.host_binding import tensor_endpoint as endpoint
from .layout import ARENA_BYTES, CODES_BYTES, FIELDS


def prepare(batch, inputs, *, device_ids=(0, 1, 2, 3), cores=None, token_count=8, publish_bf16=True):
    """Bind a complete QA or a physical directory of pending QA replicas."""
    if type(token_count) is not int or not 1 <= token_count <= 8:
        raise ValueError("QA normalization requires one to eight tokens")
    if type(publish_bf16) is not bool:
        raise TypeError("publish_bf16 must be bool")
    worker = batch.worker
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
    distributed = isinstance(qa, dict)
    length = ARENA_BYTES if publish_bf16 else CODES_BYTES
    host_offset = (length + 63) // 64 * 64
    allocations, cleanup = allocate_frames(batch, memories, placement, length if distributed else host_offset + 20480)
    initial = FrameInputs(batch)
    allocations = tuple(dict(zip(cores, row, strict=True)) for cores, row in zip(placement, allocations, strict=True))
    windows = []
    bound = []
    for child, row in enumerate(placement):
        replicas = {}
        targets = {}
        for local, core in enumerate(row):
            rank = 4 * local + child
            base = allocations[child][core]

            def view(offset, n, c=child, k=core, a=base):
                start = a + offset
                return batch.view(start.tensor((n,), DataType.UINT8), address=start, child=c, core=k)

            targets[core] = base.tensor((length,), DataType.UINT8)
            initial.write(view(*FIELDS["gamma"]), gamma[256 * (rank % 10) : 256 * (rank % 10 + 1)])
            if publish_bf16:
                batch.output(view(*FIELDS["qr"]))
            batch.output(view(FIELDS["qr_codes"][0], 132))
            if distributed:
                source = (
                    qa["windows"][child][core]
                    if "windows" in qa
                    else qa["endpoints"][rank].tensor(shapes=(8, 1280), dtype=DataType.BFLOAT16)
                )
                operand = batch.input(source, child=child, core=core)
                if (
                    not operand.contiguous
                    or operand.nbytes != 20480
                    or tuple(source.shapes) != (8, 1280)
                    or DataType(source.dtype) != DataType.BFLOAT16
                ):
                    raise ValueError("QA requires local BF16 replicas")
                replicas[core] = source
            else:
                start = base + host_offset
                replicas[core] = start.tensor((8, 1280), DataType.BFLOAT16)
                initial.write(batch.view(replicas[core], address=start, child=child, core=core), qa)
        windows.append(targets)
        bound.append(dict(qa=replicas))
    specs = {
        "qr": ((1, 128), DataType.BFLOAT16),
        "qr_codes": ((1, 128), DataType.UINT8),
        "qr_scales": ((1, 4), DataType.UINT8),
    }
    outputs = {
        name: dict(
            windows=tuple(
                {core: (address + FIELDS[name][0]).tensor(shape, dtype) for core, address in row.items()}
                for row in allocations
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
    initial.retain(cleanup)
    return Binding(
        worker=worker,
        device_ids=devices,
        cores=placement,
        batch=batch,
        cleanup=cleanup,
        allocations=tuple(allocations),
        windows=windows,
        inputs=tuple(bound),
        outputs=outputs,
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
                if name == "qa":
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


def arguments(binding, child):
    args = TaskArgs()
    cores = binding["cores"][child]
    for row, tag in (
        (binding["windows"][child], TensorArgType.INOUT),
        (binding["inputs"][child]["qa"], TensorArgType.INPUT),
    ):
        for local in range(20):
            args.add_tensor(row[cores[local % len(cores)]], tag)
    for scalar in (child, int(binding["publish_bf16"]), binding["token_count"], *pack_core_list(cores)):
        args.add_scalar(scalar)
    return args
