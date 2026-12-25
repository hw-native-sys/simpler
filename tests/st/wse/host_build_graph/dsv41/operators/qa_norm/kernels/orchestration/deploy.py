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

from .....common.deployment import FrameInputs, allocate_frames
from .....common.host_binding import physical_core_words
from .....common.host_binding import tensor_endpoint as endpoint
from .....common.topology import DEVICE_CORES, device_id, interleaved_owner, physical_core_id, placement_override
from .layout import ARENA_BYTES, CODES_BYTES, FIELDS


def _placement(qa, devices, cores, token_count):
    """Interleave the HC logical shards while looking up replicas by physical Core."""
    source_windows = None
    if isinstance(qa, dict) and "windows" in qa:
        source_windows = {core: tensor for row in qa["windows"] for core, tensor in row.items()}
        if len(source_windows) != sum(map(len, qa["windows"])) or tuple(qa.get("device_ids", devices)) != devices:
            raise ValueError("QA replicas must have distinct physical Cores on the executing Device")
        if cores is None and qa.get("layout") == "hc_rank_4local_plus_child":
            cores = qa["cores"]
    cores = tuple(cores) if cores is not None else None
    if cores is not None and len(cores) == 4 and all(isinstance(row, (tuple, list)) for row in cores):
        physical = tuple(core for row in cores for core in row)
        counts = (len(range(shard, 10 * token_count, 4)) for shard in range(4))
        if (
            any(len(row) not in (count, 20) for row, count in zip(cores, counts, strict=True))
            or any(type(core) is not int or not 0 <= core < DEVICE_CORES for core in physical)
            or len(set(physical)) != len(physical)
        ):
            raise ValueError("QA requires distinct physical Core IDs for each token's HC shards")
        row = tuple(cores[rank % 4][rank // 4] for rank in range(10 * token_count))
    else:
        core_ids = placement_override(cores)
        row = tuple(physical_core_id(interleaved_owner(rank), core_ids) for rank in range(10 * token_count))
    if source_windows is not None and not set(row) <= source_windows.keys():
        raise ValueError("QA requires local BF16 replicas on every selected Core")
    return (row,), source_windows


def prepare(batch, inputs, *, device_ids=(0,), cores=None, token_count=8, publish_bf16=True):
    """Bind a complete QA or a physical directory of pending QA replicas."""
    if type(token_count) is not int or not 1 <= token_count <= 8:
        raise ValueError("QA normalization requires one to eight tokens")
    if type(publish_bf16) is not bool:
        raise TypeError("publish_bf16 must be bool")
    worker = batch.worker
    devices = (device_id(worker, device_ids),)
    qa, gamma = inputs["qa"], inputs["gamma"]
    distributed = isinstance(qa, dict)
    placement, source_windows = _placement(qa, devices, cores, token_count)
    memories = (worker.device_memory(),)
    for child, memory in enumerate(memories):
        actual = memory.get_base_addr(coreid=0)
        declared = memory.get_base_addr(coreid=0, deviceid=devices[child])
        if actual.identity != declared.identity or actual.base != declared.base:
            raise ValueError("physical Device ID differs from the Worker's selected Device")
    length = ARENA_BYTES if publish_bf16 else CODES_BYTES
    host_offset = (length + 63) // 64 * 64
    allocated, cleanup = allocate_frames(batch, placement[0], length if distributed else host_offset + 20480)
    initial = FrameInputs(batch)
    allocations = (dict(zip(placement[0], allocated, strict=True)),)
    windows = []
    bound = []
    for child, row in enumerate(placement):
        replicas = {}
        targets = {}
        for local, core in enumerate(row):
            rank = len(devices) * local + child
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
                    source_windows[core]
                    if source_windows is not None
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

    def site(self, rank):
        local, child = divmod(rank, len(self["device_ids"]))
        return child, self["cores"][child][local]

    @property
    def arenas(self):
        return tuple(self["allocations"][child][core] for child, core in self.sites())

    def sites(self):
        return (self.site(rank) for rank in range(10 * self["token_count"]))

    @property
    def cores(self):
        return self["cores"]

    @property
    def input_endpoints(self):
        result = {"qa": {}, "gamma": {}}
        for rank, (child, core) in enumerate(self.sites()):
            for name, endpoints in result.items():
                if name == "qa":
                    tensor = self["inputs"][child]["qa"][core]
                else:
                    size = FIELDS[name][1]
                    tensor = (self["allocations"][child][core] + FIELDS[name][0]).tensor((size,), DataType.UINT8)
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
                    descriptor["windows"][child][core],
                    memory=self["worker"].device_memory(worker_id=child),
                    child=child,
                    core=core,
                    device_id=self["device_ids"][child],
                )
                for rank, (child, core) in enumerate(self.sites())
            }
            for name, descriptor in self["outputs"].items()
        }

    @property
    def outputs(self):
        return self.output_endpoints

    @property
    def inputs(self):
        return self.input_endpoints


def arguments(binding, child, *, explicit_placement=False):
    args = TaskArgs()
    cores = binding["cores"][child]
    for row, tag in (
        (binding["windows"][child], TensorArgType.INOUT),
        (binding["inputs"][child]["qa"], TensorArgType.INPUT),
    ):
        for local in range(len(cores)):
            args.add_tensor(row[cores[local % len(cores)]], tag)
    default = tuple(physical_core_id(interleaved_owner(rank)) for rank in range(len(cores)))
    words = physical_core_words(cores) if explicit_placement or tuple(cores) != default else ()
    scalars = (int(binding["publish_bf16"]), binding["token_count"], *words)
    for scalar in scalars:
        args.add_scalar(scalar)
    return args
