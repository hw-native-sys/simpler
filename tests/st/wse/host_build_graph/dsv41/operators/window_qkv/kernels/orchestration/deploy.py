# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Reserve native Q/KV frames while retaining complete input identities."""

from simpler.task_interface import DataType, TaskArgs, TensorArgType

from .....common.deployment import FrameInputs, allocate_frames, logical_core_rows
from .....common.host_binding import physical_core_words
from .....common.host_binding import tensor_endpoint as endpoint
from .....common.peer_binding import prepare_sram_peers
from .....common.rotation import RotationReplica
from .....common.topology import device_id, physical_core_id, region_owner
from .layout import FIELDS, KV_BYTES, QUERY_BYTES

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
    batch,
    inputs,
    *,
    device_ids=(0,),
    query_cores=None,
    kv_cores=None,
    group_id=5,
    compensated=False,
    core_ids=None,
    graph_inputs=False,
    kv_only=False,
):
    worker = batch.worker
    devices = (device_id(worker, device_ids),)
    query_rows = logical_core_rows(query_cores, 16)
    kv_rows = logical_core_rows(kv_cores, 10, first_core=20)
    if any(set(q) & set(k) for q, k in zip(query_rows, kv_rows, strict=True)):
        raise ValueError("Q and KV must use disjoint physical Cores")
    if type(group_id) is not int or not 0 <= group_id < 8:
        raise ValueError("QKV Group ID must be in [0, 8)")
    query = tuple(
        physical_core_id(region_owner(rank % 4, query_rows[rank % 4][rank // 4]), core_ids) for rank in range(64)
    )
    kv = tuple(physical_core_id(region_owner(rank % 4, kv_rows[rank % 4][rank // 4]), core_ids) for rank in range(40))
    if kv_only:
        query = ()
    cores = query + kv
    sizes = (QUERY_BYTES,) * len(query) + (KV_BYTES + 1600,) * 32 + (KV_BYTES - 2048 + 1600,) * 8
    # Standalone invocations still receive preloaded Q/KV inputs. The backbone
    # keeps only the weights, local work and persistent outputs in these frames.
    prefix = {c: (10560 if i < len(query) else 2048) if graph_inputs else 0 for i, c in enumerate(cores)}
    sizes = tuple(n - prefix[c] for c, n in zip(cores, sizes, strict=True))
    flat, cleanup = allocate_frames(batch, cores, sizes)
    initial = FrameInputs(batch)
    allocations = dict(zip(cores, flat, strict=True))
    windows = {}
    partials, tables = [], []
    activations = {name: [] for name in ("qr_input", "qr_scales", "hidden")}
    rotations = []
    replicas = []
    coefficients = inputs["rotation"].tobytes()
    for rank, (core, base) in enumerate(zip(cores, flat, strict=True)):
        is_q = rank < len(query)
        index = rank if is_q else rank - len(query)

        def view(offset, size, dtype=DataType.UINT8, a=base, k=core):
            start = a + (offset - prefix[k])
            return batch.view(
                start.tensor(size if isinstance(size, tuple) else (size,), dtype), address=start, child=0, core=k
            )

        length = (QUERY_BYTES if is_q else KV_BYTES - (2048 if index >= 32 else 0)) - prefix[core]
        windows[core] = base.tensor((length,), DataType.UINT8)
        names = ("qr_input", "qr_scales", "wq", "sq", "rotation") if is_q else ("hidden", "wkv", "skv")
        for name in names:
            if graph_inputs and name in activations:
                if name in inputs:
                    raise ValueError("graph inputs must have a producer")
                continue
            field = view(*FIELDS[name])
            if name in activations:
                activations[name].append(field)
            if name not in inputs:
                batch.output(field)
                continue
            value = inputs[name]
            if name == "rotation":
                continue
            if name == "wq":
                value = value[:, 512 * index : 512 * (index + 1)]
            elif name == "sq":
                value = value[512 * index : 512 * (index + 1)]
            elif name == "hidden":
                value = value[2 * index : 2 * index + 2]
            elif name == "wkv":
                value = value[128 * index : 128 * (index + 1)]
            elif name == "skv":
                value = value[:, 4 * index : 4 * index + 4]
            initial.write(field, value.tobytes())
        if is_q:
            batch.output(view(*FIELDS["query"]))
        else:
            for name in ("kv_codes", "kv_scales", "kv_sum"):
                batch.output(view(*FIELDS[name]))
            partials.append(view(FIELDS["kv_sum"][0], (8, 512), DataType.FLOAT32))
            tables.append(view(length + prefix[core], 1600))
            if index >= 32:
                continue
        rotation = view(FIELDS["rotation" if is_q else "kv_rotation"][0], (8, 32, 2), DataType.FLOAT32)
        rotations.append(rotation)
        replicas.append(RotationReplica(batch, rotation, coefficients))
    peers = prepare_sram_peers(batch, name="KV", sources=partials, targets=tables)
    initial.retain(cleanup, tables)
    outputs = {}
    for name, shape, dtype, selected in (
        ("query", (8, 512), DataType.BFLOAT16, query),
        ("rotation", (8, 32, 2), DataType.FLOAT32, query),
        ("kv_rotation", (8, 32, 2), DataType.FLOAT32, kv[:32]),
        ("kv_sum", (8, 512), DataType.FLOAT32, kv),
        ("kv_codes", (8, 128), DataType.UINT8, kv),
        ("kv_scales", (8, 4), DataType.UINT8, kv),
    ):
        outputs[name] = dict(
            windows=(
                {
                    core: (allocations[core] + (FIELDS[name][0] - prefix[core])).tensor(shape, dtype)
                    for core in selected
                },
            ),
            cores=(selected,),
            device_ids=devices,
            layout="qkv_rank_4local_plus_child",
            pending=True,
        )
    for name, values in (
        ("kv_sum", partials),
        ("kv_rotation", rotations[len(query) :]),
        ("rotation", rotations[: len(query)]),
    ):
        outputs[name]["operands"] = ({v.core: v for v in values},)
    return Binding(
        worker=worker,
        batch=batch,
        cleanup=cleanup,
        tables=peers.endpoints,
        activations=activations,
        rotations=replicas,
        windows=windows,
        allocations=allocations,
        prefix=prefix,
        outputs=outputs,
        query_cores=query,
        kv_cores=kv,
        device_ids=devices,
        group_id=group_id,
        compensated=bool(compensated),
    )


class Binding(dict):
    """Pending native fields with explicit Endpoint views for existing consumers."""

    @property
    def query_cores(self):
        return self["query_cores"]

    @property
    def kv_cores(self):
        return self["kv_cores"]

    @property
    def output_endpoints(self):
        memory = self["worker"].device_memory()
        device = self["device_ids"][0]
        return {
            name: {
                rank: endpoint(descriptor["windows"][0][core], memory=memory, child=0, core=core, device_id=device)
                for rank, core in enumerate(descriptor["cores"][0])
            }
            for name, descriptor in self["outputs"].items()
        }

    @property
    def outputs(self):
        return self.output_endpoints


def arguments(binding):
    cores = tuple(binding["query_cores"]) + tuple(binding["kv_cores"])
    args = TaskArgs()
    for core in cores:
        args.add_tensor(binding["windows"][core], TensorArgType.INOUT)
    for table in binding["tables"]:
        args.add_tensor(table, TensorArgType.INPUT)
    args.add_scalar(binding["group_id"])
    if binding["query_cores"]:
        args.add_scalar(int(binding["compensated"]))
    for word in physical_core_words(cores):
        args.add_scalar(word)
    return args
