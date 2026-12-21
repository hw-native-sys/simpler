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

from .....common.deployment import FrameInputs, allocate_frames, core_lists, pack_core_list, require_die
from .....common.host_binding import tensor_endpoint as endpoint
from .....common.peer_binding import prepare_sram_peers
from .....common.rotation import RotationReplica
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
    device_ids=(0, 1, 2, 3),
    query_cores=None,
    kv_cores=None,
    group_id=5,
    compensated=False,
):
    worker = batch.worker
    devices = tuple(device_ids)
    memories = require_die(worker, devices)
    query = core_lists(query_cores, 16)
    kv = core_lists(kv_cores, 10, first_core=20)
    if any(set(q) & set(k) for q, k in zip(query, kv, strict=True)):
        raise ValueError("Q and KV must use disjoint physical Cores")
    if type(group_id) is not int or not 0 <= group_id < 8:
        raise ValueError("QKV Group ID must be in [0, 8)")
    rows = tuple(q + v for q, v in zip(query, kv, strict=True))
    sizes = ([QUERY_BYTES] * 16 + [KV_BYTES + 1600] * 8 + [KV_BYTES - 2048 + 1600] * 2,) * 4
    frames, cleanup = allocate_frames(batch, memories, rows, sizes)
    initial = FrameInputs(batch)
    allocations = tuple(dict(zip(row, frame, strict=True)) for row, frame in zip(rows, frames, strict=True))
    windows = [{} for _ in rows]
    partials, tables = [], []
    activations = {name: [] for name in ("qr_input", "qr_scales", "hidden")}
    rotations = []
    replicas = []
    coefficients = inputs["rotation"].tobytes()
    for rank in range(104):
        is_q = rank < 64
        index = rank if is_q else rank - 64
        child = index % 4
        core = (query if is_q else kv)[child][index // 4]
        base = allocations[child][core]

        def view(offset, size, dtype=DataType.UINT8, a=base, c=child, k=core):
            start = a + offset
            return batch.view(
                start.tensor(size if isinstance(size, tuple) else (size,), dtype), address=start, child=c, core=k
            )

        length = QUERY_BYTES if is_q else KV_BYTES - (2048 if index >= 32 else 0)
        windows[child][core] = base.tensor((length,), DataType.UINT8)
        names = ("qr_input", "qr_scales", "wq", "sq", "rotation") if is_q else ("hidden", "wkv", "skv")
        for name in names:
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
            tables.append(view(length, 1600))
            if index >= 32:
                continue
        rotation = view(FIELDS["rotation" if is_q else "kv_rotation"][0], (8, 32, 2), DataType.FLOAT32)
        rotations.append(rotation)
        replicas.append(RotationReplica(batch, rotation, coefficients))
    peers = prepare_sram_peers(batch, name="KV", sources=partials, targets=tables)
    initial.retain(cleanup, tables)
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
                {
                    core: (allocations[child][core] + FIELDS[name][0]).tensor(shape, dtype)
                    for core in row[: 8 if name == "kv_rotation" else len(row)]
                }
                for child, row in enumerate(cores)
            ),
            cores=cores,
            device_ids=devices,
            layout="qkv_rank_4local_plus_child",
            pending=True,
        )
    for name, values in (("kv_sum", partials), ("kv_rotation", rotations[64:]), ("rotation", rotations[:64])):
        outputs[name]["operands"] = [{v.core: v for v in values[c::4]} for c in range(4)]
    return Binding(
        worker=worker,
        batch=batch,
        cleanup=cleanup,
        tables=peers.endpoints,
        activations=activations,
        rotations=replicas,
        windows=windows,
        allocations=tuple(allocations),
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


def arguments(binding, child):
    args = TaskArgs()
    for core in binding["query_cores"][child] + binding["kv_cores"][child]:
        args.add_tensor(binding["windows"][child][core], TensorArgType.INOUT)
    for table in binding["tables"][child::4]:
        args.add_tensor(table, TensorArgType.INPUT)
    for value in (child, binding["group_id"], int(binding["compensated"]), *binding["device_ids"]):
        args.add_scalar(value)
    for row in binding["query_cores"]:
        for value in pack_core_list(row):
            args.add_scalar(value)
    for row in binding["kv_cores"]:
        for value in pack_core_list(row):
            args.add_scalar(value)

    return args
