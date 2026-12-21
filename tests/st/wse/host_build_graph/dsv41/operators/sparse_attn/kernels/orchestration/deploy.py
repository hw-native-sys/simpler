# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Native deployment of the original token/head/lane sparse-attention scopes."""

from dataclasses import dataclass

from simpler.task_interface import DataType, TaskArgs, Tensor, TensorArgType

from tests.st.wse.host_build_graph.dsv41.common import host_binding
from tests.st.wse.host_build_graph.dsv41.common.deployment import core_lists, pack_core_list, require_die
from tests.st.wse.host_build_graph.dsv41.common.tensor_transfer import Endpoint
from tests.st.wse.host_build_graph.dsv41.common.topology import CORES_PER_DEVICE, FA_GROUPS, scope_placement

from .layout import FIELDS, OUTPUT, WORKSPACE_BYTES

DEVICE_IDS = (0, 1, 2, 3)


def placement(token, half, lane, device_ids=DEVICE_IDS, scope_owners=None):
    if not (0 <= token < 8 and 0 <= half < 2 and 0 <= lane < 5):
        raise ValueError("invalid sparse attention owner")
    logical = FA_GROUPS[2 * token + half][lane]
    owner = logical if scope_owners is None else scope_owners[logical]
    child, core = divmod(owner, CORES_PER_DEVICE)
    return device_ids[child], core


@dataclass
class Deployment:
    task_args_by_device: list
    outputs: dict
    output_endpoints: tuple
    workspaces: dict
    device_ids: tuple


def prepare_bound(  # noqa: PLR0912
    worker, bindings, *, workspaces, device_ids=DEVICE_IDS, scope_owners=None
):
    """Bind existing device views; retain workspace ownership through completion.

    Keys are (token, half, lane). Values are ordinary Tensor field bindings.
    Selected cache lanes consume one u32 count and up to 128 local 320-byte records.
    query_compact=True packs 32 real heads into the first 64 rows of reserved [128,512] Q storage.
    Each workspace is a DeviceAddress of at least WORKSPACE_BYTES on placement().
    """
    device_ids = tuple(device_ids)
    memories = require_die(worker, device_ids)
    live, writes = [], []
    physical = scope_placement(scope_owners)
    cores = [[] for _ in device_ids]
    # All eighty inputs remain live while every workspace is initialized.
    for token in range(8):
        child = token // 2
        for half in range(2):
            for lane in range(5):
                key = token, half, lane
                _, core = placement(*key, device_ids, physical)
                cores[child].append(core)
                fields = bindings[key]
                required = {"query", "sink", "window"}
                if fields.get("has_selection", 1):
                    required.add("visible")
                    required.update(("lengths",) if "records" in fields else ("selection", "cache"))
                else:
                    required.add("positions")
                if "unused" in fields and (lane != 0 or "records" in fields or "lengths" in fields):
                    raise ValueError("only the window lane accepts unused record slots")
                if "records" in fields:
                    if (
                        lane == 0
                        or fields["records"].dtype != DataType.UINT8.value
                        or tuple(fields["records"].shapes) != (128, 320)
                        or tuple(fields["records"].strides) != (320, 1)
                    ):
                        raise ValueError("cache records require a cache lane and a [128,320] byte Tensor")
                    lengths = fields.get("lengths")
                    if lengths is None or lengths.dtype != DataType.UINT32.value or tuple(lengths.shapes) != (1,):
                        raise ValueError("each selected cache lane requires one u32 count")
                if missing := required.difference(fields):
                    raise ValueError(f"sparse-attention binding {key} lacks {sorted(missing)}")
                if fields.get("query_compact", False) and not fields.get("chained", True):
                    raise ValueError("compact sparse-attention query requires chained packing")
                writes.append(
                    (
                        f"workspace{key}",
                        Endpoint(
                            workspaces[key],
                            WORKSPACE_BYTES,
                            child,
                            core,
                            device_ids[child],
                        ),
                    )
                )
                for name in FIELDS:
                    if name == "workspace" or name not in fields:
                        continue
                    source = host_binding.tensor_endpoint(
                        fields[name],
                        memories[child],
                        child=child,
                        core=core,
                        device_id=device_ids[child],
                        allow_global=name in ("window", "cache"),
                    )
                    if source is not None:
                        live.append((f"{name}{key}", source))
    host_binding.validate(memories, device_ids, live=live, writes=writes)
    tasks, outputs = [], {}
    endpoints = []
    for child in range(4):
        task = TaskArgs()
        for token in range(2 * child, 2 * child + 2):
            for half in range(2):
                for lane in range(5):
                    key = token, half, lane
                    fields = bindings[key]
                    workspace = workspaces[key]
                    if workspace.nbytes < WORKSPACE_BYTES:
                        raise ValueError("sparse-attention workspace exceeds its SRAM window")
                    dummy = fields["query"]
                    native = dict(fields)
                    # All Blocks in a WSE launch require the same dtype in every Tensor slot.
                    if "unused" in fields:
                        native["records"], native["lengths"] = fields["unused"]
                    native["workspace"] = workspace.tensor(shapes=(WORKSPACE_BYTES,), dtype=DataType.UINT8)
                    for name in FIELDS:
                        direction = TensorArgType.INOUT if name == "workspace" else TensorArgType.INPUT
                        task.add_tensor(native.get(name, dummy), direction)
                    if lane == 0:
                        address = workspace + OUTPUT
                        _, core = placement(token, half, lane, device_ids, physical)
                        endpoints.append(Endpoint(address, 32768, child, core, device_ids[child]))
                        outputs[token, half] = address.tensor(shapes=(32, 512), dtype=DataType.BFLOAT16)
        task.add_scalar(child)
        task.add_scalar(2)
        for device in device_ids:
            task.add_scalar(device)
        for row in cores:
            for word in pack_core_list(row):
                task.add_scalar(word)
        tasks.append(task)
    return Deployment(tasks, outputs, tuple(endpoints), dict(workspaces), device_ids)


SPECS = {
    "query": ((8, 64, 512), DataType.BFLOAT16),
    "window": ((256, 544), DataType.UINT8),
    "sink": ((64,), DataType.FLOAT32),
    "visible": ((8, 128), DataType.INT32),
}
QUERY_BYTES = 4 * 16 * 512 * 2
ARENA_BYTES = WORKSPACE_BYTES + QUERY_BYTES + 128 + 512


def _validate_group(group_id):
    if type(group_id) is not int or not 0 <= group_id < 8:
        raise ValueError("attention Group ID must be in [0,8)")


def placement_rows(scope_owners=None, placement=None):
    if placement is not None:
        if scope_owners is not None:
            raise ValueError("sparse attention requires either placement or scope_owners")
        return core_lists(placement, 20)
    physical = scope_placement(scope_owners)
    return tuple(
        tuple(physical[owner] % CORES_PER_DEVICE for group in FA_GROUPS[4 * child : 4 * child + 4] for owner in group)
        for child in range(4)
    )


def prepare(  # noqa: PLR0912
    worker, inputs, *, device_ids=DEVICE_IDS, global_offset=0, group_id=2, placement=None
):
    cores = placement_rows(inputs.get("scope_owners"), placement)
    devices = tuple(device_ids)
    memories = require_die(worker, devices)
    _validate_group(group_id)
    mask = sum(1 << index for index, name in enumerate(("query", "window")) if isinstance(inputs[name], dict))
    physical = bool(mask)
    for name in ("query", "window"):
        if isinstance(inputs[name], dict) and inputs[name].get("layout") != "fa_source_owner_order":
            raise ValueError("pending attention needs actual physical source directories")
    bound = []
    for child, memory in enumerate(memories):
        actual, declared = memory.get_base_addr(coreid=0), memory.get_base_addr(coreid=0, deviceid=devices[child])
        if actual.identity != declared.identity or actual.base != declared.base:
            raise ValueError("attention physical Device mapping differs from the Worker")
        row = {}
        for index, (name, (shape, dtype)) in enumerate(SPECS.items()):
            value = inputs[name]
            if index < 2 and mask & (1 << index):
                shape = (32, 512) if name == "query" else shape
                if tuple(value.get("device_ids", ())) != devices:
                    raise ValueError("pending attention inputs must retain their producer Device identities")
                replicas = tuple(tensor for row in value["windows"] for tensor in row)
                if len(replicas) != 120:
                    raise ValueError("pending attention physical directory requires 120 actual windows")
            else:
                if not isinstance(value, Tensor):
                    raise TypeError(f"attention prepare requires native {name}")
                replicas = (value,)
            if any(tensor.strides[-1] != 1 for tensor in replicas):
                raise ValueError(f"attention {name} requires unit innermost stride")
            if name == "window":
                shape = tuple(replicas[0].shapes)
                if shape not in ((128, 544), (256, 544)) or any(
                    tuple(tensor.shapes) != shape or tuple(tensor.strides) != (544, 1) for tensor in replicas
                ):
                    raise ValueError("attention window requires the original contiguous 128 or 256 records")
            row[name] = tuple(
                memory.bind_input(tensor, shape=shape, dtype=dtype, strides=tensor.strides) for tensor in replicas
            )
        for name in ("cache", "table", "cache_ids"):
            value = inputs.get(name)
            row[name] = (
                (row["window"][0],)
                if value is None
                else (memory.bind_input(value, shape=value.shapes, dtype=value.dtype, strides=value.strides),)
            )
        bound.append(row)
    allocations = []
    try:
        for memory, row in zip(memories, cores, strict=True):
            allocations.append(memory.alloc_local(row, shape=(ARENA_BYTES,), dtype=DataType.UINT8))
    except Exception:
        for memory, row in zip(memories, allocations, strict=False):
            memory.free_local(row)
        raise
    windows = tuple(tuple(address.tensor((ARENA_BYTES,), DataType.UINT8) for address in row) for row in allocations)
    endpoints = tuple(
        Endpoint(allocations[child][block] + OUTPUT, 32 * 512 * 2, child, row[block], devices[child])
        for child, row in enumerate(cores)
        for block in range(0, len(row), 5)
    )
    return Binding(
        worker=worker,
        inputs=tuple(bound),
        windows=windows,
        allocations=tuple(allocations),
        outputs={"attention": endpoints},
        device_ids=devices,
        mask=mask,
        physical_directories=physical,
        group_id=group_id,
        chained=bool(inputs.get("chained", True)),
        cache_rows=inputs["cache"].shapes[0] if "cache" in inputs else 0,
        cores=cores,
        next_global_offset=global_offset,
    )


class Binding(dict):
    @property
    def output_endpoints(self):
        return self["outputs"]["attention"]
