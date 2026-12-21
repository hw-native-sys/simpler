# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Full-history Retrieval on one L2, ordered by token and then by logical stripe."""

from dataclasses import dataclass

from simpler.task_interface import DataType, TaskArgs, TensorArgType

from .....common.host_binding import encode_bf16
from .....common.index_scan_inputs import scan_page_slice
from .....common.topology import CORES, LI_GROUPS
from .deploy import RetrievalMode, _bind_full_cache, _plan_scan

# Each pair of tokens occupies 30 physical Cores in the same 36-Core synchronization region.
DEFAULT_CORE_IDS = tuple(36 * (owner // 30) + owner % 30 for owner in range(CORES))


@dataclass
class DeviceScan:
    args: TaskArgs
    output_addresses: dict
    selection_fa: dict
    outputs: dict


def deploy_device(worker, inputs, *, mode, device_id, core_ids=DEFAULT_CORE_IDS, workspace_offset=0, global_offset=0):
    """Bind eight independent tokens. core_ids indexes physical Cores by logical owner."""
    if not isinstance(mode, RetrievalMode) or worker.level != 2:
        raise ValueError("single-Device Retrieval requires L2 and an explicit C1 or C2 mode")
    if any(name in inputs for name in ("scan_q", "index_cache", "cand_pool", "scope_owners")):
        raise ValueError("standalone Retrieval expects Host inputs, a full history and placement via core_ids")
    if any(type(offset) is not int or offset < 0 or offset % 64 for offset in (workspace_offset, global_offset)):
        raise ValueError("Retrieval offsets must be nonnegative and 64-byte aligned")
    cores = tuple(core_ids)
    if len(cores) != CORES or any(type(c) is not int or not 0 <= c < 256 for c in cores) or len(set(cores)) != CORES:
        raise ValueError("Retrieval requires 120 distinct physical Core IDs that fit in one byte")
    memory = worker.device_memory()
    # Validate every selected window before initializing any cache, query or workspace.
    for core in cores:
        memory.get_base_addr(coreid=core, deviceid=device_id)
    owners = tuple((0, core) for core in cores)
    placement = {(t, s): owners[owner] for t, group in enumerate(LI_GROUPS) for s, owner in enumerate(group)}
    scan = _plan_scan(inputs, mode, (device_id,), (memory,), workspace_offset, owners, placement)
    outputs, pages, _ = _bind_full_cache(worker, scan, global_offset)
    args = TaskArgs()
    order = []
    for (token, stripe), arena in scan.arenas.items():
        order.append(arena.core)
        local = scan.local_inputs[token, stripe]
        table = local["split_pages"]
        # Expose the whole preflighted region, including the inputs appended to the workspace.
        size = table.address.base + table.nbytes - arena.address.base
        metadata = scan.metadata(token, stripe)
        metadata[13:16] = [local[name].address.base - arena.address.base for name in ("query", "weight", "split_pages")]
        worker.copy_to(arena.address, metadata)
        worker.copy_to(local["query"].address, scan.context["query"][token].copy())
        worker.copy_to(local["weight"].address, bytearray(encode_bf16(scan.context["weight"][token])))
        visible = scan_page_slice(inputs["start"], inputs["ratio"], token, stripe)
        if visible.start < visible.stop:
            worker.copy_to(table.address + 4 * visible.start, scan.split_table[visible])
        args.add_tensor(arena.address.tensor(shapes=(size,), dtype=DataType.UINT8), TensorArgType.INOUT)

    # Keep the actual cache reads visible to the scheduler. All stripes of a token share these two views.
    for token in range(len(LI_GROUPS)):
        for field in ("split_k", "split_s"):
            args.add_tensor(pages[field]["endpoints"][token].tensor(), TensorArgType.INPUT)
    for i in range(0, len(order), 8):
        args.add_scalar(int.from_bytes(order[i : i + 8], "little"))
    return DeviceScan(args, scan.output_views(), scan.selection_fa, outputs)
