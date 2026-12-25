# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Bind private MLA fields and the accepted L2 selection and cache in the receiving layer."""

import numpy as np

from .....common import fixed_global_regions as storage
from .....common.deployment import SOURCE_REVISION, require_die
from .....operators.sparse_attn import program as attention
from .....operators.sparse_attn.kernels.orchestration import deploy as paged
from ....l2_c2_full.kernels.orchestration.backbone import prepare_front, prepare_tail


def predecessor(worker, inputs, device_ids):
    incoming = inputs["incoming"]
    native = incoming.get("resident")
    if native is not None:
        if (
            native["worker"] is not worker
            or native["layer"] != 2
            or native["source_revision"] != SOURCE_REVISION
            or native["completion"] is not native["storage"].completion
        ):
            raise ValueError("L3 resident input requires this Worker's actual source L2 outputs")
        if tuple(native["device_ids"]) != tuple(device_ids) or native["storage"].worker is not worker:
            raise ValueError("L3 resident predecessor storage belongs to another placement or Worker")
        if not np.array_equal(native["table"], incoming["table"]):
            raise ValueError("L3 resident pool page table differs from the golden-bound predecessor")
        if native["selection_run_id"] != native["pool_run_id"]:
            raise ValueError("L3 selection and main cache originate from different L2 runs")
    elif incoming.get("cpu_fixture") is True:
        if incoming.get("provenance"):
            raise ValueError("L3 CPU fixtures cannot claim native provenance")
    elif not incoming.get("provenance"):
        raise ValueError("L3 file-backed inputs require verified predecessor provenance")
    return native


def selection(incoming, source):
    if source is None:
        return dict(pool=incoming["pool"], table=incoming["table"], ids=incoming["ids"])
    resident = incoming["resident"]
    scan = resident["storage"].stages["scan_attention"].scan
    return dict(
        pool=resident["storage"].outputs["main_cache"]["pool"],
        selection_lease=resident["lease"],
        pool_binding=source.homes,
        pool_slots=source.shape[0],
        selection_sources=source.roots,
        selection_counts=tuple(scan.frames[t, 0].count for t in range(8)),
        table=np.frombuffer(source.page_bytes, "<u4"),
    )


def admit_host_pool(worker, devices, offset, pool):
    """Check a planned Host upload before a new SRAM binding retires the current batch."""
    if isinstance(pool, dict):
        return  # Resident cache reads retain their producer through the existing lease.
    if type(offset) is not int or offset < 0 or offset % 64:
        raise ValueError("attention GM offset must be a nonnegative aligned byte offset")
    memories = require_die(worker, devices)
    region = storage.global_region("attention pool", memories, devices, offset, np.asarray(pool).nbytes)
    storage.preflight(worker, (region,), replacing=True)


def prepare_attention(binding, inputs, front, sources):
    fields = dict(inputs["attention"], front=front, global_offset=binding.next_global_offset)
    fields.update(sources)
    fa = attention.prepare(binding.worker, fields, device_ids=binding.device_ids, batch=binding.batch, group_id=2)
    binding.stages["attention"] = fa
    binding.next_global_offset = fa["next_global_offset"]
    return fa


def prepare(binding, inputs, sources):
    """L3 and L25 share a read-only home, their own window and the same output chain."""
    front = prepare_front(binding, dict(inputs, compensated_wq_b=True))
    fa = prepare_attention(binding, inputs, front, sources)
    abi, batch = binding.bindings, binding.batch
    abi.bind_home(batch, fa["source"].homes, writer_children=())
    abi.bind_operands(batch, fa["fixed_operands"])
    abi.add("attention", fa["tasks"])
    prepare_tail(binding, inputs, front, fa)
    return abi.seal(batch, dependencies=front["dependencies"])


def prepare_c2(layer, inputs, scan, main):
    front = prepare_front(layer, dict(inputs, compensated_wq_b=True))
    abi, batch = layer.bindings, layer.batch
    abi.bind_home(batch, main["pool"]["home_tensors"], writer_children=())
    abi.bind_operands(batch, main["pages"]["pending"].values())
    fields = dict(
        inputs["attention"], front=front, scan=scan, main_cache=main, table=main["table"], fixed_receivers=False
    )
    attended = paged.prepare(batch, fields, device_ids=layer.device_ids, group_id=2, placement=None)
    layer.stages["attention"] = attended
    abi.add("attention", attended.task_args_by_device)
    prepare_tail(layer, inputs, front, attended)
    return abi.seal(batch, dependencies=front["dependencies"])
