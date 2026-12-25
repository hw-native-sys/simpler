# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Physical output views of the completed C2 producers."""

from dataclasses import dataclass
from math import prod
from types import MappingProxyType

from .....common.deployment import EXPERT_UP, LI_GROUPS
from .....common.host_binding import tensor_endpoint
from .....common.tensor_transfer import Endpoint
from .....operators.ffn import program as ffn
from .....operators.gate import program as gate


@dataclass(frozen=True)
class Field:
    owners: tuple
    shape: tuple
    dtype: str
    endpoints: tuple
    allocations: tuple

    def verify(self, name, owners, endpoints, shape, dtype):
        if tuple(owners) != self.owners or tuple(shape) != self.shape or dtype != self.dtype:
            raise ValueError(f"{name}: terminal owner order, storage type or shape changed")
        if len(endpoints) != len(self.endpoints):
            raise ValueError(f"{name}: terminal owner count changed")
        for owner, ep, source in zip(self.owners, endpoints, self.endpoints, strict=True):
            if (
                not isinstance(ep, Endpoint)
                or (ep.child, ep.device_id, ep.core, ep.nbytes)
                != (source.child, source.device_id, source.core, source.nbytes)
                or ep.address.base != source.address.base
                or ep.address.identity != source.address.identity
            ):
                raise ValueError(f"{name}[{owner}]: terminal source address, backing or extent changed")


def _public_view(worker, tensor, ep):
    return tensor_endpoint(
        tensor, worker.device_memory(worker_id=ep.child), child=ep.child, core=ep.core, device_id=ep.device_id
    )


def completed_fields(binding):
    """Capture storage from actual producer outputs before any observer supplies its own list."""
    out = binding.outputs
    fields = {}
    worker = binding.worker
    produced = gate.output_bindings(worker, binding.stages["gate"])
    produced.update(ffn.resident_outputs(binding.stages["ffn"]))

    def add(name, owners, shape, endpoints, dtype="|u1", *, allocations=()):
        owners, shape, endpoints = tuple(owners), tuple(shape), tuple(endpoints)
        n = prod(shape) * {"|u1": 1, "<f4": 4, "bf16": 2}[dtype]
        if len(owners) != len(endpoints) or any(ep.nbytes != n for ep in endpoints):
            raise ValueError(f"{name}: terminal producer has the wrong byte extent")
        fields[name] = Field(owners, shape, dtype, endpoints, tuple(allocations))

    def tail(name, owners, shape, dtype="|u1"):
        raw = produced[name]
        if tuple(out[name]) != tuple(raw):
            raise ValueError(f"{name}: terminal tail differs from its producer")
        allocations = tuple(ep.tensor() for ep in raw)
        endpoints = tuple(_public_view(worker, t, ep) for t, ep in zip(allocations, raw, strict=True))
        add(name, owners, shape, endpoints, dtype, allocations=allocations)

    front = binding.stages["front"]
    windows = tuple(sorted(front.outputs["window"]))
    operands = front["outputs"]["window"]["operands"]
    tensors = tuple(operands[o // 30][front.outputs["window"][o].core].tensor for o in windows)
    views = tuple(_public_view(worker, t, front.outputs["window"][o]) for o, t in zip(windows, tensors, strict=True))
    add("window", windows, (256, 544), views, allocations=tensors)

    cap = binding.stages["gate"]["capacity"]
    tail("selected", range(8), (1, 24))
    tail("weights", range(8), (1, 6), "<f4")
    for slot, members in enumerate(EXPERT_UP):
        prefix = f"slot{slot}_"
        root = members[:1]
        tail(prefix + "count", members, (1, 8))
        tail(prefix + "result", root, (cap, 5120), "bf16")
        if slot < 3:
            tail(prefix + "map", root, (cap, 8))
            for row in range(cap):
                tail(prefix + f"index_{row}", root, (1, 4))
                tail(prefix + f"weight_{row}", root, (1, 1), "<f4")

    index = binding.stages["index_cache"]
    s, c = len(index["split_table"]), len(index["combined_table"])
    for name, shape in (("split_k", (128 * s, 64)), ("split_s", (128 * s, 4)), ("combined_k", (16 * c, 544))):
        add(name, range(8), shape, (index[name]["endpoints"][r] for r in range(8)))
    add("combined_pages", (0,), (1, 4 * c), (index["combined_pages"]["endpoints"][0],))
    main = binding.stages["main_cache"]
    pool = main["pool"]
    home = Endpoint(pool["addresses"][0], pool["nbytes"], 0, 0, binding.device_ids[0])
    add("compressed_pool", (2**32 - 1,), pool["shape"], (home,))
    add("compressed_pages", (0,), (1, 4 * len(main["table"])), (main["pages"]["endpoints"][0],))
    compressor = binding.stages["compressor"]
    actual = compressor.resident_outputs(binding.completion)["c2_state"]
    state = out["c2_state"]
    if state["completion"] is not actual["completion"] or state["endpoints"] != actual["endpoints"]:
        raise ValueError("C2 state differs from the completed compressor")
    add("c2_state", range(8), (2, 64), (actual["endpoints"][r] for r in range(8)), "<f4")
    scan = binding.stages["retrieval"].output_addresses["selected_positions"]
    roots = tuple(group[0] for group in LI_GROUPS)
    add("selected_positions", roots, (1, 2052), (scan[r] for r in roots))
    return MappingProxyType(fields)
