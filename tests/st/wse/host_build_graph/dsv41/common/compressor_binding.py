# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Ordered K64 projection sites, producer bindings and disjoint per-role allocations."""

import numpy as np
from simpler.task_interface import DataType
from simpler.wse import SramOperand

from ..operators.hc_qa.kernels.orchestration.norm import NormPublication
from . import fixed_global_regions as storage
from . import host_binding
from .deployment import allocate_frames, place_blocks
from .tensor_transfer import Endpoint


def activation(source, worker, batch):
    if isinstance(source, tuple) and source and isinstance(source[0], SramOperand):
        if batch is None or len(source) != 80:
            raise ValueError("pending norm must belong to this SRAM batch")
        for v in source:
            if (
                v.address is None
                or not v.contiguous
                or tuple(v.tensor.shapes) != (8, 64)
                or v.tensor.dtype != DataType.BFLOAT16.value
            ):
                raise ValueError("requires eighty native BF16 [8,64] shards")
            batch.indirect_input(v)
        return tuple((Endpoint(v.address, 1024, v.child, v.core, v.device), 128) for v in source)
    if isinstance(source, dict):
        publication = source.get("publication")
        if not isinstance(publication, NormPublication):
            raise ValueError("resident activation requires an actual HC norm publication")
        return publication.inputs(worker, source)
    if np.asarray(source).shape != (8, 5120):
        raise ValueError("activation requires [8,5120]")
    return ()


def positions(members, rows):
    if len(members) != 80 or len(set(members)) != 80 or any(type(i) is not int or not 0 <= i < 120 for i in members):
        raise ValueError("requires eighty distinct source logical owners")
    sites = place_blocks(((owner % 4, owner // 4) for owner in members), rows)
    ranks = tuple(tuple(i for i, (c, _) in enumerate(sites) if c == child) for child in range(4))
    if any(len(row) != 20 for row in ranks):
        raise ValueError("source placement requires twenty participants per Device")
    return sites, ranks


def frames(worker, memories, devices, sites, ranks, sizes, batch, offset, activations):
    for memory, device in zip(memories, devices, strict=True):
        local = memory.get_base_addr(coreid=0)
        declared = memory.get_base_addr(coreid=0, deviceid=device)
        if local.identity != declared.identity or local.base != declared.base:
            raise ValueError("compressor physical Device differs from its Worker child")
    rows = tuple(tuple(sites[r][1] for r in row) for row in ranks)
    if batch is not None:
        requests = tuple(tuple(sizes[r] for r in row) for row in ranks)
        allocated, _ = allocate_frames(batch, memories, rows, requests)
    else:
        if type(offset) is not int or offset < 0 or offset % 64:
            raise ValueError("compressor arena offset must be nonnegative and 64-byte aligned")
        allocated = tuple(
            tuple(memories[c].get_base_addr(coreid=k) + offset for k in row) for c, row in enumerate(rows)
        )
    frames = [None] * 80
    for c, row in enumerate(ranks):
        for r, address in zip(row, allocated[c], strict=True):
            frames[r] = Endpoint(address, sizes[r], c, sites[r][1], devices[c])
    host_binding.validate(
        memories,
        devices,
        live=[(f"batch_{b}.hidden_{r}", e) for b, act in enumerate(activations) for r, (e, _) in enumerate(act)],
        writes=[(f"arena_{r}", e) for r, e in enumerate(frames)],
    )
    storage.preflight(worker, (storage.region("compressor arena", e.address, e.nbytes) for e in frames), disjoint=True)
    return tuple(frames)


def prefixes(batch, targets, devices, rows, batches):
    """One writable K prefix per ordered column shard and batch."""
    if batch is None or len(targets) != 8 * batches:
        raise ValueError("one K projection needs eight ordered prefixes per batch")
    seen = set()
    sites = []
    for v in targets:
        if (
            not isinstance(v, SramOperand)
            or v.child != 0
            or v.device != devices[0]
            or v.address is None
            or not v.contiguous
            or tuple(v.tensor.shapes) != (rows, 64)
            or v.tensor.dtype != DataType.BFLOAT16.value
            or v.nbytes != 128 * rows
            or v.base in seen
        ):
            raise ValueError("invalid or repeated K64 destination")
        seen.add(v.base)
        sites.append((v.child, v.core))
        batch.indirect_input(v)
    if len(set(sites[:8])) != 8 or any(site != sites[i % 8] for i, site in enumerate(sites)):
        raise ValueError("K prefixes must have eight distinct, stable physical owners")
    return tuple(sites[:8])
