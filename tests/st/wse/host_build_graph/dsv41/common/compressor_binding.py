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
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import DataType, TensorArgType
from simpler.wse import SramOperand

from ..operators.hc_qa.kernels.orchestration.norm import NormPublication
from . import fixed_global_regions as storage
from . import host_binding
from .deployment import allocate_frames
from .tensor_transfer import Endpoint
from .topology import device_id, interleaved_owner, physical_core_id, placement_override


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


def deployment_sites(worker, device_ids, placement, members):
    devices = (device_id(worker, device_ids),)
    placement = placement_override(placement)
    sites = positions(members, placement)
    return devices, (worker.device_memory(),), sites


def positions(members, rows):
    """Map logical owners directly to physical Cores and rank order."""
    if len(members) != 80 or len(set(members)) != 80 or any(type(i) is not int or not 0 <= i < 120 for i in members):
        raise ValueError("requires eighty distinct source logical owners")
    return tuple((0, physical_core_id(interleaved_owner(owner), rows)) for owner in members)


def frames(worker, memories, devices, sites, sizes, batch, offset, activations):
    for memory, device in zip(memories, devices, strict=True):
        local = memory.get_base_addr(coreid=0)
        declared = memory.get_base_addr(coreid=0, deviceid=device)
        if local.identity != declared.identity or local.base != declared.base:
            raise ValueError("compressor physical Device differs from the selected Device")
    cores = tuple(site[1] for site in sites)
    if batch is not None:
        allocated, _ = allocate_frames(batch, cores, sizes)
    else:
        if type(offset) is not int or offset < 0 or offset % 64:
            raise ValueError("compressor arena offset must be nonnegative and 64-byte aligned")
        allocated = tuple(memories[0].get_base_addr(coreid=k) + offset for k in cores)
    frames = [
        Endpoint(address, size, 0, core, devices[0])
        for address, size, core in zip(allocated, sizes, cores, strict=True)
    ]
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


BLOCKS = 80


def retain_standalone_inputs(binding, args, operands):
    """Expose each gather source that the direct activation operands do not already cover."""
    covered = {(tensor.buffer.identity, *storage.native_span(tensor)) for tensor in operands.values()}
    for parts in binding.source_bindings:
        for source, _ in parts:
            key = (source.address.identity, source.address.base, source.nbytes)
            if key not in covered:
                args.add_tensor(source.tensor(), TensorArgType.INPUT)
                covered.add(key)


def root_options(binding):
    root = binding.arguments
    batches = root.scalar(2)
    cache = binding.cache is not None
    prefixes = root.scalar(3).bit_count() + root.scalar(4).bit_count()
    readers = root.tensor_count() - BLOCKS - prefixes - cache - BLOCKS * batches
    return dict(batches=batches, readers=readers, cache=cache, prefixes=prefixes)


def root_signature(batches, readers, cache, prefixes, scalars):
    if batches not in (1, 2) or not 0 <= prefixes <= BLOCKS or not 0 <= readers <= BLOCKS * batches:
        raise ValueError("invalid compressor batch or reader window count")
    return (
        [D.INOUT, D.IN] * BLOCKS
        + [D.IN] * (BLOCKS * (batches - 1))
        + [D.INOUT] * (prefixes + cache)
        + [D.IN] * readers
        + [D.SCALAR] * scalars
    )
