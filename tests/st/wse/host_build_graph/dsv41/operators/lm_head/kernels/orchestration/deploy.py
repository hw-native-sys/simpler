# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Bind every N16 vocabulary shard to its executing Core and one local Shared input."""

from dataclasses import dataclass, field

from simpler.task_interface import TaskArgs, TensorArgType

from .....common import fixed_global_regions as storage
from .....common.deployment import allocate_frames
from .....common.host_binding import physical_core_words
from .....common.peer_binding import prepare_sram_peers
from .....common.tensor_transfer import Endpoint
from .....common.topology import interleaved_owner, physical_core_id, region_owner

VOCAB = 129280
HIDDEN = 5120
CORES = 120
X_BYTES = 8 * HIDDEN * 2
BOUNDARIES = tuple(16 * (r * (VOCAB // 16) // CORES) for r in range(CORES + 1))
WIDTHS = tuple(end - start for start, end in zip(BOUNDARIES[:-1], BOUNDARIES[1:], strict=True))


@dataclass(frozen=True)
class Weight(Endpoint):
    """An actual initialized local W shard with its transferable allocation owner."""

    owner: dict = field(repr=False, compare=False)


def positions(worker, device_ids, placement):
    devices = tuple(device_ids)
    memories = (worker.device_memory(),)
    sites = tuple((0, physical_core_id(interleaved_owner(r), placement)) for r in range(CORES))
    return memories, tuple((child, core, devices[child]) for child, core in sites)


def weight_source(worker, inputs, sites):
    weights = inputs["w"]
    if not isinstance(weights, dict):
        return None
    if set(weights) != set(range(CORES)) or not isinstance(weights[0], Weight):
        raise ValueError("LM weight binding requires all 120 initialized shards")
    owner = weights[0].owner
    owner["generation"].require(worker, 0)
    for rank, ((child, core, device), width) in enumerate(zip(sites, WIDTHS, strict=True)):
        ep = weights[rank]
        if ep is not owner["shards"][rank] or (ep.child, ep.core, ep.device_id, ep.nbytes) != (
            child,
            core,
            device,
            2 * HIDDEN * width,
        ):
            raise ValueError("LM weight binding differs from the initialized rank or physical owner")
    return owner


def _frames(batch, memories, sites, sizes):
    return allocate_frames(batch, tuple(core for _, core, _ in sites), sizes)


def _region(name, endpoint):
    return storage.region(name, endpoint.address, endpoint.nbytes)


def _weights(batch, memories, sites, data, owner):
    if owner is None:
        lengths = tuple(width * HIDDEN * 2 for width in WIDTHS)
        bases, cleanup = _frames(batch, memories, sites, lengths)
        owner = dict(batch=batch, cleanup=cleanup)
        shards = tuple(Weight(bases[i], lengths[i], *sites[i], owner) for i in range(CORES))
        for ep, payload in zip(shards, data, strict=True):
            view = batch.view(ep.tensor(), child=ep.child, core=ep.core, address=ep.address)
            batch.input(view, data=payload)
        owner["shards"] = shards
        owner["generation"] = storage.Image(batch.worker, (_region("W", ep) for ep in shards))
        cleanup.callback(owner["generation"].close)
    else:
        owner["batch"] = batch
        for ep in owner["shards"]:
            batch.input(ep.tensor(), child=ep.child, core=ep.core)
    owner["generation"].retain(batch.worker, batch)
    return owner


def prepare(batch, memories, sites, x, data, source):
    """Register writes and runtime outputs in the caller's single SRAM transaction."""
    weights = _weights(batch, memories, sites, data, source)
    # Keep the original four logical rank segments. Only the local panel source
    # appears in each 40-byte table, including on a remapped owner.
    sizes = tuple(X_BYTES + 16 * width + 40 for width in WIDTHS)
    frames, _ = _frames(batch, memories, sites, sizes)
    fields, stable = {}, []
    for i, (address, site) in enumerate(zip(frames, sites, strict=True)):
        child, core, _ = site
        src = fields[i, "source"] = Endpoint(address, X_BYTES, *site)
        out = fields[i, "partial"] = Endpoint(address + X_BYTES, 16 * WIDTHS[i], *site)
        table = fields[i, "directory"] = Endpoint(address + X_BYTES + out.nbytes, 40, *site)
        fields[i, "w"] = weights["shards"][i]
        source_view = batch.view(src.tensor(), child=child, core=core, address=address)
        table_view = batch.view(table.tensor(), child=child, core=core, address=table.address)
        batch.input(source_view, data=x)
        batch.output(batch.view(out.tensor(), child=child, core=core, address=out.address))
        prepare_sram_peers(batch, name="vocabulary X", sources=(source_view,), targets=(table_view,))
        stable.extend((_region("source", src), _region("directory", table)))
    image = storage.Image(batch.worker, stable)
    batch.callback(image.close)
    image.retain(batch.worker, batch)
    calls = []
    for segment in range(4):
        args = TaskArgs()
        ranks = range(segment, CORES, 4)
        for rank in ranks:
            for name in ("source", "partial", "w", "directory"):
                tag = TensorArgType.INOUT if name == "partial" else TensorArgType.INPUT
                args.add_tensor(fields[rank, name].tensor(), tag)
        args.add_scalar(30)
        args.add_scalar(segment)
        cores = tuple(sites[rank][1] for rank in ranks)
        default = tuple(physical_core_id(region_owner(segment, i)) for i in range(30))
        words = () if cores == default else physical_core_words(cores)
        for word in words:
            args.add_scalar(word)
        calls.append(args)
    return fields, tuple(calls), (weights["generation"], image)
