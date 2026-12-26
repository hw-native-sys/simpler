# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Tie each ordered HC norm output to its actual standalone Run and storage lifetime."""

from dataclasses import dataclass

from simpler.worker import RunHandle

from .....common import fixed_global_regions as storage
from .....common.host_binding import tensor_endpoint
from .layout import ARENA_BYTES, FIELDS


@dataclass(frozen=True, eq=False)
class NormPublication:
    producer: object
    completion: RunHandle
    generation: storage.Image
    endpoints: tuple

    def require(self, worker):
        self.generation.require(worker, 0)
        if self.producer["worker"] is not worker or self.producer.get("norm_publication") is not self:
            raise ValueError("HC norm producer or generation was replaced")

    def inputs(self, worker, source):
        self.require(worker)
        if (
            source.get("worker") is not worker
            or source.get("completion") is not self.completion
            or tuple(source.get("shape", ())) != (8, 5120)
            or source.get("dtype") != "bf16"
        ):
            raise ValueError("resident HC norm requires the original Worker, completion and BF16 [8,5120]")
        shards = source.get("shards", ())
        if len(shards) != 80:
            raise ValueError("requires eighty HC norm shards")
        for rank, (shard, ep) in enumerate(zip(shards, self.endpoints, strict=True)):
            if (
                shard.get("endpoint") is not ep
                or shard.get("column") != 64 * rank
                or type(shard.get("row_stride_bytes")) is not int
                or shard["row_stride_bytes"] != 128
                or self.generation.regions[rank] != storage.region("HC norm", ep.address, 1024)
            ):
                raise ValueError("resident HC norm shard differs from its producer")
        return tuple((ep, 128) for ep in self.endpoints)


def _retire(binding):
    binding.pop("norm_publication").generation.close()


def launch(worker, binding, root, *, args=None, config=None):
    if worker is not binding["worker"]:
        raise ValueError("HC norm producer belongs to a different Worker")
    offset, size = FIELDS["norm"]
    endpoints = []
    memories = tuple(worker.device_memory(worker_id=i) for i in range(1))
    for rank, base in enumerate(binding.arenas):
        child = rank % 4
        core = binding["cores"][child][rank // 4]
        window = binding["windows"][child][core]
        if window.buffer.identity != base.identity or storage.native_span(window) != (base.base, ARENA_BYTES):
            raise ValueError("HC norm requires the submitted rank allocation")
        target = binding["outputs"]["norm"]["windows"][child][core]
        actual = 0
        ep = tensor_endpoint(target, memories[actual], child=actual, core=core, device_id=binding["device_ids"][actual])
        if ep.address.base != base.base + offset or ep.nbytes != size:
            raise ValueError("HC norm output differs from its actual frame")
        endpoints.append(ep)
    regions = tuple(storage.region("HC norm", e.address, size) for e in endpoints)

    generation = None

    def publish():
        nonlocal generation
        storage.begin_writes(worker, regions)
        generation = storage.Image(worker, regions)

    def graph(orch, args, config):
        publish()
        root(orch, args, config)

    batch = binding["batch"]
    run = batch.launch(root, args, config, before_submit=publish)
    if "norm_publication" not in binding:
        # The frame stack can be transferred to a following batch before this one closes.
        binding["cleanup"].callback(_retire, binding)
    binding["norm_publication"] = NormPublication(binding, run, generation, tuple(endpoints))
    return run


def resident_norm(binding, completion):
    """Export the actual pending Run. Consumption must still wait it successfully."""
    publication = binding.get("norm_publication")
    if publication is None or publication.completion is not completion:
        raise ValueError("requires the current HC norm completion")
    worker = binding["worker"]
    publication.require(worker)
    return dict(
        worker=worker,
        shape=[8, 5120],
        dtype="bf16",
        completion=completion,
        publication=publication,
        shards=[dict(column=64 * r, endpoint=e, row_stride_bytes=128) for r, e in enumerate(publication.endpoints)],
    )
