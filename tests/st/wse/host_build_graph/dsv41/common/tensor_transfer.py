# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Bounded native Tensor edges between resident producers and consumers.

This backend helper has no source kernel-lib counterpart. It binds metadata;
PTO movement remains in tensor_transfer.cpp and peer.copy_bytes. Consumers
read visible SRAM directly. Only remote domains need an explicit read grant
on a source-owned GM page. Reuse waits for every consumer completion.
"""

from bisect import bisect_left
from dataclasses import dataclass
from itertools import accumulate
from pathlib import Path

from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable, DataType, TaskArgs, TensorArgType, get_element_size

from simpler_setup.kernel_compiler import KernelCompiler

from .host_binding import CORE_CAPACITY, core_words, pack_cores
from .peer_binding import _shared_home, prepare_publications, sram_visible

MAX_BATCH = 80


@dataclass(frozen=True)
class Endpoint:
    address: object
    nbytes: int
    child: int
    core: int
    device_id: int

    def __post_init__(self):
        if (
            not 0 <= self.child < 4
            or type(self.core) is not int
            or not 0 <= self.core < CORE_CAPACITY
            or self.nbytes <= 0
            or self.nbytes > self.address.nbytes
        ):
            raise ValueError("resident endpoint must fit its selected Device/Core byte view")

    def slice(self, offset, length):
        if offset < 0 or length <= 0 or offset > self.nbytes or length > self.nbytes - offset:
            raise ValueError("resident byte span exceeds endpoint")
        return Endpoint(self.address + offset, length, self.child, self.core, self.device_id)

    def tensor(self, *, shapes=None, dtype=DataType.UINT8):
        shape = (self.nbytes,) if shapes is None else tuple(shapes)
        elements = 1
        for dimension in shape:
            if dimension < 0:
                raise ValueError("resident tensor requires concrete nonnegative dimensions")
            elements *= dimension
        if elements * int(get_element_size(dtype)) > self.nbytes:
            raise ValueError("resident tensor exceeds its declared source endpoint")
        return self.address.tensor(shapes=shape, dtype=dtype)


@dataclass(frozen=True)
class Edge:
    source: Endpoint
    target: Endpoint

    def __post_init__(self):
        if self.source.nbytes != self.target.nbytes:
            raise ValueError("resident edge source and target byte counts differ")


@dataclass
class Program:
    core: object
    orchestration: bytes

    def register(self, worker, counts):
        return {
            count: worker.register(
                ChipCallable.build(
                    signature=[direction for _ in range(count) for direction in (D.IN, D.INOUT)]
                    + [D.SCALAR] * (2 + core_words(MAX_BATCH)),
                    func_name="aicpu_orchestration_entry",
                    config_name="aicpu_orchestration_config",
                    binary=self.orchestration,
                    children=[(120, self.core)],
                )
            )
            for count in sorted(set(counts))
        }


def build_core(platform="wsesim", *, build_dir=None, pto_isa_root=None):
    if build_dir is not None:
        Path(build_dir).mkdir(parents=True, exist_ok=True)
    compiler = KernelCompiler(platform)
    source = str(Path(__file__).with_suffix(".cpp"))
    return CoreCallable.build(
        signature=[D.IN, D.INOUT, D.SCALAR],
        binary=compiler.compile_incore(
            source,
            core_type="",
            build_dir=build_dir,
            pto_isa_root=pto_isa_root,
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        ),
    )


def build(platform="wsesim", *, build_dir=None, pto_isa_root=None):
    if build_dir is not None:
        Path(build_dir).mkdir(parents=True, exist_ok=True)
    compiler = KernelCompiler(platform)
    core = build_core(platform, build_dir=build_dir, pto_isa_root=pto_isa_root)
    orchestration = compiler.compile_orchestration(
        "host_build_graph", str(Path(__file__).with_name("tensor_transfer_orchestration.cpp")), build_dir=build_dir
    )
    return Program(core, orchestration)


@dataclass
class Plan:
    publications: tuple
    consumptions: tuple
    next_global_offset: int
    domain: object = None
    reads_peers: bool = False

    def bind(self, orch):
        if self.domain is not None:
            orch.get_domain(self.domain.ref)
        return self

    @property
    def counts(self):
        return {
            len(batch)
            for phase in (self.publications, self.consumptions)
            for group in phase
            for batch in group.values()
        }

    def _launch_groups(self, orch, handles, groups, config, phase, dependencies):
        completions = []
        for group in groups:
            args, workers, count_handles = [], [], []
            for child, batch in sorted(group.items()):
                invocation = TaskArgs()
                chosen = []
                for source, target, core in batch:
                    invocation.add_tensor(source, TensorArgType.INPUT)
                    invocation.add_tensor(target, TensorArgType.INOUT)
                    chosen.append(core)
                cores = pack_cores(chosen, capacity=MAX_BATCH, distinct=False)
                for value in (len(batch), phase, *cores):
                    invocation.add_scalar(value)
                for dependency in dependencies:
                    invocation.add_dep(dependency)
                args.append(invocation)
                workers.append(child)
                count_handles.append(handles[len(batch)])
            # Native grouped submission accepts one handle per member.
            if any(value != count_handles[0] for value in count_handles):
                raise ValueError("transfer group batch widths must match across selected Devices")
            completions.append(orch.submit_next_level_group(count_handles[0], args, config, workers=workers))
        return tuple(completions)

    def launch(self, orch, handles, config, *, dependencies=()):
        self.bind(orch)
        published = self._launch_groups(orch, handles, self.publications, config, 0, dependencies)
        return self._launch_groups(orch, handles, self.consumptions, config, 1, tuple(dependencies) + published)


def _groups(operations):
    # Group each equal-width batch by Device; every ready member submits together.
    local = {child: operations.get(child, []) for child in range(4)}
    groups = []
    for first in range(0, max(map(len, local.values()), default=0), MAX_BATCH):
        by_width = {}
        for child, records in local.items():
            batch = tuple(records[first : first + MAX_BATCH])
            if batch:
                by_width.setdefault(len(batch), {})[child] = batch
        groups.extend(by_width.values())
    return tuple(groups)


def _validate_edges(edges, memories, devices):
    windows = {}
    for edge in edges:
        for endpoint in (edge.source, edge.target):
            if endpoint.device_id != devices[endpoint.child]:
                raise ValueError("endpoint physical Device differs from its L3 child binding")
            location = (endpoint.child, endpoint.core)
            if location not in windows:
                windows[location] = memories[endpoint.child].get_base_addr(coreid=endpoint.core)
            window = windows[location]
            if endpoint.address.identity.owner_instance_id != window.identity.owner_instance_id:
                raise ValueError("resident endpoint belongs to a different Worker session")
            endpoint.tensor()
            relative = endpoint.address.base - window.base
            if relative < 0 or relative > window.nbytes or endpoint.nbytes > window.nbytes - relative:
                raise ValueError("resident endpoint address is outside its declared Core application SRAM")


def reject_source_destination_overlaps(reads, writes):
    """Check half-open byte spans on each physical Core in one Worker session.

    A raw window and an allocation can name the same bytes with different
    allocation identities. Compare addresses within the physical SRAM window.
    """
    destinations = {}
    for target, offset, size in writes:
        start = target.address.base + offset
        destinations.setdefault((target.device_id, target.core), []).append((start, start + size))
    indexed = {}
    for location, spans in destinations.items():
        spans.sort()
        indexed[location] = ([start for start, _ in spans], list(accumulate((end for _, end in spans), max)))
    for source, offset, size in reads:
        location = (source.device_id, source.core)
        if location not in indexed:
            continue
        start = source.address.base + offset
        starts, ends = indexed[location]
        stop = bisect_left(starts, start + size)
        if stop and ends[stop - 1] > start:
            raise ValueError("transfer Plan source and destination ranges overlap; preserve sources before writing")


def prepare(
    _worker,
    edges,
    memories,
    *,
    global_offset,
    device_ids=(0, 1, 2, 3),
    grant_allocator=None,
):
    """Bind source spans and reserve disjoint home-GM pages for invisible readers."""
    if global_offset < 0 or global_offset % 64 or len(memories) != 4:
        raise ValueError("resident transfer requires four home-GM views and aligned storage")
    devices = tuple(device_ids)
    if len(devices) != 4 or len(set(devices)) != 4:
        raise ValueError("resident transfers require four distinct physical Devices")
    edges = tuple(edges)
    publications, consumptions = {}, {}
    snapshots = {}
    cursor = global_offset
    _validate_edges(edges, memories, devices)
    reject_source_destination_overlaps(
        ((edge.source, 0, edge.source.nbytes) for edge in edges),
        ((edge.target, 0, edge.target.nbytes) for edge in edges),
    )
    publication = None
    source_indices = {}
    if not _shared_home(memories) and edges:
        sources, readers = [], []
        for edge in edges:
            source = edge.source
            key = (source.child, source.core, source.address.base, source.nbytes)
            if key not in source_indices:
                source_indices[key] = len(sources)
                sources.append(source)
                readers.append(set())
            readers[source_indices[key]].add(edge.target.device_id)
        visible = tuple(tuple(sram_visible(memory, source) for source in sources) for memory in memories)
        publication = prepare_publications(
            sources, memories, readers, devices, visible, global_offset, grant_allocator=grant_allocator
        )
        cursor = publication.next_global_offset

    for edge in edges:
        source, target = edge.source, edge.target
        if sram_visible(memories[target.child], source):
            consumptions.setdefault(target.child, []).append((source.tensor(), target.tensor(), target.core))
            continue
        if publication is None:
            raise ValueError("unreachable source SRAM requires an explicit source-GM grant")
        key = (source.child, source.core, source.address.base, source.nbytes)
        if key not in snapshots:
            slots = tuple(
                None if address is None else address.tensor(shapes=(source.nbytes,), dtype=DataType.UINT8)
                for address in publication.addresses[source_indices[key]]
            )
            snapshots[key] = slots
            publications.setdefault(source.child, []).append((source.tensor(), slots[source.child], source.core))
        slots = snapshots[key]
        consumptions.setdefault(target.child, []).append((slots[target.child], target.tensor(), target.core))
    return Plan(
        _groups(publications),
        _groups(consumptions),
        cursor,
        None if publication is None else publication.domain,
        reads_peers=any(edge.source.child != edge.target.child for edge in edges),
    )
