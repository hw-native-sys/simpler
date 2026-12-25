# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Bounded native Tensor edges between resident producers and consumers.

The binding carries metadata.
PTO movement remains in tensor_transfer.cpp and peer.copy_bytes. Consumers
read visible SRAM directly. Only remote domains need an explicit read grant
on a source-owned GM page. Reuse waits for every consumer completion.
"""

from bisect import bisect_left
from dataclasses import dataclass, field
from itertools import accumulate
from pathlib import Path

from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable, DataType, TaskArgs, TensorArgType, get_element_size
from simpler.worker import RunReclamationUnconfirmed

from simpler_setup.kernel_compiler import KernelCompiler

from . import fixed_global_regions as storage
from .host_binding import core_words, physical_core_words, registering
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
            type(self.child) is not int
            or self.child < 0
            or type(self.core) is not int
            or self.core < 0
            or self.nbytes <= 0
            or self.nbytes > self.address.nbytes
        ):
            raise ValueError("resident endpoint must fit its selected Device/Core byte view")

    def protected_input(self, batch, *, shapes=None, dtype=DataType.UINT8):
        """Pin a published producer view for the active reader, preserving its allocation identity."""
        tensor = self.tensor(shapes=shapes, dtype=dtype)
        view = batch.view(tensor, address=self.address, child=self.child, core=self.core)
        if view.device != self.device_id:
            raise ValueError("published input belongs to another physical Device")
        batch.input(view)
        return view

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
        with registering(worker) as keep:
            return {
                count: keep(
                    worker.register(
                        ChipCallable.build(
                            signature=[direction for _ in range(count) for direction in (D.IN, D.INOUT)]
                            + [D.SCALAR] * (2 + core_words(MAX_BATCH)),
                            func_name="aicpu_orchestration_entry",
                            config_name="aicpu_orchestration_config",
                            binary=self.orchestration,
                            children=[(120, self.core)],
                        )
                    )
                )
                for count in sorted(set(counts))
            }


def build(platform="wsesim", *, build_dir=None, pto_isa_root=None):
    if build_dir is not None:
        Path(build_dir).mkdir(parents=True, exist_ok=True)
    compiler = KernelCompiler(platform)
    source = str(Path(__file__).with_suffix(".cpp"))
    core = CoreCallable.build(
        signature=[D.IN, D.INOUT, D.SCALAR],
        binary=compiler.compile_incore(
            source,
            core_type="",
            build_dir=build_dir,
            pto_isa_root=pto_isa_root,
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        ),
    )
    orchestration = compiler.compile_orchestration(
        "host_build_graph", str(Path(__file__).with_name("tensor_transfer_orchestration.cpp")), build_dir=build_dir
    )
    return Program(core, orchestration)


@dataclass
class Plan:
    publications: tuple
    consumptions: tuple
    next_global_offset: int
    worker: object
    permit: object
    targets: tuple
    generation: object
    domain: object = None
    published_spans: tuple = ()
    original: tuple = field(init=False, repr=False)
    revision: int = field(init=False, default=0)
    started: bool = field(init=False, default=False)

    def _arguments(self):
        return (
            tuple(
                tuple(tuple((child, tuple(batch)) for child, batch in sorted(group.items())) for group in stage)
                for stage in (self.publications, self.consumptions)
            ),
            self.worker,
            self.targets,
            self.permit,
            self.generation,
            self.domain,
            self.published_spans,
        )

    def __post_init__(self):
        self.original = self._arguments()
        if self.generation is not None:
            self.revision = self.generation.revision

    def validate(self):
        if self.original != self._arguments():
            raise ValueError("transfer changed its ordered publication or consumption spans")
        update = (self.generation, self.revision) if self.generation is not None else None
        storage.preflight(self.worker, self.published_spans, disjoint=True)
        storage.preflight(self.worker, self.targets, permit=self.permit, update=update)
        if self.permit is not None:
            self.permit.expect(self.targets)

    def completion(self):
        image, revision = self.generation, self.revision
        retired = False

        def completed(error):
            nonlocal retired
            if retired:
                raise ValueError("transfer completion already retired")
            retired = True
            if isinstance(error, RunReclamationUnconfirmed):
                storage.quarantine(self.worker)
            elif self.started and self.revision == revision and self.generation is image:
                self.started = False
                image.complete(self.worker, revision=revision, error=error)
                self.revision = image.revision

        return completed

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
                cores = physical_core_words(chosen, capacity=MAX_BATCH, distinct=False)
                for value in (len(batch), phase, *cores):
                    invocation.add_scalar(value)
                for dependency in dependencies:
                    invocation.add_dep(dependency)
                args.append(invocation)
                workers.append(child)
                count_handles.append(handles[len(batch)])
            # Native grouped submission accepts one handle per member.
            if any(value != count_handles[0] for value in count_handles):
                raise ValueError("transfer group batch widths must match on the selected Device")
            completions.append(orch.submit_next_level_group(count_handles[0], args, config, workers=workers))
        return tuple(completions)

    def launch(self, orch, handles, config, *, dependencies=()):
        self.validate()
        if not self.counts.issubset(handles or ()):
            raise ValueError("missing handle for a transfer group")
        storage.begin_writes(self.worker, self.published_spans)
        update = (self.generation, self.revision) if self.generation is not None else None
        writes = storage.begin_writes(self.worker, self.targets, permit=self.permit, update=update)
        self.started = update is not None
        self.bind(orch)
        published = self._launch_groups(orch, handles, self.publications, config, 0, dependencies)
        result = self._launch_groups(orch, handles, self.consumptions, config, 1, tuple(dependencies) + published)
        storage.written(self.permit, writes)
        return result


def _groups(operations):
    # Group each equal-width batch by Device; every ready member submits together.
    if any(type(child) is not int or child < 0 for child in operations):
        raise ValueError("tensor transfers require non-negative child indices")
    local = {child: operations[child] for child in sorted(operations)}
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
            if not 0 <= endpoint.child < len(devices) or endpoint.device_id != devices[endpoint.child]:
                raise ValueError("endpoint physical Device differs from the selected Device")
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
    worker,
    edges,
    memories,
    *,
    global_offset,
    device_ids=(0,),
    grant_allocator=None,
    permit=None,
    generation=None,
):
    """Bind source spans and reserve disjoint home-GM pages for invisible readers."""
    devices = tuple(device_ids)
    if global_offset < 0 or global_offset % 64 or not memories or len(memories) != len(devices):
        raise ValueError("resident transfer requires matching home-GM views and aligned storage")
    if len(set(devices)) != len(devices):
        raise ValueError("resident transfers require distinct physical Devices")
    edges = tuple(edges)
    publications, consumptions = {}, {}
    snapshots = {}
    cursor = global_offset
    _validate_edges(edges, memories, devices)
    targets = tuple(storage.region("transfer", e.target.address, e.target.nbytes) for e in edges)
    storage.preflight(worker, targets, permit=permit)
    if permit is not None:
        permit.expect(targets)
    reject_source_destination_overlaps(
        ((edge.source, 0, edge.source.nbytes) for edge in edges),
        ((edge.target, 0, edge.target.nbytes) for edge in edges),
    )
    publication = None
    published_spans = []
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
            # Only the source's home mappings are write targets. Foreign
            # read-only grants live in independent reader address spaces.
            owner_slots = publication.addresses[source_indices[key]]
            homes = tuple(
                dict.fromkeys(
                    address.base
                    for child, address in enumerate(owner_slots)
                    if address is not None and visible[child][source_indices[key]]
                )
            )
            published_spans.append(storage.Region("transfer publication", homes, source.nbytes))
            publications.setdefault(source.child, []).append((source.tensor(), slots[source.child], source.core))
        slots = snapshots[key]
        consumptions.setdefault(target.child, []).append((slots[target.child], target.tensor(), target.core))
    plan = Plan(
        _groups(publications),
        _groups(consumptions),
        cursor,
        worker,
        permit,
        targets,
        generation,
        None if publication is None else publication.domain,
        tuple(published_spans),
    )
    plan.validate()
    return plan
