# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Bounded native Tensor edges between resident producers and consumers.

The binding carries metadata. tensor_transfer.cpp and peer.copy_bytes move
the data. Within a domain the source Core reads its own SRAM and writes the
target's landing buffer. Across domains the source publishes to a GM page
and the target imports it with an explicit read grant. Reuse waits for all
transfers to complete.
"""

import os
from bisect import bisect_left
from contextlib import ExitStack
from dataclasses import dataclass, field
from itertools import accumulate
from pathlib import Path

from simpler.buffer import FixedMemoryAddress
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable, DataType, TaskArgs, TensorArgType, get_element_size

from simpler_setup.kernel_compiler import KernelCompiler

MAX_BATCH = 80
CORE_WORDS = (MAX_BATCH + 7) // 8

# ── Program Build ─────────────────────


@dataclass
class Program:
    core: object
    orchestration: bytes
    platform: str = "wsesim"

    def register(self, worker, counts):
        handles = {}
        with ExitStack() as rollback:
            for count in sorted(set(counts)):
                if not 1 <= count <= MAX_BATCH:
                    raise ValueError("invalid transfer width")
                entry = ChipCallable.build(
                    platform=self.platform,
                    signature=[D.IN, D.INOUT] * count + [D.SCALAR] * (2 + CORE_WORDS),
                    func_name="aicpu_orchestration_entry",
                    config_name="aicpu_orchestration_config",
                    binary=self.orchestration,
                    children=[(120, self.core)],
                )
                handles[count] = worker.register(entry)
                rollback.callback(worker.unregister, handles[count])
            rollback.pop_all()
        return handles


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
    return Program(core, orchestration, platform)


# ── Resource Planning ─────────────────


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
            or not 0 <= self.child < 4
            or type(self.core) is not int
            or not 0 <= self.core < 144
            or type(self.nbytes) is not int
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


def sram_visible(memory, source):
    """Ask the native selected Device view whether this exact source SRAM is reachable."""
    try:
        window = memory.get_base_addr(deviceid=source.device_id, coreid=source.core)
    except ValueError:
        return False
    relative = source.address.base - window.base
    if relative < 0 or relative > window.nbytes or source.nbytes > window.nbytes - relative:
        raise ValueError("native source SRAM window differs from the bound endpoint")
    return True


@dataclass(frozen=True)
class Publications:
    addresses: tuple
    next_global_offset: int
    domain: object = None


# ── Request Preparation ───────────────


def prepare(
    worker,
    edges,
    memories,
    *,
    global_offset,
    device_ids=(0,),
    grant_allocator=None,
):
    """Bind source spans and reserve disjoint home-GM pages for invisible readers."""
    devices = tuple(device_ids)
    if global_offset < 0 or global_offset % 64 or len(devices) not in (1, 4) or len(memories) != len(devices):
        raise ValueError("resident transfer requires one or four matching home-GM views and aligned storage")
    if len(set(devices)) != len(devices):
        raise ValueError("resident transfers require distinct physical Devices")
    edges = tuple(edges)
    publications, consumptions = {}, {}
    snapshots = {}
    cursor = global_offset
    _validate_endpoints((ep for edge in edges for ep in (edge.source, edge.target)), memories, devices)
    _check_destinations(tuple(edge.target for edge in edges))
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
        publication = prepare_publications(
            sources, memories, readers, devices, global_offset, grant_allocator=grant_allocator
        )
        cursor = publication.next_global_offset

    for edge in edges:
        source, target = edge.source, edge.target
        if sram_visible(memories[target.child], source):
            # Only the source Core can read its SRAM. The target exposes a write window.
            consumptions.setdefault(source.child, []).append((source.tensor(), target.tensor(), source.core))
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
        worker,
        None if publication is None else publication.domain,
    )


def prepare_publications(
    sources,
    memories,
    readers,
    devices,
    global_offset,
    *,
    grant_allocator=None,
):
    """Reserve exclusive source GM pages and grant only invisible consumers access.

    This binds addresses and lifetimes only. The caller still schedules its
    original publication and consumption loops and holds every last reader.
    """
    if len(devices) not in (1, 4) or len(memories) != len(devices) or len(set(devices)) != len(devices):
        raise ValueError("publication requires one or four distinct Devices")
    if global_offset < 0 or global_offset % 64:
        raise ValueError("invalid publication offset")
    _validate_endpoints(sources, memories, devices)
    visible = tuple(tuple(sram_visible(memory, source) for source in sources) for memory in memories)
    page = os.sysconf("SC_PAGE_SIZE")
    homes = tuple(memory.get_base_addr(memory="global") for memory in memories)
    cursor = global_offset
    unique = {}
    keys = []
    for index, (source, consumers) in enumerate(zip(sources, readers, strict=True)):
        if not set(consumers).issubset(devices):
            raise ValueError("publication reader outside selected Devices")
        foreign = {child for child, device in enumerate(devices) if device in consumers and not visible[child][index]}
        key = (source.child, source.core, source.address.base, source.nbytes)
        keys.append(key)
        if foreign:
            if not callable(grant_allocator):
                raise ValueError("cross-domain sources require an explicit native GM grant allocator")
            if key not in unique:
                cursor = (cursor + page - 1) // page * page
                padding = source.address.base & 31
                extent = (padding + source.nbytes + page - 1) // page * page
                source_page = homes[source.child] + cursor
                unique[key] = dict(
                    name=f"source{index}",
                    offset=cursor,
                    padding=padding,
                    extent=extent,
                    source=source_page.tensor(shapes=(extent,), dtype=DataType.UINT8),
                    readers=set(),
                )
                cursor += extent
            unique[key]["readers"].update(foreign)
    if any(cursor > home.nbytes for home in homes):
        raise ValueError("publication pages exceed actual home GM")
    domain = None
    if unique:
        domain = grant_allocator(
            members=list(range(len(devices))),
            bindings={
                entry["name"]: dict(source=entry["source"], reader_ranks=sorted(entry["readers"]))
                for entry in unique.values()
            },
        )
    addresses = []
    for index, key in enumerate(keys):
        entry = unique.get(key)
        if entry is None:
            addresses.append(None)
            continue
        slots = []
        for child, home in enumerate(homes):
            if visible[child][index]:
                slots.append(home + entry["offset"] + entry["padding"])
            elif child in entry["readers"]:
                slots.append(FixedMemoryAddress(domain.member(child).buffers[entry["name"]], entry["padding"]))
            else:
                slots.append(None)
        addresses.append(tuple(slots))
    return Publications(tuple(addresses), cursor, domain)


# ── Execution ─────────────────────────


@dataclass(frozen=True)
class Plan:
    publications: tuple
    consumptions: tuple
    next_global_offset: int
    worker: object
    domain: object
    original: tuple = field(init=False, repr=False)

    def _arguments(self):
        return tuple(
            tuple(tuple((child, tuple(batch)) for child, batch in sorted(group.items())) for group in stage)
            for stage in (self.publications, self.consumptions)
        )

    def __post_init__(self):
        object.__setattr__(self, "original", self._arguments())

    def launch(self, orch, handles, config, *, dependencies=()):
        # Consumers wait for every publication. The caller holds the domain through the final read.
        if self.original != self._arguments():
            raise ValueError("transfer changed its ordered publication or consumption spans")
        if not self.counts.issubset(handles or ()):
            raise ValueError("missing handle for a transfer group")
        if self.domain is not None:
            orch.get_domain(self.domain.ref)
        published = self._launch_groups(orch, handles, self.publications, config, 0, dependencies)
        return self._launch_groups(orch, handles, self.consumptions, config, 1, tuple(dependencies) + published)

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
                packed = bytes(chosen).ljust(MAX_BATCH, b"\0")
                cores = (int.from_bytes(packed[i : i + 8], "little") for i in range(0, MAX_BATCH, 8))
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


# ── Private Implementation ────────────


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


def _validate_endpoints(endpoints, memories, devices):
    windows = {}
    for endpoint in endpoints:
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


def _check_destinations(targets):
    spans = sorted((e.device_id, e.core, e.address.base, e.address.base + e.nbytes) for e in targets)
    for left, right in zip(spans, spans[1:]):
        if left[:2] == right[:2] and left[3] > right[2]:
            raise ValueError("transfer destinations overlap")


def _shared_home(memories):
    return len({memory.get_base_addr(memory="global").identity for memory in memories}) == 1
