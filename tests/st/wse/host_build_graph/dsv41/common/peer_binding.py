# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Native SRAM and mixed SRAM/GM collective metadata; caller owns arenas and lifetimes.

This backend binding has no source kernel-lib counterpart. Sources are ordered
physical endpoints. Producer completion precedes collective consumption and all
consumer completions precede reuse, as explicit caller task dependencies.
"""

import os
import struct
from collections import defaultdict
from collections.abc import Iterable, Mapping, Set
from contextlib import ExitStack
from dataclasses import dataclass

from simpler.buffer import FixedMemoryAddress
from simpler.task_interface import DataType, TaskArgs, Tensor, TensorArgType
from simpler.wse import SramBinding, SramOperand

from . import fixed_global_regions as storage

_ENDPOINT = struct.Struct("<QQQIIII")
ENDPOINT_BYTES = _ENDPOINT.size


def retain_operands(orch, inputs):
    """Hold indirect native operands in the Run that dispatches their consumers."""
    orch._retain_device_inputs(tuple(inputs))


def _encode_endpoint(base, nbytes, device, core, *, published=0, visible=True):
    return _ENDPOINT.pack(base, published, nbytes, device, core, int(visible), 0)


@dataclass(frozen=True)
class SramPeerBinding:
    endpoints: tuple[Tensor, ...]


def _location(view):
    return f"Device {view.device} Core {view.core} [{view.offset}, {view.offset + view.span})"


def _retain_operands(binding, name, role, operands):
    if isinstance(operands, (Mapping, Set, str, bytes)):
        raise ValueError(f"{name} requires ordered {role} views")
    views = tuple(operands)
    if not views:
        raise ValueError(f"{name} requires at least one {role}")
    for index, view in enumerate(views):
        if not isinstance(view, SramOperand):
            raise TypeError(f"{name} {role}[{index}] requires an SRAM operand")
        if not view.contiguous:
            raise ValueError(f"{name} {role}[{index}] {_location(view)} must be contiguous")
        try:
            binding.indirect_input(view)
        except ValueError as exc:
            raise ValueError(f"{name} {role}[{index}] {_location(view)}: {exc}") from exc
    return views


def _check_visibility(memory, sources, target_label):
    for index, source in enumerate(sources):
        try:
            window = memory.get_base_addr(memory="local", deviceid=source.device, coreid=source.core)
        except ValueError as exc:
            raise ValueError(f"{target_label} cannot see source[{index}] {_location(source)}") from exc
        if (
            window.identity != source.window.identity
            or window.base != source.window.base
            or source.offset + source.nbytes > window.nbytes
        ):
            raise ValueError(f"{target_label} has a different SRAM window for source[{index}] {_location(source)}")


def prepare_sram_peers(
    binding: SramBinding, *, name: str, sources: Iterable[SramOperand], targets: Iterable[SramOperand]
) -> SramPeerBinding:
    """Register one complete, rank-ordered Endpoint table per consumer in the active SRAM batch.

    The caller declares live inputs and runtime writes and orders production,
    indirect reads and reuse. Registration only inspects the source metadata.
    """
    sources = _retain_operands(binding, name, "source", sources)
    targets = _retain_operands(binding, name, "target", targets)
    payload = b"".join(_encode_endpoint(src.base, src.nbytes, src.device, src.core) for src in sources)
    local_sources = defaultdict(list)
    for index, source in enumerate(sources):
        local_sources[source.window.identity].append((index, source))

    checked = set()
    tables = []
    for index, target in enumerate(targets):
        label = f"{name} target[{index}] {_location(target)}"
        address = target.address
        if address is None or DataType(target.tensor.dtype) != DataType.UINT8:
            raise ValueError(f"{label} requires a writable UINT8 target")
        if target.base % 8 or target.nbytes < len(payload):
            raise ValueError(f"{label} requires 8-byte alignment and at least {len(payload)} bytes")
        end = target.offset + len(payload)
        for rank, source in local_sources[target.window.identity]:
            if target.offset < source.offset + source.nbytes and source.offset < end:
                raise ValueError(f"{label} table prefix overlaps source[{rank}] {_location(source)}")
        # All Cores of one child share its native mapping.
        if target.child not in checked:
            _check_visibility(binding.worker.device_memory(worker_id=target.child), sources, label)
            checked.add(target.child)
        if tuple(target.tensor.shapes) == (len(payload),):
            tables.append(target)
        else:
            prefix = address.tensor((len(payload),), DataType.UINT8)
            tables.append(binding.view(prefix, address=address, child=target.child, core=target.core))

    storage.check_targets(binding.worker, (table.tensor for table in tables))
    for table in tables:
        binding.input(table, data=payload)
    return SramPeerBinding(tuple(table.tensor for table in tables))


class Uploads:
    """Validate a complete table/configuration set before copying its first byte."""

    def __init__(self, worker, memories, devices):
        self.worker = worker
        self.homes = tuple(m.get_base_addr(memory="global") for m in memories)
        self.devices = tuple(devices)
        self.copies = []
        self.targets = []
        self.publications = []
        self._stable = []
        self._overwritten = []
        self._inputs = {}
        self._sources = []
        self._image = None

    @property
    def image(self):
        return self._image

    def protect(self, image):
        """Prevent any part of this preparation from replacing its own planned input."""
        self._inputs[image] = image.revision

    def borrow(self, endpoints):
        """Keep the exact bytes from already completed producers through delayed use."""
        self._sources.extend((ep.address.base, ep.address.base + ep.nbytes) for ep in endpoints)

    def borrow_region(self, region):
        """Retain all physical aliases of one already initialized range."""
        self._sources.extend((start, start + region.size) for start in region.starts)

    def sources(self):
        # A following batch may read the same shard again.
        spans = []
        for start, end in sorted(self._sources):
            if spans and start < spans[-1][1]:
                spans[-1] = (spans[-1][0], max(end, spans[-1][1]))
            else:
                spans.append((start, end))
        return tuple(storage.Region("completed input", (start,), end - start) for start, end in spans)

    def overwrite(self, regions):
        self._overwritten.extend(regions)

    def _target(self, address, size):
        for i, home in enumerate(self.homes):
            if address.identity == home.identity:
                offset = address.base - home.base
                aliases = tuple(
                    m.base + offset
                    for child, m in enumerate(self.homes)
                    if self.devices[child] // 4 == self.devices[i] // 4
                )
                if (
                    offset < 0
                    or size > address.nbytes
                    or any(
                        offset + size > m.nbytes
                        for child, m in enumerate(self.homes)
                        if self.devices[child] // 4 == self.devices[i] // 4
                    )
                ):
                    raise ValueError("exchange metadata exceeds the selected GM window")
                return storage.Region("exchange metadata", tuple(dict.fromkeys(aliases)), size)
        return storage.region("exchange input", address, size)

    def add(self, copy, address, payload, *args, stable=True):
        target = self._target(address, len(payload))
        self.targets.append(target)
        self.copies.append((copy, address, bytes(payload), args))
        if stable:
            self._stable.append(target)

    def publish(self, sources, publications):
        seen = set()
        for source, slots in zip(sources, publications, strict=True):
            if slots is not None:
                target = self._target(slots[source.child], source.nbytes)
                if target not in seen:
                    self.publications.append(target)
                    seen.add(target)

    def check(self, *, replacing=False):
        storage.preflight(self.worker, (*self.publications, *self.targets), disjoint=True, replacing=replacing)

    def initialize(self):
        initialize_all((self,))
        return self.image

    def verify(self):
        if self.image is None:
            raise ValueError("exchange metadata not initialized")
        self.image.require(self.worker, 0)


def initialize_all(stages):
    """Finish each existing stage's layout, then issue its original ordered copies."""
    plans = tuple(stages)
    worker = plans[0].worker
    destinations, prepared = [], []
    with ExitStack() as protected:
        for plan in plans:
            if plan.worker is not worker or plan.image is not None or len(plan.copies) != len(plan.targets):
                raise ValueError("invalid or already initialized fixed upload group")
            for (_, address, data, _), target in zip(plan.copies, plan.targets, strict=True):
                if plan._target(address, len(data)) != target:
                    raise ValueError("fixed upload target changed after planning")
            for image, revision in plan._inputs.items():
                image.require(worker, revision)
                image.retain(worker, protected)
            sources = plan.sources()
            if sources:
                storage.Image(worker, sources).retain(worker, protected)
            destinations.extend((*plan.publications, *plan.targets))
            immutable = storage.stable_parts(plan._stable, plan._overwritten)
            prepared.append((plan, tuple(plan.copies), (*immutable, *sources)))
        storage.preflight(worker, destinations, disjoint=True)
        for plan, copies, _ in prepared:
            plan.copies.clear()
            for copy, address, payload, args in copies:
                copy(worker, address, payload, *args)
        for plan, _, inputs in prepared:
            plan._image = storage.Image(worker, inputs)
            plan._inputs.clear()
            plan._stable.clear()
            plan._overwritten.clear()
            plan._sources.clear()


def _upload(worker, address, payload, temporary_buffers=None):
    storage.preflight(worker, [storage.region("peer table", address, len(payload))])
    host = worker.create_buffer(len(payload))
    try:
        host.host_view()[:] = payload
        storage.check_upload(worker, address, len(payload))
        worker.copy_to(address, host)
    finally:
        if temporary_buffers is None:
            worker.release_buffer(host)
        else:
            temporary_buffers.append(host)


def _source_inputs(sources):
    """Snapshot exact source views before their addresses become opaque table entries."""
    inputs = defaultdict(TaskArgs)
    for source in sources:
        inputs[source.child].add_tensor(source.tensor(), TensorArgType.INPUT)
    return tuple(inputs.items())


@dataclass(frozen=True)
class EndpointBinding:
    endpoints: tuple
    payloads: tuple
    transport: tuple
    publications: tuple
    next_global_offset: int
    source_inputs: tuple
    uploads: Uploads
    domain: object = None

    def bind(self, orch):
        """Retain cached table grants in this run before submitting their consumers."""
        self.uploads.verify()
        retain_operands(orch, self.source_inputs)
        if self.domain is not None:
            orch.get_domain(self.domain.ref)
        return self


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


def _validate_source(source, memories, devices):
    if not 0 <= source.child < len(devices) or source.device_id != devices[source.child]:
        raise ValueError("source physical Device differs from the selected Device")
    window = memories[source.child].get_base_addr(coreid=source.core)
    if source.address.identity.owner_instance_id != window.identity.owner_instance_id:
        raise ValueError("source endpoint belongs to a different Worker session")
    source.address.tensor(shapes=(source.nbytes,), dtype=DataType.UINT8)
    relative = source.address.base - window.base
    if relative < 0 or relative > window.nbytes or source.nbytes > window.nbytes - relative:
        raise ValueError("source endpoint is outside declared Core application SRAM")


def prepare_publications(
    sources,
    memories,
    readers,
    devices,
    visible,
    global_offset,
    *,
    grant_allocator=None,
    tail_bytes=0,
    empty_transport_bytes=0,
):
    """Reserve exclusive source GM pages and grant only invisible consumers access.

    This binds addresses and lifetimes only. The caller still schedules its
    original publication and consumption loops and holds every last reader.
    """
    page = os.sysconf("SC_PAGE_SIZE")
    homes = tuple(memory.get_base_addr(memory="global") for memory in memories)
    cursor = global_offset
    unique = {}
    keys = []
    for index, (source, consumers) in enumerate(zip(sources, readers, strict=True)):
        _validate_source(source, memories, devices)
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
    if not unique:
        tail_bytes += empty_transport_bytes
    if any(cursor > home.nbytes or tail_bytes > home.nbytes - cursor for home in homes):
        raise ValueError("publication pages and metadata exceed actual home GM")
    domain = None
    if unique:
        domain = grant_allocator(
            members=list(range(len(memories))),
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


def _shared_home(memories):
    return len({memory.get_base_addr(memory="global").identity for memory in memories}) == 1


def prepare_peers(
    worker,
    sources,
    memories,
    *,
    consumer_devices,
    global_offset,
    device_ids=(0,),
    consumer_devices_by_source=None,
    grant_allocator=None,
    temporary_buffers=None,
    _pending=None,
):
    """Bind actual source SRAM and only necessary foreign publication slots.

    ``sources`` are rank-ordered tensor_transfer.Endpoint objects. ``memories``
    are selected child home-GM views. The caller reserves
    [global_offset, next_global_offset) until acknowledgement.
    """
    sources, memories = tuple(sources), tuple(memories)
    consumers = frozenset(int(device) for device in consumer_devices)
    devices = tuple(int(device) for device in device_ids)
    if (
        not sources
        or not memories
        or len(memories) != len(devices)
        or not consumers
        or global_offset < 0
        or global_offset % 64
    ):
        raise ValueError("mixed collective requires sources, matching home-GM views and aligned storage")
    if grant_allocator is not None and temporary_buffers is None:
        raise ValueError("callback metadata uploads need caller-owned temporary Buffers until run completion")
    if len(set(devices)) != len(devices) or not consumers.issubset(devices):
        raise ValueError("collective consumer Devices must belong to the selected Device map")
    visible = tuple(tuple(sram_visible(memory, source) for source in sources) for memory in memories)
    per_source = (
        ([consumers] * len(sources))
        if consumer_devices_by_source is None
        else [frozenset(values) for values in consumer_devices_by_source]
    )
    if len(per_source) != len(sources) or any(not values.issubset(consumers) for values in per_source):
        raise ValueError("per-source consumers must belong to the declared consumer Devices")
    publication = prepare_publications(
        sources,
        memories,
        per_source,
        devices,
        visible,
        global_offset,
        grant_allocator=grant_allocator,
        tail_bytes=len(memories) * ((len(sources) * ENDPOINT_BYTES + 63) // 64 * 64),
        empty_transport_bytes=64,
    )
    publications = publication.addresses
    cursor = publication.next_global_offset
    publication_bytes = cursor - global_offset
    # Keep the native transport argument bounded even when it carries no payload.
    # The one-byte ABI placeholder is separate from endpoint metadata and is never copied.
    if not publication_bytes:
        cursor += 64
    transport = tuple(
        (memory.get_base_addr(memory="global") + global_offset).tensor(
            shapes=(publication_bytes or 1,), dtype=DataType.UINT8
        )
        for memory in memories
    )
    uploads = _pending if _pending is not None else Uploads(worker, memories, devices)
    uploads.publish(sources, publications)
    payloads = []
    views = []
    for child, memory in enumerate(memories):
        payload = b"".join(
            _encode_endpoint(
                source.address.base,
                source.nbytes,
                source.device_id,
                source.core,
                published=0 if publication is None or publication[child] is None else publication[child].base,
                visible=visible[child][source_index],
            )
            for source_index, (source, publication) in enumerate(zip(sources, publications, strict=True))
        )
        metadata_offset = cursor
        cursor += (len(payload) + 63) // 64 * 64
        address = memory.get_base_addr(memory="global") + metadata_offset
        uploads.add(_upload, address, payload, temporary_buffers)
        views.append(address.tensor(shapes=(len(payload),), dtype=DataType.UINT8))
        payloads.append(payload)
    binding = EndpointBinding(
        tuple(views),
        tuple(payloads),
        transport,
        tuple(publications),
        cursor,
        _source_inputs(sources),
        uploads,
        publication.domain,
    )
    if _pending is None:
        uploads.initialize()
    return binding


# Discontiguous per-member source-region binding.
REGION_BYTES = 48


@dataclass(frozen=True)
class Region:
    member: int
    offset: int
    endpoint: object


@dataclass(frozen=True)
class RegionBinding:
    regions: tuple
    tables: tuple
    publications: tuple
    next_global_offset: int
    source_inputs: tuple
    uploads: Uploads
    domain: object = None

    def bind(self, orch):
        self.uploads.verify()
        retain_operands(orch, self.source_inputs)
        if self.domain is not None:
            orch.get_domain(self.domain.ref)
        return self


def prepare_regions(
    worker,
    regions,
    memories,
    *,
    members,
    consumer_devices_by_region,
    source_aliases=(),
    device_ids=(0,),
    global_offset,
    grant_allocator=None,
    temporary_buffers=None,
    _pending=None,
):
    regions = tuple(regions)
    memories = tuple(memories)
    devices = tuple(device_ids)
    readers = tuple(frozenset(values) for values in consumer_devices_by_region)
    if (
        not regions
        or len(regions) != len(readers)
        or type(members) is not int
        or members <= 0
        or not memories
        or len(memories) != len(devices)
        or len(set(devices)) != len(devices)
        or global_offset < 0
        or global_offset % 64
    ):
        raise ValueError("source regions require logical members, matching memory views and aligned GM storage")
    if grant_allocator is not None and temporary_buffers is None:
        raise ValueError("callback metadata uploads need caller-owned temporary Buffers until run completion")
    visible = tuple(tuple(sram_visible(memory, region.endpoint) for region in regions) for memory in memories)
    for region, consumers in zip(regions, readers, strict=True):
        source = region.endpoint
        if (
            not 0 <= region.member < members
            or region.offset < 0
            or region.offset > 0xFFFFFFFF - source.nbytes + 1
            or not 0 <= source.child < len(devices)
            or source.device_id != devices[source.child]
            or not consumers.issubset(devices)
        ):
            raise ValueError("region member, offset, source Device or consumer map differs")
    sources = tuple(region.endpoint for region in regions)
    source_aliases = tuple(source_aliases)
    for alias in source_aliases:
        _validate_source(alias, memories, devices)
    publication = prepare_publications(
        sources,
        memories,
        readers,
        devices,
        visible,
        global_offset,
        grant_allocator=grant_allocator,
        tail_bytes=len(memories) * ((len(regions) * REGION_BYTES + 63) // 64 * 64),
    )
    publications, cursor = publication.addresses, publication.next_global_offset
    uploads = _pending if _pending is not None else Uploads(worker, memories, devices)
    uploads.publish(sources, publications)
    tables = []
    for child, memory in enumerate(memories):
        payload = b"".join(
            struct.pack(
                "<4Q4I",
                region.endpoint.address.base,
                0 if slots is None or slots[child] is None else slots[child].base,
                region.endpoint.nbytes,
                region.offset,
                region.member,
                region.endpoint.device_id,
                region.endpoint.core,
                int(visible[child][region_index]),
            )
            for region_index, (region, slots) in enumerate(zip(regions, publications, strict=True))
        )
        address = memory.get_base_addr(memory="global") + cursor
        cursor += (len(payload) + 63) // 64 * 64
        uploads.add(_upload, address, payload, temporary_buffers)
        tables.append(address.tensor(shapes=(len(payload),), dtype=DataType.UINT8))
    binding = RegionBinding(
        regions,
        tuple(tables),
        tuple(publications),
        cursor,
        _source_inputs(sources + source_aliases),
        uploads,
        publication.domain,
    )
    if _pending is None:
        uploads.initialize()
    return binding
