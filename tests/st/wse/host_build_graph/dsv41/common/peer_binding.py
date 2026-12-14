# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Native mixed SRAM/GM collective metadata; caller owns arenas and lifetimes.

This backend binding has no source kernel-lib counterpart. Sources are ordered
physical endpoints. Producer completion precedes collective consumption and all
consumer completions precede reuse, as explicit caller task dependencies.
"""

import struct
from dataclasses import dataclass

from simpler.task_interface import DataType

ENDPOINT_BYTES = 32
ROUTE_BYTES = 56
PES = 4


def _upload(worker, address, payload):
    host = worker.create_buffer(len(payload))
    try:
        host.shm.buf[:] = payload
        worker.copy_to(address, host)
    finally:
        worker.release_buffer(host)


@dataclass(frozen=True)
class EndpointBinding:
    endpoints: tuple
    payloads: tuple
    transport: tuple
    publications: tuple
    next_global_offset: int


def prepare_peers(
    worker,
    sources,
    memories,
    *,
    consumer_devices,
    global_offset,
    observations=None,
    device_ids=(0, 1, 2, 3),
    consumer_devices_by_source=None,
):
    """Bind actual source SRAM and only necessary foreign publication slots.

    ``sources`` are rank-ordered tensor_transfer.Endpoint objects. ``memories``
    are selected child home-GM views. Every supplied observation Endpoint owns
    four independent arrays of ``len(sources)`` 56-byte RouteObservation records.
    The caller reserves [global_offset, next_global_offset) until acknowledgement.
    """
    sources, memories = tuple(sources), tuple(memories)
    consumers = frozenset(int(device) for device in consumer_devices)
    if not sources or len(memories) != 4 or not consumers or global_offset < 0 or global_offset % 64:
        raise ValueError("mixed collective requires sources, four home-GM views and aligned storage")
    if len({device // 4 for device in consumers | {source.device_id for source in sources}}) != 1:
        raise ValueError("mixed collective endpoints must share one home-GM domain")
    devices = tuple(int(device) for device in device_ids)
    if len(devices) != 4 or len(set(devices)) != 4 or not consumers.issubset(devices):
        raise ValueError("collective consumer Devices must belong to the selected child map")
    cursor, publications = global_offset, []
    per_source = (
        ([consumers] * len(sources))
        if consumer_devices_by_source is None
        else [frozenset(values) for values in consumer_devices_by_source]
    )
    if len(per_source) != len(sources) or any(not values.issubset(consumers) for values in per_source):
        raise ValueError("per-source consumers must belong to the declared consumer Devices")
    for source, readers in zip(sources, per_source, strict=True):
        if source.device_id != devices[source.child]:
            raise ValueError("source physical Device differs from its selected child binding")
        memory = memories[source.child]
        window = memory.get_base_addr(coreid=source.core)
        relative = source.address.base - window.base
        if relative < 0 or source.nbytes > window.nbytes - relative:
            raise ValueError("source endpoint is outside declared Core application SRAM")
        if any(device != source.device_id for device in readers):
            publications.append(tuple(m.get_base_addr(memory="global") + cursor for m in memories))
            cursor += (source.nbytes + 63) // 64 * 64
        else:
            publications.append(None)
    publication_bytes = cursor - global_offset
    transport = (
        tuple(
            (memory.get_base_addr(memory="global") + global_offset).tensor(
                shapes=(publication_bytes,), dtype=DataType.UINT8
            )
            for memory in memories
        )
        if publication_bytes
        else (None,) * 4
    )
    payloads = []
    views = []
    for child, memory in enumerate(memories):
        payload = b"".join(
            struct.pack(
                "<QQQII",
                source.address.base,
                0 if publication is None else publication[child].base,
                source.nbytes,
                source.device_id,
                source.core,
            )
            for source, publication in zip(sources, publications, strict=True)
        )
        metadata_offset = cursor
        cursor += (len(payload) + 63) // 64 * 64
        address = memory.get_base_addr(memory="global") + metadata_offset
        _upload(worker, address, payload)
        views.append(address.tensor(shapes=(len(payload),), dtype=DataType.UINT8))
        payloads.append(payload)
    if observations is not None:
        required = PES * len(sources) * ROUTE_BYTES
        for endpoint in observations.values():
            if endpoint.nbytes < required:
                raise ValueError("route observation endpoint is smaller than its four PE records")
            _upload(worker, endpoint.address, bytes(required))
    return EndpointBinding(tuple(views), tuple(payloads), transport, tuple(publications), cursor)


# Discontiguous per-member source-region binding.
REGION_BYTES = 48
OBSERVATION_BYTES = 80


@dataclass(frozen=True)
class Region:
    member: int
    offset: int
    endpoint: object


@dataclass(frozen=True)
class RegionBinding:
    regions: tuple
    tables: tuple
    payloads: tuple
    publications: tuple
    device_ids: tuple
    next_global_offset: int


def prepare_regions(
    worker, regions, memories, *, members, consumer_devices_by_region, device_ids=(0, 1, 2, 3), global_offset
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
        or len(memories) != 4
        or len(devices) != 4
        or len(set(devices)) != 4
        or len({device // 4 for device in devices}) != 1
        or global_offset < 0
        or global_offset % 64
    ):
        raise ValueError("source regions require logical members, four memory views and aligned GM storage")
    cursor = global_offset
    publications = []
    for region, consumers in zip(regions, readers, strict=True):
        source = region.endpoint
        if (
            not 0 <= region.member < members
            or region.offset < 0
            or region.offset > 0xFFFFFFFF - source.nbytes + 1
            or source.device_id != devices[source.child]
            or not consumers.issubset(devices)
        ):
            raise ValueError("region member, offset, source Device or consumer map differs")
        window = memories[source.child].get_base_addr(coreid=source.core)
        relative = source.address.base - window.base
        if relative < 0 or relative > window.nbytes or source.nbytes > window.nbytes - relative:
            raise ValueError("source region exceeds its actual Core application SRAM")
        if any(device != source.device_id for device in consumers):
            # Preserve the source low five address bits: gather's original
            # aligned-128B branch assigns a whole tile to one PE.
            own_gm = memories[source.child].get_base_addr(memory="global")
            padding = (source.address.base - own_gm.base - cursor) & 31
            slots = tuple(memory.get_base_addr(memory="global") + cursor + padding for memory in memories)
            if any((slot.base & 31) != (source.address.base & 31) for slot in slots):
                raise ValueError("GM views cannot preserve original source alignment")
            publications.append(slots)
            cursor += (padding + source.nbytes + 63) // 64 * 64
        else:
            publications.append(None)
    payloads = []
    tables = []
    for child, memory in enumerate(memories):
        payload = b"".join(
            struct.pack(
                "<4Q4I",
                region.endpoint.address.base,
                0 if slots is None else slots[child].base,
                region.endpoint.nbytes,
                region.offset,
                region.member,
                region.endpoint.device_id,
                region.endpoint.core,
                0,
            )
            for region, slots in zip(regions, publications, strict=True)
        )
        address = memory.get_base_addr(memory="global") + cursor
        cursor += (len(payload) + 63) // 64 * 64
        _upload(worker, address, payload)
        tables.append(address.tensor(shapes=(len(payload),), dtype=DataType.UINT8))
        payloads.append(payload)
    return RegionBinding(regions, tuple(tables), tuple(payloads), tuple(publications), devices, cursor)


def verify_regions(worker, binding, observations, *, members):
    measured = 0
    local = 0
    foreign = 0
    copies = 0
    empty = []
    outgoing = set()
    for address, child, rank, spans in observations:
        nbytes = 4 * len(binding.regions) * OBSERVATION_BYTES
        host = worker.create_buffer(nbytes)
        try:
            worker.copy_from(host, address)
            raw = bytes(host.shm.buf)
        finally:
            worker.release_buffer(host)
        expected = [0] * len(binding.regions)
        for member, start, _to, count in spans:
            matches = [
                index
                for index, region in enumerate(binding.regions)
                if region.member == member
                and start >= region.offset
                and start - region.offset <= region.endpoint.nbytes
                and count <= region.endpoint.nbytes - (start - region.offset)
            ]
            if not matches:
                raise AssertionError("declared gather span lost its bounded source region")
            selected = min(matches, key=lambda index: binding.regions[index].endpoint.nbytes)
            expected[selected] += count
            outgoing.add(member)
        actual = [0] * len(binding.regions)
        if not spans:
            empty.append(rank)
        table = binding.payloads[child]
        for pe in range(4):
            for index, region in enumerate(binding.regions):
                values = struct.unpack_from("<5Q6I2Q", raw, (pe * len(binding.regions) + index) * OBSERVATION_BYTES)
                (
                    base,
                    extent,
                    relative,
                    read,
                    nbytes,
                    device,
                    core,
                    consumer,
                    is_foreign,
                    observed_region,
                    member,
                    reads,
                    total,
                ) = values
                if not reads:
                    if any(values):
                        raise AssertionError("address resolution was reported as an executed read")
                    continue
                sram, published, size, offset, logical, source_device, source_core, _ = struct.unpack_from(
                    "<4Q4I", table, index * REGION_BYTES
                )
                if (base, extent, device, core, consumer, observed_region, member) != (
                    sram,
                    size,
                    source_device,
                    source_core,
                    binding.device_ids[child],
                    index,
                    logical,
                ) or (sram, size, offset, logical, source_device, source_core) != (
                    region.endpoint.address.base,
                    region.endpoint.nbytes,
                    region.offset,
                    region.member,
                    region.endpoint.device_id,
                    region.endpoint.core,
                ):
                    raise AssertionError("region read source identity differs")
                if (
                    not nbytes
                    or relative > extent
                    or nbytes > extent - relative
                    or is_foreign != int(device != consumer)
                    or read != (published if is_foreign else sram) + relative
                    or total < nbytes
                ):
                    raise AssertionError("region read exceeds the actual SRAM/GM bounded span")
                actual[index] += total
                measured += total
                copies += reads
                if is_foreign:
                    foreign += total
                else:
                    local += total
        if actual != expected:
            raise AssertionError("measured source-region bytes differ from the ordered segment list")
    return dict(
        members=members,
        regions=len(binding.regions),
        receivers=len(observations),
        zero_incoming_members=empty,
        zero_outgoing_members=sorted(set(range(members)) - outgoing),
        zero_payload_members=sorted(set(empty) - outgoing),
        measured_bytes=measured,
        local_bytes=local,
        foreign_bytes=foreign,
        copy_ranges=copies,
    )
