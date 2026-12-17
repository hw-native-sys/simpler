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


def _upload(worker, address, payload):
    host = worker.create_buffer(len(payload))
    try:
        host.host_view()[:] = payload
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
    device_ids=(0, 1, 2, 3),
    consumer_devices_by_source=None,
):
    """Bind actual source SRAM and only necessary foreign publication slots.

    ``sources`` are rank-ordered tensor_transfer.Endpoint objects. ``memories``
    are selected child home-GM views. The caller reserves
    [global_offset, next_global_offset) until acknowledgement.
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
    return EndpointBinding(tuple(views), tuple(payloads), transport, tuple(publications), cursor)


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
            # Keep the same 32-byte source alignment in local and published views.
            own_gm = memories[source.child].get_base_addr(memory="global")
            padding = (source.address.base - own_gm.base - cursor) & 31
            slots = tuple(memory.get_base_addr(memory="global") + cursor + padding for memory in memories)
            if any((slot.base & 31) != (source.address.base & 31) for slot in slots):
                raise ValueError("GM views cannot preserve original source alignment")
            publications.append(slots)
            cursor += (padding + source.nbytes + 63) // 64 * 64
        else:
            publications.append(None)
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
    return RegionBinding(regions, tuple(tables), tuple(publications), cursor)
