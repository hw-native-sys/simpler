# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Thin native ABI for original ordered row/segment gathers.

Operators supply source-corresponding prefixes/segments, physical endpoints and
local barrier membership. Publication, actual mixed routing and acknowledgement
are shared backend mechanics. The payload algorithm remains rows.h/segments.cpp.
"""

import struct
from dataclasses import dataclass, field
from pathlib import Path

from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable, DataType, TaskArgs, TensorArgType

from simpler_setup.kernel_compiler import KernelCompiler

from ..peer_binding import prepare_peers as bind_peers
from ..tensor_transfer import Endpoint


def upload(worker, address, payload):
    host = worker.create_buffer(len(payload))
    try:
        host.shm.buf[:] = payload
        worker.copy_to(address, host)
    finally:
        worker.release_buffer(host)


@dataclass
class Program:
    core: object
    orchestration: bytes

    def register(self, worker, counts, *, kernel_id=120):
        if type(kernel_id) is not int or not 0 <= kernel_id <= 0xFFFFFFFF:
            raise ValueError("invalid gather kernel ID")
        return {
            count: worker.register(
                ChipCallable.build(
                    signature=[direction for _ in range(count) for direction in (D.IN, D.INOUT, D.IN, D.IN, D.INOUT)]
                    + [D.SCALAR] * 8,
                    func_name="aicpu_orchestration_entry",
                    config_name="aicpu_orchestration_config",
                    binary=self.orchestration,
                    children=[(identifier, self.core) for identifier in dict.fromkeys((120, kernel_id))],
                )
            )
            for count in sorted(set(counts))
        }


def build(platform="wsesim", *, build_dir=None, pto_isa_root=None):
    if build_dir is not None:
        Path(build_dir).mkdir(parents=True, exist_ok=True)
    compiler = KernelCompiler(platform)
    root = Path(__file__).parent
    core = CoreCallable.build(
        signature=[D.IN, D.INOUT, D.IN, D.IN, D.INOUT] + [D.SCALAR] * 4,
        binary=compiler.compile_incore(
            str(root / "native.cpp"),
            core_type="",
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
            build_dir=build_dir,
            pto_isa_root=pto_isa_root,
        ),
    )
    return Program(
        core,
        compiler.compile_orchestration("host_build_graph", str(root / "native_orchestration.cpp"), build_dir=build_dir),
    )


@dataclass
class Plan:
    publications: tuple
    gathers: tuple
    observations: tuple
    next_global_offset: int
    group_base: int
    local_barriers: bool
    kernel_id: int = field(default=120, kw_only=True)

    @property
    def counts(self):
        return {
            len(batch) for groups in (self.publications, self.gathers) for group in groups for batch in group.values()
        }

    def _launch(self, orch, handles, groups, config, phase, dependencies):
        complete = []
        for group in groups:
            arguments = []
            children = []
            counts = []
            for child, batch in sorted(group.items()):
                args = TaskArgs()
                cores = [0, 0, 0]
                for i, (source, destination, endpoints, metadata, observation, core) in enumerate(batch):
                    for tensor, tag in (
                        (source, TensorArgType.INPUT),
                        (destination, TensorArgType.INOUT),
                        (endpoints, TensorArgType.INPUT),
                        (metadata, TensorArgType.INPUT),
                        (observation, TensorArgType.INOUT),
                    ):
                        args.add_tensor(tensor, tag)
                    cores[i // 12] |= core << (5 * (i % 12))
                for scalar in (
                    len(batch),
                    phase,
                    int(self.local_barriers and phase == 1),
                    self.group_base,
                    *cores,
                    self.kernel_id if phase == 1 else 120,
                ):
                    args.add_scalar(scalar)
                for dependency in dependencies:
                    args.add_dep(dependency)
                arguments.append(args)
                children.append(child)
                counts.append(len(batch))
            if len(set(counts)) != 1:
                raise ValueError("equal-width native gather submission expected")
            complete.append(orch.submit_next_level_group(handles[counts[0]], arguments, config, workers=children))
        return tuple(complete)

    def launch(self, orch, handles, config, *, dependencies=()):
        published = self._launch(orch, handles, self.publications, config, 0, dependencies)
        return (
            self._launch(orch, handles, self.gathers, config, 1, (*dependencies, *published))
            if self.gathers
            else (*dependencies, *published)
        )

    def verify(self, worker):
        records = []
        slices = {}
        for endpoint, table, members, consumer in self.observations:
            host = worker.create_buffer(endpoint.nbytes)
            try:
                worker.copy_from(host, endpoint.address)
                raw = bytes(host.shm.buf)
            finally:
                worker.release_buffer(host)
            for pe in range(4):
                for source in range(members):
                    values = struct.unpack_from("<QQQQQIIII", raw, (pe * members + source) * 56)
                    if not any(values):
                        continue
                    base, extent, relative, address, count, device, core, current, foreign = values
                    sram, published, size, source_device, source_core = struct.unpack_from("<QQQII", table, source * 32)
                    if (
                        (base, extent, device, core, current) != (sram, size, source_device, source_core, consumer)
                        or not count
                        or relative + count > extent
                        or foreign != int(device != current)
                        or address != (published if foreign else sram) + relative
                    ):
                        raise AssertionError("native gather executed route differs from actual bound source")
                    records.append(dict(pe=pe, source=source, bytes=count, foreign=bool(foreign)))
                    key = f"{pe}:{relative}:{count}"
                    slices[key] = slices.get(key, 0) + 1
        if not records:
            raise AssertionError("native gather produced no executed route observations")
        return dict(
            records=len(records),
            observed_slices=slices,
            local=sum(not r["foreign"] for r in records),
            foreign=sum(r["foreign"] for r in records),
        )


def _group(operations):
    by_child = {child: [] for child in range(4)}
    for child, operation in operations:
        by_child[child].append(operation)
    batches = {child: [] for child in range(4)}
    for child, values in by_child.items():
        pending = []
        cores = set()
        for operation in values:
            core = operation[-1]
            if len(pending) == 32 or core in cores:
                batches[child].append(tuple(pending))
                pending = []
                cores = set()
            pending.append(operation)
            cores.add(core)
        if pending:
            batches[child].append(tuple(pending))
    groups = []
    for first in range(max(map(len, batches.values()), default=0)):
        by_width = {}
        for child, values in batches.items():
            if first < len(values):
                batch = values[first]
                by_width.setdefault(len(batch), {})[child] = batch
        groups.extend(by_width.values())
    return tuple(groups)


def _publications(worker, sources, peers, memories, cursor):
    operations = []
    # Each selected logical source publishes its own bounded field.
    for rank, (source, slots) in enumerate(zip(sources, peers.publications, strict=True)):
        if slots is None:
            continue
        values = (0, len(sources), rank, 0, source.nbytes, 0, 0, source.nbytes)
        payload = struct.pack("<8I", *values)
        address = memories[source.child].get_base_addr(memory="global") + cursor
        cursor += 64
        upload(worker, address, payload)
        metadata = address.tensor(shapes=(len(payload),), dtype=DataType.UINT8)
        # Publication does not observe remote sources; use its own bounded config as unused metadata.
        operations.append(
            (
                source.child,
                (
                    source.tensor(),
                    slots[source.child].tensor(shapes=(source.nbytes,), dtype=DataType.UINT8),
                    peers.endpoints[source.child],
                    metadata,
                    (address + 32).tensor(shapes=(32,), dtype=DataType.UINT8),
                    source.core,
                ),
            )
        )
    return operations, cursor


def prepare_publication(
    worker, sources, memories, *, consumer_devices, global_offset, device_ids=(0, 1, 2, 3), source_indices=None
):
    """Publish only declared source tables; dynamic reads stay in source kernels.

    Return (peer_binding.EndpointBinding, Plan). Register Plan.counts and launch it with
    producer dependencies; its returned completions establish table readiness.
    The caller adds every dynamic consumer completion before publication reuse.
    """
    sources = tuple(sources)
    selected = set(range(len(sources))) if source_indices is None else set(source_indices)
    if any(not 0 <= index < len(sources) for index in selected):
        raise ValueError("publication must select actual logical source indices")
    consumers = tuple(consumer_devices)
    readers = [consumers if index in selected else () for index in range(len(sources))]
    peers = bind_peers(
        worker,
        sources,
        memories,
        consumer_devices=consumers,
        global_offset=global_offset,
        device_ids=device_ids,
        consumer_devices_by_source=readers,
    )
    operations, cursor = _publications(worker, sources, peers, memories, peers.next_global_offset)
    return peers, Plan(_group(operations), (), (), cursor, 0, False)


def _validate_receiver(group, sources, rank, reference, destination, data, memories, device_ids):
    if not 0 <= rank < len(sources) or (reference.child, reference.core, reference.device_id) != (
        destination.child,
        destination.core,
        destination.device_id,
    ):
        raise ValueError("gather receiver rank or actual reference/destination ownership differs")
    if destination.device_id != device_ids[destination.child]:
        raise ValueError("receiver physical Device differs from selected child binding")
    window = memories[destination.child].get_base_addr(coreid=destination.core)
    for endpoint in (reference, destination):
        relative = endpoint.address.base - window.base
        if relative < 0 or relative > window.nbytes or endpoint.nbytes > window.nbytes - relative:
            raise ValueError("receiver view exceeds its actual application SRAM")
    if group["kind"] == "rows":
        if len(data) != len(sources) + 1 or data[0] != 0 or any(a > b for a, b in zip(data, data[1:])):
            raise ValueError("row prefix must be ordered with one boundary per logical member")
        receives = (
            (not group.get("limit", 0) or rank < group["limit"])
            if group.get("destination_rank", -1) < 0
            else rank == group["destination_rank"]
        )
        if receives and group.get("rows", 0) * data[-1] > destination.nbytes:
            raise ValueError("row gather output exceeds its actual bound destination")
    elif group["kind"] == "segments":
        for source, start, to, count in data:
            if (
                not 0 <= source < len(sources)
                or min(start, to, count) < 0
                or not count
                or start + count > sources[source].nbytes
                or to + count > destination.nbytes
            ):
                raise ValueError("segment exceeds its actual source or destination endpoint")
    else:
        raise ValueError("native exchange kind must name a source row or segment gather")


def prepare(
    worker,
    groups,
    memories,
    *,
    device_ids=(0, 1, 2, 3),
    global_offset,
    group_base=0,
    local_barriers=True,
    kernel_id=120,
):  # noqa: PLR0913
    """Groups contain ordered sources and concrete receiver records.

    A receiver record is (logical_rank, reference Endpoint, destination Endpoint,
    prefix-or-segments). Rows additionally supply rows/destination_rank/limit.
    Segment source/from/to offsets remain the caller's original deployment data.
    All producer completion dependencies and all consumer acknowledgements must
    enclose Plan.launch before arena or GM reuse.
    """
    if global_offset < 0 or global_offset % 64 or group_base not in (0, 4):
        raise ValueError("native exchange requires aligned storage and one four-lane Group range")
    publications = []
    gathers = []
    observations = []
    cursor = global_offset
    for group in groups:
        sources = tuple(group["sources"])
        receivers = tuple(group["receivers"])
        if not sources or not receivers:
            raise ValueError("native exchange requires ordered sources and receiver bindings")
        source_consumers = [set() for _ in sources]
        for rank, reference, destination, data in receivers:
            _validate_receiver(group, sources, rank, reference, destination, data, memories, device_ids)
            used = range(len(sources)) if group["kind"] == "rows" else {span[0] for span in data}
            for source in used:
                if group["kind"] == "rows" and data[source + 1] == data[source]:
                    continue
                source_consumers[source].add(destination.device_id)
        peers = bind_peers(
            worker,
            sources,
            memories,
            consumer_devices=device_ids,
            global_offset=cursor,
            device_ids=device_ids,
            consumer_devices_by_source=source_consumers,
        )
        cursor = peers.next_global_offset
        phase, cursor = _publications(worker, sources, peers, memories, cursor)
        publications.extend(phase)
        for rank, reference, destination, data in receivers:
            kind = 1 if group["kind"] == "rows" else 2
            values = (
                kind,
                len(sources),
                rank,
                group.get("rows", 0),
                len(data),
                group.get("destination_rank", -1) & 0xFFFFFFFF,
                group.get("limit", 0),
                max(reference.nbytes, *(source.nbytes for source in sources)),
            )
            payload = struct.pack("<8I", *values) + b"".join(
                struct.pack("<I", value) if kind == 1 else struct.pack("<4I", *value) for value in data
            )
            child = destination.child
            address = memories[child].get_base_addr(memory="global") + cursor
            cursor += (len(payload) + 63) // 64 * 64
            upload(worker, address, payload)
            metadata = address.tensor(shapes=(len(payload),), dtype=DataType.UINT8)
            obsbytes = 4 * len(sources) * 56
            obsaddress = memories[child].get_base_addr(memory="global") + cursor
            cursor += (obsbytes + 63) // 64 * 64
            upload(worker, obsaddress, bytes(obsbytes))
            obs = Endpoint(obsaddress, obsbytes, child, destination.core, destination.device_id)
            gathers.append(
                (
                    child,
                    (
                        reference.tensor(),
                        destination.tensor(),
                        peers.endpoints[child],
                        metadata,
                        obs.tensor(),
                        destination.core,
                    ),
                )
            )
            observations.append((obs, peers.payloads[child], len(sources), destination.device_id))
    if local_barriers:
        locations = [(child, operation[-1]) for child, operation in gathers]
        if len(set(locations)) != len(locations):
            raise ValueError("one local barrier cohort cannot bind two logical receivers to the same physical Core")
    return Plan(
        _group(publications),
        _group(gathers),
        tuple(observations),
        cursor,
        group_base,
        local_barriers,
        kernel_id=kernel_id,
    )


@dataclass
class RegionPlan(Plan):
    region_binding: object
    region_observations: tuple
    members: int

    def verify(self, worker):
        from ..peer_binding import verify_regions  # noqa: PLC0415

        return verify_regions(worker, self.region_binding, self.region_observations, members=self.members)


def prepare_regions(  # noqa: PLR0912,PLR0913
    worker,
    regions,
    receivers,
    memories,
    *,
    members,
    device_ids=(0, 1, 2, 3),
    global_offset,
    group_base=0,
    local_barriers=True,
    kernel_id=120,
):  # noqa: PLR0913
    """Run the same ordered segment loop over disjoint bounded source regions.

    Regions name logical source member + integer source offset + actual Endpoint.
    Receiver records retain all original members, including empty span lists.
    Source-offset coordinates are metadata; no whole-SRAM/envelope Endpoint is
    constructed, and only consumed foreign regions receive publication storage.
    """
    from .. import peer_binding  # noqa: PLC0415

    regions = tuple(regions)
    receivers = tuple(receivers)
    memories = tuple(memories)
    devices = tuple(device_ids)
    if not regions or group_base not in (0, 4) or global_offset < 0 or global_offset % 64:
        raise ValueError("region gather requires bounded regions and an aligned Group range")
    if len(receivers) != members or {rank for rank, _, _, _ in receivers} != set(range(members)):
        raise ValueError("region gather must retain every original logical member, including empty owners")
    canonical = []
    for region in regions:
        for old in canonical:
            if old.member != region.member:
                continue
            left = max(old.offset, region.offset)
            right = min(old.offset + old.endpoint.nbytes, region.offset + region.endpoint.nbytes)
            if left < right:
                if (
                    old.offset,
                    old.endpoint.address.base,
                    old.endpoint.nbytes,
                    old.endpoint.child,
                    old.endpoint.core,
                    old.endpoint.device_id,
                ) == (
                    region.offset,
                    region.endpoint.address.base,
                    region.endpoint.nbytes,
                    region.endpoint.child,
                    region.endpoint.core,
                    region.endpoint.device_id,
                ):
                    break
                if (
                    old.endpoint.child,
                    old.endpoint.core,
                    old.endpoint.device_id,
                    old.endpoint.address.base - old.offset,
                ) != (
                    region.endpoint.child,
                    region.endpoint.core,
                    region.endpoint.device_id,
                    region.endpoint.address.base - region.offset,
                ):
                    raise ValueError("logical source regions overlap ambiguously")
        else:
            canonical.append(region)
            continue
    regions = tuple(canonical)
    readers = [set() for _ in regions]
    locations = []
    for rank, reference, destination, data in receivers:
        if (reference.child, reference.core, reference.device_id) != (
            destination.child,
            destination.core,
            destination.device_id,
        ):
            raise ValueError("region gather receiver/reference ownership differs")
        if destination.device_id != devices[destination.child]:
            raise ValueError("receiver physical Device differs from child map")
        window = memories[destination.child].get_base_addr(coreid=destination.core)
        for endpoint in (reference, destination):
            relative = endpoint.address.base - window.base
            if relative < 0 or relative > window.nbytes or endpoint.nbytes > window.nbytes - relative:
                raise ValueError("receiver view exceeds actual SRAM")
        locations.append((destination.child, destination.core))
        for member, start, to, count in data:
            if (
                min(start, to, count) < 0
                or not count
                or start > 0xFFFFFFFF
                or to > 0xFFFFFFFF
                or count > 0xFFFFFFFF
                or to + count > destination.nbytes
            ):
                raise ValueError("region gather segment exceeds original offset ABI or target")
            matches = [
                i
                for i, region in enumerate(regions)
                if region.member == member
                and start >= region.offset
                and start - region.offset <= region.endpoint.nbytes
                and count <= region.endpoint.nbytes - (start - region.offset)
            ]
            if not matches:
                raise ValueError("segment must resolve to an actual bounded source region")
            selected = min(matches, key=lambda index: regions[index].endpoint.nbytes)
            readers[selected].add(destination.device_id)
    if local_barriers and len(set(locations)) != len(locations):
        raise ValueError("logical members cannot share a physical barrier participant")
    binding = peer_binding.prepare_regions(
        worker,
        regions,
        memories,
        members=members,
        consumer_devices_by_region=readers,
        device_ids=devices,
        global_offset=global_offset,
    )
    cursor = binding.next_global_offset
    publications = []
    gathers = []
    observations = []
    for region, slots in zip(regions, binding.publications, strict=True):
        if slots is None:
            continue
        source = region.endpoint
        payload = struct.pack("<8I", 0, members, region.member, 0, source.nbytes, 0, 0, source.nbytes)
        address = memories[source.child].get_base_addr(memory="global") + cursor
        cursor += 64
        upload(worker, address, payload)
        config = address.tensor(shapes=(32,), dtype=DataType.UINT8)
        unused = (address + 32).tensor(shapes=(32,), dtype=DataType.UINT8)
        publications.append(
            (
                source.child,
                (
                    source.tensor(),
                    slots[source.child].tensor(shapes=(source.nbytes,), dtype=DataType.UINT8),
                    binding.tables[source.child],
                    config,
                    unused,
                    source.core,
                ),
            )
        )
    for rank, reference, destination, data in receivers:
        payload = struct.pack("<8I", 3, members, rank, 0, len(data), 0xFFFFFFFF, 0, len(regions)) + b"".join(
            struct.pack("<4I", *span) for span in data
        )
        child = destination.child
        address = memories[child].get_base_addr(memory="global") + cursor
        cursor += (len(payload) + 63) // 64 * 64
        upload(worker, address, payload)
        config = address.tensor(shapes=(len(payload),), dtype=DataType.UINT8)
        nbytes = 4 * len(regions) * peer_binding.OBSERVATION_BYTES
        observation = memories[child].get_base_addr(memory="global") + cursor
        cursor += (nbytes + 63) // 64 * 64
        gathers.append(
            (
                child,
                (
                    reference.tensor(),
                    destination.tensor(),
                    binding.tables[child],
                    config,
                    observation.tensor(shapes=(nbytes,), dtype=DataType.UINT8),
                    destination.core,
                ),
            )
        )
        observations.append((observation, child, rank, tuple(data)))
    return RegionPlan(
        _group(publications),
        _group(gathers),
        (),
        cursor,
        group_base,
        local_barriers,
        binding,
        tuple(observations),
        members,
        kernel_id=kernel_id,
    )


def prepare_strided_rows(worker, sources, destinations, memories, *, rows, width, device_ids, global_offset):
    """Gather one strided source shard per member into contiguous rows."""
    from ..peer_binding import Region  # noqa: PLC0415

    regions, receivers = [], []
    for rank, ((source, stride), dst) in enumerate(zip(sources, destinations, strict=True)):
        if stride < width or width <= 0 or rows <= 0:
            raise ValueError("invalid source row extent")
        if stride == width:
            regions.append(Region(rank, 0, source.slice(0, rows * width)))
            spans = [(rank, 0, 0, rows * width)]
        else:
            spans = []
            for row in range(rows):
                regions.append(Region(rank, row * stride, source.slice(row * stride, width)))
                spans.append((rank, row * stride, row * width, width))
        receivers.append((rank, dst, dst, spans))
    return prepare_regions(
        worker, regions, receivers, memories, members=len(receivers), device_ids=device_ids, global_offset=global_offset
    )
