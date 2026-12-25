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

from .. import fixed_global_regions as storage
from ..host_binding import PHYSICAL_CORES, core_words, physical_core_words, registering
from ..peer_binding import Uploads
from ..peer_binding import prepare_peers as bind_peers
from ..tensor_transfer import reject_source_destination_overlaps


def upload(worker, address, payload, *, permit=None):
    target = storage.region("upload", address, len(payload))
    storage.preflight(worker, (target,), permit=permit)
    host = worker.create_buffer(len(payload))
    try:
        host.host_view()[:] = payload
        writes = storage.check_upload(worker, address, len(payload), permit=permit)
        worker.copy_to(address, host)
        storage.written(permit, writes)
    finally:
        worker.release_buffer(host)


@dataclass
class Program:
    core: object
    orchestration: bytes

    def register(self, worker, counts, *, kernel_id=120):
        if type(kernel_id) is not int or not 0 <= kernel_id <= 0xFFFFFFFF:
            raise ValueError("invalid gather kernel ID")
        with registering(worker) as keep:
            return {
                count: keep(
                    worker.register(
                        ChipCallable.build(
                            signature=[direction for _ in range(count) for direction in (D.IN, D.INOUT, D.IN, D.IN)]
                            + [D.SCALAR] * (5 + core_words(PHYSICAL_CORES)),
                            func_name="aicpu_orchestration_entry",
                            config_name="aicpu_orchestration_config",
                            binary=self.orchestration,
                            children=[(identifier, self.core) for identifier in dict.fromkeys((120, kernel_id))],
                        )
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
        signature=[D.IN, D.INOUT, D.IN, D.IN] + [D.SCALAR] * 4,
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
    next_global_offset: int
    group_base: int
    local_barriers: bool
    bindings: tuple = field(kw_only=True)
    worker: object = field(kw_only=True)
    writes: tuple = field(kw_only=True)
    permit: object = field(default=None, kw_only=True)
    arguments: tuple = field(init=False, repr=False)
    kernel_id: int = field(default=120, kw_only=True)

    def _arguments(self):
        stages = tuple(
            tuple(tuple((child, tuple(batch)) for child, batch in sorted(group.items())) for group in groups)
            for groups in (self.publications, self.gathers)
        )
        return (
            self.bindings,
            stages,
            self.worker,
            self.writes,
            self.permit,
            self.group_base,
            self.local_barriers,
            self.kernel_id,
        )

    def __post_init__(self):
        self.arguments = self._arguments()

    @property
    def counts(self):
        return {
            len(batch) for groups in (self.publications, self.gathers) for group in groups for batch in group.values()
        }

    @property
    def images(self):
        return tuple(dict.fromkeys(binding.uploads.image for binding in self.bindings))

    def _launch(self, orch, handles, groups, config, phase, dependencies):
        complete = []
        for group in groups:
            arguments = []
            children = []
            counts = []
            for child, batch in sorted(group.items()):
                args = TaskArgs()
                chosen = []
                for source, destination, endpoints, metadata, core in batch:
                    for tensor, tag in (
                        (source, TensorArgType.INPUT),
                        (destination, TensorArgType.INOUT),
                        (endpoints, TensorArgType.INPUT),
                        (metadata, TensorArgType.INPUT),
                    ):
                        args.add_tensor(tensor, tag)
                    chosen.append(core)
                cores = physical_core_words(chosen, capacity=PHYSICAL_CORES)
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

    def validate(self):
        if self._arguments() != self.arguments:
            raise ValueError("exchange changed after destination validation")
        for uploads in dict.fromkeys(binding.uploads for binding in self.bindings):
            uploads.verify()
            storage.preflight(self.worker, uploads.publications)
        storage.preflight(self.worker, self.writes, permit=self.permit)
        if self.permit is not None:
            self.permit.expect(self.writes)

    def launch(self, orch, handles, config, *, dependencies=()):
        self.validate()
        if not self.counts.issubset(handles or ()):
            raise ValueError("missing handle for an exchange group")
        writes = storage.begin_writes(self.worker, self.writes, permit=self.permit)
        storage.check_targets(
            self.worker, (dst for group in self.publications for batch in group.values() for _, dst, *_ in batch)
        )
        # Indirect sources are absent from the gather's explicit Tensor arguments.
        for binding in self.bindings:
            binding.bind(orch)
        published = self._launch(orch, handles, self.publications, config, 0, dependencies)
        result = (
            self._launch(orch, handles, self.gathers, config, 1, (*dependencies, *published))
            if self.gathers
            else (*dependencies, *published)
        )
        storage.written(self.permit, writes)
        return result


def _group(operations):
    by_child = {}
    for child, operation in operations:
        if type(child) is not int or child < 0:
            raise ValueError("native exchange operations require non-negative child indices")
        by_child.setdefault(child, []).append(operation)
    batches = {child: [] for child in sorted(by_child)}
    for child, values in by_child.items():
        pending = []
        cores = set()
        for operation in values:
            core = operation[-1]
            if type(core) is not int or not 0 <= core < PHYSICAL_CORES:
                raise ValueError("exchange core must fit the wire format")
            if len(pending) == PHYSICAL_CORES or core in cores:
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


def _publications(uploads, sources, peers, memories, cursor):
    operations = []
    # Each selected logical source publishes its own bounded field.
    for rank, (source, slots) in enumerate(zip(sources, peers.publications, strict=True)):
        if slots is None:
            continue
        values = (0, len(sources), rank, 0, source.nbytes, 0, 0, source.nbytes)
        payload = struct.pack("<8I", *values)
        address = memories[source.child].get_base_addr(memory="global") + cursor
        cursor += 64
        uploads.add(upload, address, payload)
        metadata = address.tensor(shapes=(len(payload),), dtype=DataType.UINT8)
        operations.append(
            (
                source.child,
                (
                    source.tensor(),
                    slots[source.child].tensor(shapes=(source.nbytes,), dtype=DataType.UINT8),
                    peers.endpoints[source.child],
                    metadata,
                    source.core,
                ),
            )
        )
    return operations, cursor


def prepare_publication(
    worker, sources, memories, *, consumer_devices, global_offset, device_ids=(0,), source_indices=None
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
    uploads = Uploads(worker, memories, device_ids)
    peers = bind_peers(
        worker,
        sources,
        memories,
        consumer_devices=consumers,
        global_offset=global_offset,
        device_ids=device_ids,
        consumer_devices_by_source=readers,
        _pending=uploads,
    )
    operations, cursor = _publications(uploads, sources, peers, memories, peers.next_global_offset)
    plan = Plan(_group(operations), (), cursor, 0, False, bindings=(peers,), worker=worker, writes=())
    uploads.initialize()
    return peers, plan


def _row_reads(group, sources, rank, destination, data):
    if len(data) != len(sources) + 1 or data[0] != 0 or any(a > b for a, b in zip(data, data[1:])):
        raise ValueError("row prefix must be ordered with one boundary per logical member")
    receives = (
        (not group.get("limit", 0) or rank < group["limit"])
        if group.get("destination_rank", -1) < 0
        else rank == group["destination_rank"]
    )
    if not receives:
        return
    rows = group.get("rows", 0)
    if rows < 0 or rows * data[-1] > destination.nbytes:
        raise ValueError("row gather output exceeds its actual bound destination")
    for index, source in enumerate(sources):
        size = rows * (data[index + 1] - data[index])
        if size > source.nbytes:
            raise ValueError("row gather exceeds its actual source")
        if size:
            yield index, 0, size


def _receiver_reads(group, sources, rank, reference, destination, data, memories, device_ids):
    if not 0 <= rank < len(sources) or (reference.child, reference.core, reference.device_id) != (
        destination.child,
        destination.core,
        destination.device_id,
    ):
        raise ValueError("gather receiver rank or actual reference/destination ownership differs")
    if destination.device_id != device_ids[destination.child]:
        raise ValueError("receiver physical Device differs from the selected Device")
    window = memories[destination.child].get_base_addr(coreid=destination.core)
    for endpoint in (reference, destination):
        relative = endpoint.address.base - window.base
        if relative < 0 or relative > window.nbytes or endpoint.nbytes > window.nbytes - relative:
            raise ValueError("receiver view exceeds its actual application SRAM")
    if group["kind"] == "rows":
        yield from _row_reads(group, sources, rank, destination, data)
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
            yield source, start, count
    else:
        raise ValueError("native exchange kind must name a source row or segment gather")


def _targets(worker, writes, permit=None):
    targets = tuple(storage.region("gather", ep.address + offset, size) for ep, offset, size in writes if size)
    storage.preflight(worker, targets, permit=permit)
    if permit is not None:
        permit.expect(targets)
    return targets


def _checked_groups(worker, groups, memories, device_ids):
    """Check all receivers together before any group's tables are uploaded."""
    checked, reads, writes = [], [], []
    for group in groups:
        sources = tuple(group["sources"])
        receivers = tuple(group["receivers"])
        if not sources or not receivers:
            raise ValueError("native exchange requires ordered sources and receiver bindings")
        source_consumers = [set() for _ in sources]
        for rank, reference, destination, data in receivers:
            spans = _receiver_reads(group, sources, rank, reference, destination, data, memories, device_ids)
            total = 0
            for source, start, count in spans:
                source_consumers[source].add(destination.device_id)
                reads.append((sources[source], start, count))
                total += count
            if group["kind"] == "segments":
                writes.extend((destination, to, count) for _, _, to, count in data)
            elif total:
                writes.append((destination, 0, total))
        checked.append((group, sources, receivers, source_consumers))
    reject_source_destination_overlaps(reads, writes)
    return checked, _targets(worker, writes)


def prepare(
    worker,
    groups,
    memories,
    *,
    device_ids=(0,),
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
    devices = tuple(device_ids)
    if (
        global_offset < 0
        or global_offset % 64
        or group_base not in (0, 4)
        or not memories
        or len(memories) != len(devices)
        or len(set(devices)) != len(devices)
    ):
        raise ValueError("native exchange requires aligned storage, matching Devices and one four-lane Group range")
    publications = []
    gathers = []
    cursor = global_offset
    bindings = []
    checked, targets = _checked_groups(worker, groups, memories, device_ids)
    uploads = Uploads(worker, memories, device_ids)
    for group, sources, receivers, source_consumers in checked:
        peers = bind_peers(
            worker,
            sources,
            memories,
            consumer_devices=device_ids,
            global_offset=cursor,
            device_ids=device_ids,
            consumer_devices_by_source=source_consumers,
            _pending=uploads,
        )
        bindings.append(peers)
        cursor = peers.next_global_offset
        phase, cursor = _publications(uploads, sources, peers, memories, cursor)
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
            uploads.add(upload, address, payload)
            metadata = address.tensor(shapes=(len(payload),), dtype=DataType.UINT8)
            gathers.append(
                (
                    child,
                    (
                        reference.tensor(),
                        destination.tensor(),
                        peers.endpoints[child],
                        metadata,
                        destination.core,
                    ),
                )
            )
    if local_barriers:
        locations = [(child, operation[-1]) for child, operation in gathers]
        if len(set(locations)) != len(locations):
            raise ValueError("one local barrier cohort cannot bind two logical receivers to the same physical Core")
    plan = Plan(
        _group(publications),
        _group(gathers),
        cursor,
        group_base,
        local_barriers,
        bindings=tuple(bindings),
        worker=worker,
        writes=targets,
        kernel_id=kernel_id,
    )
    uploads.initialize()
    return plan


@dataclass
class RegionPlan(Plan):
    members: int
    receivers: tuple

    def _arguments(self):
        return super()._arguments(), self.members, self.receivers

    @property
    def region_binding(self):
        return self.bindings[0]


def prepare_regions(  # noqa: PLR0912,PLR0913
    worker,
    regions,
    receivers,
    memories,
    *,
    members,
    device_ids=(0,),
    global_offset,
    group_base=0,
    local_barriers=True,
    kernel_id=120,
    permit=None,
    _pending=None,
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
    if not devices or len(memories) != len(devices) or len(set(devices)) != len(devices):
        raise ValueError("native region exchange requires distinct Devices matching memory views")
    if not regions or group_base not in (0, 4) or global_offset < 0 or global_offset % 64:
        raise ValueError("region gather requires bounded regions and an aligned Group range")
    if len(receivers) != members or {rank for rank, _, _, _ in receivers} != set(range(members)):
        raise ValueError("region gather must retain every original logical member, including empty owners")
    canonical = []
    source_aliases = []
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
                    # A window and an allocation can share a table row but have independent lifetimes.
                    if old.endpoint.address.identity != region.endpoint.address.identity:
                        source_aliases.append(region.endpoint)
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
    reads, writes = [], []
    locations = []
    for rank, reference, destination, data in receivers:
        if (reference.child, reference.core, reference.device_id) != (
            destination.child,
            destination.core,
            destination.device_id,
        ):
            raise ValueError("region gather receiver/reference ownership differs")
        if destination.device_id != devices[destination.child]:
            raise ValueError("receiver physical Device differs from the selected Device")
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
            region = regions[selected]
            reads.append((region.endpoint, start - region.offset, count))
            writes.append((destination, to, count))
    reject_source_destination_overlaps(reads, writes)
    targets = _targets(worker, writes, permit)
    if local_barriers and len(set(locations)) != len(locations):
        raise ValueError("logical members cannot share a physical barrier participant")
    uploads = _pending if _pending is not None else Uploads(worker, memories, device_ids)
    binding = peer_binding.prepare_regions(
        worker,
        regions,
        memories,
        members=members,
        consumer_devices_by_region=readers,
        source_aliases=source_aliases,
        _pending=uploads,
        device_ids=devices,
        global_offset=global_offset,
    )
    cursor = binding.next_global_offset
    publications = []
    gathers = []
    for region, slots in zip(regions, binding.publications, strict=True):
        if slots is None:
            continue
        source = region.endpoint
        payload = struct.pack("<8I", 0, members, region.member, 0, source.nbytes, 0, 0, source.nbytes)
        address = memories[source.child].get_base_addr(memory="global") + cursor
        cursor += 64
        uploads.add(upload, address, payload)
        config = address.tensor(shapes=(32,), dtype=DataType.UINT8)
        publications.append(
            (
                source.child,
                (
                    source.tensor(),
                    slots[source.child].tensor(shapes=(source.nbytes,), dtype=DataType.UINT8),
                    binding.tables[source.child],
                    config,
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
        uploads.add(upload, address, payload)
        config = address.tensor(shapes=(len(payload),), dtype=DataType.UINT8)
        gathers.append(
            (
                child,
                (
                    reference.tensor(),
                    destination.tensor(),
                    binding.tables[child],
                    config,
                    destination.core,
                ),
            )
        )
    plan = RegionPlan(
        _group(publications),
        _group(gathers),
        cursor,
        group_base,
        local_barriers,
        members,
        receivers,
        bindings=(binding,),
        worker=worker,
        writes=targets,
        permit=permit,
        kernel_id=kernel_id,
    )
    if _pending is None:
        uploads.initialize()
    return plan


def prepare_strided_rows(
    worker, sources, destinations, memories, *, rows, width, device_ids, global_offset, _pending=None
):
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
        worker,
        regions,
        receivers,
        memories,
        members=len(receivers),
        device_ids=device_ids,
        global_offset=global_offset,
        _pending=_pending,
    )
