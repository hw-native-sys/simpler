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
PTO movement remains in tensor_transfer.cpp and peer.copy_bytes. Cross-Device
sources are published once to shared home GM and reused only after every
consumer completion. No Worker lifecycle or payload arithmetic lives here.
"""

import struct
from dataclasses import dataclass
from pathlib import Path

from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable, DataType, TaskArgs, TensorArgType, get_element_size

from simpler_setup.kernel_compiler import KernelCompiler

MAX_BATCH = 80
OBSERVATION_BYTES = 256
HEADER_BYTES = 32
ROUTE_BYTES = 56


@dataclass(frozen=True)
class Endpoint:
    address: object
    nbytes: int
    child: int
    core: int
    device_id: int

    def __post_init__(self):
        if not 0 <= self.child < 4 or not 0 <= self.core < 32 or self.nbytes <= 0 or self.nbytes > self.address.nbytes:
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
                    signature=[direction for _ in range(count) for direction in (D.IN, D.INOUT, D.INOUT)]
                    + [D.SCALAR] * 10,
                    func_name="aicpu_orchestration_entry",
                    config_name="aicpu_orchestration_config",
                    binary=self.orchestration,
                    children=[(120, self.core)],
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
        signature=[D.IN, D.INOUT, D.INOUT, D.SCALAR],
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
    observations: tuple

    @property
    def counts(self):
        return {
            len(batch)
            for phase in (self.publications, self.consumptions)
            for group in phase
            for batch in group.values()
        }

    def verify(self, worker):
        """Check executed source addresses after all returned consumers complete.

        Records contain only bounded transport metadata. No application values
        or complete memory-access stream are collected.
        """
        checked = {"publication_pe_spans": 0, "local_sram_pe_spans": 0, "foreign_gm_pe_spans": 0}
        payload = dict(publication_payload_bytes=0, target_payload_bytes=0, foreign_payload_bytes=0)
        for record in self.observations:
            host = worker.create_buffer(OBSERVATION_BYTES)
            try:
                worker.copy_from(host, record["address"])
                raw = bytes(host.shm.buf)
            finally:
                worker.release_buffer(host)
            for pe in range(4):
                base, extent, relative, address, nbytes, device, core, consumer, foreign = struct.unpack_from(
                    "<5Q4I", raw, HEADER_BYTES + pe * ROUTE_BYTES
                )
                first, last = record["nbytes"] * pe // 4, record["nbytes"] * (pe + 1) // 4
                expected = (
                    record["source_sram"],
                    record["nbytes"],
                    first,
                    record["read_base"] + first,
                    last - first,
                    record["source_device"],
                    record["source_core"],
                    record["consumer_device"],
                    int(record["phase"] == 1 and record["source_device"] != record["consumer_device"]),
                )
                observed = (base, extent, relative, address, nbytes, device, core, consumer, foreign)
                if observed != expected:
                    raise AssertionError(
                        f"executed resident route differs from bound endpoint: {observed} != {expected}"
                    )
                if record["phase"] == 0:
                    payload["publication_payload_bytes"] += nbytes
                else:
                    payload["target_payload_bytes"] += nbytes
                    if foreign:
                        payload["foreign_payload_bytes"] += nbytes
                if nbytes:
                    key = (
                        "publication_pe_spans"
                        if record["phase"] == 0
                        else ("foreign_gm_pe_spans" if foreign else "local_sram_pe_spans")
                    )
                    checked[key] += 1
        return dict(
            operations=len(self.observations),
            **checked,
            **payload,
            aligned_publication_bytes=sum((r["nbytes"] + 63) // 64 * 64 for r in self.observations if r["phase"] == 0),
            diagnostic_bytes=len(self.observations) * OBSERVATION_BYTES,
            dispatch_groups=len(self.publications) + len(self.consumptions),
        )

    def _launch_groups(self, orch, handles, groups, config, phase, dependencies):
        completions = []
        for group in groups:
            args, workers, count_handles = [], [], []
            for child, batch in sorted(group.items()):
                invocation = TaskArgs()
                cores = [0] * 8
                for index, (source, target, core, observation) in enumerate(batch):
                    invocation.add_tensor(source, TensorArgType.INPUT)
                    invocation.add_tensor(target, TensorArgType.INOUT)
                    invocation.add_tensor(observation, TensorArgType.INOUT)
                    cores[index // 12] |= core << (5 * (index % 12))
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


def prepare(worker, edges, memories, *, global_offset, device_ids=(0, 1, 2, 3)):
    """Prepare bounded descriptor metadata before orchestration starts.

    The caller reserves the home-GM interval [global_offset,next_global_offset).
    Span/placement metadata travels as ordinary arguments. Each transport
    operation also owns 256 bytes of home-GM diagnostic metadata. Distinct Plans
    reserve disjoint intervals. Reuse waits for every consumer completion.
    """
    if global_offset < 0 or global_offset % 64 or len(memories) != 4:
        raise ValueError("resident transfer requires four home-GM views and aligned storage")
    devices = tuple(device_ids)
    if len(devices) != 4 or len(set(devices)) != 4 or len({device // 4 for device in devices}) != 1:
        raise ValueError("resident transfers require four Devices in one shared home-GM domain")
    publications, consumptions = {}, {}
    observations = []
    snapshots = {}
    cursor = global_offset
    windows = {}

    def operation(read, write, issuer, origin, consumer, phase, *, read_base=None):
        nonlocal cursor
        storage = memories[issuer.child].get_base_addr(memory="global") + cursor
        cursor += OBSERVATION_BYTES
        header = struct.pack(
            "<QQIIII",
            origin.address.base,
            origin.nbytes,
            origin.device_id,
            origin.core,
            consumer.device_id,
            phase,
        )
        host = worker.create_buffer(OBSERVATION_BYTES)
        try:
            host.shm.buf[:] = header + bytes(OBSERVATION_BYTES - HEADER_BYTES)
            worker.copy_to(storage, host)
        finally:
            worker.release_buffer(host)
        observations.append(
            dict(
                address=storage,
                phase=phase,
                source_sram=origin.address.base,
                nbytes=origin.nbytes,
                read_base=origin.address.base if read_base is None else read_base,
                source_device=origin.device_id,
                source_core=origin.core,
                consumer_device=consumer.device_id,
            )
        )
        diagnostic = storage.tensor(shapes=(OBSERVATION_BYTES,), dtype=DataType.UINT8)
        return read, write, issuer.core, diagnostic

    for edge in edges:
        source, target = edge.source, edge.target
        if source.device_id != devices[source.child] or target.device_id != devices[target.child]:
            raise ValueError("endpoint physical Device differs from its L3 child binding")
        for endpoint in (source, target):
            location = (endpoint.child, endpoint.core)
            if location not in windows:
                windows[location] = memories[endpoint.child].get_base_addr(coreid=endpoint.core)
            window = windows[location]
            relative = endpoint.address.base - window.base
            if relative < 0 or relative > window.nbytes or endpoint.nbytes > window.nbytes - relative:
                raise ValueError("resident endpoint address is outside its declared Core application SRAM")
        if source.child == target.child:
            consumptions.setdefault(target.child, []).append(
                operation(source.tensor(), target.tensor(), target, source, target, 1)
            )
            continue
        key = (source.child, source.core, source.address.base, source.nbytes)
        if key not in snapshots:
            offset = cursor
            cursor += (source.nbytes + 63) // 64 * 64
            addresses = tuple(memory.get_base_addr(memory="global") + offset for memory in memories)
            slots = tuple(address.tensor(shapes=(source.nbytes,), dtype=DataType.UINT8) for address in addresses)
            snapshots[key] = slots, addresses
            publications.setdefault(source.child, []).append(
                operation(source.tensor(), slots[source.child], source, source, source, 0)
            )
        slots, addresses = snapshots[key]
        consumptions.setdefault(target.child, []).append(
            operation(
                slots[target.child], target.tensor(), target, source, target, 1, read_base=addresses[target.child].base
            )
        )
    return Plan(_groups(publications), _groups(consumptions), cursor, tuple(observations))
