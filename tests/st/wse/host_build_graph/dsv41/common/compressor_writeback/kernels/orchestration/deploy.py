# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Compose compression, K projection, cache replication, probes and optional scoring in one batch."""

from contextlib import ExitStack
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
from simpler.task_interface import TaskArgs, TensorArgType

from .....operators.c1_compressor.kernels.orchestration import deploy as c1
from .....operators.c2_compressor.kernels.orchestration import deploy as c2
from .....operators.k.kernels.orchestration import deploy as key
from .....operators.retrieval.kernels.orchestration import deploy as retrieval
from .....operators.retrieval.kernels.orchestration.layout import partition
from .... import fixed_global_regions as storage
from .... import host_binding, indexer_qw, indexer_runtime
from ....deployment import LI_GROUPS, allocate_frames
from ....index_cache_binding import index_target_spans
from ....orchestration.native_arguments import NativeBindings
from ....peer_binding import prepare_sram_peers
from ....tensor_transfer import Endpoint
from ....topology import CORES, physical_core_id
from .cache import Cache


@dataclass(frozen=True)
class Probe:
    start: int
    rows: int
    targets: tuple
    writers: dict
    directory: Endpoint
    result: Endpoint
    arguments: tuple
    image: storage.Image


def _address(batch, memories, devices, site, size):
    child, core = site
    if child != 0 or len(memories) != 1 or len(devices) != 1:
        raise ValueError("single-device writeback address requires the selected Device")
    allocations, _ = allocate_frames(batch, (core,), size)
    return Endpoint(allocations[0], size, 0, core, devices[0])


def _view(batch, endpoint):
    return batch.view(endpoint.tensor(), child=endpoint.child, core=endpoint.core, address=endpoint.address)


def _pages(table, start, rows):
    return int(table[start // 128]) | int(table[(start + rows - 1) // 128]) << 32


def _probe(batch, memories, cache, producer, start, site):
    index, devices = cache.index, cache.devices
    rows = producer.rows
    spans = index_target_spans(batch.worker, index, start, rows)
    if len(spans) != rows or any(len(part) != 32 for part in spans):
        raise ValueError("one cache probe must read the eight full split and combined replicas")
    if producer.targets and producer.targets != spans:
        raise ValueError("K and the cache reader disagree on the physical slots")
    records = producer.outputs["records"]
    area = _address(batch, memories, devices, site, 32 * 40 + 16 * 68)
    directory = area.slice(0, 32 * 40)
    tables = [directory]
    result = area.slice(32 * 40, 16 * 68)
    batch.output(_view(batch, result))
    prepare_sram_peers(
        batch,
        name="published cache rows",
        sources=tuple(_view(batch, e) for e in spans[-1]),
        targets=(_view(batch, directory),),
    )
    by_site = {x: owner for owner, x in index["split_k"]["owner_placement"].items()}
    if len(by_site) != 8:
        raise ValueError("K records require eight distinct cache owners")
    writers = {}

    task = TaskArgs()
    entries = []
    if not producer.targets:
        # The observer consumes its two fields after all writer fields.
        for here in sorted(by_site, key=lambda candidate: (candidate == site, candidate)):
            local = here == (records.child, records.core)
            if local:
                source = records
            else:
                source = _address(batch, memories, devices, here, 40)
                tables.append(source)
                prepare_sram_peers(
                    batch,
                    name="ordered K records",
                    sources=(_view(batch, records),),
                    targets=(_view(batch, source),),
                )
            writers[here] = source
            task.add_tensor(source.tensor(), TensorArgType.INPUT)
            for name in ("split_k", "split_s", "combined_k"):
                task.add_tensor(index[name]["pending"][by_site[here]].tensor, TensorArgType.INOUT)
            entries.append(here[1] | (int(local) << 8))
    task.add_tensor(directory.tensor(), TensorArgType.INPUT)
    task.add_tensor(result.tensor(), TensorArgType.INOUT)
    cores = tuple(physical_core_id(i) for i in range(CORES))
    frames, _ = allocate_frames(batch, cores, 5120)
    for core, addr in zip(cores, frames, strict=True):
        ep = Endpoint(addr, 5120, 0, core, devices[0])
        batch.workspace(_view(batch, ep), data=0)
        task.add_tensor(ep.tensor(), TensorArgType.INOUT)
    for value in (
        0 if producer.targets else rows,
        start % 128,
        _pages(index["split_table"], start, rows),
        _pages(index["combined_table"], start, rows),
        site[1],
        *entries,
    ):
        task.add_scalar(value)
    image = indexer_runtime.read_image(batch, operands=tables)
    return Probe(start, rows, spans, writers, directory, result, (task,), image)


def _prepare_scan(batch, inputs, scope, cache):
    devices = cache.devices
    start = inputs["batches"][0]["start"]
    qw = indexer_qw.prepare_host(
        batch, inputs["query"], fused_q=True, device_ids=devices, scope_owners=scope, group_ids=(3, 4)
    )
    slots = tuple(tuple((0, physical_core_id(scope[owner])) for owner in group) for group in LI_GROUPS)
    receivers = tuple(
        tuple(core for token in range(2 * panel, 2 * panel + 2) for _, core in slots[token][:10]) for panel in range(4)
    )
    rows = tuple(tuple(f.rows for f in partition((start + t + 1) // 2)) for t in range(8))
    layout = SimpleNamespace(
        start=start,
        slots=slots,
        sites=slots,
        rows=rows,
        merges=tuple(row[0] for row in slots),
        cache_sites=frozenset(cache.index["split_k"]["owner_placement"].values()),
        receivers=receivers,
    )

    def active(views):
        return {name: {k: v for k, v in views[name].items() if rows[k[0]][k[1]]} for name in ("scan_q", "scan_weights")}

    projection = retrieval.Projection(batch, layout, active(qw.scan_operands))
    parameters = dict(
        active(qw.scan_inputs),
        query_rows=1,
        ratio=2,
        start=start,
        core_ids=tuple(physical_core_id(owner) for owner in scope),
        main_cache=cache.main,
        index_cache=cache.index,
        observe_scores=True,
    )
    planned = retrieval.plan_scan(
        batch.worker, parameters, mode=retrieval.RetrievalMode.C2, device_ids=devices, projection=projection
    )
    return qw, retrieval.prepare(batch, planned)


def _keys(batch, inputs, cache, rows, members, owner, cores):
    stages = []
    # K132 writes all eight replicas in place or K62 publishes the complete set before probing.
    replicas = set(cache.index["split_k"]["owner_placement"].values())
    in_place = rows == 4 and replicas == {(0, core) for core in cores}
    for data in inputs["batches"]:
        if rows == 8:
            values = {name: value for name, value in inputs["k"].items() if name != "x"}
        else:
            values = key.index_key_arguments(
                (*inputs["key_parameters"], data["rotation"]), indexer_qw.index_transform_operand({}), rows=rows
            )
        if "latent" in inputs:
            values["x"] = indexer_qw.bf16(inputs["latent"])
        else:
            values["prefix_rows"] = rows
        if in_place:
            values["index_cache"] = cache.index
            values["publish_delay_iters"] = inputs.get("publish_delay_iters", 0)
        start = data["start"] // (8 // rows)
        values.update(start=start, kernel_id=132, group_id=0, k_members=members, k_owner=owner, observe_input=True)
        selected = (*cores, *(physical_core_id(i) for i in range(CORES) if physical_core_id(i) not in cores))
        stages.append(key.prepare(batch, values, device_ids=cache.devices, placement=selected))
    return tuple(stages)


def _compress(batch, inputs, cache, rows, scope, keys):
    if "latent" in inputs:
        return None
    batches = inputs["batches"]
    rotation = np.concatenate([b["rotation"] for b in batches])
    targets = tuple(v for k in keys for v in k.prefix)
    values = dict(start=batches[0]["start"], main_cache=cache.main)
    if rows == 8:
        values.update(batches=tuple(b["x"] for b in batches), wk=inputs["wk"], gamma=inputs["gamma"], rotation=rotation)
        return c1.prepare(batch, values, device_ids=cache.devices, targets=targets)
    values["x"] = batches[0]["x"]
    if len(batches) == 2:
        values["following"] = batches[1]["x"]
    slots = {owner: i for i, owner in enumerate(sorted(scope[:80]))}
    members = tuple(slots[owner] for owner in scope[:80])
    values.update(inputs["compressor"], main_rotation=rotation)
    return c2.prepare(batch, values, device_ids=cache.devices, members=members, targets=targets)


def check_disjoint(memories, devices, normalized, destinations):
    """Packed K inputs and all K scratch are disjoint from the observable normalized rows."""
    host_binding.validate(
        memories,
        devices,
        live=[(f"normalized[{r}]", source) for r, source in enumerate(normalized)],
        writes=[(f"K[{i}]", target) for i, target in enumerate(destinations)],
    )


def _check_compression(compressor, keys, memories, devices):
    if compressor is None:
        if any(k.prefix for k in keys):
            raise ValueError("a direct K input must not claim a pending compression")
        return
    compressor.validate()
    for n, stage in enumerate(keys):
        prefix = f"k_prefix{n}" if stage.rows == 8 else ("latent", "following")[n]
        for r, target in enumerate(stage.prefix):
            src = compressor.fields[r, prefix]
            if (
                (src.child, src.core, src.device_id, src.nbytes)
                != (target.child, target.core, target.device, target.nbytes)
                or src.address.identity != target.address.identity
                or src.address.base != target.base
            ):
                raise ValueError("K must consume the ordered prefix of its actual compressor")
        if stage.rows == 8:
            normalized = tuple(compressor.fields[r, f"row{n}"] for r in range(8))
            check_disjoint(memories, devices, normalized, (*stage.frames, *stage.outputs["input_k64"]))


def _seal(batch, cache, compressor, keys, probes, qw, scan):
    native = NativeBindings(batch.worker, cache.devices, core_ids=tuple(physical_core_id(o) for o in range(CORES)))
    native.bind_operands(batch, cache.operands())
    pool = TaskArgs()
    if compressor is not None:
        homes = cache.main["pool"]["home_tensors"]
        native.bind_home(batch, homes, writer_children=(0,))
        pool.add_tensor(homes[0], TensorArgType.INOUT)
        pool.add_scalar(keys[0].rows)
    native.add("pool", (pool,))
    native.add("compressor", TaskArgs() if compressor is None else compressor.arguments)
    for i, prefix in enumerate(("", "next_")):
        native.add(prefix + "key", (keys[i].arguments if i < len(keys) else TaskArgs(),))
        native.add(prefix + "probe", probes[i].arguments if i < len(probes) else (TaskArgs(),))
    projected = qw.arguments if qw is not None else {}
    native.add("idx_weights", projected.get("idx_weights", (TaskArgs(),)))
    native.add("idx_qblock", projected.get("idx_qblock", TaskArgs()))
    native.add("idx_postblock", projected.get("idx_postblock", TaskArgs()))
    native.add("scan", scan.task_args if scan is not None else TaskArgs())
    return native, native.seal(batch, reader_children=() if compressor is not None else None)


@dataclass
class Binding:
    batch: object
    cache: Cache
    compressor: object
    keys: tuple
    probes: tuple
    projection: object
    scan: object
    bindings: NativeBindings
    tasks: tuple
    handle: object = None
    registration: object = None
    completion: object = None
    images: tuple = field(init=False)
    readers: ExitStack = field(init=False, default_factory=ExitStack)

    def __post_init__(self):
        self.images = self._inputs()
        self.batch.callback(self.readers.close)

    def _inputs(self):
        projected = () if self.projection is None else (self.projection.image, self.projection.delivery.image)
        return tuple(stage.image for stage in (*self.keys, *self.probes)) + projected

    def validate(self):
        if self.handle is not self.registration or self.completion is not self.cache.run:
            raise ValueError("cache registration or completion no longer belongs to this invocation")
        if self.images != self._inputs():
            raise ValueError("cache writeback inputs changed after preparation")
        for probe in self.probes:
            probe.image.require(self.batch.worker, 0)
        devices = self.cache.devices
        self.bindings.require_live(self.batch, self.tasks)
        self.cache.validate()
        _check_compression(self.compressor, self.keys, (self.bindings.memory,), devices)
        for stage in self.keys:
            stage.validate()
        if self.scan is not None:
            self.projection.validate()
            self.scan.validate()


def prepare(batch, inputs, *, device_ids, rows, scope, replicas, probe, k_members, k_owner):
    devices = tuple(device_ids)
    memories = (batch.worker.device_memory(),)
    if (
        rows not in (4, 8)
        or len(scope) != 120
        or any(type(o) is not int for o in scope)
        or set(scope) != set(range(120))
    ):
        raise ValueError("cache writeback requires a permutation of the 120 physical owners")
    if len(inputs["batches"]) not in (1, 2) or len(k_members) != 8 or k_owner not in k_members:
        raise ValueError("cache writeback requires one or two batches and eight ordered K members")
    start = inputs["batches"][0]["start"]
    if any(batch_input["start"] != start + 8 * i for i, batch_input in enumerate(inputs["batches"])):
        raise ValueError("cache updates must describe successive token positions")
    sites = {block: (0, physical_core_id(scope[block])) for block in replicas}
    cores = list(range(8))
    if rows == 8:
        # A local replica can read the original K records on their own producer Core.
        owner = k_members.index(k_owner)
        local = next((core for child, core in sites.values() if not child and core < 20), None)
        if local is not None:
            if local in cores:
                cores[cores.index(local)] = cores[owner]
            cores[owner] = local
    main_sites = {r: (0, cores[r]) for r in range(rows)}
    cache = Cache(
        batch,
        inputs,
        devices,
        main_sites,
        sites,
        main_writer="latent" not in inputs,
        pool_offset=0x100000 if rows == 8 else 0,
    )
    keys = _keys(batch, inputs, cache, rows, k_members, k_owner, tuple(cores))
    compressor = _compress(batch, inputs, cache, rows, scope, keys)
    _check_compression(compressor, keys, memories, devices)
    probes = tuple(
        _probe(batch, memories, cache, stage, data["start"] // (8 // rows), (0, physical_core_id(scope[probe])))
        for stage, data in zip(keys, inputs["batches"], strict=True)
    )
    cache.declare(compressor, probes)
    projection, scan = _prepare_scan(batch, inputs, scope, cache) if "query" in inputs else (None, None)
    native, tasks = _seal(batch, cache, compressor, keys, probes, projection, scan)
    result = Binding(batch, cache, compressor, keys, probes, projection, scan, native, tasks)
    result.validate()
    return result
