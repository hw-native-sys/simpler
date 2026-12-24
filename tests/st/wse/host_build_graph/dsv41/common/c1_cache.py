# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Native resident bindings for the source C1/C2 main and index page layouts."""

import hashlib
from dataclasses import dataclass, replace

import numpy as np
from simpler.task_interface import DataType

from . import fixed_global_regions as storage
from .deployment import require_die
from .exchange.native import upload
from .tensor_transfer import Endpoint

PAGE_ROWS = 128
INDEX_LAYOUTS = {
    "split_k": (("position", "byte"), 64),
    "split_s": (("position", "byte"), 4),
    "combined_k": (("group", "byte"), 544),
}


def _cache_sizes(inputs):
    sp, cp = inputs["index"]["history"][:2]
    sparse = inputs["attention"]
    return dict(
        split_k=128 * len(sp) * 64,
        split_s=128 * len(sp) * 4,
        combined_k=16 * len(cp) * 544,
        main_pages=np.asarray(sparse["table"]).size * 4,
        split_pages=len(sp) * 4,
        combined_pages=len(cp) * 4,
    )


def allocate_cache(worker, inputs, memory, main, index, reader, stack):
    """Keep each bounded SRAM allocation with the reader that owns its lifetime."""
    fields = {}
    for name, size in _cache_sizes(inputs).items():
        pages = name == "main_pages"
        cores = tuple(range(8 // inputs["options"]["index_ratio"] if pages else 8))
        addresses = memory.alloc_local(cores, shape=(size,), dtype=DataType.UINT8)
        (reader if pages else stack).callback(memory.free_local, addresses)
        storage.allocated(worker, addresses)
        fields[name] = dict(zip(cores, addresses, strict=True))
        target = main if pages else index
        target.extend(storage.region(name, address, size) for address in addresses)
    return fields


def _page_table(table, slots):
    table = np.asarray(table)
    if (
        table.ndim != 1
        or not table.size
        or table.dtype.kind not in "iu"
        or np.any(table < 0)
        or np.any(table >= (slots + PAGE_ROWS - 1) // PAGE_ROWS)
    ):
        raise ValueError("invalid cache page table for the target capacity")
    return table.astype("<u4", copy=True)


def cache_slots(table, slots, start, rows):
    """Validate the logical range and return the mapped physical slots."""
    if type(start) is not int or rows < 0 or not 0 <= start <= 131072 - rows:
        raise ValueError("cache range must fit in the 128K context")
    pos = np.arange(start, start + rows, dtype="int64")
    pages = pos // PAGE_ROWS
    if len(pages) and pages[-1] >= len(table):
        raise ValueError("cache page table is too short for this batch")
    mapped = PAGE_ROWS * table[pages].astype("int64") + pos % PAGE_ROWS
    if np.any(mapped < 0) or np.any(mapped >= slots):
        raise ValueError("cache batch exceeds the target capacity")
    return mapped


@dataclass(frozen=True)
class ReplicaImage:
    """The successful publisher owns the ordered image, including any subsequent K writes."""

    worker: object
    devices: tuple
    endpoints: tuple
    shape: tuple
    dtype: str
    content: bytes
    batch: object
    generation: storage.Image | None

    def verify(self, worker, devices, binding, *, words=None, batch=None):
        if self.worker is not worker or self.devices != tuple(devices):
            raise ValueError("cache replica belongs to another Worker or mapping")
        if self.generation is None or (self.batch is not None and self.batch is not batch):
            raise ValueError("cache initialization belongs to a different batch")
        self.generation.require(worker, self.generation.revision, batch=batch)
        ranks = tuple(rank for rank, _ in self.endpoints)
        if (
            binding["worker"] is not worker
            or tuple(binding["device_ids"]) != self.devices
            or tuple(binding["owners"]) != ranks
            or any(
                set(binding[name]) != set(ranks) for name in ("owner_placement", "endpoints", "tensors", "addresses")
            )
        ):
            raise ValueError("cache replica ownership changed")
        if tuple(binding["shape"]) != self.shape or binding["dtype"] != self.dtype:
            raise ValueError("cache replica representation changed")
        if words is not None and (self.dtype != "u32" or self.content != np.asarray(words, "<u4").tobytes()):
            raise ValueError("cache page table differs from the initialized replica")
        dtype = DataType.UINT32 if self.dtype == "u32" else DataType.UINT8
        for rank, original in self.endpoints:
            endpoint = binding["endpoints"][rank]
            if (
                endpoint is not original
                or (endpoint.child, endpoint.core, endpoint.device_id, endpoint.nbytes)
                != (original.child, original.core, original.device_id, original.nbytes)
                or endpoint.address.identity != original.address.identity
                or endpoint.address.base != original.address.base
                or binding["owner_placement"][rank] != (endpoint.child, endpoint.core)
                or binding["addresses"][rank].identity != endpoint.address.identity
                or binding["addresses"][rank].base != endpoint.address.base
                or binding["tensors"][rank] != original.tensor(shapes=self.shape, dtype=dtype)
            ):
                raise ValueError("cache replica lost its producer allocation")


def _initialize(worker, copies, *, batch, permit, pool=None):
    """Validate every owner before recording any writes, including delayed GM."""
    ranges = [storage.region("cache", address, len(data)) for address, data, _ in copies]
    all_targets = ranges if pool is None else [pool[0], *ranges]
    storage.preflight(worker, all_targets, permit=permit, disjoint=True)
    if permit is not None:
        permit.expect(all_targets)
    if batch is None and pool is not None:
        upload(worker, pool[1], pool[2], permit=permit)
    for address, data, view in copies:
        if batch is None:
            upload(worker, address, data, permit=permit)
        else:
            batch.input(view, data=data)
    if batch is None:
        return storage.Image(worker, all_targets)
    return storage.Image(worker, ranges, batch=batch, deferred=pool[0] if pool is not None else None)


def _cache_memories(worker, device_ids):
    if len(device_ids) == 1:
        return (worker.device_memory(),)
    return require_die(worker, device_ids)


def _cache_placement(memories, device_ids, owners, placement):
    if placement is None:
        placement = {owner: (owner % len(memories), owner // len(memories)) for owner in owners}
    if set(placement) != set(owners) or len(set(placement.values())) != len(owners):
        raise ValueError("cache owner placement must name each logical owner's actual child and Core")
    for child, core in placement.values():
        if not 0 <= child < len(memories):
            raise ValueError("cache owner placement must name an available child")
        memories[child].get_base_addr(coreid=core, deviceid=device_ids[child])
    return placement


def _resident(worker, memories, device_ids, owners, offset, axes, data, *, copies, owner_placement=None, batch=None):
    """Bind an ordinary native SRAM Tensor at each explicitly selected owner."""

    values = np.ascontiguousarray(data)
    dtype = "u32" if values.dtype == np.dtype("<u4") else "u8"
    native = DataType.UINT32 if dtype == "u32" else DataType.UINT8
    placement = _cache_placement(memories, device_ids, owners, owner_placement)
    if isinstance(offset, dict):
        addresses = {owner: offset[owner] for owner in owners}
    else:
        addresses = {
            owner: memories[placement[owner][0]].get_base_addr(coreid=placement[owner][1]) + offset for owner in owners
        }
    payload = values.tobytes()
    pending = {}
    for rank, address in addresses.items():
        view = None
        if batch is not None:
            child, core = placement[rank]
            view = batch.view(address.tensor(values.shape, native), child=child, core=core, address=address)
            pending[rank] = view
        copies.append((address, payload, view))
    result = dict(
        worker=worker,
        device_ids=tuple(device_ids),
        owners=tuple(owners),
        owner_placement=dict(placement),
        axes=axes,
        memory="sram",
        shape=values.shape,
        dtype=dtype,
        addresses=addresses,
        nbytes=values.nbytes,
        endpoints={
            owner: Endpoint(address, values.nbytes, *placement[owner], int(device_ids[placement[owner][0]]))
            for owner, address in addresses.items()
        },
        tensors={owner: address.tensor(shapes=values.shape, dtype=native) for owner, address in addresses.items()},
        pending=pending,
    )
    result["image"] = ReplicaImage(
        worker,
        tuple(device_ids),
        tuple(result["endpoints"].items()),
        values.shape,
        dtype,
        payload if dtype == "u32" else hashlib.sha256(payload).digest(),
        batch,
        None,
    )
    return result


@dataclass(frozen=True)
class MainInitialization:
    worker: object
    batch: object
    copies: tuple
    result: dict
    pool: tuple


def bind_main_cache(
    worker,
    pool,
    table,
    *,
    owners,
    offset,
    page_offset,
    device_ids=(0, 1, 2, 3),
    owner_placement=None,
    batch=None,
    permit=None,
):
    plan = plan_main_cache(
        worker,
        pool,
        table,
        owners=owners,
        offset=offset,
        page_offset=page_offset,
        device_ids=device_ids,
        owner_placement=owner_placement,
        batch=batch,
    )
    current = _initialize(worker, plan.copies, batch=batch, permit=permit, pool=plan.pool)
    pages = plan.result["pages"]
    pages["image"] = replace(pages["image"], generation=current)
    plan.result["pool"]["generation"] = current
    return plan.result


def plan_main_cache(
    worker,
    pool,
    table,
    *,
    owners,
    offset,
    page_offset,
    device_ids=(0, 1, 2, 3),
    owner_placement=None,
    batch=None,
):
    owners = tuple(owners)
    pool = np.asarray(pool)
    if pool.dtype != np.dtype("u1") or pool.ndim != 2 or pool.shape[1] != 320:
        raise ValueError("main pool must contain 320-byte records")
    table = _page_table(table, pool.shape[0])
    memories = _cache_memories(worker, device_ids)

    placement = _cache_placement(memories, device_ids, owners, owner_placement)
    addresses = {owner: memories[placement[owner][0]].get_base_addr(memory="global") + offset for owner in owners}
    if not addresses:
        raise ValueError("main cache requires at least one consumer owner")
    home_windows = tuple(memory.get_base_addr(memory="global") for memory in memories)
    if len({int(device) // 4 for device in device_ids}) != 1:
        raise ValueError("main cache home views require one shared GM domain")
    if any(offset < 0 or offset > window.nbytes or pool.nbytes > window.nbytes - offset for window in home_windows):
        raise ValueError("main cache payload exceeds a selected home GM window")
    home_tensors = tuple((window + offset).tensor(shapes=pool.shape, dtype=DataType.UINT8) for window in home_windows)
    # One payload with one canonical view per participating child.
    main_range = storage.global_region("main pool", memories, device_ids, offset, pool.nbytes)
    binding = dict(
        worker=worker,
        device_ids=tuple(device_ids),
        owners=tuple(owners),
        owner_placement=dict(placement),
        axes=("slot", "byte"),
        shape=pool.shape,
        dtype="u8",
        memory="global",
        home_tensors=home_tensors,
        global_offset=offset,
        addresses=addresses,
        nbytes=pool.nbytes,
        tensors={
            owner: address.tensor(shapes=pool.shape, dtype=DataType.UINT8) for owner, address in addresses.items()
        },
    )
    copies = []
    pages = _resident(
        worker,
        memories,
        device_ids,
        owners,
        page_offset,
        ("page",),
        table,
        copies=copies,
        owner_placement=placement,
        batch=batch,
    )
    payload = None if batch is not None else np.ascontiguousarray(pool).tobytes()
    return MainInitialization(
        worker,
        batch,
        tuple(copies),
        dict(pool=binding, pages=pages, table=table),
        (main_range, next(iter(addresses.values())), payload),
    )


def main_updates(worker, cache, devices, start, rows, *, batch=None):
    """Resolve the same GM views and page slots used by the compressor."""
    pool = cache["pool"]
    if pool["worker"] is not worker or tuple(pool["device_ids"]) != tuple(devices):
        raise ValueError("main pool belongs to another Worker or Device order")
    homes = [m.get_base_addr(memory="global") for m in _cache_memories(worker, devices)]
    offset = pool["global_offset"]
    shape = pool["shape"]
    views = tuple((h + offset).tensor(shapes=shape, dtype=DataType.UINT8) for h in homes)
    if views != tuple(pool["home_tensors"]) or tuple(shape) != (pool["nbytes"] // 320, 320):
        raise ValueError("compressor requires the original main pool")
    for owner in pool["owners"]:
        home = homes[pool["owner_placement"][owner][0]]
        addr = pool["addresses"][owner]
        if addr.identity != home.identity or addr.base != home.base + offset:
            raise ValueError("compressor main pointer differs from the bound pool")
    pages = cache["pages"]
    pages["image"].verify(worker, devices, pages, words=cache["table"], batch=batch)
    if pool["generation"] is not pages["image"].generation:
        raise ValueError("main pool and pages require the same initialization")
    slots = cache_slots(cache["table"], shape[0], start, rows)
    bases = tuple(dict.fromkeys(h.base + offset for h in homes))
    return tuple(storage.Region("compressor row", tuple(a + 320 * int(p) for a in bases), 320) for p in slots)


@dataclass(frozen=True)
class IndexInitialization:
    worker: object
    batch: object
    copies: tuple
    result: dict

    def initialize(self, *, permit=None):
        current = _initialize(self.worker, self.copies, batch=self.batch, permit=permit)
        for name in (*INDEX_LAYOUTS, "split_pages", "combined_pages"):
            field = self.result[name]
            field["image"] = replace(field["image"], generation=current)
        return self.result


def index_generation(worker, cache, *, batch=None):
    """Verify the ordered targets and both page images before an in-place K update."""
    generation = cache["split_k"]["image"].generation
    for name in (*INDEX_LAYOUTS, "split_pages", "combined_pages"):
        binding = cache[name]
        image = binding["image"]
        words = cache[name.replace("_pages", "_table")] if name.endswith("_pages") else None
        image.verify(worker, binding["device_ids"], binding, words=words, batch=batch)
        if image.generation is not generation:
            raise ValueError("mixed index cache generations")
    return generation


def bind_index_cache(
    worker,
    split_table,
    combined_table,
    *,
    owners,
    offsets,
    history=None,
    initial=None,
    batch=None,
    device_ids=(0, 1, 2, 3),
    owner_placement=None,
):
    """Bind independent fixed cache replicas in one initialization."""
    return plan_index_cache(
        worker,
        split_table,
        combined_table,
        owners=owners,
        offsets=offsets,
        history=history,
        initial=initial,
        batch=batch,
        device_ids=device_ids,
        owner_placement=owner_placement,
    ).initialize()


def plan_index_cache(
    worker,
    split_table,
    combined_table,
    *,
    owners,
    offsets,
    history=None,
    initial=None,
    batch=None,
    device_ids=(0, 1, 2, 3),
    owner_placement=None,
):
    """Validate all index layouts before the layer uploads the companion pool."""
    owners = tuple(owners)
    copies = []
    if initial is None:
        split_rows = PAGE_ROWS * np.asarray(split_table).size
        combined_rows = PAGE_ROWS * np.asarray(combined_table).size
    else:
        split_rows = np.asarray(initial["split_k"]).shape[0]
        combined_rows = 8 * np.asarray(initial["combined_k"]).shape[0]
    split_table = _page_table(split_table, split_rows)
    combined_table = _page_table(combined_table, combined_rows)
    shapes = {"split_k": (split_rows, 64), "split_s": (split_rows, 4), "combined_k": (combined_rows // 8, 544)}
    if initial is None:
        keys, scales = history
        if keys.shape != (len(keys), 64) or scales.shape != (len(keys), 4):
            raise ValueError("index history requires 64 code bytes and 4 scale bytes per row")
        split = cache_slots(split_table, split_rows, 0, len(keys))
        combined = cache_slots(combined_table, combined_rows, 0, len(keys))
        initial = {name: np.full(shape, 0xA5, "u1") for name, shape in shapes.items()}
        initial["split_k"][split] = keys
        initial["split_s"][split] = scales
        packed = initial["combined_k"]
        packed[:, :512].reshape(-1, 8, 64)[combined // 8, combined % 8] = keys
        packed[:, 512:].reshape(-1, 8, 4)[combined // 8, combined % 8] = scales
    memories = _cache_memories(worker, device_ids)
    result = dict(split_table=split_table, combined_table=combined_table)
    for name, (axes, _) in INDEX_LAYOUTS.items():
        data = np.asarray(initial[name])
        if data.shape != shapes[name] or data.dtype != np.dtype("u1"):
            raise ValueError(f"invalid index cache layout {name}")
        result[name] = _resident(
            worker,
            memories,
            device_ids,
            owners,
            offsets[name],
            axes,
            data,
            owner_placement=owner_placement,
            copies=copies,
            batch=batch,
        )
    for name, table in (("split_pages", split_table), ("combined_pages", combined_table)):
        result[name] = _resident(
            worker,
            memories,
            device_ids,
            owners,
            offsets[name],
            ("page",),
            table,
            owner_placement=owner_placement,
            copies=copies,
            batch=batch,
        )
    return IndexInitialization(worker, batch, tuple(copies), result)


def claim_cache(batch, main, index):
    """Expose pending cache views only within the planning transaction."""
    for cache, fields in ((main, ("pages",)), (index, (*INDEX_LAYOUTS, "split_pages", "combined_pages"))):
        image = storage.Image(batch.worker, _regions(cache, fields), batch=batch)
        for name in fields:
            f = cache[name]
            f["image"] = replace(f["image"], generation=image)
        if "pool" in cache:
            cache["pool"]["generation"] = image


def _regions(cache, fields):
    return tuple(
        storage.region(name, e.address, e.nbytes) for name in fields for e in cache[name]["endpoints"].values()
    )


def initial_segments(plan, targets=()):
    """Partition each initial image into immutable bytes and the exact first writes of the projection."""
    cuts = {}
    for row in targets:
        for e in row:
            cuts.setdefault((e.child, e.core), []).append((e.address.base, e.nbytes))
    for address, data, view in plan.copies:
        end = address.base + len(data)
        cursor = 0
        for first, size in sorted(cuts.get((view.child, view.core), ())):
            if not address.base <= first < end:
                continue
            pos = first - address.base
            if pos < cursor or pos + size > len(data):
                raise ValueError("K writeback targets overlap or exceed an initial index field")
            if pos > cursor:
                yield address + cursor, data[cursor:pos], view
            cursor = pos + size
        if cursor < len(data):
            yield address + cursor, data[cursor:], view


def declare_static(batch, stack, owner, parts, extra=()):
    """Register exactly the immutable intervals under one ordered writer permit."""
    regions = tuple(storage.region("initial cache bytes", addr, len(data)) for addr, data, _ in parts)
    permit = stack.enter_context(owner.writer((*regions, *extra)))
    storage.preflight(batch.worker, regions, permit=permit, disjoint=True)
    issued = storage.begin_writes(batch.worker, regions, permit=permit)
    for addr, data, v in parts:
        if v.base == addr.base and v.nbytes == len(data):
            target = v
        else:
            target = batch.view(addr.tensor((len(data),), DataType.UINT8), child=v.child, core=v.core, address=addr)
        batch.input(target, data=data)
    return permit, issued


def cache_outputs(main, index, *, page_tables=True):
    outputs = {name: index[name] for name in INDEX_LAYOUTS}
    outputs["compressed_pool"] = main["pool"]
    if page_tables:
        outputs["compressed_pages"] = main["pages"]
        outputs["combined_pages"] = index["combined_pages"]
    return outputs
