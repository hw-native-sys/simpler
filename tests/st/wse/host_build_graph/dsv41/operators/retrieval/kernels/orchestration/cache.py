# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Validation and binding for the full index replicas and host-owned fixtures."""

from contextlib import ExitStack
from dataclasses import dataclass

import numpy as np
from simpler.task_interface import DataType

from .....common import fixed_global_regions as storage
from .....common.c1_cache import bind_index_cache, bind_main_cache, cache_outputs
from .....common.tensor_transfer import Endpoint


def _validate_pages(inputs, split, combined, blocks):
    names = ("split_k", "split_s") if combined is None else ("split_k", "split_s", "combined_k")
    if "index_cache" in inputs:
        cache = inputs["index_cache"]
        shapes = {name: tuple(cache[name]["shape"]) for name in names}
    else:
        cache = inputs["read_only_cache"]
        shapes = {name: np.asarray(cache[name]).shape for name in names}
        if any(np.asarray(cache[name]).dtype != np.uint8 for name in shapes):
            raise ValueError("index cache requires byte records")
    if len(shapes["split_k"]) != 2 or shapes["split_k"][1] != 64 or shapes["split_s"] != (shapes["split_k"][0], 4):
        raise ValueError("invalid split cache shape")
    tables = [(split, shapes["split_k"][0] // 8)]
    if combined is not None:
        if len(shapes["combined_k"]) != 2 or shapes["combined_k"][1] != 544:
            raise ValueError("invalid combined cache shape")
        tables.append((combined, shapes["combined_k"][0]))
    for values, rows in tables:
        table = np.asarray(values)
        if (
            table.ndim != 1
            or table.dtype.kind not in "ui"
            or len(table) * 16 < blocks
            or np.any(table < 0)
            or np.any(table >= len(table))
        ):
            raise ValueError("invalid or short scan page table")
        block = np.arange(blocks)
        if np.any(16 * table[block // 16].astype("i8") + block % 16 >= rows):
            raise ValueError("scan page table exceeds cache capacity")


def _resident_pool_end(worker, main, pages, memories, device_ids, *, c1):
    pool = main["pool"]
    placement = pages["split_k"]["owner_placement"]
    if (
        set(placement) != set(range(8))
        or len(set(placement.values())) != 8
        or any(
            pages[name]["owner_placement"] != placement
            for name in ("split_s", "combined_k", "split_pages", "combined_pages")
        )
    ):
        raise ValueError("index cache fields must share eight owner placements")
    if c1 and main["pages"]["owner_placement"] != placement:
        raise ValueError("main and index cache must share the ordered eight-owner prefix")
    start = pool["global_offset"]
    shape = tuple(pool["shape"])
    if (
        pool["worker"] is not worker
        or tuple(pool["device_ids"]) != device_ids
        or pool["memory"] != "global"
        or type(start) is not int
        or start < 0
        or len(shape) != 2
        or shape[1] != 320
        or shape[0] <= 0
        or pool["nbytes"] != 320 * shape[0]
    ):
        raise ValueError("invalid main pool binding")
    end = start + pool["nbytes"]
    for memory, tensor in zip(memories, pool["home_tensors"], strict=True):
        window = memory.get_base_addr(memory="global")
        if end > window.nbytes or tensor != (window + start).tensor(shapes=shape, dtype=DataType.UINT8):
            raise ValueError("main pool must bind the same home GM range on every child")
    return end


def plan_cache(worker, inputs, memories, device_ids, sites, workspace_offset, history_blocks, *, batch=None):
    """Use full history bounds for addressing even when only candidate blocks are scored."""
    rescan = inputs.get("cand_pool") is not None
    live, cache_writes = [], []
    sources = {"split_k": {}, "split_s": {}}
    if "index_cache" in inputs:
        pages = inputs["index_cache"]
        sp = pages["split_table"]
        cp = None if rescan else pages["combined_table"]
        for name in ("split_k", "split_s", "combined_k", "split_pages", "combined_pages"):
            if name in pages:
                words = pages[name.replace("_pages", "_table")] if name.endswith("_pages") else None
                pages[name]["image"].verify(worker, device_ids, pages[name], words=words, batch=batch)
                live.extend(
                    (f"index_cache.{name}[{owner}]", endpoint) for owner, endpoint in pages[name]["endpoints"].items()
                )
        if not rescan:
            main = inputs["main_cache"]
            main["pages"]["image"].verify(worker, device_ids, main["pages"], words=main["table"], batch=batch)
            live.extend((f"main_pages[{owner}]", endpoint) for owner, endpoint in main["pages"]["endpoints"].items())
        for name in sources:
            sources[name] = pages[name]["endpoints"]
    else:
        sp = inputs["history"][0]
        cp = None if rescan else inputs["history"][1]
        data = inputs["read_only_cache"]
        fields = [
            ("split_k", 0x1000000, np.asarray(data["split_k"]).nbytes),
            ("split_s", 0x2000000, np.asarray(data["split_s"]).nbytes),
        ]
        if not rescan:
            fields += [
                ("combined_k", 0x2100000, np.asarray(data["combined_k"]).nbytes),
                ("main_pages", 0x3000000, np.asarray(inputs["table"]).size * 4),
                ("split_pages", 0x3001000, np.asarray(sp).size * 4),
                ("combined_pages", 0x3002000, np.asarray(cp).size * 4),
            ]
        for owner, (child, core) in enumerate(sites):
            window = memories[child].get_base_addr(coreid=core)
            for name, offset, size in fields:
                if batch is not None and rescan:
                    # A standalone reindex layer receives host replicas rather than a live L20 publication.
                    memory = memories[child]
                    addresses = memory.alloc_local((core,), shape=(size,), dtype=DataType.UINT8)
                    batch.callback(memory.free_local, addresses)
                    storage.allocated(worker, addresses)
                    endpoint = Endpoint(addresses[0], size, child, core, device_ids[child])
                    sources[name][owner] = endpoint
                    cache_writes.append((f"initialize_{name}[{owner}]", endpoint))
                    continue
                begin = workspace_offset + offset
                if begin + size > window.nbytes:
                    raise ValueError(
                        f"Retrieval {name} on Core {core} requires bytes [{begin}, {begin + size}), "
                        f"exceeding the {window.nbytes}-byte application SRAM window"
                    )
                endpoint = Endpoint(window + begin, size, child, core, device_ids[child])
                if name in sources:
                    sources[name][owner] = endpoint
                cache_writes.append((f"initialize_{name}[{owner}]", endpoint))
    _validate_pages(inputs, sp, cp, history_blocks)
    return np.require(sp, "<u4", requirements=["C", "W"]), sources, live, cache_writes


def _verify_frame(binding, batch, devices, table=None):
    image = binding["image"]
    if image.batch is not None and image.batch is not batch:
        raise ValueError("Scan cache belongs to another initialization batch")
    image.verify(batch.worker, devices, binding, words=table, batch=batch)
    if tuple(binding["owners"]) != tuple(range(8)) or binding["worker"] is not batch.worker:
        raise ValueError("Scan requires eight ordered, live cache replicas")
    for owner, endpoint in binding["endpoints"].items():
        if endpoint.nbytes != int(np.prod(binding["shape"])) * (4 if binding["dtype"] == "u32" else 1):
            raise ValueError("index cache endpoint extent differs from its bound tensor")
        if endpoint.nbytes != binding["nbytes"] or endpoint.device_id != devices[endpoint.child]:
            raise ValueError("cache extent or device differs from its producer")


def cache_operand(batch, binding, rank, *, first=0, words=None):
    """Preserve an in-batch static write. Only borrow completed producer storage."""
    endpoint = binding["endpoints"][rank]
    if words is None:
        tensor = binding["tensors"][rank]
        if binding["image"].batch is batch:
            result = binding["pending"][rank]
            batch.indirect_input(result)
            return result
        return endpoint.protected_input(batch, shapes=tensor.shapes, dtype=DataType(tensor.dtype))
    if words <= 0 or first < 0 or (first + words) * 4 > endpoint.nbytes:
        raise ValueError("page slice exceeds original page table")
    page = endpoint.slice(first * 4, words * 4)
    if binding["image"].batch is not batch:
        return page.protected_input(batch, shapes=(words,), dtype=DataType.UINT32)
    tensor = page.tensor(shapes=(words,), dtype=DataType.UINT32)
    return batch.view(tensor, child=page.child, core=page.core, address=page.address)


@dataclass(frozen=True)
class PoolUpload:
    address: object
    data: bytes
    image: object
    reservation: object
    batch: object
    cleanup: ExitStack

    def publish(self, worker, copy):
        """Keep all GM homes reserved until the SRAM reader protects them too."""
        if worker is not self.batch.worker:
            raise ValueError("main pool belongs to another Worker")
        with self.reservation.writer(self.reservation.regions) as permit:
            copy(worker, self.address, self.data, permit=permit)
        self.image.publish_pool(worker, self.batch, self.reservation)
        self.cleanup.close()


def reserve_pool(batch, image, address, data):
    payload = np.ascontiguousarray(data).tobytes()
    if address.base not in image.deferred.starts or len(payload) != image.deferred.size:
        raise ValueError("invalid deferred main pool upload")
    cleanup = ExitStack()
    batch.callback(cleanup.close)
    reservation = storage.Reservation(batch.worker, (image.deferred,), publications=1)
    cleanup.callback(reservation.close)
    return PoolUpload(address, payload, image, reservation, batch, cleanup)


def bind_cache(batch, plan, global_offset):
    inputs, devices, memories = plan.inputs, plan.device_ids, plan.memories
    worker = batch.worker
    offset = plan.workspace_offset
    outputs = {}
    images = []
    upload = None
    if "index_cache" in inputs:
        pages = inputs["index_cache"]
        main = None if plan.rescan else inputs["main_cache"]
    elif plan.rescan:
        views = {}
        ranges = tuple(
            storage.region(name, ep.address, ep.nbytes)
            for name, replicas in plan.sources.items()
            for ep in replicas.values()
        )
        images.append(storage.Image(worker, ranges, batch=batch))
        for name, replicas in plan.sources.items():
            data = np.ascontiguousarray(inputs["read_only_cache"][name])
            views[name] = {}
            for rank, endpoint in replicas.items():
                v = batch.view(
                    endpoint.tensor(shapes=data.shape),
                    child=endpoint.child,
                    core=endpoint.core,
                    address=endpoint.address,
                )
                batch.input(v, data=data.tobytes())
                views[name][rank] = v
        return outputs, views, {}, global_offset, upload, images
    else:
        owners = tuple(range(8))
        sites = {rank: (e.child, e.core) for rank, e in plan.sources["split_k"].items()}
        data = inputs["read_only_cache"]
        pool_offset = inputs.get("pool_offset", global_offset)
        main = bind_main_cache(
            worker,
            data["pool"],
            inputs["table"],
            owners=owners,
            offset=pool_offset,
            page_offset=offset + 0x3000000,
            device_ids=devices,
            owner_placement=sites,
            batch=batch,
        )
        upload = reserve_pool(batch, main["pool"]["generation"], main["pool"]["addresses"][0], data["pool"])
        pages = bind_index_cache(
            worker,
            *inputs["history"][:2],
            owners=owners,
            device_ids=devices,
            offsets=dict(
                split_k=offset + 0x1000000,
                split_s=offset + 0x2000000,
                combined_k=offset + 0x2100000,
                split_pages=offset + 0x3001000,
                combined_pages=offset + 0x3002000,
            ),
            owner_placement=sites,
            initial=data,
            batch=batch,
        )
    if main is not None:
        end = _resident_pool_end(worker, main, pages, memories, devices, c1=plan.c1)
        global_offset = max(global_offset, (end + 63) // 64 * 64)
        outputs = cache_outputs(main, pages, page_tables=inputs.get("publish_pages", "cache_bindings" in inputs))
        _verify_frame(pages["combined_k"], batch, devices)
        _verify_frame(pages["combined_pages"], batch, devices, pages["combined_table"])
        image = main["pages"]["image"]
        image.verify(worker, devices, main["pages"], words=main["table"], batch=batch)
        if main["pool"]["generation"] is not image.generation:
            raise ValueError("main pool generation differs from its initialized page table")
        images.append(image.generation)
    for name in ("split_k", "split_s"):
        _verify_frame(pages[name], batch, devices)
    if pages["split_k"]["owner_placement"] != pages["split_s"]["owner_placement"]:
        raise ValueError("Scan K codes and scales must have the same physical owners")
    pages_by_site = {}
    if "split_pages" in pages:
        _verify_frame(pages["split_pages"], batch, devices, plan.split_table)
        pages_by_site = {
            site: (pages["split_pages"], rank) for rank, site in pages["split_pages"]["owner_placement"].items()
        }
    generation = pages["split_k"]["image"].generation
    for name in ("split_s", "split_pages", "combined_k", "combined_pages"):
        if name in pages and pages[name]["image"].generation is not generation:
            raise ValueError("mixed index cache generations")
    images.append(generation)
    for current in images:
        if current.staged is None:
            current.retain(worker, batch)
    sources = {
        name: {rank: cache_operand(batch, pages[name], rank) for rank in range(8)} for name in ("split_k", "split_s")
    }
    return outputs, sources, pages_by_site, global_offset, upload, images
