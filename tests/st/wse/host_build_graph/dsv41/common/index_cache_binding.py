# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Validate native resident index-record sources, replica targets and page-table initialization."""

import numpy as np
from simpler.worker import RunHandle

from .c1_cache import INDEX_LAYOUTS, cache_slots
from .tensor_transfer import Edge


def index_record_addresses(deployment, index_records, rows):
    """Return addresses from a declared native producer after its actual completion."""
    if index_records is not None:
        if not isinstance(index_records, dict) or index_records.get("rows") != rows:
            raise ValueError("index_records requires one 68-byte K record per cache row")
        owner = index_records.get("owner")
        addresses = index_records.get("record_addresses")
        completion = index_records.get("completion")
        if (
            type(owner) is not int
            or owner not in deployment["owners"]
            or not isinstance(completion, RunHandle)
            or not isinstance(addresses, (list, tuple))
            or len(addresses) != rows
        ):
            raise ValueError("invalid index_records owner, addresses or completion boundary")
        # wait() propagates producer failure and completes cleanup; done alone is insufficient.
        completion.wait()
        for address in addresses:
            numeric = address.base
            if not any(
                r["owner"] == owner and r["address"].base <= numeric and numeric + 68 <= r["address"].base + r["bytes"]
                for r in deployment["application_regions"]
            ):
                raise ValueError("index_records requires a declared 68-byte source region")
        if len({address.base for address in addresses}) != rows:
            raise ValueError("index_records requires distinct row addresses")
        return addresses
    return None


def index_target_addresses(worker, cache, start, rows):
    """Check native resident layout extents and return destinations in replica order."""
    buffers = [cache[name] for name in INDEX_LAYOUTS]
    if any(
        not isinstance(buffer, dict) or buffer.get("worker") is not worker or buffer.get("memory") != "sram"
        for buffer in buffers
    ):
        raise ValueError("K index targets must bind resident SRAM in this Worker")
    owners = buffers[0]["owners"]
    for buffer, (axes, width) in zip(buffers, INDEX_LAYOUTS.values(), strict=True):
        if (
            set(buffer["owners"]) != set(owners)
            or buffer["axes"] != axes
            or len(buffer["shape"]) != 2
            or buffer["shape"][1] != width
            or buffer["dtype"] != "u8"
            or buffer["nbytes"] < np.prod(buffer["shape"])
            or set(buffer["addresses"]) != set(owners)
        ):
            raise ValueError("incompatible K index target owners or byte layout")
    split_k, split_s, combined = buffers
    split_rows = split_k["shape"][0]
    if split_s["shape"][0] != split_rows:
        raise ValueError("K split codes and scales must have the same row count")
    cache_slots(cache["split_table"], split_rows, start, rows)
    cache_slots(cache["combined_table"], combined["shape"][0] * 8, start, rows)
    return np.asarray([[buffer["addresses"][owner].base for buffer in buffers] for owner in owners], "<u8")


def bind_page_table(receivers, arg, table):
    """Bind source U32 page words into receiver images at the supplied byte offset."""
    values = np.ascontiguousarray(np.asarray(table, "<u4").ravel())
    payload = values.tobytes()
    for image in receivers:
        if arg < 0 or arg + len(payload) > len(image):
            raise ValueError("page table exceeds the receiver input image")
        image[arg : arg + len(payload)] = payload
    return len(values)


def index_target_spans(worker, cache, start, rows):
    """Resolve each produced row to actual ordered replica byte spans.

    The four spans preserve split codes/scales and combined codes/scales.
    Physical target endpoints are independent of producer logical roles.
    """
    index_target_addresses(worker, cache, start, rows)
    codes, scales, combined = (cache[name] for name in INDEX_LAYOUTS)
    split_slots = cache_slots(cache["split_table"], codes["shape"][0], start, rows)
    combined_slots = cache_slots(cache["combined_table"], combined["shape"][0] * 8, start, rows)
    result = []
    for split_slot, combined_slot in zip(split_slots, combined_slots, strict=True):
        block, within = divmod(int(combined_slot), 8)
        spans = []
        for owner in codes["owners"]:
            for binding, offset, extent in (
                (codes, 64 * int(split_slot), 64),
                (scales, 4 * int(split_slot), 4),
                (combined, 544 * block + 64 * within, 64),
                (combined, 544 * block + 512 + 4 * within, 4),
            ):
                endpoint = binding["endpoints"][owner]
                if endpoint.address.base != binding["addresses"][owner].base or endpoint.nbytes < binding["nbytes"]:
                    raise ValueError("index target endpoint differs from its declared resident allocation")
                spans.append(endpoint.slice(offset, extent))
        result.append(tuple(spans))
    return tuple(result)


def index_record_edges(worker, cache, start, records):
    """Bind every split/combined replica to the producer's separate 64/4-byte intervals."""
    targets = index_target_spans(worker, cache, start, len(records))
    edges = []
    for record, spans in zip(records, targets, strict=True):
        if record.nbytes != 68:
            raise ValueError("index publication requires bounded complete 68-byte producer records")
        codes, scales = record.slice(0, 64), record.slice(64, 4)
        edges.extend(Edge(codes if index % 2 == 0 else scales, target) for index, target in enumerate(spans))
    return tuple(edges)
