# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Accept a completed C1 cache in this Worker and validate its high watermark."""

from simpler.worker import RunHandle


def accept(worker, incoming, global_offset, fields):
    resident_fields = fields
    completion = incoming.get("completion")
    if any(name in incoming for name in resident_fields) and not isinstance(completion, RunHandle):
        raise ValueError("resident layer predecessors require their actual native whole-run completion")
    if completion is not None:
        completion.wait()
    if type(global_offset) is not int or global_offset < 0 or global_offset % 64:
        raise ValueError("layer GM start must be a nonnegative 64-byte-aligned byte offset")
    resident = any(name in incoming for name in resident_fields)
    high_watermark = incoming.get("global_high_watermark")
    if resident or high_watermark is not None:
        if type(high_watermark) is not int or high_watermark < 0 or high_watermark % 64:
            raise ValueError("resident predecessors require a nonnegative aligned GM high watermark")
        if "pool_binding" in incoming:
            pool = incoming["pool"]
            if not isinstance(pool, dict) or pool.get("memory") != "global" or pool.get("worker") is not worker:
                raise ValueError("resident pool must retain its original native GM binding in this Worker")
            start, size = pool.get("global_offset"), pool.get("nbytes")
            if type(start) is not int or type(size) is not int or start < 0 or size <= 0:
                raise ValueError("resident pool requires its actual GM byte offset and extent")
            if high_watermark < start + size:
                raise ValueError("resident GM high watermark does not cover the live predecessor pool")
        global_offset = max(global_offset, high_watermark)
    return global_offset


def prepare(incoming):
    source = dict(pool=incoming["pool"], table=incoming["table"])
    for name in ("pool_binding", "pool_slots", "page_bindings", "page_count"):
        if name in incoming:
            source[name] = incoming[name]
    return source
