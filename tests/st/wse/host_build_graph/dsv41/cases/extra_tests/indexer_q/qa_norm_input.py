# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Native producer for the original public QR-binding fixture, not a QA model run."""

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import (
    interleaved_owner,
    physical_core_id,
    region_owner,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_validation import upload
from tests.st.wse.host_build_graph.dsv41.common.communication.tensor_transfer import Edge, Endpoint
from tests.st.wse.host_build_graph.dsv41.operators.indexer_q.program import default_plan


def input_spec(rows=8):
    return dict(
        plan=default_plan(
            query_count=rows, qr_width=1280, heads=1, li_receivers=tuple((112 + row,) for row in range(rows))
        ).to_dict()
    )


def producer_config(worker, inputs, memories, *, device_ids, outside=False, clustered=False):
    """Copy the original already-quantized fixture into its declared live regions."""
    plan = inputs["plan"]
    rows = plan.query_count
    codes = np.empty((rows, 1280), "u1")
    scales = np.empty((rows, 40), "u1")
    # These are byte slices of the original fixture's inputs, with no new QR
    # quantization or reference arithmetic in the binding adapter.
    for task in plan.qr_tasks:
        for row in range(*task.rows):
            first, last = task.channels
            codes[row, first:last] = inputs["sources"][task.core, 64 + row * 1280 + first : 64 + row * 1280 + last]
            start = 64 + rows * 1280 + row * 40 + first // 32
            scales[row, first // 32 : last // 32] = inputs["sources"][task.core, start : start + (last - first) // 32]
    source = dict(shape=[rows, 1280], scale_shape=[rows, 40], shards=[], ready_after_task=0, allocations=[])
    edges = []
    guards = []
    frames = []
    for index in range(rows * 10):
        owner = 79 - index
        child, core = 0, physical_core_id(interleaved_owner(owner))
        if outside and index == 0:
            core = 119
        payload_offset = 0x40000 + 4 * index
        scale_offset = 0x41000 + index
        if clustered:
            core = 0
            payload_offset = 0x40000 + 256 * index
            scale_offset = payload_offset + 176
        base = memories[child].get_base_addr(coreid=core)
        payload = Endpoint(base + payload_offset, 128, child, core, device_ids[child])
        scale = Endpoint(base + scale_offset, 4, child, core, device_ids[child])
        row, lane = divmod(index, 10)
        first = 128 * lane
        canonical_bytes = (
            codes[row, first : first + 128].tobytes() + scales[row, first // 32 : first // 32 + 4].tobytes()
        )
        producer_core = physical_core_id(region_owner((owner + 1) % 4, owner // 4))
        canonical = Endpoint(
            memories[child].get_base_addr(coreid=producer_core) + 0x900000,
            132,
            child,
            producer_core,
            device_ids[child],
        )
        upload(worker, canonical.address, canonical_bytes)
        source["allocations"].extend(
            (
                (owner, Endpoint(base + (payload_offset - 16), 160, child, core, device_ids[child])),
                (owner, Endpoint(base + (scale_offset - 16), 36, child, core, device_ids[child])),
            )
        )
        upload(worker, base + (payload_offset - 16), bytes([0xA5]) * 160)
        upload(worker, base + (scale_offset - 16), bytes([0xA5]) * 36)
        edges.extend((Edge(canonical.slice(0, 128), payload), Edge(canonical.slice(128, 4), scale)))
        source["shards"].append(
            dict(
                owner=owner,
                row=row,
                column=first,
                payload_offset=payload_offset,
                scale_offset=scale_offset,
                payload=payload,
                scale=scale,
            )
        )
        guards.extend(
            (
                Endpoint(base + (payload_offset - 16), 16, child, core, device_ids[child]),
                Endpoint(base + payload_offset + 128, 16, child, core, device_ids[child]),
                Endpoint(base + (scale_offset - 16), 16, child, core, device_ids[child]),
                Endpoint(base + scale_offset + 4, 16, child, core, device_ids[child]),
            )
        )
        frames.append(
            dict(
                owner=owner,
                row=row,
                column=first,
                child=child,
                core=core,
                payload_address=payload.address.base,
                payload_bytes=128,
                scale_address=scale.address.base,
                scale_bytes=4,
                payload_offset=payload_offset,
                scale_offset=scale_offset,
            )
        )
    # The original validator normalizes an intentionally shuffled producer list.
    source["shards"].reverse()
    return source, tuple(edges), tuple(guards), tuple(frames)
