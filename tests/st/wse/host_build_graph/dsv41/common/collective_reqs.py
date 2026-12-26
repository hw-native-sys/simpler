# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Exact Python counterparts of wse/collective_requirements.h for host-side layout planning."""

import struct


def align_up(value, alignment=64):
    return (value + alignment - 1) & ~(alignment - 1)


def counter_bytes(count):
    return 8 * count


def levels(n):
    k = 0
    while (2 << k) <= n:
        k += 1
    return k


def subtree(rank, n):
    return min(rank & -rank, n - rank) if rank else n


def children(rank, n):
    length = subtree(rank, n)
    return 0 if length == 1 else levels(length - 1) + 1


def boundary(lane, extra):
    return lane + min(lane, extra)


def rs_blocks(n, lane, steps):
    active = 1 << levels(n)
    extra = n - active
    blocks = n
    for k in range(steps):
        bit = active >> (k + 1)
        first = lane & ~(bit - 1)
        blocks += boundary(first + bit, extra) - boundary(first, extra)
    return blocks


def relay_bytes(n, rank, payload):
    blocks = subtree(rank, n)
    return blocks * payload if rank and blocks > 1 else 0


def broadcast_requirements(n, rank, payload):
    return 0, (1 if rank else 0)


def scatter_requirements(n, rank, payload):
    return relay_bytes(n, rank, payload), (1 if rank else 0)


def gather_requirements(n, rank, payload):
    return relay_bytes(n, rank, payload), children(rank, n)


def reduce_requirements(n, rank, payload, elem_size=4):
    if payload % elem_size:
        raise ValueError("reduce payload must be a multiple of element size")
    c = children(rank, n)
    return (c + 1) * payload, c


def allgather_requirements(n, rank, payload):
    steps = levels(n)
    extra = n - (1 << steps)
    if rank < 2 * extra and (rank & 1):
        return 0, 1
    return 0, steps + (1 if rank < 2 * extra else 0)


def reduce_scatter_requirements(n, rank, payload, elem_size=4):
    if payload % elem_size:
        raise ValueError("reduce_scatter payload must be a multiple of element size")
    _, counters = allgather_requirements(n, rank, payload)
    steps = levels(n)
    extra = n - (1 << steps)
    if rank < 2 * extra and (rank & 1):
        return 0, counters
    lane = rank // 2 if rank < 2 * extra else rank - extra
    blocks = rs_blocks(n, lane, steps) + (n if lane < extra else 0)
    return blocks * payload, counters


def allreduce_requirements(n, rank, payload, elem_size=4):
    if payload % elem_size:
        raise ValueError("allreduce payload must be a multiple of element size")
    steps = levels(n)
    active = 1 << steps
    elements = payload // elem_size
    slices = 0
    for _ in range(steps):
        elements = (elements + 1) // 2
        slices += elements * elem_size
    if rank >= active:
        return 0, 1
    paired = rank < n - active
    return slices + (payload if paired else 0), 2 * steps + (1 if paired else 0)


def alltoall_requirements(n, rank, payload):
    return 0, (1 if n > 1 else 0)


def pack_buffer(src_off, src_bytes, dst_off, dst_bytes, scratch_off, scratch_bytes, notify_off, counter_count):
    return struct.pack(
        "<8I",
        src_off,
        src_bytes,
        dst_off,
        dst_bytes,
        scratch_off,
        scratch_bytes,
        notify_off,
        counter_count,
    )
