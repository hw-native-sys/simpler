# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Bounded resident SRAM Tensor endpoints, edges, and overlap validation."""

from bisect import bisect_left
from dataclasses import dataclass
from itertools import accumulate

from simpler.task_interface import DataType, get_element_size


@dataclass(frozen=True)
class Endpoint:
    address: object
    nbytes: int
    child: int
    core: int
    device_id: int

    def __post_init__(self):
        if (
            type(self.child) is not int
            or self.child != 0
            or type(self.core) is not int
            or not 0 <= self.core < 120
            or type(self.nbytes) is not int
            or self.nbytes <= 0
            or self.nbytes > self.address.nbytes
        ):
            raise ValueError("resident endpoint must fit its selected Device/Core byte view")

    def protected_input(self, batch, *, shapes=None, dtype=DataType.UINT8):
        """Pin a published producer view for the active reader, preserving its allocation identity."""
        tensor = self.tensor(shapes=shapes, dtype=dtype)
        view = batch.view(tensor, address=self.address, child=self.child, core=self.core)
        if view.device != self.device_id:
            raise ValueError("published input belongs to another physical Device")
        batch.input(view)
        return view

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


def reject_source_destination_overlaps(reads, writes):
    """Check half-open byte spans on each physical Core in one Worker session.

    A raw window and an allocation can name the same bytes with different
    allocation identities. Compare addresses within the physical SRAM window.
    """
    destinations = {}
    for target, offset, size in writes:
        start = target.address.base + offset
        destinations.setdefault((target.device_id, target.core), []).append((start, start + size))
    indexed = {}
    for location, spans in destinations.items():
        spans.sort()
        indexed[location] = ([start for start, _ in spans], list(accumulate((end for _, end in spans), max)))
    for source, offset, size in reads:
        location = (source.device_id, source.core)
        if location not in indexed:
            continue
        start = source.address.base + offset
        starts, ends = indexed[location]
        stop = bisect_left(starts, start + size)
        if stop and ends[stop - 1] > start:
            raise ValueError("transfer Plan source and destination ranges overlap; preserve sources before writing")


def _check_destinations(targets):
    spans = sorted((e.device_id, e.core, e.address.base, e.address.base + e.nbytes) for e in targets)
    for left, right in zip(spans, spans[1:]):
        if left[:2] == right[:2] and left[3] > right[2]:
            raise ValueError("transfer destinations overlap")
