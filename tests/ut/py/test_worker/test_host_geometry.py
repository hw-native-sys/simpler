# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Exact byte sets for L3+ Host access, independent of any particular mapping."""

import sys
from itertools import product

import pytest
from simpler._host_geometry import HostRegion
from simpler.buffer import mint_owner_instance_id, wrap_fork_inherited
from simpler.task_interface import DataType


@pytest.fixture
def backing():
    # Only the layout is queried. No Host memory is mapped.
    return wrap_fork_inherited(4096, 1 << 42, mint_owner_instance_id(), 1)


@pytest.mark.parametrize(("strides", "scale"), [((12, 8, 4, 1), 5), ((20, 16, 12, 1), 3)])
@pytest.mark.parametrize("hole", [False, True])
def test_overlapping_strides_have_bounded_work_for_covered_bytes_and_holes(backing, strides, scale, hole):
    n = 65536
    tensor = backing.tensor((n, n, scale * n, 2), DataType.UINT8, strides=strides)
    offset = (strides[0] + strides[1]) * (n - 1) + (2 if hole else 1)
    byte = HostRegion.span(offset, 1)
    # The first two axes have n**2 index pairs for this offset. Count work
    # inside the geometry module so a search that visits those pairs fails early.
    remaining = 3000

    def limit_work(frame, event, _arg):
        nonlocal remaining
        if frame.f_globals.get("__name__") != HostRegion.__module__:
            return None
        if event == "line":
            remaining -= 1
            assert remaining > 0, "Host view query exceeded its operation budget"
        return limit_work

    previous = sys.gettrace()
    try:
        sys.settrace(limit_work)
        region = HostRegion.from_tensor(tensor)
        assert region.overlaps(byte) is not hole
        assert region.covers(byte) is not hole
    finally:
        sys.settrace(previous)


def test_regions_match_enumerated_byte_sets(backing):
    cases = []
    for size, dtype in ((1, DataType.UINT8), (2, DataType.INT16), (4, DataType.FLOAT32)):
        for i, j in product(range(1, 6), repeat=2):
            tensor = backing.tensor((3, 2), dtype, strides=(i, j), byte_offset=2 * size)
            origin = 4 * (i % 3)
            offsets = {
                origin + (2 + row * i + col * j) * size + byte
                for row, col, byte in product(range(3), range(2), range(size))
            }
            cases.append((HostRegion.from_tensor(tensor, origin), offsets))
    for offset in range(0, 60, 2):
        for width in (0, 1, 3, 8):
            cases.append((HostRegion.span(offset, width), set(range(offset, offset + width))))
    for (left, a), (right, b) in product(cases, repeat=2):
        assert left.overlaps(right) is bool(a & b), (left, right)
        assert left.covers(right) is (a >= b), (left, right)


def test_large_sparse_slices_do_not_require_a_mask_of_their_full_span(backing):
    matrix = backing.tensor((1 << 25, 3), DataType.INT32, strides=(140, 67))
    parent = HostRegion.from_tensor(matrix)
    for sub in (matrix[2::7], matrix[1::2, 1:], matrix[-1], matrix[:, 1]):
        child = HostRegion.from_tensor(sub)
        assert parent.covers(child)
        assert parent.overlaps(child)
    odd = HostRegion.from_tensor(matrix[1::2])
    even = HostRegion.from_tensor(matrix[::2])
    assert not odd.overlaps(even)
    assert not parent.covers(HostRegion.span(4, 4))


def test_large_interleaved_layout_can_prove_slice_coverage_without_full_mask(backing):
    matrix = backing.tensor((1 << 23, 8), DataType.INT32, strides=(6, 7))
    region = HostRegion.from_tensor(matrix)
    for view in (matrix[2::7], matrix[:, 1], matrix[-4:], matrix[1::2, 1::3]):
        assert region.covers(HostRegion.from_tensor(view))
        assert region.overlaps(HostRegion.from_tensor(view))
