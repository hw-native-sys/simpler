# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""WSE logical address encoding and fixed-memory startup directory."""

from __future__ import annotations

import struct
from collections.abc import Iterable, Sequence

L2_ADDRESS_BITS = 48
_L2_ADDRESS_LIMIT = 1 << L2_ADDRESS_BITS
_L2_ADDRESS_MASK = _L2_ADDRESS_LIMIT - 1
_DEVICE_ID_LIMIT = 1 << (64 - L2_ADDRESS_BITS)

_LOGICAL_HEADER = struct.Struct("<I4x")
_LOGICAL_REGION = struct.Struct("<i4xQQ")


def device_id_supported(physical: int) -> bool:
    return 0 <= physical < _DEVICE_ID_LIMIT


def l2_address(global_addr: int) -> int:
    return global_addr & _L2_ADDRESS_MASK


def offset_global_address(global_base: int, offset: int, window_bytes: int) -> int:
    if offset == window_bytes or l2_address(global_base) + offset >= _L2_ADDRESS_LIMIT:
        raise ValueError("global address is outside the fixed memory window")
    return global_base + offset


def device_logical_windows(physical: int, regions: Iterable[tuple[int, int, int]]) -> dict[tuple[int, int], int]:
    """Validate one Device's logical intervals and attach its global prefix."""
    if not device_id_supported(physical):
        raise ValueError("WSE global address Device ID out of range")
    directory = {}
    ranges = []
    for core, base, extent in regions:
        key = (physical, core)
        if core < -1 or not 0 < base < _L2_ADDRESS_LIMIT or not 0 < extent <= _L2_ADDRESS_LIMIT - base:
            raise ValueError("invalid WSE L2 logical interval")
        if key in directory:
            raise ValueError("duplicate WSE L2 logical interval")
        ranges.append((base, base + extent))
        directory[key] = (physical << L2_ADDRESS_BITS) | base
    ranges.sort()
    if any(end > start for (_, end), (start, _) in zip(ranges, ranges[1:])):
        raise ValueError("overlapping WSE L2 logical intervals")
    return directory


def write_logical_windows(payload: memoryview, regions: Sequence[tuple[int, int, int]]) -> None:
    if _LOGICAL_HEADER.size + len(regions) * _LOGICAL_REGION.size > len(payload):
        raise ValueError("WSE logical directory exceeds startup mailbox")
    _LOGICAL_HEADER.pack_into(payload, 0, len(regions))
    for index, region in enumerate(regions):
        _LOGICAL_REGION.pack_into(payload, _LOGICAL_HEADER.size + index * _LOGICAL_REGION.size, *region)


def read_logical_windows(physical: int, payload: memoryview) -> dict[tuple[int, int], int]:
    if len(payload) < _LOGICAL_HEADER.size:
        raise ValueError("invalid WSE logical directory header")
    (count,) = _LOGICAL_HEADER.unpack_from(payload)
    end = _LOGICAL_HEADER.size + count * _LOGICAL_REGION.size
    if end > len(payload):
        raise ValueError("invalid WSE logical directory size")
    records = bytes(payload[_LOGICAL_HEADER.size : end])
    return device_logical_windows(physical, _LOGICAL_REGION.iter_unpack(records))
