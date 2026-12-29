# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""WSE logical address encoding and fixed-memory directory control."""

from __future__ import annotations

import struct
from collections.abc import Callable, Iterable, Sequence

L2_ADDRESS_BITS = 48
_L2_ADDRESS_LIMIT = 1 << L2_ADDRESS_BITS
_L2_ADDRESS_MASK = _L2_ADDRESS_LIMIT - 1
_DEVICE_ID_LIMIT = 1 << (64 - L2_ADDRESS_BITS)

CTRL_LOGICAL_WINDOWS = 34
CTRL_BATCHER_ATTACH = 35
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


def device_logical_windows(
    physical: int, regions: Iterable[tuple[int, int, int]]
) -> dict[tuple[int, int], tuple[int, int]]:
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
        directory[key] = ((physical << L2_ADDRESS_BITS) | base, extent)
    ranges.sort()
    if any(end > start for (_, end), (start, _) in zip(ranges, ranges[1:])):
        raise ValueError("overlapping WSE L2 logical intervals")
    return directory


def write_logical_windows(payload: memoryview, get_regions: Callable[[], Sequence[tuple[int, int, int]]]) -> None:
    """Reply to the count query or fill the caller's exact-size immutable directory frame."""
    if len(payload) < _LOGICAL_HEADER.size:
        raise ValueError("invalid WSE logical directory header")
    (requested,) = _LOGICAL_HEADER.unpack_from(payload)
    regions = get_regions()
    count = len(regions)
    if len(payload) == _LOGICAL_HEADER.size and requested == 0:
        _LOGICAL_HEADER.pack_into(payload, 0, count)
    else:
        if requested != count or len(payload) != (_LOGICAL_HEADER.size + count * _LOGICAL_REGION.size):
            raise ValueError("invalid WSE logical directory frame")
        for index, region in enumerate(regions):
            _LOGICAL_REGION.pack_into(payload, _LOGICAL_HEADER.size + index * _LOGICAL_REGION.size, *region)


def collect_logical_directory(
    devices: Sequence[int], chips: Iterable[int], control: Callable[[int, int, bytes], bytes]
) -> dict[tuple[int, int], tuple[int, int]] | None:
    """Collect L2-owned logical geometry, then confirm peer Batcher attachment."""
    if any(not device_id_supported(physical) for physical in devices):
        # The entire group lacks the optional global-address capability;
        # native Device addressing does not use the global prefix.
        return None
    directory = {}
    children = sorted(chips)
    for child in children:
        reply = control(child, CTRL_LOGICAL_WINDOWS, bytes(_LOGICAL_HEADER.size))
        (count,) = _LOGICAL_HEADER.unpack(reply)
        if not count:
            continue
        frame = bytearray(_LOGICAL_HEADER.size + count * _LOGICAL_REGION.size)
        _LOGICAL_HEADER.pack_into(frame, 0, count)
        reply = control(child, CTRL_LOGICAL_WINDOWS, bytes(frame))
        if len(reply) != len(frame) or _LOGICAL_HEADER.unpack_from(reply)[0] != count:
            raise ValueError("invalid WSE logical directory size")
        regions = _LOGICAL_REGION.iter_unpack(reply[_LOGICAL_HEADER.size :])
        directory.update(device_logical_windows(devices[child], regions))
    for child in children:
        control(child, CTRL_BATCHER_ATTACH, b"\0")
    return directory
