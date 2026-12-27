# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Exact byte regions for Host tensor grants in the storage owner's coordinates."""

from __future__ import annotations

from typing import NamedTuple

from .task_interface import Tensor, get_element_size

# An axis is a byte stride and the largest valid index. The innermost
# (1, itemsize - 1) axis includes every byte of a multi-byte element.
_Axes = tuple[tuple[int, int], ...]
_MAX_MASK_BITS = 8 * 1024 * 1024


class HostRegionTooComplex(ValueError):
    """A view cannot be compared exactly within the geometry budget."""


def _fold(axes: _Axes) -> _Axes:
    merged: list[tuple[int, int]] = []
    for step, limit in sorted(axes):
        if merged:
            inner, last = merged[-1]
            # Consecutive copies of the inner progression leave no missing
            # multiple when their displacement is at most one past its end.
            multiple, rem = divmod(step, inner)
            if not rem and multiple <= last + 1:
                merged[-1] = inner, last + limit * multiple
                continue
        merged.append((step, limit))
    return tuple(merged)


def _mask(axes: _Axes, width: int) -> int:
    """One bit per reachable byte. Each shift doubles the covered axis index range."""
    if width > _MAX_MASK_BITS:
        raise HostRegionTooComplex("cannot prove Host view bounds for this overlapping strided layout")
    bits = 1
    cutoff = (1 << width) - 1
    for step, limit in axes:
        left = min(limit, (width - 1) // step)
        count = 1
        while left:
            chunk = min(count, left)
            bits |= bits << (chunk * step)
            count *= 2
            left -= chunk
        bits &= cutoff
    return bits


def _reachable(axes: _Axes, target: int) -> bool:
    """Is target a sum of legal stride multiples?"""
    extent = sum(step * limit for step, limit in axes)
    # Reversing all indices reflects the byte set about its midpoint.
    target = min(target, extent - target)
    if target < 0:
        return False
    for i in reversed(range(len(axes))):
        step, limit = axes[i]
        extent -= step * limit
        if target >= step and extent >= step:
            # All solutions must use at least this many repetitions of
            # the outer stride. Only the remaining suffix needs a mask.
            first = max(0, (target - extent + step - 1) // step)
            target -= first * step
            # Several indices fit. A bounded bitset avoids visiting their Cartesian product.
            suffix = (*axes[:i], (step, limit - first))
            return bool(_mask(suffix, target + 1) >> target)
        target %= step
        if target > extent:
            return False
    return True


class HostRegion(NamedTuple):
    """The addressed bytes of a view, including its origin and excluding its gaps."""

    start: int
    end: int
    axes: _Axes

    @classmethod
    def _layout(cls, start: int, axes: _Axes) -> HostRegion:
        axes = tuple((step, limit) for step, limit in axes if step and limit)
        return cls(start, start + 1 + sum(step * limit for step, limit in axes), axes)

    @classmethod
    def from_tensor(cls, tensor: Tensor, origin: int = 0) -> HostRegion:
        start = origin + tensor.byte_offset
        width = get_element_size(tensor.dtype)
        if 0 in tensor.shapes:
            return cls.span(start, 0)
        axes = tuple((stride * width, n - 1) for stride, n in zip(tensor.strides, tensor.shapes))
        return cls._layout(start, ((1, width - 1), *axes))

    @classmethod
    def span(cls, start: int, nbytes: int) -> HostRegion:
        if nbytes < 0:
            raise ValueError("invalid Host span size")
        return cls(start, start + nbytes, ((1, nbytes - 1),) if nbytes > 1 else ())

    def _contains_slice(self, other: HostRegion) -> bool:
        # Match each child axis to a multiple of a parent axis. A successful
        # assignment proves coverage even when the parent axes interleave.
        if other.start < self.start or other.end > self.end:
            return False
        available = sorted(self.axes, reverse=True)
        for step, limit in sorted(other.axes, reverse=True):
            for i, (stride, last) in enumerate(available):
                if step % stride == 0 and step * limit <= stride * last:
                    available[i] = stride, last - (step // stride) * limit
                    break
            else:
                return False
        offset = other.start - self.start
        for stride, last in available:
            offset -= min(last, offset // stride) * stride
        return offset == 0

    def overlaps(self, other: HostRegion) -> bool:
        if max(self.start, other.start) >= min(self.end, other.end):
            return False
        if self.end - self.start > _MAX_MASK_BITS and self._contains_slice(other):
            return True
        if other.end - other.start > _MAX_MASK_BITS and other._contains_slice(self):
            return True
        # Reflect the second view. A shared byte satisfies start + i = other.end - 1 - j.
        return _reachable(_fold(self.axes + other.axes), other.end - 1 - self.start)

    def covers(self, other: HostRegion) -> bool:
        if other.start == other.end:
            return True
        if other.start < self.start or other.end > self.end:
            return False
        if self == other or self._contains_slice(other):
            return True
        offset = other.start - self.start
        axes = _fold(self.axes)
        if not other.axes:
            return _reachable(axes, offset)
        width = self.end - self.start
        for i in reversed(range(len(axes))):
            step, limit = axes[i]
            width -= step * limit
            if step < width:
                # Interleaved copies can fill earlier gaps.
                outer = _mask(axes, self.end - self.start)
                inner = _mask(_fold(other.axes), other.end - other.start)
                return ((outer >> offset) & inner) == inner
            if step > width:
                # Each gap between adjacent copies repeats across the outer axes.
                gaps = ((1, step - width - 1), (step, limit - 1), *axes[i + 1 :])
                if self._layout(self.start + width, gaps).overlaps(other):
                    return False
        return True
