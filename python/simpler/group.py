# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Build local Group slots from prebound Tensor descriptors in a HOST callback."""

from collections.abc import Sequence
from typing import Any, cast

from .buffer import AddressSpace
from .task_interface import TensorArgType

_Dims = tuple[int, ...]
# Shape, rank-zero origins, per-rank increments and erased source axes.
_Slice = tuple[_Dims, _Dims, _Dims, _Dims]


def array_element(array: Sequence[Any], index: int, name: str) -> Any:
    """Select an existing descriptor without Python's negative-index wraparound."""
    if not 0 <= index < len(array):
        raise IndexError(f"Tensor array {name!r} index {index} out of bounds for extent {len(array)}")
    return array[index]


def view_fields(
    tensor: Any, workers: list[int], name: str, bits: int, views: tuple[_Slice, ...], sequence: bool
) -> dict[str, Any]:
    """Compose nested affine slices in the coordinates of the supplied wire view.

    Python integer arithmetic keeps signed offsets exact until Simpler checks
    transport bounds. The selected descriptor already includes its own byte offset.
    """
    if sequence:
        if not isinstance(tensor, (list, tuple)):
            raise TypeError(f"{name!r} expects a list or tuple of Tensor descriptors")
        members = cast(Sequence[Any], tensor)
        if len(members) != len(workers):
            raise ValueError(f"{name!r} expects {len(workers)} descriptors, got {len(members)}")
        if not views:
            return {}
        if not members:
            raise ValueError(f"{name!r} requires at least one descriptor")
        tensor = members[0]
        if any(t.shapes != tensor.shapes or t.strides != tensor.strides for t in members[1:]):
            raise ValueError(f"Group slices of {name!r} require the same local layout on every rank")
    elif not views:
        return {}
    sizes = tuple(tensor.shapes)
    strides = tuple(tensor.strides)
    if any(s <= 0 for s in strides):
        raise ValueError(f"Group view of {name!r} requires positive strides")
    offset = increment = 0
    for shape, base, step, drops in views:
        if not len(sizes) == len(strides) == len(shape) == len(base) == len(step):
            raise ValueError(f"Group slice of {name!r} requires matching dimensions")
        for axis, (limit, stride, length, start, delta) in enumerate(zip(sizes, strides, shape, base, step)):
            # Each origin is affine, so its extrema occur at the two endpoints.
            end = start + (len(workers) - 1) * delta
            if length <= 0 or min(start, end) < 0 or max(start, end) + length > limit:
                raise ValueError(
                    f"Group slice of {name!r} out of bounds on axis {axis}, "
                    f"extent {limit}, length {length}, first/last origins {start}/{end}"
                )
            if axis in drops and length != 1:
                raise ValueError(f"Group slice of {name!r} can only drop unit dimensions")
            offset += start * stride
            increment += delta * stride
        sizes = tuple(n for d, n in enumerate(shape) if d not in drops)
        strides = tuple(s for d, s in enumerate(strides) if d not in drops)
    if bits % 8:
        raise ValueError(f"Group view of {name!r} requires whole-byte storage units, got {bits} bits")
    return dict(
        shape=sizes,
        strides=strides,
        offset_bytes=offset * (bits // 8),
        rank_stride_bytes=increment * (bits // 8),
    )


def require_host(source: Any, chip: str, slot: int) -> None:
    """HOST control arguments must stay host accessible on every member."""
    members = cast(Sequence[Any], source) if isinstance(source, (list, tuple)) else (source,)
    if any(t.buffer.address_space != AddressSpace.HOST for t in members):
        raise ValueError(f"Chip {chip!r} host control tensor slot {slot} requires a HOST Tensor")


def window_members(domain: Any, workers: list[int], slot: str, shape: _Dims, dtype: Any) -> tuple[Any, ...]:
    """Keep one immutable descriptor sequence per slot on the owning domain."""
    domain._require_ready()
    layout = (tuple(workers), shape, dtype)
    cached = domain._window_views.get(slot)
    if cached is not None and cached[0] == layout:
        return cached[1]
    # An L3 owner publishes workers and members in domain rank order, even without
    # local mappings. A borrowed domain only grants this L3 its local contexts.
    by_worker = dict(zip(domain.workers, domain.members)) or domain.contexts
    views = tuple(by_worker[w].buffers[slot].tensor(shapes=shape, dtype=dtype) for w in workers)
    domain._window_views[slot] = (layout, views)
    return views


def add_order_tokens(args: Any, workers: list[int], domains: tuple[tuple[Any, Any], ...]) -> None:
    """Append one INOUT slot per distinct domain, including aliased external windows."""
    seen: set[int] = set()
    for domain, tokens in domains:
        if id(domain) in seen:
            continue
        seen.add(id(domain))
        args.add_tensor(tuple(tokens[w] for w in workers), TensorArgType.INOUT)
