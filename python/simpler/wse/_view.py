# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
from __future__ import annotations

from dataclasses import dataclass
from itertools import chain
from math import prod
from typing import TYPE_CHECKING

from ..buffer import AccessMode, BackendKind, FixedMemoryAddress
from ..task_interface import DataType, Tensor, get_element_size

if TYPE_CHECKING:
    from ..worker import Worker


@dataclass(frozen=True, eq=False)
class SramOperand:
    """One native operand and its byte range in the physical Core window."""

    tensor: Tensor
    address: FixedMemoryAddress | None
    child: int
    device: int
    core: int
    window: FixedMemoryAddress
    offset: int
    nbytes: int
    span: int

    @property
    def base(self) -> int:
        return self.window.base + self.offset

    @property
    def contiguous(self) -> bool:
        stride = 1
        for size, step in reversed(list(zip(self.tensor.shapes, self.tensor.strides))):
            if size > 1 and step != stride:
                return False
            stride *= size
        return True


def resolve(worker: Worker, tensor: Tensor, child: int, core: int, address: FixedMemoryAddress | None) -> SramOperand:
    if not isinstance(tensor, Tensor):
        raise TypeError("SRAM view requires a native Tensor")
    memory = worker.device_memory(worker_id=child)
    window = memory.get_base_addr(memory="local", coreid=core)
    device = worker._config["device_ids"][child]
    desc = tensor.buffer
    if desc.backend_kind != BackendKind.VMM_WINDOW or len(desc.body) != 8:
        raise ValueError("expected a fixed SRAM allocation")
    shape, strides = tuple(tensor.shapes), tuple(tensor.strides)
    if not shape or min(shape) <= 0 or len(shape) != len(strides):
        raise ValueError("invalid SRAM shape or strides")
    dtype = DataType(tensor.dtype)
    width = int(get_element_size(dtype))
    span = width * (1 + sum((size - 1) * step for size, step in zip(shape, strides)))
    base = int.from_bytes(desc.body, "little") + tensor.byte_offset
    offset = base - window.base
    if offset < 0 or offset + span > window.nbytes or tensor.byte_offset + span > desc.nbytes:
        raise ValueError(f"SRAM view outside allocation or Device {device} Core {core} window")

    if address is not None:
        if not isinstance(address, FixedMemoryAddress) or desc.access != AccessMode.READWRITE:
            raise ValueError("SRAM write requires a writable fixed address")
        target = address.tensor(shape, dtype, strides)
        if target.buffer != desc or target.byte_offset != tensor.byte_offset or address.base != base:
            raise ValueError("write address must name the original allocation and exact Tensor offset")

    # bind_input reserves a root range for the Worker's lifetime. Only borrowed
    # inputs need that reservation. A suballocation already owns its extent.
    if address is None or desc.identity != window.identity:
        memory.bind_input(tensor, shape=shape, dtype=dtype, strides=strides)
    elif desc != window.tensor((1,), DataType.UINT8).buffer:
        raise ValueError("SRAM descriptor differs from the selected window")
    return SramOperand(tensor, address, child, device, core, window, offset, width * prod(shape), span)


def validate_writes(
    worker: Worker, writes: dict[SramOperand, bytes | None], protected: set[SramOperand], outputs: set[SramOperand]
) -> None:
    """Check half-open intervals against parent storage, including root aliases."""
    blocked = {}
    for view in chain(protected, outputs):
        blocked.setdefault(view.window.identity, []).append((view.offset, view.span))
    for origin, offset, size in worker._fixed_input_ranges:
        blocked.setdefault(origin, []).append((offset, size))

    # A root handle grants access to the whole window. Even alignment padding
    # inside a live alloc_local reservation belongs to its original allocation.
    reserved = {}
    for _, origin, offset, size in worker._fixed_allocations.values():
        reserved.setdefault(origin, []).append((offset, size))

    for view in chain(outputs, writes):
        origin = view.window.identity
        start, end = view.offset, view.offset + view.span
        if view.tensor.buffer.identity == origin and any(
            start < pos + size and pos < end for pos, size in reserved.get(origin, ())
        ):
            raise ValueError(
                f"root write overlaps reserved SRAM on Device {view.device} Core {view.core} at [{start}, {end})"
            )
        if view not in writes:
            continue
        ranges = blocked.setdefault(origin, [])
        if any(start < pos + size and pos < end for pos, size in ranges):
            raise ValueError(
                f"SRAM initialization overlaps another range on Device {view.device} Core {view.core} "
                f"at [{start}, {end})"
            )
        ranges.append((start, view.span))
