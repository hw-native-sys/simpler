# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Chip-local storage and synchronous operations for a remote Region."""

from __future__ import annotations

import ctypes
import math
import operator
import time
from collections.abc import Callable
from contextlib import ExitStack

from _task_interface import (
    _mailbox_load_i32,
    _mailbox_store_i32,
    _region_vmm_allocate_export,
    _region_vmm_begin,
    _region_vmm_release,
    _region_vmm_zero_bytes,
)

from .comm_provider import (
    _COUNTER_BASE_ALIGNMENT,
    RegionPartKind,
    RegionPartLocalView,
    _align_up,
    _require_counter_logical_bytes,
    _require_int32,
    _require_positive_uint64,
    validate_independent_local_views,
)
from .comm_region import NotifyOp, RegionPartSpan, SignalTestResult, WaitCmp

_COMPARE = {
    WaitCmp.EQ: operator.eq,
    WaitCmp.NE: operator.ne,
    WaitCmp.GT: operator.gt,
    WaitCmp.GE: operator.ge,
    WaitCmp.LT: operator.lt,
    WaitCmp.LE: operator.le,
}


def _check(status: int, name: str) -> None:
    if status:
        raise RuntimeError(f"remote Region {name} failed with ACL status {status}")


class _AclCopies:
    """Synchronous ACL copies using the owning Chip's current context."""

    def __init__(self) -> None:
        self._acl = ctypes.CDLL("libascendcl.so")
        ptr, size = ctypes.c_void_p, ctypes.c_size_t
        self._acl.aclrtGetCurrentContext.argtypes = [ctypes.POINTER(ptr)]
        self._acl.aclrtSetCurrentContext.argtypes = [ptr]
        self._acl.aclrtMemcpy.argtypes = [ptr, size, ptr, size, ctypes.c_int]
        self._ctx = ptr()
        _check(self._acl.aclrtGetCurrentContext(ctypes.byref(self._ctx)), "aclrtGetCurrentContext")
        if not self._ctx.value:
            raise RuntimeError("remote Region has no current ACL context")

    def bind_thread(self) -> None:
        _check(self._acl.aclrtSetCurrentContext(self._ctx), "aclrtSetCurrentContext")

    def put(self, address: int, data: bytes) -> None:
        _check(self._acl.aclrtMemcpy(address, len(data), data, len(data), 1), "aclrtMemcpy H2D")

    def get(self, address: int, nbytes: int) -> bytes:
        data = ctypes.create_string_buffer(nbytes)
        _check(self._acl.aclrtMemcpy(data, nbytes, address, nbytes, 2), "aclrtMemcpy D2H")
        return data.raw


class RegionOwner:
    """Chip owner with disjoint Payload and Counter access. Join all services before close."""

    def __init__(
        self,
        platform: str,
        device_id: int,
        payload_bytes: int,
        counter_bytes: int,
    ) -> None:
        if platform not in ("a2a3sim", "a5sim", "a2a3", "a5"):
            raise ValueError("unsupported remote Region platform")
        self._sim = platform.endswith("sim")
        if _require_int32("device_id", device_id) < 0:
            raise ValueError("negative device_id")
        self._device_id = device_id
        _require_positive_uint64("payload_bytes", payload_bytes)
        _require_counter_logical_bytes(counter_bytes)
        self._closed = False
        self._close_error: BaseException | None = None
        self._resources = ExitStack()
        self._buffers: list[ctypes.Array] = []
        try:
            self.payload_view = self._allocate(RegionPartKind.PAYLOAD, payload_bytes)
            self.counter_view = self._allocate(RegionPartKind.COUNTER, counter_bytes)
            validate_independent_local_views(self.payload_view, self.counter_view)
            self._copies = None if self._sim else _AclCopies()
        except BaseException:
            self.close()
            raise

    def _allocate(self, kind: RegionPartKind, nbytes: int) -> RegionPartLocalView:
        alignment = _COUNTER_BASE_ALIGNMENT
        aligned = _align_up(nbytes, alignment)
        if self._sim:
            buffer = ctypes.create_string_buffer(aligned + alignment - 1)
            self._buffers.append(buffer)
            return RegionPartLocalView(kind, _align_up(ctypes.addressof(buffer), alignment), nbytes)
        handle = _region_vmm_begin(self._device_id)
        self._resources.callback(_region_vmm_release, handle)
        mapping = _region_vmm_allocate_export(handle, nbytes)
        if not mapping.device_addr or mapping.mapping_bytes < aligned:
            raise RuntimeError("remote Region VMM mapping does not cover its aligned span")
        chunk = 1 << 20
        for offset in range(0, nbytes, chunk):
            _region_vmm_zero_bytes(handle, offset, min(nbytes - offset, chunk))
        return RegionPartLocalView(kind, int(mapping.device_addr), nbytes)

    def bind_thread(self) -> None:
        self._require_open()
        if self._copies is not None:
            self._copies.bind_thread()

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("remote Region owner is closed")

    def _payload_address(self, offset: int, nbytes: int) -> int:
        self._require_open()
        if any(not isinstance(v, int) or isinstance(v, bool) for v in (offset, nbytes)):
            raise TypeError("payload offset and nbytes must be int")
        RegionPartSpan(0, self.payload_view.logical_bytes).validate_range(offset, nbytes, "payload")
        return self.payload_view.local_base + offset

    def write(self, offset: int, data: bytes) -> None:
        if not isinstance(data, bytes):
            raise TypeError("payload data must be bytes")
        destination = self._payload_address(offset, len(data))
        if self._copies is None:
            ctypes.memmove(destination, data, len(data))
        else:
            self._copies.put(destination, data)

    def read(self, offset: int, nbytes: int) -> bytes:
        source = self._payload_address(offset, nbytes)
        if self._copies is None:
            return ctypes.string_at(source, nbytes)
        return self._copies.get(source, nbytes)

    def _counter_address(self, offset: int, value: int) -> int:
        self._require_open()
        _require_int32("counter operand", value)
        if (
            not isinstance(offset, int)
            or isinstance(offset, bool)
            or offset < 0
            or offset % 4
            or offset + 4 > self.counter_view.logical_bytes
        ):
            raise ValueError("counter offset must be 4-byte aligned and inside the counter range")
        return self.counter_view.local_base + offset

    def _load(self, address: int) -> int:
        if self._copies is None:
            return _mailbox_load_i32(address)
        return int.from_bytes(self._copies.get(address, 4), "little", signed=True)

    def notify(self, offset: int, value: int, op: NotifyOp) -> None:
        address = self._counter_address(offset, value)
        if NotifyOp(op) is NotifyOp.Add:
            value = ctypes.c_int32(self._load(address) + value).value
        if self._copies is None:
            _mailbox_store_i32(address, value)
        else:
            self._copies.put(address, value.to_bytes(4, "little", signed=True))

    def test(self, offset: int, value: int, cmp: WaitCmp) -> SignalTestResult:
        compare = _COMPARE[WaitCmp(cmp)]
        observed = self._load(self._counter_address(offset, value))
        return SignalTestResult(bool(compare(observed, value)), observed)

    def wait(self, offset: int, value: int, cmp: WaitCmp, timeout: float, cancelled: Callable[[], bool]) -> int:
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("region counter wait requires a finite positive timeout")
        address = self._counter_address(offset, value)
        compare = _COMPARE[WaitCmp(cmp)]
        deadline = time.monotonic() + timeout
        while not cancelled():
            observed = self._load(address)
            if compare(observed, value):
                return observed
            if time.monotonic() >= deadline:
                raise TimeoutError(f"SIGNAL_WAIT timed out; observed={observed}")
        raise RuntimeError("region counter wait cancelled")

    def close(self) -> None:
        if self._close_error is not None:
            raise self._close_error
        self._closed = True
        self._buffers.clear()
        try:
            self._resources.close()
        except BaseException as exc:
            self._close_error = exc
            raise
