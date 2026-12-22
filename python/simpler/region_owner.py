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
import logging
import operator

from _task_interface import (
    _mailbox_load_i32,
    _mailbox_store_i32,
    _region_vmm_allocate_export,
    _region_vmm_begin,
    _region_vmm_owner_counter,
    _region_vmm_release,
    _region_vmm_zero_bytes,
    _worker_host_counter_map_supported,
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
from .comm_region import CounterPart, HostVmmCopyAccess, NotifyOp, RegionPartSpan, SignalTestResult, WaitCmp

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
        self._acl.aclrtMemcpy.argtypes = [ptr, size, ptr, size, ctypes.c_int]
        self._ctx = ptr()
        _check(self._acl.aclrtGetCurrentContext(ctypes.byref(self._ctx)), "aclrtGetCurrentContext")
        if not self._ctx.value:
            raise RuntimeError("remote Region has no current ACL context")

    def put(self, address: int, data: bytes) -> None:
        _check(self._acl.aclrtMemcpy(address, len(data), data, len(data), 1), "aclrtMemcpy H2D")

    def transfer(self, device: int, host: int, size: int, *, to_device: bool) -> None:
        destination, source, mode = (device, host, 1) if to_device else (host, device, 2)
        _check(self._acl.aclrtMemcpy(destination, size, source, size, mode), "registered Host copy")

    def get(self, address: int, nbytes: int) -> bytes:
        data = ctypes.create_string_buffer(nbytes)
        _check(self._acl.aclrtMemcpy(data, nbytes, address, nbytes, 2), "aclrtMemcpy D2H")
        return data.raw


class OwnerRollbackError(RuntimeError):
    def __init__(self, owner):
        super().__init__("Region allocation rollback unconfirmed")
        self.owner = owner


class RegionOwner:
    """Chip owner with disjoint payload and counter allocations."""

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
        self._pending_release: dict[int, bool] = {}
        self._buffers: list[ctypes.Array] = []
        self._mapped_counter: CounterPart | None = None
        try:
            self.payload_view = self._allocate(RegionPartKind.PAYLOAD, payload_bytes)
            self.counter_view = self._allocate(RegionPartKind.COUNTER, counter_bytes)
            validate_independent_local_views(self.payload_view, self.counter_view)
            self._copies = None if self._sim else _AclCopies()
            logging.getLogger(__name__).info("L2 Counter access for device %d: %s", device_id, self.counter_access)
        except BaseException:
            try:
                self.close()
            except BaseException as exc:
                raise OwnerRollbackError(self) from exc
            raise

    def _allocate(self, kind: RegionPartKind, nbytes: int) -> RegionPartLocalView:
        alignment = _COUNTER_BASE_ALIGNMENT
        aligned = _align_up(nbytes, alignment)
        if self._sim:
            buffer = ctypes.create_string_buffer(aligned + alignment - 1)
            self._buffers.append(buffer)
            return RegionPartLocalView(kind, _align_up(ctypes.addressof(buffer), alignment), nbytes)
        handle = _region_vmm_begin(self._device_id)
        self._pending_release[handle] = False
        mapping = _region_vmm_allocate_export(handle, nbytes)
        if not mapping.device_addr or mapping.mapping_bytes < aligned:
            raise RuntimeError("remote Region VMM mapping does not cover its aligned span")
        chunk = 1 << 20
        for offset in range(0, nbytes, chunk):
            _region_vmm_zero_bytes(handle, offset, min(nbytes - offset, chunk))
        if kind is RegionPartKind.COUNTER and _worker_host_counter_map_supported(self._device_id):
            lease = _region_vmm_owner_counter(handle)
            if lease is not None:
                self._mapped_counter = CounterPart(RegionPartSpan(0, nbytes), HostVmmCopyAccess(lease))
        return RegionPartLocalView(kind, int(mapping.device_addr), nbytes)

    @property
    def counter_access(self) -> str:
        return "map" if self._copies is None or self._mapped_counter is not None else "copy"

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

    def copy_host(self, offset: int, view: memoryview, *, to_device: bool) -> None:
        device = self._payload_address(offset, view.nbytes)
        if view.readonly:
            if not to_device:
                raise ValueError("Region output requires writable storage")
            self.write(offset, view.tobytes())
            return
        host = ctypes.addressof(ctypes.c_char.from_buffer(view))
        if self._copies is not None:
            self._copies.transfer(device, host, view.nbytes, to_device=to_device)
        elif to_device:
            ctypes.memmove(device, host, view.nbytes)
        else:
            ctypes.memmove(host, device, view.nbytes)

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
        if self._mapped_counter is not None:
            self._mapped_counter.notify(offset, value, op)
            return
        if NotifyOp(op) is NotifyOp.Add:
            value = ctypes.c_int32(self._load(address) + value).value
        if self._copies is None:
            _mailbox_store_i32(address, value)
        else:
            self._copies.put(address, value.to_bytes(4, "little", signed=True))

    def test(self, offset: int, value: int, cmp: WaitCmp) -> SignalTestResult:
        address = self._counter_address(offset, value)
        if self._mapped_counter is not None:
            return self._mapped_counter.test(offset, value, cmp)
        compare = _COMPARE[WaitCmp(cmp)]
        observed = self._load(address)
        return SignalTestResult(bool(compare(observed, value)), observed)

    def close(self) -> None:
        self._closed = True
        self._buffers.clear()
        # Drop the borrowed counter view before the owner unmaps the allocation.
        self._mapped_counter = None
        errors = []
        for handle in reversed(tuple(self._pending_release)):
            retry = self._pending_release[handle]
            self._pending_release[handle] = True
            try:
                # The native ledger never reissues an uncertain VA release or free.
                _region_vmm_release(handle, retry_safe_only=retry)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)
            else:
                del self._pending_release[handle]
        if errors:
            raise errors[0]
