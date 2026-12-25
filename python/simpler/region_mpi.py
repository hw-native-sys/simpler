# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Bounded requests over the existing Direct MPI command tags."""

from __future__ import annotations

import ctypes
import math
import struct
import time
from collections.abc import Collection
from dataclasses import dataclass
from enum import IntEnum

from .comm_provider import _require_int32
from .comm_region import NotifyOp, RegionCounter, RegionPartSpan, SignalTestResult, WaitCmp
from .region_owner import OwnerRollbackError, RegionOwner
from .remote_l3_protocol import MAX_INLINE_PAYLOAD_BYTES


class Operation(IntEnum):
    OPEN = 1
    CLOSE = 2
    WRITE = 3
    READ = 4
    NOTIFY = 5
    TEST = 6
    LOOKUP = 7
    UPLOAD = 8
    DOWNLOAD = 9


class RegionExchangeError(RuntimeError):
    """Request identity comes from the correlated exchange, independent of the diagnostic."""

    def __init__(self, message: str, worker_id: int, operation: Operation, identity: tuple[bytes, int]):
        super().__init__(message)
        self.worker_id = worker_id
        self.operation = operation
        self.allocation_identity = identity


class RegionRejected(RegionExchangeError):
    """The executor confirmed that it rejected this operation."""


_HEADER = struct.Struct("<B8sQ")
_PAIR = struct.Struct("<QQ")
_SIGNAL = struct.Struct("<QiB")
_SAMPLE = struct.Struct("<?i")
_REFERENCE = struct.Struct("<QQQ?")
_COPY = struct.Struct("<QQQQQ")
_MAX_NAME = 128
_OK = b"\x00"
_ERROR = b"\x01"


def _name_bytes(name: str) -> bytes:
    if not isinstance(name, str) or not name or len(name.encode()) > _MAX_NAME or "\x00" in name:
        raise ValueError("Region Host buffer name must contain 1 to 128 UTF-8 bytes without NUL")
    return name.encode()


def prepare_host_buffer(name: str, data, *, writable: bool) -> tuple[bytes, tuple[memoryview, bool]]:
    """Borrow application storage without importing any address from the parent."""
    key = _name_bytes(name)
    if not isinstance(writable, bool):
        raise TypeError("writable must be bool")
    with memoryview(data) as view:
        if "O" in view.format or "P" in view.format:
            raise ValueError("Host buffers cannot contain object or pointer fields")
        if not view.c_contiguous or not view.nbytes or (writable and view.readonly):
            raise ValueError("expected nonempty contiguous storage with the requested access")
        return key, (view.cast("B"), writable)


@dataclass(frozen=True)
class RemoteHostBuffer:
    """A bounded L2 Host reference valid only on its originating Region."""

    binding: object
    buffer_id: int
    generation: int
    nbytes: int
    writable: bool


class RegionService:
    """L2 command-loop state. Requests never wait for a device signal here."""

    def __init__(self, spec, exports):
        self.spec = spec
        self.owners: dict[tuple[bytes, int], RegionOwner] = {}
        self.draining = False
        self.release_blocked = False
        self.staged_tokens: Collection[int] = ()
        self.session: bytes | None = None
        self.last_transaction = 0
        self.sequence = 0
        self.names = {name: index for index, name in enumerate(exports, 1)}
        self.views = dict(enumerate(exports.values(), 1))

    def handle(self, sequence: int, request: bytes, *, active: bool) -> bytes:
        if sequence != self.sequence + 1:
            raise RuntimeError("out-of-order MPI Region request")
        self.sequence = sequence
        try:
            op, session, transaction = _HEADER.unpack_from(request)
            result = self._dispatch(Operation(op), (session, transaction), request[_HEADER.size :], active)
            return _OK + result
        except OwnerRollbackError:
            # The executor must terminate before admitting another task or reusing storage.
            raise
        except (ValueError, KeyError, struct.error, OverflowError, RuntimeError) as exc:
            return _ERROR + str(exc).encode()[:1024]

    def _dispatch(self, op, key, body, active):
        session, transaction = key
        if self.draining and op != Operation.CLOSE:
            raise RuntimeError("L2 accepts only Region release while draining")
        if op in (Operation.OPEN, Operation.CLOSE) and (active or self.staged_tokens):
            raise ValueError("cannot change Region lifetime during an L2 task")
        if op == Operation.OPEN:
            if self.session not in (None, session) or transaction <= self.last_transaction:
                raise ValueError("stale MPI Region identity")
            payload, counters = _PAIR.unpack(body)
            self.session = session
            self.last_transaction = transaction
            try:
                owner = RegionOwner(self.spec.platform, self.spec.device_ids[0], payload, counters)
            except OwnerRollbackError as exc:
                self.owners[key] = exc.owner
                raise
            self.owners[key] = owner
            return _PAIR.pack(owner.payload_view.local_base, owner.counter_view.local_base)
        owner = self.owners.get(key)
        if owner is None:
            raise ValueError("unknown or closed MPI Region")
        if op == Operation.CLOSE:
            if self.release_blocked:
                raise RuntimeError("cannot release Region before confirmed staging drain")
            if body:
                raise ValueError("unexpected Region close payload")
            owner.close()
            del self.owners[key]
            return b""
        if op == Operation.LOOKUP:
            index = self.names.get(body)
            if index is None:
                raise ValueError("unknown Region Host buffer")
            view, writable = self.views[index]
            return _REFERENCE.pack(index, transaction, view.nbytes, writable)
        if op in (Operation.UPLOAD, Operation.DOWNLOAD):
            self._copy(owner, transaction, body, to_device=op == Operation.UPLOAD)
            return b""
        if op in (Operation.WRITE, Operation.READ):
            return self._inline(owner, op, body)
        offset, value, mode = _SIGNAL.unpack(body)
        if op == Operation.NOTIFY:
            owner.notify(offset, value, NotifyOp(mode))
            return b""
        sample = owner.test(offset, value, WaitCmp(mode))
        return _SAMPLE.pack(sample.matched, sample.observed)

    def _copy(self, owner, transaction, body, *, to_device):
        index, generation, start, offset, size = _COPY.unpack(body)
        if generation != transaction or index not in self.views:
            raise ValueError("stale Region Host buffer")
        view, writable = self.views[index]
        if not to_device and not writable:
            raise ValueError("Region Host buffer was not published for output")
        RegionPartSpan(0, view.nbytes).validate_range(start, size, "Region Host buffer")
        owner.copy_host(offset, view[start : start + size], to_device=to_device)

    @staticmethod
    def _inline(owner, op, body):
        offset, size = _PAIR.unpack_from(body)
        data = body[_PAIR.size :]
        if not 0 < size <= MAX_INLINE_PAYLOAD_BYTES or len(data) != (size if op == Operation.WRITE else 0):
            raise ValueError("invalid inline Region size")
        if op == Operation.READ:
            return owner.read(offset, size)
        owner.write(offset, data)
        return b""


class RegionClient:
    """Synchronous L3 operations with replies scoped to a single Region."""

    def __init__(self, session, worker_id, identity, layout):
        self._hub = session.hub
        self._timeout = session.topology.session_timeout_s
        self._worker_id = worker_id
        self._identity = identity
        self._binding = object()
        self._layout = layout

    def _request(self, op, body, expected=0):
        message = _HEADER.pack(op, *self._identity) + body
        try:
            result = self._hub.region_exchange(self._worker_id, message, self._timeout)
        except (RuntimeError, OSError) as exc:
            raise RegionExchangeError(str(exc), self._worker_id, op, self._identity) from exc
        if result[:1] == _ERROR:
            raise RegionRejected(result[1:].decode(errors="replace"), self._worker_id, op, self._identity)
        if result[:1] != _OK or len(result) != expected + 1:
            raise RegionExchangeError("malformed MPI Region reply", self._worker_id, op, self._identity)
        return result[1:]

    def open(self):
        body = _PAIR.pack(self._layout.payload_bytes, self._layout.counter_bytes)
        return _PAIR.unpack(self._request(Operation.OPEN, body, _PAIR.size))

    def close(self):
        self._request(Operation.CLOSE, b"")

    def host_buffer(self, name):
        result = self._request(Operation.LOOKUP, _name_bytes(name), _REFERENCE.size)
        return RemoteHostBuffer(self._binding, *_REFERENCE.unpack(result))

    def transfer(self, ref, offset, nbytes, *, to_device):
        if not to_device and not ref.writable:
            raise ValueError("Region Host buffer was not published for output")
        if ref.binding is not self._binding:
            raise ValueError("Host buffer belongs to another Region")
        size = ref.nbytes if nbytes is None else nbytes
        RegionPartSpan(0, ref.nbytes).validate_range(0, size, "Region Host buffer")
        RegionPartSpan(0, self._layout.payload_bytes).validate_range(offset, size, "Region payload")
        body = _COPY.pack(ref.buffer_id, ref.generation, 0, offset, size)
        self._request(Operation.UPLOAD if to_device else Operation.DOWNLOAD, body)

    def write_bytes(self, span, offset, host_ptr, nbytes):
        span.validate_range(offset, nbytes, "Region write")
        for start in range(0, nbytes, MAX_INLINE_PAYLOAD_BYTES):
            size = min(MAX_INLINE_PAYLOAD_BYTES, nbytes - start)
            body = _PAIR.pack(span.offset + offset + start, size)
            self._request(Operation.WRITE, body + ctypes.string_at(host_ptr + start, size))

    def read_bytes(self, span, offset, host_ptr, nbytes):
        span.validate_range(offset, nbytes, "Region read")
        for start in range(0, nbytes, MAX_INLINE_PAYLOAD_BYTES):
            size = min(MAX_INLINE_PAYLOAD_BYTES, nbytes - start)
            body = _PAIR.pack(span.offset + offset + start, size)
            data = self._request(Operation.READ, body, size)
            ctypes.memmove(host_ptr + start, data, size)

    def counter(self, offset):
        if offset < 0 or offset % 4 or offset + 4 > self._layout.counter_bytes:
            raise ValueError("counter must be aligned and inside the counter area")
        return RegionCounter(self, offset)

    def notify(self, offset, value, op):
        body = _SIGNAL.pack(offset, _require_int32("value", value), NotifyOp(op))
        self._request(Operation.NOTIFY, body)

    def test(self, offset, value, cmp):
        body = _SIGNAL.pack(offset, _require_int32("value", value), WaitCmp(cmp))
        result = self._request(Operation.TEST, body, _SAMPLE.size)
        return SignalTestResult(*_SAMPLE.unpack(result))

    def wait(self, offset, value, cmp, timeout):
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Region wait requires a finite positive timeout")
        deadline = time.monotonic() + timeout
        while True:
            sample = self.test(offset, value, cmp)
            if sample.matched:
                return sample.observed
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"SIGNAL_WAIT timed out; observed={sample.observed}")
            time.sleep(min(remaining, 0.00005))
