# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Fabric windows owned by one SubWorker process, addressed by domain reference."""

from __future__ import annotations

import struct
import threading
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field

import _task_interface as _native

from .buffer_export import BufferExport, BufferImportError, BufferMapping, _VmmMapping
from .comm_domain import CommDomainRef
from .global_comm_domain import GLOBAL_DOMAIN_MAX_RANKS

# A zero count releases the reference. A map command carries one export per rank.
_HEADER = struct.Struct("<8sQQII")
_EXPORT = struct.Struct("<QIqQ128s")


def header(ref, count, rank=0):
    return _HEADER.pack(ref.owner_instance_id, ref.domain_id, ref.generation, count, rank)


def unpack_header(payload):
    owner, domain, generation, count, rank = _HEADER.unpack_from(payload)
    if count > GLOBAL_DOMAIN_MAX_RANKS or (count and rank >= count):
        raise ValueError("invalid SubWorker domain size or rank")
    return CommDomainRef(owner, domain, generation), count, rank, payload[_HEADER.size :]


def pack_export(exported):
    if exported.handle_type != "fabric" or exported.shareable_handle or len(exported.fabric_handle) != 128:
        raise ValueError("SubWorker windows require Fabric V2 exports")
    return (
        _EXPORT.pack(
            exported.token, exported.device_id, exported.superpod_id, exported.mapping_bytes, exported.fabric_handle
        )
        + exported.descriptor
    )


def unpack_export(payload):
    token, device, pod, mapped, fabric = _EXPORT.unpack_from(payload)
    return BufferExport(bytes(payload[_EXPORT.size :]), token, device, 0, mapped, pod, fabric)


def _segments(segments, source_bytes, target_bytes):
    batch = []
    for src, dst, size in segments:
        if any(type(value) is not int for value in (src, dst, size)):
            raise TypeError("segment offsets and length must be integers")
        if min(src, dst) < 0 or size <= 0 or src + size > source_bytes or dst + size > target_bytes:
            raise ValueError("segment outside logical window")
        batch.append((src, dst, size))
    if not batch:
        raise ValueError("batch_put requires at least one segment")
    end = 0
    for _, dst, size in sorted(batch, key=lambda item: item[1]):
        if dst < end:
            raise ValueError("overlapping destination segments")
        end = dst + size
    return batch


@dataclass
class _Windows:
    rank: int
    exports: tuple[BufferExport, ...]
    restore_context: Callable[[], None]
    mappings: list[BufferMapping] = field(default_factory=list)
    ready: bool = False
    partial: _VmmMapping | None = None

    def close(self):
        self.ready = False
        self.restore_context()
        if self.partial is not None:
            self.partial.close()
            self.partial = None
        while self.mappings:
            self.mappings[-1].close()
            self.mappings.pop()


class SubWorkerDomainContext:
    """Synchronous peer writes valid on the calling SubWorker during this callback."""

    def __init__(self, windows):
        self._windows = windows
        self._thread = threading.get_ident()

    # This is a callback capability. Copies must share its revocation at callback exit.
    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    def batch_put(self, *, dst_rank: int, segments) -> None:
        """Write disjoint destination ranges. Offsets and lengths are in bytes."""
        windows = self._windows
        if windows is None or threading.get_ident() != self._thread or not windows.ready:
            raise RuntimeError("SubWorker domain context is outside its callback")
        if type(dst_rank) is not int or not 0 <= dst_rank < len(windows.mappings) or dst_rank == windows.rank:
            raise ValueError("dst_rank must be a peer in this domain")
        source = windows.mappings[windows.rank]
        target = windows.mappings[dst_rank]
        batch = _segments(segments, source.descriptor.nbytes, target.descriptor.nbytes)
        for src, dst, size in batch:
            _native._buffer_fabric_put(int(source._handle), int(target._handle), src, dst, size)


class SubWorkerDomains:
    """The executor serializes control and callbacks on one thread."""

    def __init__(self):
        self._domains: dict[CommDomainRef, _Windows] = {}
        self._device = None
        self._restore_context = None

    def control(self, payload):
        ref, count, rank, data = unpack_header(payload)
        existing = self._domains.get(ref)
        if not count:
            if data:
                raise ValueError("unexpected data on SubWorker unmap")
            if existing is not None:
                existing.close()
                del self._domains[ref]
            return
        width, extra = divmod(len(data), count)
        if extra or width <= _EXPORT.size:
            raise ValueError("invalid SubWorker domain export table")
        exports = tuple(unpack_export(data[i : i + width]) for i in range(0, len(data), width))
        if existing is not None:
            if existing.ready and existing.rank == rank and existing.exports == exports:
                return
            raise ValueError("duplicate or partially mapped SubWorker domain")
        device = exports[rank].device_id
        if self._domains and device != self._device:
            raise ValueError("one SubWorker can only map domains on one NPU")
        if self._device != device or self._restore_context is None:
            self._restore_context = _native._bind_fabric_device(device)
            self._device = device
        else:
            self._restore_context()
        windows = _Windows(rank, exports, self._restore_context)
        self._domains[ref] = windows
        for exported in exports:
            try:
                windows.mappings.append(BufferMapping(exported))
            except BufferImportError as error:
                windows.partial = error.mapping
                raise
        windows.ready = True

    @contextmanager
    def bind(self, args, bindings):
        contexts = {}
        for binding in bindings:
            ref = CommDomainRef(binding.owner_instance_id, binding.domain_id, binding.generation)
            windows = self._domains.get(ref)
            index = binding.scalar_index
            if windows is None or not windows.ready or windows.rank != binding.domain_rank:
                raise ValueError("stale or misdirected SubWorker domain reference")
            if index in contexts or not 0 <= index < args.scalar_count() or args.scalar(index) != 0:
                raise ValueError("invalid SubWorker domain scalar slot")
            contexts[index] = SubWorkerDomainContext(windows)
        args._domain_contexts = contexts
        try:
            yield
        finally:
            for context in contexts.values():
                context._windows = None
            contexts.clear()

    def close(self):
        for windows in self._domains.values():
            windows.close()
        self._domains.clear()
