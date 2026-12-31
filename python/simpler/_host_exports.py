# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Host shared-memory exports retained through NumPy and memoryview derivatives."""

from __future__ import annotations

import ctypes
import mmap
import os
import threading
import weakref
from collections.abc import Callable, Iterable
from contextlib import AbstractContextManager, ExitStack, nullcontext
from functools import cache
from multiprocessing.shared_memory import SharedMemory
from typing import Any


class HostSharedMemory(SharedMemory):
    """SharedMemory whose exported carriers pin the mmap until their final release."""

    def __init__(self, *args: Any, **kwargs: Any):
        self._init_exports()
        super().__init__(*args, **kwargs)

    def _init_exports(self):
        self._export_pid = os.getpid()
        self._export_lock = threading.RLock()
        self._export_count = 0
        self._domain_borrows: dict[int, str] = {}
        self._closing = False
        self._release_guard: Callable[[], AbstractContextManager[None]] = nullcontext

    def _check_pid(self) -> None:
        if os.getpid() != self._export_pid:
            raise ValueError("Host mapping belongs to another process")

    @property
    def buf(self) -> memoryview | None:
        """Export bytes while retaining the mapping through all carrier derivatives."""
        self._check_pid()
        with self._export_lock:
            if self._mmap is None:
                return None
            if self._closing:
                raise BufferError("Host mapping is closing; new CPU exports are forbidden")
            # NumPy can keep a temporary memoryview's base instead of the view.
            # The carrier retains a real mmap export until every derivative dies.
            backing = memoryview(self._mmap)
            try:
                address = ctypes.addressof(ctypes.c_ubyte.from_buffer(backing))
                carrier = (ctypes.c_ubyte * self.size).from_address(address)
            except BaseException:
                backing.release()
                raise
            finalizer = weakref.finalize(carrier, self._release_export, backing)
            finalizer.atexit = False
            self._export_count += 1
            return memoryview(carrier).cast("B")

    def _release_export(self, backing: memoryview) -> None:
        if os.getpid() != self._export_pid:
            backing.release()
            return
        with self._export_lock:
            backing.release()
            self._export_count -= 1

    def block_new_exports(self) -> None:
        """Stop new views while a failed peer copy retains its existing pin."""
        with self._export_lock:
            self._closing = True

    def seal(self) -> None:
        """Reject live exports before permanently closing new export admission."""
        seal_host_mappings((self,))

    def close(self) -> None:
        if not hasattr(self, "_export_pid"):
            return
        self._check_pid()
        with self._release_guard(), self._export_lock:
            self.seal()
            super().close()

    def unlink(self) -> None:
        self._check_pid()
        with self._release_guard(), self._export_lock:
            self.seal()
            super().unlink()


@cache
def _libc_memfd_create() -> Callable[[bytes, int], int]:
    """Resolve the libc binding lazily on Python builds without os.memfd_create."""
    create = ctypes.CDLL(None, use_errno=True).memfd_create
    create.argtypes = [ctypes.c_char_p, ctypes.c_uint]
    create.restype = ctypes.c_int
    return create


def _create_memfd() -> int:
    if hasattr(os, "memfd_create"):
        return os.memfd_create("simpler-host", os.MFD_CLOEXEC)
    create = _libc_memfd_create()
    fd = create(b"simpler-host", 1)  # MFD_CLOEXEC
    if fd < 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    return fd


class HostMemfd(HostSharedMemory):
    """Anonymous Host storage with the same close/export fences as shared memory."""

    def __init__(self, size: int, fd: int | None = None):
        self._init_exports()
        self._name = "simpler-host"
        self._size = size
        self._buf = None
        self._mmap = None
        self._fd = _create_memfd() if fd is None else os.dup(fd)
        try:
            if fd is None:
                os.ftruncate(self._fd, size)
            elif os.fstat(self._fd).st_size != size:
                raise ValueError("Host FD size does not match import")
            self._mmap = mmap.mmap(self._fd, size, flags=mmap.MAP_SHARED)
        except BaseException:
            self.close()
            raise

    def fileno(self) -> int:
        self._check_pid()
        return self._fd

    def unlink(self) -> None:
        # There is no name or resource-tracker registration to remove.
        self._check_pid()


def seal_host_mappings(mappings: Iterable[HostSharedMemory], *, seal: bool = True) -> None:
    """Reject live exports and optionally close admission for the whole set."""
    ordered = sorted({id(mapping): mapping for mapping in mappings}.values(), key=id)
    for mapping in ordered:
        mapping._check_pid()
    with ExitStack() as locks:
        for mapping in ordered:
            locks.enter_context(mapping._export_lock)
        for mapping in ordered:
            if mapping._domain_borrows:
                users = ", ".join(mapping._domain_borrows.values())
                raise BufferError(f"{users}; wait for each domain to be freed or for Worker cleanup")
            if mapping._export_count:
                raise BufferError(
                    f"Host mapping {mapping.name!r} has live CPU exports; "
                    "drop arrays and release memoryviews before closing or releasing storage"
                )
        if seal:
            for mapping in ordered:
                mapping._closing = True
