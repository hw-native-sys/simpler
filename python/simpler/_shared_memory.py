# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Non-owning shared-memory mappings; the creator controls backing lifetime."""

from __future__ import annotations

import _posixshmem
import ctypes
import mmap
import os


class SharedMemoryAttachment:
    """A local mapping without resource-tracker registration or unlink ownership."""

    def __init__(self, fd: int, *, expected: tuple[int, int, int] | None = None):
        self.name = ""
        info = os.fstat(fd)
        if expected is not None and (info.st_dev, info.st_ino, info.st_size) != expected:
            raise ValueError("Host backing identity or size changed before import")
        self.size = info.st_size
        self._mmap: mmap.mmap | None = mmap.mmap(fd, self.size)
        self._buffer: memoryview | None = memoryview(self._mmap)
        self.address = ctypes.addressof(ctypes.c_char.from_buffer(self._mmap))

    @classmethod
    def from_name(cls, name: str, *, expected: tuple[int, int, int] | None = None) -> SharedMemoryAttachment:
        fd = _posixshmem.shm_open("/" + name.lstrip("/"), os.O_RDWR, mode=0o600)
        try:
            attachment = cls(fd, expected=expected)
            attachment.name = name
            return attachment
        finally:
            os.close(fd)

    @property
    def buf(self) -> memoryview | None:
        return self._buffer

    def close(self) -> None:
        if self._buffer is not None:
            self._buffer.release()
            self._buffer = None
        if self._mmap is not None:
            self._mmap.close()
            self._mmap = None

    def __del__(self) -> None:
        if hasattr(self, "_mmap"):
            try:
                self.close()
            except (BufferError, OSError):
                pass
