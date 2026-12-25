# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Descriptors for existing storage used by communication windows."""

from __future__ import annotations

import operator
import os
import stat
import struct
from abc import ABC, abstractmethod
from dataclasses import dataclass

from _task_interface import AccessMode, AddressSpace

# L3 sends each L2 a tagged descriptor. The common request already carries nbytes.
_FILE = 1
_FILE_HEADER = struct.Struct("<IIQQQ")  # kind, path length, offset, device, inode


@dataclass(frozen=True)
class _WindowBinding:
    """Immutable reuse identity and control data, without process-local pointers."""

    nbytes: int
    access: AccessMode
    payload: bytes


class WindowSource(ABC):
    """Existing storage for one member's window. Use a supported concrete source."""

    nbytes: int
    address_space: AddressSpace
    access: AccessMode

    @abstractmethod
    def _capture(self, engines: tuple[str, ...]) -> _WindowBinding:
        """Validate the storage and snapshot its identity on every allocation or reuse."""


@dataclass(frozen=True)
class FileSource(WindowSource):
    """Borrow a byte range of a writable regular file for A5 Host URMA reads.

    Keep the file stable until ``handle.freed`` is true or Worker cleanup completes. The shared
    mapping is writable even though the member buffer is an input.
    """

    path: str | os.PathLike[str]
    nbytes: int
    offset: int = 0
    address_space = AddressSpace.HOST
    access = AccessMode.READ

    def _capture(self, engines: tuple[str, ...]) -> _WindowBinding:
        if engines != ("urma",):
            raise ValueError("FileSource requires the URMA workspace")
        offset, nbytes = operator.index(self.offset), operator.index(self.nbytes)
        path = os.path.realpath(os.fsdecode(self.path))
        info = os.stat(path)
        if not stat.S_ISREG(info.st_mode) or offset < 0 or nbytes <= 0 or offset + nbytes > info.st_size:
            raise ValueError("FileSource requires an in-bounds, non-empty regular file range")
        encoded = os.fsencode(path)
        header = _FILE_HEADER.pack(_FILE, len(encoded), offset, info.st_dev, info.st_ino)
        return _WindowBinding(nbytes, AccessMode.READ, header + encoded)


def decode_window_source(payload: bytes) -> dict:
    """Translate the L3 descriptor into native allocation arguments in the owning L2."""
    if len(payload) < _FILE_HEADER.size:
        raise ValueError("truncated window source")
    kind, count, offset, device, inode = _FILE_HEADER.unpack_from(payload)
    if kind != _FILE:
        raise ValueError(f"unknown window source kind {kind}")
    end = _FILE_HEADER.size + count
    path = os.fsdecode(payload[_FILE_HEADER.size : end])
    if end > len(payload) or any(payload[end:]) or not os.path.isabs(path) or "\x00" in path:
        raise ValueError("invalid file window source")
    return dict(host_file_path=path, host_file_offset=offset, host_file_device=device, host_file_inode=inode)
