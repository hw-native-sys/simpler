# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Memory operations for a selected chip on an initialized Worker."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .buffer import Buffer, FixedMemoryAddress
    from .worker import Worker


@dataclass(frozen=True)
class DynamicDeviceMemory:
    """Allocate and free caller-owned device buffers on one logical chip."""

    _worker: Worker
    _worker_id: int

    def malloc(self, nbytes: int, *, exportable: bool = False) -> Buffer:
        """Allocate a nonnegative byte count. Exportable storage requires a supporting onboard platform."""
        return self._worker._malloc_device_buffer(self._worker_id, nbytes, exportable=exportable)

    def free(self, handle: Buffer) -> None:
        """Release a buffer on its owning chip after its users and export leases retire.

        If VMM cleanup fails, retry with the same buffer or close the Worker.
        """
        self._worker._free_device_buffer(handle, self._worker_id)


@dataclass(frozen=True)
class FixedDeviceMemory:
    """Borrow initialized device windows whose backing is owned by the Worker."""

    _worker: Worker
    _worker_id: int

    def get_base_addr(self, memory: str | None = None, *, coreid: int | None = None) -> FixedMemoryAddress:
        """Return the global window or the local application window for coreid."""
        return self._worker._get_fixed_memory_address(self._worker_id, memory, coreid)
