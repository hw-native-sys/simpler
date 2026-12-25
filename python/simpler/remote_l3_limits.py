# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""SLR3 frame limits shared by extension-free launcher code."""

from __future__ import annotations

import os
from pathlib import Path

FRAME_HEADER_BYTES = 40
MAX_FRAME_PAYLOAD_BYTES = 16 * 1024 * 1024
MAX_FRAME_BYTES = FRAME_HEADER_BYTES + MAX_FRAME_PAYLOAD_BYTES


def _memory_cgroups() -> list[tuple[Path, str, str]]:
    """Resolve memory-controller paths from the current process to the mount root."""
    root = Path("/sys/fs/cgroup")
    controllers = {
        "": (root, "memory.max", "memory.current"),
        "memory": (root / "memory", "memory.limit_in_bytes", "memory.usage_in_bytes"),
    }
    try:
        memberships = Path("/proc/self/cgroup").read_text().splitlines()
    except OSError:
        return list(controllers.values())

    paths = []
    for line in memberships:
        fields = line.split(":", 2)
        if len(fields) != 3:
            continue
        _, names, member = fields
        if names and "memory" not in names.split(","):
            continue
        mount, limit, usage = controllers["memory" if names else ""]
        relative = Path(member.lstrip("/"))
        if ".." in relative.parts:
            relative = Path()
        for group in (relative, *relative.parents):
            paths.append((mount / group, limit, usage))
    return paths or list(controllers.values())


def _available_host_bytes() -> int:
    try:
        available = next(
            int(line.split()[1]) * 1024
            for line in Path("/proc/meminfo").read_text().splitlines()
            if line.startswith("MemAvailable:")
        )
    except (OSError, StopIteration):
        available = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    for root, limit, usage in _memory_cgroups():
        try:
            remaining = int((root / limit).read_text()) - int((root / usage).read_text())
        except (OSError, ValueError):
            continue
        available = min(available, max(0, remaining))
    return available


def mpi_staging_limit(ranks: int, pending_bytes: int, *, executor: bool = False, host_routes: int | None = None) -> int:
    """Bound per-route staging by Host storage and the aggregate MPI receipt budget."""
    try:
        available = _available_host_bytes()
        if executor:
            shm = os.statvfs("/dev/shm")
            available = min(available, shm.f_bavail * shm.f_frsize)
    except (OSError, ValueError):
        # Without a memory budget only the active task can be admitted.
        return 1
    # One maximum frame per slot. Each successor also needs an outstanding receipt.
    slots = available // ((host_routes or ranks) * MAX_FRAME_BYTES)
    receipts = pending_bytes // (ranks * (FRAME_HEADER_BYTES + 1))
    # The active task needs no staging slot. Keep serial dispatch available on small hosts.
    return max(1, min(slots, receipts + 1))
