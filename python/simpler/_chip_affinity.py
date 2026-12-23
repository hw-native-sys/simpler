# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Plan CPU masks before fork for the local A5 HBG chip processes."""

from __future__ import annotations

import os
import stat
import sys
from collections.abc import Sequence
from pathlib import Path

_SYSTEM = Path("/sys/devices/system")
# Leave room for submission, recording and progress to run concurrently.
_MIN_CORES_PER_RANK = 3


def _cpu_list(path: Path) -> set[int]:
    cpus: set[int] = set()
    text = path.read_text().strip()
    if not text:  # A memory-only node may have no CPUs.
        return cpus
    for interval in text.split(","):
        first, sep, last = interval.partition("-")
        lo = int(first)
        hi = int(last) if sep else lo
        if lo < 0 or hi < lo:
            raise ValueError("invalid CPU range")
        cpus.update(range(lo, hi + 1))
    return cpus


def _node_cores(allowed: set[int], nodes: Sequence[int]) -> dict[int, list[frozenset[int]]]:
    """Group allowed hardware threads by physical core and NUMA node."""
    result: dict[int, list[frozenset[int]]] = {}
    remaining = allowed.copy()
    for node in nodes:
        path = _SYSTEM / "node" / f"node{node}" / "cpulist"
        cpus = _cpu_list(path) & allowed
        if not cpus <= remaining:
            return {}
        remaining.difference_update(cpus)
        for cpu in sorted(cpus):
            if cpu not in cpus:
                continue
            siblings = _cpu_list(_SYSTEM / "cpu" / f"cpu{cpu}" / "topology/thread_siblings_list") & allowed
            if cpu not in siblings or not siblings <= cpus:
                return {}
            result.setdefault(node, []).append(frozenset(siblings))
            cpus.difference_update(siblings)
    return {} if remaining else result


def _device_node(device_id: int) -> int | None:
    """Use a kernel device association when exported. Never initialize a device before fork."""
    from _task_interface import _driver_visible_device_id  # noqa: PLC0415

    # A container may renumber the driver-visible devices independently of
    # the host's character devices. The parent cannot verify that mapping.
    if os.environ.get("ASCEND_VISIBLE_DEVICES"):
        return None
    driver_id = _driver_visible_device_id(device_id)
    if driver_id is None:
        return None
    try:
        dev = Path(f"/dev/davinci{driver_id}").stat()
        if not stat.S_ISCHR(dev.st_mode):
            return None
        name = f"{os.major(dev.st_rdev)}:{os.minor(dev.st_rdev)}"
        node = int((Path("/sys/dev/char") / name / "device/numa_node").read_text())
        return node if node >= 0 else None
    except (OSError, ValueError):
        return None


def _distances(node: int, nodes: Sequence[int]) -> dict[int, int]:
    try:
        row = (_SYSTEM / "node" / f"node{node}/distance").read_text().split()
        if len(row) == len(nodes):
            return dict(zip(nodes, map(int, row)))
    except (OSError, ValueError):
        pass
    return {}


def _partition(
    cores: dict[int, list[frozenset[int]]], nodes: Sequence[int], preferred: Sequence[int | None]
) -> tuple[frozenset[int], ...]:
    # A node can give its kth rank at most floor(cores / k) cores while
    # giving the earlier k-1 ranks the same share. The Nth largest such
    # share is the best minimum attainable without splitting a rank.
    count = len(preferred)
    slots = sorted(
        ((len(group) // k, node) for node, group in cores.items() for k in range(1, count + 1)),
        key=lambda pair: -pair[0],
    )
    if len(slots) < count or slots[count - 1][0] < _MIN_CORES_PER_RANK:
        return ()
    cutoff = slots[count - 1][0]
    slots = [entry for entry in slots if entry[0] >= cutoff]
    ranks: dict[int, list[int]] = {node: [] for node in cores}
    unknown: list[int] = []
    overflow: list[tuple[int, int]] = []
    # Reserve every possible local slot before a displaced rank can take it.
    for rank, home in enumerate(preferred):
        if home is None:
            unknown.append(rank)
            continue
        index = next((i for i, (_, node) in enumerate(slots) if node == home), None)
        if index is None:
            overflow.append((rank, home))
            continue
        slots.pop(index)
        ranks[home].append(rank)

    # Ties keep the larger share first.
    hints: dict[int, dict[int, int]] = {}
    for rank, home in overflow:
        if home not in hints:
            hints[home] = _distances(home, nodes)
        distances = hints[home]
        index = min(range(len(slots)), key=lambda i: distances.get(slots[i][1], sys.maxsize))
        _, node = slots.pop(index)
        ranks[node].append(rank)

    # Keep consecutive ranks together when there is no device locality hint.
    owners = sorted(node for _, node in slots[: len(unknown)])
    for rank, node in zip(unknown, owners):
        ranks[node].append(rank)

    masks: list[frozenset[int]] = [frozenset()] * count
    for node, group in ranks.items():
        if not group:
            continue
        width, extra = divmod(len(cores[node]), len(group))
        start = 0
        for i, rank in enumerate(sorted(group)):
            stop = start + width + int(i < extra)
            masks[rank] = frozenset().union(*cores[node][start:stop])
            start = stop
    return tuple(masks)


def _shared_l3(cpu: int) -> frozenset[int]:
    cache = _SYSTEM / "cpu" / f"cpu{cpu}" / "cache"
    # Cache indices are platform-specific. Require an unambiguous unified L3.
    (index,) = (
        path
        for path in cache.glob("index*")
        if (path / "level").read_text().strip() == "3" and (path / "type").read_text().strip() == "Unified"
    )
    return frozenset(_cpu_list(index / "shared_cpu_list"))


def _prefer_shared_l3(
    masks: tuple[frozenset[int], ...], cores: dict[int, list[frozenset[int]]]
) -> tuple[frozenset[int], ...]:
    """Keep submission and recording in one cache without changing a rank's NUMA placement."""
    assigned = frozenset().union(*masks)
    reports: dict[frozenset[int], set[int]] = {}
    core_ids: set[int] = set()
    try:
        for node in cores.values():
            for siblings in node:
                if siblings.isdisjoint(assigned):
                    continue
                core_ids.add(min(siblings))
                for cpu in siblings:
                    shared = _shared_l3(cpu)
                    if not siblings <= shared:
                        return masks
                    reports.setdefault(shared, set()).add(cpu)
    except (OSError, ValueError):
        return masks

    # Check only assigned CPUs, but keep the full sharing list for selection.
    if any(shared & assigned != cpus for shared, cpus in reports.items()):
        return masks

    # A strict majority identifies at most one whole cache per rank and
    # avoids shrinking a large mask to a small fraction of its capacity.
    selected: list[frozenset[int]] = []
    width = None
    for mask in masks:
        minimum = max(_MIN_CORES_PER_RANK, len(mask & core_ids) // 2 + 1)
        group = next((cpus for cpus in reports if cpus <= mask and len(cpus & core_ids) >= minimum), None)
        if group is None:
            return masks
        count = len(group & core_ids)
        if width is not None and count != width:
            return masks
        width = count
        selected.append(group)
    return tuple(selected)


def plan_chip_cpus(platform: str, runtime: str, device_ids: Sequence[int]) -> tuple[frozenset[int], ...]:
    """Return a disjoint mask per local rank, or leave the inherited policy in place."""
    if sys.platform != "linux" or platform != "a5" or runtime != "host_build_graph" or len(device_ids) < 2:
        return ()
    try:
        allowed = os.sched_getaffinity(0)
        if len(allowed) < len(device_ids) * _MIN_CORES_PER_RANK:
            return ()
        nodes = sorted(int(path.name[4:]) for path in (_SYSTEM / "node").glob("node[0-9]*"))
        cores = _node_cores(allowed, nodes)
        if not cores:
            return ()
        masks = _partition(cores, nodes, [_device_node(device) for device in device_ids])
        return _prefer_shared_l3(masks, cores) if masks else ()
    except (OSError, ValueError):
        return ()


def bind_chip_cpus(mask: frozenset[int]) -> None:
    """Narrow only the forked chip thread, before it creates its own threads."""
    try:
        if mask and mask <= os.sched_getaffinity(0):
            os.sched_setaffinity(0, mask)
    except OSError:
        # A container may deny binding or change the cpuset during startup.
        return
