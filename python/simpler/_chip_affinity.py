# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Plan CPU and memory placement for local A5 HBG chip processes."""

from __future__ import annotations

import ctypes
import logging
import os
import stat
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

_SYSTEM = Path("/sys/devices/system")
# Leave room for submission, recording and progress to run concurrently.
_MIN_CORES_PER_RANK = 3


class ChipAffinity(NamedTuple):
    cpus: frozenset[int]
    memory_node: int | None = None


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
    cores: dict[int, list[frozenset[int]]], nodes: Sequence[int], preferred: Sequence[int | None], bind_memory: bool
) -> tuple[ChipAffinity, ...]:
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

    placements = [ChipAffinity(frozenset())] * count
    for node, group in ranks.items():
        if not group:
            continue
        width, extra = divmod(len(cores[node]), len(group))
        start = 0
        for i, rank in enumerate(sorted(group)):
            stop = start + width + int(i < extra)
            cpus = frozenset().union(*cores[node][start:stop])
            placements[rank] = ChipAffinity(cpus, node if bind_memory else None)
            start = stop
    return tuple(placements)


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
    placements: tuple[ChipAffinity, ...], cores: dict[int, list[frozenset[int]]]
) -> tuple[ChipAffinity, ...]:
    """Keep submission and recording in one cache without changing a rank's NUMA placement."""
    assigned = frozenset().union(*(p.cpus for p in placements))
    reports: dict[frozenset[int], set[int]] = {}
    core_ids: set[int] = set()
    try:
        for group_cores in cores.values():
            for siblings in group_cores:
                if siblings.isdisjoint(assigned):
                    continue
                core_ids.add(min(siblings))
                for cpu in siblings:
                    shared = _shared_l3(cpu)
                    if not siblings <= shared:
                        return placements
                    reports.setdefault(shared, set()).add(cpu)
    except (OSError, ValueError):
        return placements

    # Check only assigned CPUs, but keep the full sharing list for selection.
    if any(shared & assigned != cpus for shared, cpus in reports.items()):
        return placements

    # Prefer whole caches inside the existing disjoint masks. Pick the
    # largest width available to every rank, then the lowest CPU at that width.
    groups = sorted(reports, key=min)
    choices = []
    for mask, _ in placements:
        by_width = {}
        for group in groups:
            if group <= mask:
                by_width.setdefault(len(group & core_ids), group)
        choices.append(by_width)
    width = max(set.intersection(*(set(c) for c in choices)), default=0)
    if width >= _MIN_CORES_PER_RANK:
        return tuple(ChipAffinity(c[width], p.memory_node) for c, p in zip(choices, placements))

    # A split at a rank boundary can leave usable caches stranded. Repack
    # within each NUMA node only on a complete, uniform cache topology.
    return _share_l3(placements, cores, reports, core_ids)


def _share_l3(
    placements: tuple[ChipAffinity, ...],
    cores: dict[int, list[frozenset[int]]],
    reports: dict[frozenset[int], set[int]],
    core_ids: set[int],
) -> tuple[ChipAffinity, ...]:
    if any(shared != cpus for shared, cpus in reports.items()):
        return placements
    sizes = {len(group & core_ids) for group in reports}
    if len(sizes) != 1 or min(sizes) < _MIN_CORES_PER_RANK:
        return placements
    size = sizes.pop()
    plans = []
    width = size
    for siblings in cores.values():
        node = frozenset().union(*siblings)
        ranks = [i for i, p in enumerate(placements) if p.cpus <= node]
        if not ranks:
            continue
        groups = [group for group in reports if group <= node]
        if len(groups) * size != len(siblings):
            return placements
        # Round-robin across caches before giving a cache another rank.
        busiest = (len(ranks) + len(groups) - 1) // len(groups)
        width = min(width, size // busiest)
        plans.append((ranks, groups))
    width = max(_MIN_CORES_PER_RANK, width)
    result = list(placements)
    by_id = {min(s): s for node in cores.values() for s in node}
    for ranks, groups in plans:
        caches = [sorted(group & core_ids) for group in groups]
        # Use every cache-local slice first. At high density a cache may
        # have fewer than three cores left. Combine tails on this node only.
        end = size - size % width
        order = [c for start in range(0, end, width) for cache in caches for c in cache[start : start + width]]
        order.extend(c for cache in caches for c in cache[end:])
        for i, rank in enumerate(ranks):
            ids = order[i * width : (i + 1) * width]
            mask = frozenset().union(*(by_id[c] for c in ids))
            result[rank] = ChipAffinity(mask, placements[rank].memory_node)
    return tuple(result)


def plan_chip_affinity(
    platform: str, runtime: str, device_ids: Sequence[int], *, bind_numa_memory: bool = False
) -> tuple[ChipAffinity, ...]:
    """Return a disjoint mask per local rank, or leave the inherited policy in place."""
    if sys.platform != "linux" or platform != "a5" or runtime != "host_build_graph" or not device_ids:
        return ()
    if len(device_ids) == 1 and not bind_numa_memory:
        return ()
    try:
        allowed = os.sched_getaffinity(0)
        if len(allowed) < len(device_ids) * _MIN_CORES_PER_RANK:
            return ()
        nodes = sorted(int(path.name[4:]) for path in (_SYSTEM / "node").glob("node[0-9]*"))
        cores = _node_cores(allowed, nodes)
        if not cores:
            return ()
        placements = _partition(cores, nodes, [_device_node(device) for device in device_ids], bind_numa_memory)
        return _prefer_shared_l3(placements, cores) if placements else ()
    except (OSError, ValueError):
        return ()


def _bind_numa_memory(node: int) -> None:
    """Bind future allocations only when the caller left the memory policy at its default."""
    numa = ctypes.CDLL("libnuma.so.1", use_errno=True)
    mode = ctypes.c_int()
    get_policy = numa.get_mempolicy
    get_policy.argtypes = [
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_ulong),
        ctypes.c_ulong,
        ctypes.c_void_p,
        ctypes.c_uint,
    ]
    get_policy.restype = ctypes.c_long
    if get_policy(ctypes.byref(mode), None, 0, None, 0) != 0:
        raise OSError(ctypes.get_errno(), "get_mempolicy failed")
    if mode.value != 0:  # MPOL_DEFAULT
        return

    # A single-node mask lets the kernel reject a disallowed or memoryless node.
    bits = ctypes.sizeof(ctypes.c_ulong) * 8
    word, bit = divmod(node, bits)
    mask = (ctypes.c_ulong * (word + 1))()
    mask[word] = 1 << bit
    set_policy = numa.set_mempolicy
    set_policy.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_ulong), ctypes.c_ulong]
    set_policy.restype = ctypes.c_long
    # Linux get_nodes subtracts one from maxnode before reading the bitmap.
    if set_policy(2, mask, len(mask) * bits + 1) != 0:  # MPOL_BIND
        raise OSError(ctypes.get_errno(), "set_mempolicy failed")


def bind_chip_affinity(placement: ChipAffinity) -> None:
    """Narrow only the forked chip thread, before it creates its own threads."""
    mask, node = placement
    try:
        if not mask or not mask <= os.sched_getaffinity(0):
            return
        os.sched_setaffinity(0, mask)
        if node is not None and os.sched_getaffinity(0) == mask:
            _bind_numa_memory(node)
    except (OSError, AttributeError) as exc:
        # A container can deny either operation or omit libnuma.
        if node is not None:
            logging.getLogger("simpler").warning("Could not apply chip affinity for NUMA node %d: %s", node, exc)
