# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""The Scan wire record and its per-role SRAM intervals."""

from dataclasses import dataclass, field

from .....common.index_scan_inputs import CAND_POOL, SELECTION
from .....common.topology import LI_GROUPS

STRIPES = 15
BLOCKS = 30
FIELDS = 6
HEADER = 128
ABSENT = 0xFFFFFFFF
ACTIVE = 1
MERGE = 2
ROOT = 4
C1 = 8
RESCAN = 16
GATHER = 32
RETURN = 64
LOCAL_CACHE = 128
PREPADDED = 256
OBSERVE = 512
CANDIDATES = 1024
FA_REPLICA = 2048
POOL_REPLICA = 4096
SCRATCH_BYTES = {128: 31232, 1024: 40448, 8192: 112128, 16384: 194048}


def align(n, boundary=512):
    return (n + boundary - 1) // boundary * boundary


def header_bytes(visible, *, blocks=False):
    """Bytes the device can change, including the count word."""
    count = min(CAND_POOL - 1, (visible + 7) // 8) if blocks else min(SELECTION - 1, visible)
    return 4 * (count + 1)


def sentinel_offset(capacity):
    return align(2 * (capacity + 32)) + 2 * align(4 * (capacity + 32))


def counter_offset(capacity):
    # The final int32_t in Scratch follows the three arrays of 2048 + 32 selected elements.
    selection_bytes = 4 * (2048 + 32)
    return sentinel_offset(capacity) + 2 * align(selection_bytes) + selection_bytes


def _rescan_rows(visible, stripe):
    # Candidate order and count are runtime data. Each additional 15 blocks
    # increases every stripe's share by exactly one.
    limit = min((visible + 7) // 8, 2048)
    blocks = max(
        n * (stripe + 1) // STRIPES - n * stripe // STRIPES for n in range(max(0, limit - STRIPES + 1), limit + 1)
    )
    return min(visible, 8 * blocks)


def scratch_writes(frame):
    """Union of field prefixes used by successive selections in this arena."""
    rows, total = frame.fragment.rows, frame.total
    blocks = frame.block_capacity
    merged = total if frame.flags & MERGE else 0
    merged_blocks = (frame.visible + 7) // 8 if frame.flags & MERGE and frame.flags & CANDIDATES else 0
    count = max(rows, blocks, merged, merged_blocks)
    if not count:
        return
    if count > frame.capacity:
        raise ValueError("Scan selection exceeds its scratch capacity")

    local = max(min(rows, SELECTION - 1), blocks)
    selected = min(merged, SELECTION - 1)
    if frame.flags & (C1 | CANDIDATES):
        selected = align(selected, 32)
    selected = max(local, selected, align(min(merged_blocks, 2048), 32))
    ids = sentinel_offset(frame.capacity)
    slots = counter_offset(frame.capacity)
    hist = align(slots + 4)
    # C++ Scratch keeps the same alignment and capacity even for a short tile.
    yield 0, 2 * count
    yield align(2 * (frame.capacity + 32)), 4 * count
    yield ids - align(4 * (frame.capacity + 32)), 4 * max(rows, blocks)
    yield ids, 4 * selected
    yield ids + align(4 * (2048 + 32)), 4 * local
    yield slots, 4
    yield hist, 512 * 4
    yield hist + 512 * 4, 4


@dataclass(frozen=True)
class Stripe:
    first: int
    end: int
    rows: int

    @property
    def take(self):
        return min(self.rows, SELECTION - 1)


def partition(visible, *, rescan=False):
    """Candidate order and the position of its short block are runtime values."""
    blocks = (visible + 7) // 8
    if rescan:
        rows = (_rescan_rows(visible, stripe) for stripe in range(STRIPES))
        return tuple(Stripe(0, (count + 7) // 8, count) for count in rows)
    starts = [blocks * s // STRIPES for s in range(STRIPES + 1)]
    return tuple(Stripe(a, b, min(visible, 8 * b) - 8 * a) for a, b in zip(starts[:-1], starts[1:], strict=True))


def lane_count(n, lane):
    return min(128, max(0, n - 128 * (lane - 1)))


def _candidate_rows(visible, stripe, header):
    # This Host header has already been validated. The device still partitions its own live copy.
    n = int(header[0])
    first, end = n * stripe // STRIPES, n * (stripe + 1) // STRIPES
    rows = 8 * (end - first)
    if visible % 8 and visible // 8 in header[1 + first : 1 + end]:
        rows -= 8 - visible % 8
    return rows


def host_cache_sites(inputs, placement, *, headers):
    """Place eight K/S replicas at the largest co-consumed ranges across the whole die."""
    rescan = inputs.get("cand_pool") is not None
    observed = inputs.get("observe_scores", False)
    loads = []
    for token in range(8):
        visible = (inputs["start"] + token + 1) // inputs["ratio"]
        parts = partition(visible, rescan=rescan)
        sites = [placement[token, stripe] for stripe in range(STRIPES)]
        if not (rescan or observed):
            # At equal K traffic the largest summary belongs on the selection root.
            winner = max(
                range(STRIPES),
                key=lambda s: parts[s].take + ((parts[s].end - parts[s].first) if inputs["ratio"] == 1 else 0),
            )
            sites[0], sites[winner] = sites[winner], sites[0]
        for stripe, part in enumerate(parts):
            if headers:
                count = _candidate_rows(visible, stripe, headers[LI_GROUPS[token][0]][0])
            else:
                count = part.rows
            loads.append((align(count, 8) if observed else count, sites[stripe]))
    return tuple(site for _, site in sorted(loads, key=lambda pair: -pair[0])[:8])


def _assign(slots, counts, local, merge, stripe):
    """Put the largest remaining position ranges at the local cache replicas."""
    available = set(slots) - {merge}
    resident = local & available
    ranked = sorted(
        (s for s in range(STRIPES) if s != stripe),
        key=lambda s: (-counts[s], slots[s] not in resident, s),
    )
    selected = set(ranked[: len(resident)])
    places = {stripe: merge}
    for s in ranked:
        if slots[s] in available and (s in selected) == (slots[s] in resident):
            places[s] = slots[s]
            available.remove(slots[s])
    for s in ranked:
        if s not in places:
            target = min(available & resident if s in selected else available - resident)
            places[s] = target
            available.remove(target)
    return tuple(places[s] for s in range(STRIPES))


def full_sites(slots, fragments, cache_sites):
    """Keep the physical output root while assigning both position and candidate summaries."""
    counts = tuple(f.rows for f in fragments)
    root = slots[0]
    choices = []
    for stripe in range(STRIPES):
        sites = _assign(slots, counts, cache_sites, root, stripe)
        cost = sum(
            68 * f.rows * (site not in cache_sites) + 6 * (f.take + f.end - f.first) * (site != root)
            for site, f in zip(sites, fragments, strict=True)
        )
        moved = sum(a != b for a, b in zip(sites, slots, strict=True))
        choices.append((cost, moved, sites))
    return min(choices)[2]


def choose_sites(slots, fragments, cache_sites, *, pinned, receivers=None, fixed_receivers=False):
    """Minimize combined split-cache, ID, merge and terminal-return payloads."""
    root = slots[0]
    counts = tuple(f.rows for f in fragments)
    n = min(512, sum(counts))
    widths = tuple(lane_count(n, lane) for lane in range(1, 5))
    options = []
    for merge in slots:
        sources = {merge, root}
        link = (merge != root) * (4 + 4 * n)
        if receivers is not None:
            if fixed_receivers:
                saved = sum(
                    width
                    for lane, width in enumerate(widths, 1)
                    if sources.intersection((receivers[lane], receivers[lane + 5]))
                )
            else:
                saved = sum(widths[: len(sources.intersection(receivers))])
            link += 4 * (n - saved)
        assignments = (
            (slots,) if pinned else (_assign(slots, counts, cache_sites, merge, stripe) for stripe in range(STRIPES))
        )
        for assignment in assignments:
            traffic = sum(
                68 * f.rows * (x not in cache_sites) + 6 * f.take * (x != merge)
                for x, f in zip(assignment, fragments, strict=True)
            )
            moved = sum(a != b for a, b in zip(assignment, slots, strict=True))
            options.append((traffic + link, merge != root, merge, moved, assignment))
    _, _, merge, _, assignment = min(options)
    return assignment, merge


@dataclass
class Frame:
    token: int
    stripe: int
    flags: int
    visible: int
    fragment: Stripe
    sites: tuple
    merge: int
    root: int
    total: int
    page_start: int
    page_count: int
    cache_rows: int
    block_capacity: int
    slots: dict = field(default_factory=dict)
    length: int = 0
    capacity: int = 0
    tail: int = 0
    unique_pages: tuple = ()

    @property
    def site(self):
        return self.sites[self.stripe]

    @property
    def count(self):
        return min(512, self.visible)

    def reserve(self, name, size, alignment=1):
        if size:
            pos = align(self.length, alignment)
            self.slots[name] = pos, size
            self.length = pos + size

    def offset(self, name):
        return self.slots[name][0] if name in self.slots else ABSENT

    def finish(self, bound):
        if bound:
            self.capacity = next(size for size in SCRATCH_BYTES if size >= bound)
            self.length = align(self.length, 128) + SCRATCH_BYTES[self.capacity] + 384

    def locate_scratch(self, base):
        if self.capacity:
            size = SCRATCH_BYTES[self.capacity]
            pos = align(base + self.length - size - 384) - base
            if pos < 0 or pos + size > self.length:
                raise ValueError("aligned Scan scratch exceeds its actual allocation")
            self.slots["scratch"] = pos, size

    def words(self, stride):
        if self.length == 16:
            return self.token, self.stripe, self.flags, self.visible
        off = self.offset
        f = self.fragment
        return (
            self.token,
            self.stripe,
            self.flags,
            self.visible,
            f.first,
            f.end,
            f.rows,
            f.take,
            self.count,
            self.page_start,
            self.page_count,
            self.cache_rows,
            stride,
            off("cache"),
            off("scores"),
            off("ids"),
            off("values"),
            off("codes"),
            off("scales"),
            off("summaries"),
            self.slots.get("summaries", (0, 0))[1] // 40,
            off("return"),
            off("compact_ids"),
            off("compact_scores"),
            off("scratch"),
            self.capacity,
            off("header"),
            self.total,
            self.sites.index(self.merge),
            self.sites.index(self.root),
            off("block"),
            self.block_capacity,
        )
