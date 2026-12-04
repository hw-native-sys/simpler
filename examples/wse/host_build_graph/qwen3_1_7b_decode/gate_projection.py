# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Static Gate/up row ownership and residual intervals for Qwen TP36."""

from .down_placement import DOWN_GROUP_CORES
from .output_projection import QKV_COLUMN_CUTS, output_compute_ranks, qkv_input_span

GATE_COLUMN_SPLIT = 888
GATE_PART_DONE = 27
DOWN_LOCAL_READY_SLOT = 1
GATE_CARRY_READY = 28
FFN_NORM_READY = 4
FFN_SHARD_READY = 11
CORES = 36
PES = 4
HIDDEN = 2048
LANE_ROWS = HIDDEN // PES
FFN_SPILL_BYTES = 12 * 65
FFN_SPILL_TAG = 1 << 31
DOWN_ROUND_STEP = 324


def ffn_widths(layer):
    return [192 if (c - 12 * layer) % CORES < 12 else 160 for c in range(CORES)]


def ffn_row_bounds(layer):
    boundaries = [0]
    for width in ffn_widths(layer):
        boundaries.append(boundaries[-1] + width)
    return boundaries


def attention_tail_cores(layer, initial_layer=0):
    root = (4 * layer + layer % 4) % CORES
    return tuple((root + rank) % CORES for rank in output_compute_ranks(layer > initial_layer)[-PES:])


def down_tail_cores(layer, final_layer, initial_layer=0):
    owners = down_group_cores(layer, PES - 1)
    if layer == final_layer:
        return owners
    attention = attention_tail_cores(layer, initial_layer)
    baseline_gate = gate_partners(layer)
    next_root = (4 * (layer + 1) + (layer + 1) % 4) % CORES
    result = []
    for lane, owner in enumerate(owners):
        alternate = (owner - 1) % CORES
        rank, alternate_rank = (owner - next_root) % CORES, (alternate - next_root) % CORES
        if (
            (rank >= 32 or not qkv_input_span(rank, lane, QKV_COLUMN_CUTS, PES))
            and alternate_rank < 32
            and qkv_input_span(alternate_rank, lane, QKV_COLUMN_CUTS, PES)
            # The same Gate/up pair cannot keep both owners on the same column range.
            and not (owner == attention[lane] and abs(baseline_gate[owner]) == alternate + 1)
        ):
            owner = alternate
        result.append(owner)
    return tuple(result)


def gate_partners(layer, down_tail=(), attention_tail=()):
    # Each nine-core band contains one rotating singleton and four contiguous pairs.
    layout = ((0, 3, 1), (3, 4, 0), (1, 4, 1), (3, 1, 1))
    owners = down_group_cores(layer, PES - 1, down_tail)
    first_lanes = (GATE_COLUMN_SPLIT + LANE_ROWS // 2) // LANE_ROWS
    first_owners, last_owners = owners[:first_lanes], owners[first_lanes:]
    attention_first, attention_last = attention_tail[:first_lanes], attention_tail[first_lanes:]
    partners = [0] * CORES
    for band, (shift, step, direction) in enumerate(layout):
        start = band * 9
        singleton = start + 2 * ((shift + step * layer) % 5)
        pairs = [core for core in range(start, start + 9) if core != singleton]
        for a, b in zip(pairs[::2], pairs[1::2], strict=True):
            if a in first_owners or b in last_owners:
                low, high = a, b
            elif b in first_owners or a in last_owners:
                low, high = b, a
            elif a in attention_first or b in attention_last:
                low, high = a, b
            elif b in attention_first or a in attention_last:
                low, high = b, a
            else:
                low, high = (a, b) if layer % 2 == direction else (b, a)
            partners[low] = high + 1
            partners[high] = -(low + 1)
    return partners


def gate_columns(partner, cut):
    return (cut if partner < 0 else 0, cut if partner > 0 else HIDDEN)


def gate_input_span(partner, cut, lane):
    first, stop = gate_columns(partner, cut)
    low = max(first, lane * LANE_ROWS)
    high = min(stop, (lane + 1) * LANE_ROWS)
    return (low, high) if low < high else None


def down_residual_refetches(core, partners, cut, lane):
    """Missing raw residual intervals keyed by the final Down issuer."""
    partner = partners[core]
    if not partner:
        return {}
    low, high = gate_columns(partner, cut)
    rows = LANE_ROWS // PES
    result = {}
    for pe in range(PES):
        first = lane * LANE_ROWS + pe * rows
        stop = first + rows
        begin, end = (max(first, high), stop) if partner > 0 else (first, min(stop, low))
        if begin < end:
            result[core, pe] = begin, end
    return result


def gate_carry_rows(layer, source, target):
    boundaries = ffn_row_bounds(layer)
    return boundaries[max(source, target) + 1] - boundaries[min(source, target)]


def gate_carry_raw_sizes(rows):
    blocks = rows // 32
    return tuple(((blocks + PES - 1 - pe) // PES) * 128 for pe in range(PES))


def gate_carry_fragments(word, rows, packed):
    raw = gate_carry_raw_sizes(rows)
    if not packed:
        return raw if word == 1 else ()
    if word >> (7 * PES) != 1:
        return ()
    minima = (2 + size * 11 // 16 for size in raw)
    sizes = tuple(minimum + ((word >> (7 * pe)) & 0x7F) for pe, minimum in enumerate(minima))
    return sizes if all(size <= limit for size, limit in zip(sizes, raw, strict=True)) else ()


def down_group_cores(layer, group, down_tail=(), *, resident_placement=True):
    if down_tail:
        if group == PES - 1:
            return tuple(down_tail)
        if resident_placement:
            return DOWN_GROUP_CORES[layer][group]
    root = (4 * layer + layer % 4) % CORES
    return tuple((root + 2 * (group * PES + lane) + 1) % CORES for lane in range(PES))


def prefer_local_gate_publishers(layer, partners, attention_owners, down_tail):
    pinned = set(attention_owners) | set(down_tail)
    widths = ffn_widths(layer)
    band_width = CORES // PES
    for band, collector in enumerate(down_collectors(layer, partners, down_tail, resident_placement=False)):
        start, stop = band * band_width, (band + 1) * band_width
        retained = sum(
            widths[core]
            for core in range(start, stop)
            if (partners[core] - 1 if partners[core] > 0 else core) == collector
        )
        best = None
        for core in down_group_cores(layer, band, down_tail, resident_placement=False):
            if core in pinned or not start <= core < stop or partners[core] <= 0:
                continue
            peer = partners[core] - 1
            if peer not in pinned and widths[core] + widths[peer] > retained:
                retained = widths[core] + widths[peer]
                best = core, peer
        if best is not None:
            core, peer = best
            partners[core] *= -1
            partners[peer] *= -1


def down_collectors(layer, partners, down_tail=(), *, resident_placement=True):
    width = CORES // PES
    result = []
    widths = ffn_widths(layer)
    for group in range(PES):
        cores = down_group_cores(layer, group, down_tail, resident_placement=resident_placement)
        current = min((core for core in cores if core // width == group), default=cores[0])
        local = dict.fromkeys(cores, 0)
        for logical in range(group * width, (group + 1) * width):
            owner = partners[logical] - 1 if partners[logical] > 0 else logical
            if owner in local:
                local[owner] += widths[logical]
        result.append(max(cores, key=lambda core: (local[core], core == current)))
    return result


def ffn_packet_spans(partners, first, stop):
    logical = first
    while logical < stop:
        count = 2 if partners[logical] else 1
        yield logical, count
        logical += count


def direct_ffn_packet(layer, cuts, partners, band, group):
    if band == group:
        return None
    width = CORES // PES
    bounds = ffn_row_bounds(layer)
    first = max(bounds[band * width], cuts[group])
    stop = min(bounds[(band + 1) * width], cuts[group + 1])
    if first >= stop:
        return None
    first, stop = first // 32 * 32, (stop + 31) // 32 * 32
    for logical, count in ffn_packet_spans(partners, band * width, (band + 1) * width):
        if bounds[logical] <= first and stop <= bounds[logical + count]:
            return logical
    return None


def collector_ffn_rows(layer, cuts, partners, logical, count):
    bounds = ffn_row_bounds(layer)
    begin, end = bounds[logical], bounds[logical + count]
    band = logical // (CORES // PES)
    retained = [
        (max(begin, start // 32 * 32), min(end, (stop + 31) // 32 * 32))
        for group, (start, stop) in enumerate(zip(cuts, cuts[1:]))
        if start // 32 * 32 < end
        and (stop + 31) // 32 * 32 > begin
        and direct_ffn_packet(layer, cuts, partners, band, group) != logical
    ]
    if not retained:
        return begin, begin
    return retained[0][0], retained[-1][1]


def local_ffn_rows(layer, partners, band, core, first, stop):
    partner = partners[core]
    if partner > 0 or core // (CORES // PES) != band:
        return None
    logical = min(core, -partner - 1) if partner else core
    bounds = ffn_row_bounds(layer)
    low, high = max(first, bounds[logical]), min(stop, bounds[logical + 1 + bool(partner)])
    return (low, high) if low < high and (low, high) != (first, stop) else None


def local_ffn_edge(layer, partners, band, core, first, stop, split=None):
    local = local_ffn_rows(layer, partners, band, core, first, stop)
    if local is None:
        return None
    low, high = local
    if split is not None and split != first:
        return (low, high, low == split) if split in local else None
    return (low, high, low == first) if low == first or high == stop else None


def retained_down_prefix(
    layer, group, core, cuts, partners, collector, first_shard, *, include_singletons=False, include_segments=False
):
    band = core // (CORES // PES)
    partner = partners[core]
    if (
        partner > 0
        or (partner == 0 and not include_singletons)
        or core == collector
        or direct_ffn_packet(layer, cuts, partners, band, group) is not None
    ):
        return None
    rows = ffn_row_bounds(layer)
    band_start = band * (CORES // PES)
    low = max(cuts[group], rows[band_start])
    high = min(cuts[group + 1], rows[band_start + CORES // PES])
    if low >= high:
        return None
    first, stop = low // 32 * 32, (high + 31) // 32 * 32
    split = rows[band_start + first_shard] if band == group and first_shard else first
    local = local_ffn_edge(layer, partners, band, core, first, stop, split)
    if local:
        for begin in range(cuts[group], cuts[group + 1], DOWN_ROUND_STEP):
            if local[0] <= begin < local[1]:
                limit = min(local[1], begin + DOWN_ROUND_STEP, cuts[group + 1])
                end = max(row for row in rows if row <= limit)
                if end >= begin + 64:
                    return begin, end
        if include_segments:
            best = None
            for chunk in range(cuts[group], cuts[group + 1], DOWN_ROUND_STEP):
                end = min(chunk + DOWN_ROUND_STEP, cuts[group + 1])
                bounds = [chunk, *(row for row in rows if chunk < row < end), end]
                for start, stop in zip(bounds, bounds[1:]):
                    if chunk < start and local[0] <= start < stop <= local[1] and stop - start >= 64:
                        if best is None or stop - start > best[1] - best[0]:
                            best = start, stop
            return best
    return None


def down_local_prefix(manifest, layer, group, core):
    if not manifest.get("down_local_prefix"):
        return None
    band = core // (CORES // PES)
    return retained_down_prefix(
        layer,
        group,
        core,
        manifest["down_column_cuts"][layer],
        manifest["gate_columns"][layer],
        manifest["ffn_collectors"][layer][band],
        manifest["ffn_first_shards"][layer][band],
        include_singletons=manifest.get("down_singleton_prefix", False),
        include_segments=manifest.get("down_local_segments", False),
    )


def ffn_first_shards(layer, cuts, partners, collectors, down_tail):
    """Choose the first producer slot of a collector's sole packed range."""
    width = CORES // PES
    rows = ffn_row_bounds(layer)
    rotations = [0] * PES
    for band, collector in enumerate(collectors):
        start, end = band * width, (band + 1) * width
        low, high = rows[start], rows[end]
        groups = [
            group
            for group, (first, stop) in enumerate(zip(cuts, cuts[1:]))
            if max(low, first) < min(high, stop) and direct_ffn_packet(layer, cuts, partners, band, group) is None
        ]
        if groups != [band]:
            continue
        first = max(low, cuts[band]) // 32 * 32
        stop = (min(high, cuts[band + 1]) + 31) // 32 * 32
        locals_ = [
            local
            for core in down_group_cores(layer, band, down_tail)
            if core != collector and (local := local_ffn_rows(layer, partners, band, core, first, stop))
        ]
        baseline = sum(b - a for a, b in locals_ if a == first or b == stop)
        for shard, _ in ffn_packet_spans(partners, start, end):
            cut = rows[shard]
            if not first < cut < stop:
                continue
            saved = sum(b - a for a, b in locals_ if cut in (a, b))
            if saved > baseline:
                rotations[band] = shard - start
                baseline = saved
    return rotations


def decode_ffn_spill(word):
    if not word & FFN_SPILL_TAG:
        return None
    source, offset = divmod((word & ~FFN_SPILL_TAG) >> 12, 1 << 10)
    return source, offset, word & ((1 << 12) - 1)
