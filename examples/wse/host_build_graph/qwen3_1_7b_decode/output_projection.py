# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Static owners of Qwen output projection tiles and context packets."""

OUTPUT_COLUMN_CUTS = (0, 592, 1184, 1776, 2048)
QKV_COLUMN_CUTS = (0, 888, 2048)
EMBEDDING_RECORD_CUTS = (0, 512, QKV_COLUMN_CUTS[1], 1024, 1536, 2048)
OUTPUT_TAIL_LANE = 1
OUTPUT_TAIL_COLUMNS = (QKV_COLUMN_CUTS[1], 2 * (QKV_COLUMN_CUTS[-1] // 4))
OUTPUT_TAIL_BYTES = 2 * (OUTPUT_TAIL_COLUMNS[1] - OUTPUT_TAIL_COLUMNS[0])
CONTEXT_HEAD_COLUMNS = 256
OUTPUT_CONTEXT_RANKS = (0, 2, 4, 6, 8, 10, 12, 16, 14, 24, 20, 22, 25, 27, 28, 30)


def output_compute_ranks(partitioned):
    return OUTPUT_CONTEXT_RANKS if partitioned else range(0, 32, 2)


def output_tail_ranks(partitioned_qkv):
    width = QKV_COLUMN_CUTS[-1] // 4
    prefix_lanes = (QKV_COLUMN_CUTS[1] + width // 2) // width
    return [24 + 2 * lane + (partitioned_qkv and lane < prefix_lanes) for lane in range(4)]


def context_segments(cuts, head, word):
    """Return column and byte ranges for the records published by one Context head."""
    begin = head * CONTEXT_HEAD_COLUMNS
    return packed_columns(cuts, begin, begin + CONTEXT_HEAD_COLUMNS, word)


def packed_columns(cuts, begin, end, word):
    bounds = [begin, *(cut for cut in cuts if begin < cut < end), end]
    sizes = (word,) if len(bounds) == 2 else (word & 0xFFFF, word >> 16)
    segments = []
    offset = 0
    for first, last, size in zip(bounds[:-1], bounds[1:], sizes, strict=True):
        columns = last - first
        if not 2 + columns * 11 // 8 <= size <= 1 + 2 * columns:
            return ()
        segments.append((first, last, offset, size))
        offset += size
    return tuple(segments)


def qkv_columns(rank, cuts):
    return cuts[:2] if rank % 2 else cuts[1:]


def qkv_input_span(rank, lane, cuts, pes):
    width = cuts[-1] // pes
    first, end = qkv_columns(rank, cuts)
    begin, stop = max(first, lane * width), min(end, (lane + 1) * width)
    return (begin, stop) if begin < stop else ()


def output_residual_refetches(root, cores, lane, pes, qkv_cuts, output_cuts, ranks=()):
    if not qkv_cuts:
        return {}
    target = attention_lane_core(root, cores, lane, pes, output_cuts, ranks)
    prefix = (target - root) % cores % 2
    width = qkv_cuts[-1] // pes
    rows = width // pes
    ranges = {}
    for pe in range(pes):
        first = lane * width + pe * rows
        begin = max(first, qkv_cuts[1]) if prefix else first
        end = first + rows if prefix else min(first + rows, qkv_cuts[1])
        if begin < end:
            ranges[target, pe] = begin, end
    return ranges


def residual_source_row(rows, shards, owner, lane, last_writer):
    """Return the record that permits the residual publisher to read all rows."""
    sources = [row for row in rows if row[-1] == shards and bool(row[-2]) == last_writer]
    if len(sources) != 1 or sources[0][2] != owner or (not last_writer and sources[0][3] != lane):
        raise ValueError("Residual publisher did not own the completed rows")
    return sources[0]


def output_placements(manifest, pes):
    return manifest.get("output_ranks") or [
        [*range(0, 2 * (pes - 1) * pes, 2), *tail] for tail in manifest.get("output_tail_ranks", ())
    ]


def output_rank(group, lane, pes, ranks=()):
    index = group * pes + lane
    return ranks[index] if ranks else 2 * index


def output_core(root, cores, group, lane, pes, ranks=()):
    return (root + output_rank(group, lane, pes, ranks)) % cores


def attention_lane_core(root, cores, lane, pes, column_cuts, ranks=()):
    if not column_cuts:
        return (root + lane * 8) % cores
    return output_core(root, cores, len(column_cuts) - 2, lane, pes, ranks)


def context_readers(cuts, head, root, cores, pes, ranks=()):
    width = CONTEXT_HEAD_COLUMNS
    return {
        (output_core(root, cores, group, lane, pes, ranks), head - begin // width)
        for group, (begin, end) in enumerate(zip(cuts, cuts[1:]))
        if begin < (head + 1) * width and end > head * width
        for lane in range(pes)
    }


def output_carry_pes(manifest, pes):
    return manifest.get("output_carry_pes") or (1 if manifest.get("output_pe_carry") else pes)


def output_packet_pes(rank, pes, down_columns, output_columns, carry_pes, ranks=()):
    if rank % 2:
        return 0 if down_columns and rank >= 24 else pes
    if not output_columns:
        return pes
    carries = rank in ranks[:-pes] if ranks else rank < 2 * (pes - 1) * pes
    return carry_pes if carries and carry_pes > 1 else 0


def output_tail_route(layer, group, lane, slot, pes):
    return layer > 0 and group == pes - 1 and lane == OUTPUT_TAIL_LANE and slot == 1


def output_tail_carry_parts(word):
    carry = word & 1023
    first = (word >> 10) & 511
    tail = word >> 19
    minimum_tail = OUTPUT_TAIL_BYTES - 256 + 178
    if 178 <= first <= 256 and 178 <= carry - first <= 256 and minimum_tail <= tail <= OUTPUT_TAIL_BYTES:
        return carry, tail
    return ()


def output_carry_bytes(word, group_pes):
    lane_bytes = 256
    if group_pes == 4:
        return lane_bytes * group_pes if word == 1 else None
    if group_pes == 1:
        return word if 178 <= word <= lane_bytes else None
    if group_pes == 2:
        raw_bytes = lane_bytes * group_pes
        prefix, size = divmod(word, 1 << 16)
        if word == raw_bytes or (
            size < raw_bytes and 178 <= prefix <= lane_bytes and 178 <= size - prefix <= lane_bytes
        ):
            return size
    return None


def carry_fragment_sizes(word, pes, values):
    if not 0 < word < 1 << (8 * pes):
        return ()
    fragments = tuple(((word >> (8 * pe)) & 0xFF) + 1 for pe in range(pes))
    minimum = 2 + values * 11 // 8
    return fragments if all(minimum <= size <= 2 * values for size in fragments) else ()


def qkv_carry_sizes(word, pes):
    return (128,) * pes if word == 1 else carry_fragment_sizes(word, pes, 64)


def down_carry_interval(word, pes, packed):
    """Return the relative scratch offset and payload bytes of a Down carry."""
    fragment_bytes = 256
    raw_bytes = fragment_bytes * pes
    if not packed:
        return (0, raw_bytes) if word == 1 else None
    fragments = carry_fragment_sizes(word, pes, 128)
    if not fragments:
        return None
    size = sum(fragments)
    return (0 if size == raw_bytes else raw_bytes + pes * (fragment_bytes + 2)), size
