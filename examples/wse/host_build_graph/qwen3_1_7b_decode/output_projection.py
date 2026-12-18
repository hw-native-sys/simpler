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
OUTPUT_TAIL_COLUMNS = (QKV_COLUMN_CUTS[1], 2 * (QKV_COLUMN_CUTS[-1] // 4))
OUTPUT_TAIL_BYTES = 2 * (OUTPUT_TAIL_COLUMNS[1] - OUTPUT_TAIL_COLUMNS[0])
OUTPUT_CONTEXT_RANKS = (0, 2, 4, 6, 8, 10, 12, 16, 14, 24, 20, 22, 25, 27, 28, 30)


def output_compute_ranks(partitioned):
    return OUTPUT_CONTEXT_RANKS if partitioned else range(0, 32, 2)


def output_tail_ranks(partitioned_qkv):
    width = QKV_COLUMN_CUTS[-1] // 4
    prefix_lanes = (QKV_COLUMN_CUTS[1] + width // 2) // width
    return [24 + 2 * lane + (partitioned_qkv and lane < prefix_lanes) for lane in range(4)]


def qkv_columns(rank, cuts):
    return cuts[:2] if rank % 2 else cuts[1:]


def qkv_input_span(rank, lane, cuts, pes):
    width = cuts[-1] // pes
    first, end = qkv_columns(rank, cuts)
    begin, stop = max(first, lane * width), min(end, (lane + 1) * width)
    return (begin, stop) if begin < stop else ()


def output_placements(manifest, pes):
    return manifest.get("output_ranks") or [
        [*range(0, 2 * (pes - 1) * pes, 2), *tail] for tail in manifest.get("output_tail_ranks", ())
    ]


def output_rank(group, lane, pes, ranks=()):
    index = group * pes + lane
    return ranks[index] if ranks else 2 * index


def output_core(root, cores, group, lane, pes, ranks=()):
    return (root + output_rank(group, lane, pes, ranks)) % cores
