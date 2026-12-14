/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 */
#pragma once
#include <stdint.h>
namespace dsv41_frontend {
struct Offsets {
    uint64_t header;
    uint64_t tasks;
    uint64_t segments;
    uint64_t source;
    uint64_t destination;
    uint64_t qb_weights;
    uint64_t qb_scales;
    uint64_t sine;
    uint64_t cosine;
    uint64_t hadamard;
    uint64_t records;
    uint64_t progress;
};

static_assert(sizeof(Offsets) == 96);

struct Header {
    uint32_t version, mode, queries, qr_width, heads, quant_mode;
    uint32_t qr_tasks, qb_tasks, post_tasks, phase_stride;
    uint32_t segment_counts[4];
};
static_assert(sizeof(Header) == 56);
// QR uses rows and group-aligned channels; QB is normalized to N64 sub-tasks.
struct Task {
    uint32_t row_begin, row_end, channel_begin, channel_end;
};
static_assert(sizeof(Task) == 16);
}  // namespace dsv41_frontend
