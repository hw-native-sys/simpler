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
#include "rows.h"

namespace exchange {
struct Segment {
    uint32_t source, from, to, bytes;
};

inline void gather_segments(const peer::Group &lane, unsigned pe, const Segment *spans, uint64_t count) {
    if (pe >= 4) __builtin_trap();
    unsigned full_tiles = 0;
    lane.sync();
    for (uint64_t i = 0; i < count; ++i) {
        const auto &span = spans[i];
        auto *src = reinterpret_cast<const uint8_t *>(
            lane.peer_address(span.source, reinterpret_cast<uint64_t>(lane.local + span.from), span.bytes)
        );
        auto *dst = lane.local + span.to;
        if (span.bytes == 128 && ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 31u) == 0) {
            if (full_tiles++ % 4 == pe) copy_bytes(dst, src, 128);
            continue;
        }
        const uint64_t first = uint64_t(span.bytes) * pe / 4;
        const uint64_t end = uint64_t(span.bytes) * (pe + 1) / 4;
        copy_bytes(dst + first, src + first, end - first);
    }
    lane.sync();
}
}  // namespace exchange
