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

template <class Group>
inline uint64_t segment_source(const Group &lane, const Segment &span) {
    if constexpr (requires { lane.segment_source(span.source, uint64_t(span.from), uint64_t(span.bytes)); })
        return lane.segment_source(span.source, span.from, span.bytes);
    else return lane.peer_address(span.source, reinterpret_cast<uint64_t>(lane.local + span.from), span.bytes);
}
template <class Group>
inline void observe_segment_read(const Group &lane, unsigned member, uint64_t from, uint64_t bytes, unsigned pe) {
    if constexpr (requires { lane.observe_read(member, from, bytes, pe); }) lane.observe_read(member, from, bytes, pe);
}
template <class Group>
inline void
gather_segments(const Group &lane, unsigned pe, const Segment *spans, uint64_t count, uint8_t *destination = nullptr) {
    if (pe >= 4) __builtin_trap();
    unsigned full_tiles = 0;
    if (lane.has_barrier()) lane.sync();
    for (uint64_t i = 0; i < count; ++i) {
        const auto &span = spans[i];
        auto *src = reinterpret_cast<const uint8_t *>(segment_source(lane, span));
        auto *dst = (destination ? destination : lane.local) + span.to;
        if (span.bytes == 128 && ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 31u) == 0) {
            if (full_tiles++ % 4 == pe) {
                observe_segment_read(lane, span.source, span.from, 128, pe);
                copy_bytes(dst, src, 128);
            }
            continue;
        }
        const uint64_t first = uint64_t(span.bytes) * pe / 4;
        const uint64_t end = uint64_t(span.bytes) * (pe + 1) / 4;
        observe_segment_read(lane, span.source, uint64_t(span.from) + first, end - first, pe);
        copy_bytes(dst + first, src + first, end - first);
    }
    if (lane.has_barrier()) lane.sync();
}
}  // namespace exchange
