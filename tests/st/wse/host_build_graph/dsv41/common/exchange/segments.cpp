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

inline uint64_t segment_source(peer::Group lane, const Segment &span, uint64_t first, uint64_t bytes, unsigned) {
    // One route slot per PE and source records the largest executed slice.
    if (span.source >= lane.size()) __builtin_trap();
    if (lane.observations && lane.observations[span.source].bytes > bytes) lane.observations = nullptr;
    return lane.peer_address(span.source, reinterpret_cast<uint64_t>(lane.local + span.from + first), bytes);
}
inline uint64_t
segment_source(const peer_regions::Group &lane, const Segment &span, uint64_t first, uint64_t bytes, unsigned pe) {
    const auto source = lane.segment_source(span.source, span.from, span.bytes);
    lane.observe_read(span.source, uint64_t(span.from) + first, bytes, pe);
    return source + first;
}
template <class Group>
inline void gather_slice(
    const Group &lane, unsigned pe, const Segment &span, uint64_t first, uint64_t bytes, uint8_t *destination
) {
    if (!bytes) return;
    auto *src = reinterpret_cast<const uint8_t *>(segment_source(lane, span, first, bytes, pe));
    copy_bytes(destination + span.to + first, src, bytes);
}

// Regular layouts generate segments in PE-interleaved order. Each PE owns
// whole segments so the consuming calculation can retain its column stripe.
template <class SegmentAt>
inline void gather_segments(const peer::Group &lane, unsigned pe, unsigned count, SegmentAt segment_at) {
    if (pe >= 4) __builtin_trap();
    if (lane.has_barrier()) lane.sync();
    for (unsigned i = pe; i < count; i += 4) {
        const Segment span = segment_at(i);
        if (span.to > lane.extent || span.bytes > lane.extent - span.to) __builtin_trap();
        gather_slice(lane, pe, span, 0, span.bytes, lane.local);
    }
    if (lane.has_barrier()) lane.sync();
}

template <class Group>
inline void
gather_segments(const Group &lane, unsigned pe, const Segment *spans, uint64_t count, uint8_t *destination = nullptr) {
    if (pe >= 4) __builtin_trap();
    if (lane.has_barrier()) lane.sync();
    for (uint64_t i = 0; i < count; ++i) {
        const auto &span = spans[i];
        const uint64_t first = uint64_t(span.bytes) * pe / 4;
        const uint64_t end = uint64_t(span.bytes) * (pe + 1) / 4;
        gather_slice(lane, pe, span, first, end - first, destination ? destination : lane.local);
    }
    if (lane.has_barrier()) lane.sync();
}
}  // namespace exchange
