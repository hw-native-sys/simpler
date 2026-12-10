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
#include <pto/pto-inst.hpp>
#include <wse/dma.h>
#include <wse/group.h>
#include <wse/pipe_sync.h>

namespace exchange {
struct Segment {
    uint32_t source, from, to, bytes;
};
inline void copy_bytes(uint8_t *dst, const uint8_t *src, uint64_t bytes) {
    if (((reinterpret_cast<uint64_t>(src) ^ reinterpret_cast<uint64_t>(dst)) & 31u) == 0) {
        while (bytes && (reinterpret_cast<uint64_t>(dst) & 31u)) {
            *dst++ = *src++;
            --bytes;
        }
        while (bytes >= 128) {
            pto::Tile<pto::Location::Vec, uint8_t, 1, 128> v;
            pto::global_tensor<uint8_t, pto::RowMajor<1, 128>> from(const_cast<uint8_t *>(src)), to(dst);
            pto::TLOAD(v, from);
            pto::TSTORE(to, v);
            src += 128;
            dst += 128;
            bytes -= 128;
        }
    }
    for (uint64_t j = 0; j < bytes; ++j)
        dst[j] = src[j];
}
inline void gather_segments(
    const int64_t *args, const wse::Group &lane, unsigned pe, const Segment *spans, uint64_t count,
    const uint8_t *published, uint64_t source_stride, uint8_t *destination, uint64_t destination_extent
) {
    pipe_sync();
    lane.sync();
    for (uint64_t i = 0; i < count; ++i) {
        const auto &span = spans[i];
        if (span.source >= 64 || !span.bytes || span.from > source_stride || span.bytes > source_stride - span.from ||
            span.to > destination_extent || span.bytes > destination_extent - span.to)
            __builtin_trap();
        const uint64_t first = uint64_t(span.bytes) * pe / 4, end = uint64_t(span.bytes) * (pe + 1) / 4;
        auto event = wse::dma_submit(
            args, {reinterpret_cast<uint64_t>(destination + span.to + first),
                   reinterpret_cast<uint64_t>(published + span.source * source_stride + span.from + first), 1,
                   end - first, end - first, end - first}
        );
        wse::dma_wait(args, event);
        wse::dma_release(args, event);
    }
    pipe_sync();
    lane.sync();
}
}  // namespace exchange
