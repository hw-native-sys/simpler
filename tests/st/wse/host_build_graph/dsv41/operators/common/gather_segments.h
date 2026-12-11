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

#include <wse/dma.h>

namespace exchange {
struct Segment {
    const uint8_t *source;
    uint8_t *destination;
    uint32_t bytes;
};

// The caller owns placement, PE assignment and the producer/consumer dependency.
inline void gather_segments(int64_t *args, const Segment *segments, unsigned count) {
    for (unsigned i = 0; i < count; ++i) {
        const auto &segment = segments[i];
        const wse::DmaTransfer transfer{
            reinterpret_cast<uint64_t>(segment.destination),
            reinterpret_cast<uint64_t>(segment.source),
            1,
            segment.bytes,
            segment.bytes,
            segment.bytes,
            0,
            0
        };
        const auto event = wse::dma_submit(args, transfer);
        wse::dma_wait(args, event);
        wse::dma_release(args, event);
    }
}
}  // namespace exchange
