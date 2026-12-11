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
#include "../../../common/gather_segments.h"
#include "layout.h"
#include "tensor.h"

namespace dsv41_cache {
void gather_window_replicas(int64_t *args, uint8_t *window, const uint8_t *published, const uint32_t *slots) {
    const unsigned chunk = get_pe_id();
    for (unsigned i = 0; i < Tokens; ++i) {
        const unsigned slot = slots[2 * i];
        if (slot == WindowSlots) {
            break;
        }
        const unsigned token = slots[2 * i + 1];
        const auto *source = published + (ShardsPerToken * token + chunk) * GmShardStride;
        auto *record = window + slot * RecordBytes;
        const exchange::Segment spans[] = {
            {source, record + CodeBytes * chunk, CodeBytes},
            {source + CodeBytes, record + ShardsPerToken * CodeBytes + ScaleBytes * chunk, ScaleBytes},
        };
        exchange::gather_segments(args, spans, 2);
    }
}
}  // namespace dsv41_cache

extern "C" void kernel_entry(int64_t *args) {
    const auto &window = *reinterpret_cast<const Tensor *>(args[0]);
    const auto &publication = *reinterpret_cast<const Tensor *>(args[1]);
    const auto &slots = *reinterpret_cast<const Tensor *>(args[2]);
    dsv41_cache::gather_window_replicas(
        args, reinterpret_cast<uint8_t *>(window.buffer.addr) + window.start_offset,
        reinterpret_cast<const uint8_t *>(publication.buffer.addr) + publication.start_offset,
        reinterpret_cast<const uint32_t *>(slots.buffer.addr) + slots.start_offset
    );
}
