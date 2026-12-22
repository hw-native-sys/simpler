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

#include "../../../../common/exchange/indexed_rows.h"

namespace dsv41::k {
inline void write_records(
    const uint8_t *records, uint8_t *codes, uint8_t *scales, uint8_t *combined, unsigned first_row,
    const uint32_t *split, const uint32_t *packed, unsigned rows, unsigned device, unsigned core, unsigned pe
) {
    for (unsigned row = 0; row < rows; ++row) {
        const auto pos = first_row + row;
        const auto slot = 128ull * split[pos / 128] + pos % 128;
        const auto other = 128ull * packed[pos / 128] + pos % 128;
        const auto group = 544 * (other / 8), within = other % 8;
        // The two destinations are disjoint slices of this receiver's own cache.
        auto publish = [&](const uint8_t *src, uint8_t *first, uint8_t *second, unsigned bytes) {
            const peer::Endpoint target{reinterpret_cast<uint64_t>(second), 0, bytes, device, core, 1, 0};
            exchange::multicast_indexed_row(src, 1, 0, bytes, first, target, 0, 1, pe);
        };
        publish(records + row * 68, codes + 64 * slot, combined + group + 64 * within, 64);
        publish(records + row * 68 + 64, scales + 4 * slot, combined + group + 512 + 4 * within, 4);
    }
}
}  // namespace dsv41::k
