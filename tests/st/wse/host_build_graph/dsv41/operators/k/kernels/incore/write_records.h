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
#include <cstdint>
#include "../../../../common/peer.h"

namespace dsv41::k {
inline void write_records(
    const uint8_t *records, uint8_t *codes, uint8_t *scales, uint8_t *combined, unsigned first_row,
    const uint32_t *split, const uint32_t *packed, unsigned rows, unsigned pe
) {
    for (unsigned row = pe; row < rows; row += 4) {
        const auto pos = first_row + row;
        const auto slot = 128ull * split[pos / 128] + pos % 128;
        const auto other = 128ull * packed[pos / 128] + pos % 128;
        const auto group = 544 * (other / 8), within = other % 8;
        peer::copy_bytes(codes + 64 * slot, records + row * 68, 64);
        peer::copy_bytes(combined + group + 64 * within, records + row * 68, 64);
        peer::copy_bytes(scales + 4 * slot, records + row * 68 + 64, 4);
        peer::copy_bytes(combined + group + 512 + 4 * within, records + row * 68 + 64, 4);
    }
}
}  // namespace dsv41::k
