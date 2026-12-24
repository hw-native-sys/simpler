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
#include "../../../dsv41/operators/mla_prolog/kernels/incore/delivery.h"

extern "C" void kernel_entry(int64_t *args) {
    // K134 reads eight live BF16 rows in each sixteen-row QK tile.
    const auto *compact = mla_address(args[0]);
    auto *padded = mla_address(args[1]);
    constexpr uint32_t row_bytes = 512 * 2;
    for (uint32_t tile = 0; tile < 4; ++tile) {
        exchange::gather_rows(
            get_pe_id(args), 1, 1, exchange::UniformColumns{8 * row_bytes},
            [&](unsigned, uint64_t) {
                return compact + tile * 8 * row_bytes;
            },
            padded + tile * 16 * row_bytes
        );
    }
    pipe_sync();
}
