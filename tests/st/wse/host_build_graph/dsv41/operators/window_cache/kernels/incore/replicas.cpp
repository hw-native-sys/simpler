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
#include "../../../../common/exchange/rows.h"
#include "../orchestration/layout.h"
#include <wse/collective.h>
#include "intrinsic.h"
#include "tensor.h"

namespace {
uint8_t *address(const Tensor &tensor) {
    return reinterpret_cast<uint8_t *>(tensor.buffer.addr) + tensor.start_offset * get_element_size(tensor.dtype);
}
}  // namespace
extern "C" void kernel_entry(int64_t *args) {
    auto tensor = [&](unsigned index) -> const Tensor & {
        return *reinterpret_cast<const Tensor *>(args[index]);
    };
    const unsigned pe = get_pe_id(args);
    auto group = wse::init_group(args, args[4]);
    pipe_sync();
    group.sync();
    const unsigned role = args[5];
    auto &state = *reinterpret_cast<dsv41::window_cache::ReplicaScratch *>(address(tensor(3)));
    if (pe == 0) wse::alltoallv(args, state.group, state.sends.data(), state.count, state.receive);
    wse::init_block_group(args).sync();
    if (role == 1) {
        auto *window = address(tensor(0));
        const auto &slots = tensor(1);
        auto *slot_data = reinterpret_cast<const uint32_t *>(address(slots));
        auto *sources = state.staging[0];
        const unsigned valid_rows = args[6];
        unsigned written[8];
        for (unsigned token = 0; token < valid_rows; ++token) {
            written[token] = slot_data[token * slots.strides[0]];
            if (written[token] >= 256) __builtin_trap();
        }
        for (unsigned token = 0; token < valid_rows; ++token) {
            bool latest = true;
            for (unsigned next = token + 1; next < valid_rows; ++next)
                if (written[next] == written[token]) latest = false;
            if (!latest) continue;
            auto *record = window + written[token] * 544;
            auto codes = [&](unsigned chunk, uint64_t) {
                return sources + (4 * token + chunk) * 136;
            };
            auto scales = [&](unsigned chunk, uint64_t bytes) {
                return codes(chunk, bytes) + 128;
            };
            exchange::gather_rows(pe, 1, 4, exchange::UniformColumns{128}, codes, record);
            exchange::gather_rows(pe, 1, 4, exchange::UniformColumns{8}, scales, record + 512);
        }
    }
    pipe_sync();
    group.sync();
}
