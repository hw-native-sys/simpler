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
    auto *sources = reinterpret_cast<uint64_t *>(address(tensor(3)));
    if (!pe && args[6] < 32) sources[args[6]] = reinterpret_cast<uint64_t>(address(tensor(0)) + 18688);
    pipe_sync();
    group.sync();
    if (args[5]) {
        auto *window = address(tensor(0)) + 18880;
        const auto &slots = tensor(1), &initial = tensor(2);
        auto *slot_data = reinterpret_cast<const uint32_t *>(address(slots));
        unsigned written[8];
        for (unsigned token = 0; token < 8; ++token) {
            written[token] = slot_data[token * slots.strides[0]];
            if (written[token] >= 256) __builtin_trap();
        }
        for (unsigned row = pe; row < 256; row += 4) {
            bool updated = false;
            for (unsigned slot : written)
                updated |= slot == row;
            if (!updated) exchange::copy_bytes(window + row * 544, address(initial) + row * initial.strides[0], 544);
        }
        for (unsigned token = 0; token < 8; ++token) {
            bool latest = true;
            for (unsigned next = token + 1; next < 8; ++next)
                if (written[next] == written[token]) latest = false;
            if (!latest) continue;
            auto *record = window + written[token] * 544;
            auto codes = [&](unsigned chunk, uint64_t) {
                return reinterpret_cast<const uint8_t *>(sources[4 * token + chunk]);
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
