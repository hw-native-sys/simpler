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
#include "../../../../common/peer.h"
#include "intrinsic.h"
#include "tensor.h"
#include "layout.h"

namespace {
uint8_t *address(const Tensor &tensor) {
    return reinterpret_cast<uint8_t *>(tensor.buffer.addr) + tensor.start_offset * get_element_size(tensor.dtype);
}
}  // namespace
extern "C" void kernel_entry(int64_t *args) {
    const unsigned pe = get_pe_id(args);
    auto tensor = [&](unsigned index) -> const Tensor & {
        return *reinterpret_cast<const Tensor *>(args[index]);
    };
    auto *frame = address(tensor(6));
    constexpr uint64_t query = sparse_attn_layout::WORKSPACE_BYTES, query_bytes = sparse_attn_layout::QUERY_BYTES;
    const unsigned count = args[7], chained = args[8], cache_rows = args[9], lane = args[10];
    if (chained) {
        peer::copy_tensor(tensor(0), frame + query, pe);
    } else {
        // Each half contains 32 heads. The Shared QK operand has four groups of eight real and eight padded rows.
        const auto &source = tensor(0);
        const auto stride = source.strides[source.ndims - 2] * sizeof(uint16_t);
        for (unsigned group = 0; group < 4; ++group) {
            auto *target = frame + query + 16 * group * 1024;
            for (unsigned row = pe; row < 8; row += 4)
                peer::copy_bytes(target + row * 1024, address(source) + (8 * group + row) * stride, 1024);
            peer::zero_bytes(target + 8 * 1024, 8 * 1024, pe);
        }
    }
    peer::copy_tensor(tensor(1), frame + query + query_bytes, pe);
    auto *positions = reinterpret_cast<int32_t *>(frame + query + query_bytes + 128);
    const auto *table = reinterpret_cast<const uint32_t *>(address(tensor(4)));
    const auto *selected = reinterpret_cast<const int32_t *>(address(tensor(2)));
    for (unsigned index = pe; index < 128; index += 4) {
        int32_t value = index < count ? selected[index] : -1;
        if (cache_rows && lane && value >= 0) {
            if (unsigned(value) / 128 >= tensor(4).shapes[0]) __builtin_trap();
            value = 128 * table[unsigned(value) / 128] + unsigned(value) % 128;
            if (unsigned(value) >= cache_rows) __builtin_trap();
        }
        positions[index] = value;
    }
    if (pe == 0) {
        auto *meta = reinterpret_cast<uint64_t *>(frame);
        meta[2] = meta[3] = meta[7] = 0;
        meta[0] = chained;
        meta[1] = chained;
        meta[4] = cache_rows;
        meta[5] = count;
        meta[6] = cache_rows && lane ? 1 : 0;
    }
    pipe_sync();
}
