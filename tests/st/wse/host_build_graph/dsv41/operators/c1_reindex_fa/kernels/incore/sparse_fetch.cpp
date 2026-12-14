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
#include "tensor.h"
#include "intrinsic.h"
#include "../../../../common/exchange/rows.h"
template <class T>
static T *fetch_tensor(int64_t value) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(value);
    return reinterpret_cast<T *>(tensor.buffer.addr + tensor.start_offset * get_element_size(tensor.dtype));
}
extern "C" void fetch_sparse_shard(int64_t *args) {
    auto *role = reinterpret_cast<const uint32_t *>(fetch_tensor<uint8_t>(args[0]));
    if (role[1] >= 5) return;
    unsigned pe = get_pe_id(), shard = role[1];
    const auto *header = reinterpret_cast<const uint32_t *>(fetch_tensor<uint8_t>(args[1]));
    unsigned count = header[0];
    if (count > 512) __builtin_trap();
    const unsigned first = shard * 128;
    const unsigned win = shard == 0 ? 128 : 0;
    const unsigned remaining = shard != 0 && count > first - 128 ? count - (first - 128) : 0;
    const unsigned cmp = remaining < 128 ? remaining : 128;
    if (!pe) {
        auto *lengths = reinterpret_cast<uint32_t *>(fetch_tensor<uint8_t>(args[5]));
        lengths[0] = win;
        lengths[1] = cmp;
    }
    for (unsigned j = pe; j < win; j += 4)
        reinterpret_cast<int32_t *>(fetch_tensor<uint8_t>(args[3]))[j] =
            reinterpret_cast<const int32_t *>(fetch_tensor<uint8_t>(args[2]))[first + j];
    for (unsigned j = pe; j < cmp; j += 4) {
        unsigned id = header[1 + first + win - 128 + j];
        if (id / 128 >= uint64_t(args[8])) __builtin_trap();
        uint64_t slot =
            128ull * reinterpret_cast<const uint32_t *>(fetch_tensor<uint8_t>(args[6]))[id / 128] + id % 128;
        if (slot >= uint64_t(args[9])) __builtin_trap();
        exchange::copy_bytes(
            reinterpret_cast<uint8_t *>(fetch_tensor<uint8_t>(args[4])) + 320 * j,
            reinterpret_cast<const uint8_t *>(fetch_tensor<uint8_t>(args[7]) + 320 * slot), 320
        );
    }
}

extern "C" void kernel_entry(int64_t *args) { fetch_sparse_shard(args); }
