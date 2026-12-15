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
#include "../exchange/rows.h"
template <class T>
static T *fetch_tensor(int64_t value) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(value);
    return reinterpret_cast<T *>(tensor.buffer.addr + tensor.start_offset * get_element_size(tensor.dtype));
}
extern "C" void fetch_sparse_shard(int64_t *args) {
    const auto *role = fetch_tensor<uint32_t>(args[0]);
    const unsigned lane = role[1];
    if (!lane || lane >= 5) return;
    const unsigned pe = get_pe_id(), first = (lane - 1) * 128;
    const auto *header = fetch_tensor<uint32_t>(args[1]);
    const unsigned total = header[0];
    if (total > 512) __builtin_trap();
    const unsigned remaining = total > first ? total - first : 0;
    const unsigned count = remaining < 128 ? remaining : 128;
    if (!pe) *fetch_tensor<uint32_t>(args[3]) = count;
    const auto *pages = fetch_tensor<uint32_t>(args[4]);
    for (unsigned j = pe; j < count; j += 4) {
        const unsigned id = header[1 + first + j];
        if (id / 128 >= uint64_t(args[6])) __builtin_trap();
        const uint64_t slot = 128ull * pages[id / 128] + id % 128;
        if (slot >= uint64_t(args[7])) __builtin_trap();
        exchange::copy_bytes(
            fetch_tensor<uint8_t>(args[2]) + 320 * j, fetch_tensor<uint8_t>(args[5]) + 320 * slot, 320
        );
    }
}

extern "C" void kernel_entry(int64_t *args) { fetch_sparse_shard(args); }
