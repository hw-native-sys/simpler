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
#include "../../../common/exchange/rows.h"
#include "../orchestration/layout.h"
#include "tensor.h"

extern "C" void fetch_sparse_shard(int64_t *args) {
    using namespace c1_reuse_fa_layout;
    const auto &arena = *reinterpret_cast<const Tensor *>(args[0]);
    const auto &pool_tensor = *reinterpret_cast<const Tensor *>(args[1]);
    const uint64_t base = arena.buffer.addr + arena.start_offset * get_element_size(arena.dtype);
    const uint64_t pool = pool_tensor.buffer.addr + pool_tensor.start_offset * get_element_size(pool_tensor.dtype);
    const auto *role = reinterpret_cast<const uint32_t *>(base + ROLE);
    if (role[1] >= 5) return;
    unsigned pe = get_pe_id(), shard = role[1];
    const auto *header = reinterpret_cast<const uint32_t *>(base + SELECTION);
    unsigned count = header[0];
    if (count > 512) __builtin_trap();
    const unsigned first = shard * 128;
    const unsigned win = shard == 0 ? 128 : 0;
    const unsigned remaining = shard != 0 && count > first - 128 ? count - (first - 128) : 0;
    const unsigned cmp = remaining < 128 ? remaining : 128;
    if (!pe) {
        auto *lengths = reinterpret_cast<uint32_t *>(base + LENGTHS);
        lengths[0] = win;
        lengths[1] = cmp;
    }
    for (unsigned j = pe; j < win; j += 4)
        reinterpret_cast<int32_t *>(base + SLOTS)[j] = reinterpret_cast<const int32_t *>(base + VISIBLE)[first + j];
    const auto pages = *reinterpret_cast<const uint64_t *>(base + PAGE_COUNT);
    const auto capacity = *reinterpret_cast<const uint64_t *>(base + POOL_SLOTS);
    for (unsigned j = pe; j < cmp; j += 4) {
        unsigned id = header[1 + first + win - 128 + j];
        if (id / 128 >= pages) __builtin_trap();
        uint64_t slot = 128ull * reinterpret_cast<const uint32_t *>(base + TABLE)[id / 128] + id % 128;
        if (slot >= capacity) __builtin_trap();
        exchange::copy_bytes(
            reinterpret_cast<uint8_t *>(base + RECORDS) + 320 * j, reinterpret_cast<const uint8_t *>(pool + 320 * slot),
            320
        );
    }
}
extern "C" void kernel_entry(int64_t *args) { fetch_sparse_shard(args); }
