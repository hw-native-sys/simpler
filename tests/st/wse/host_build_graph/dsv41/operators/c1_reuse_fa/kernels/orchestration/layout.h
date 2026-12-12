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
namespace c1_reuse_fa_layout {
constexpr uint64_t ROLE = 0, PAGE_COUNT = 16, POOL_SLOTS = 24, SPAN_COUNT = 32;
constexpr uint64_t SPANS = 128, SELECTION_SOURCE = 256, SELECTION = 2432;
constexpr uint64_t VISIBLE = 4608, SLOTS = 5120, RECORDS = 5632, LENGTHS = 46592;
constexpr uint64_t PEER_BASES = 46720, TABLE = 46976;
constexpr uint64_t SELECTION_BYTES = 513 * 4;
constexpr unsigned CORES = 30, FIELDS = 2;
static_assert(LENGTHS + 2 * sizeof(uint32_t) <= PEER_BASES);
static_assert(PEER_BASES + CORES * sizeof(uint64_t) <= TABLE);
static_assert(PEER_BASES % alignof(uint64_t) == 0);
}  // namespace c1_reuse_fa_layout
