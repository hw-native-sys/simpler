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
namespace reindex_layout {
constexpr uint64_t align(uint64_t n) { return (n + 63) / 64 * 64; }
constexpr uint64_t COUNT = 256, BLOCKS = 320;
constexpr uint64_t history_offset(unsigned p) { return align(BLOCKS + 4 * p); }
constexpr uint64_t scores_offset(unsigned p) { return align(history_offset(p) + 544 * p); }
constexpr uint64_t work_offset(unsigned p) { return align(scores_offset(p) + 32 * p); }
constexpr uint64_t summary_offset(unsigned p) { return work_offset(p) + 4 * 8192; }
constexpr uint64_t received_offset(unsigned p, unsigned k) { return align(summary_offset(p) + 4 * (1 + 2 * k)); }
constexpr uint64_t prefix_offset(unsigned p, unsigned k) { return 192; }
constexpr uint64_t selected_offset(unsigned p, unsigned k) {
    return align(received_offset(p, k) + 15 * 4 * (1 + 2 * k));
}
constexpr uint64_t workspace_bytes(unsigned p, unsigned k) { return align(selected_offset(p, k) + 1025 * 4); }
}  // namespace reindex_layout
