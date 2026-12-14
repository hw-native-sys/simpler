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
namespace retrieval_layout {
constexpr uint64_t align(uint64_t n) { return (n + 511) / 512 * 512; }
constexpr uint64_t META = 0, BLOCKS = 512, LOCAL_CANDIDATES = 320;
constexpr uint64_t scores_offset(unsigned p) { return align(BLOCKS + 4 * p); }
constexpr uint64_t work_offset(unsigned p) { return align(scores_offset(p) + (p > 16 ? p : 16) * 8 * 2); }
constexpr uint64_t select_work_offset(unsigned p) { return work_offset(p) + 16 * 544; }
constexpr uint64_t ids_offset(unsigned p) { return align(select_work_offset(p) + 208 * 1024); }
constexpr uint64_t compact_scores_offset(unsigned p, unsigned c) { return align(ids_offset(p) + 4 * c); }
constexpr uint64_t summary_offset(unsigned p, unsigned c) { return align(compact_scores_offset(p, c) + 2 * c); }
constexpr uint64_t received_offset(unsigned p, unsigned c, unsigned k, unsigned b) {
    return align(summary_offset(p, c) + 4 * (2 + 2 * (k + b)));
}
constexpr uint64_t prefix_offset(unsigned p, unsigned c, unsigned k, unsigned b) { return 256; }
constexpr uint64_t selected_offset(unsigned p, unsigned c, unsigned k, unsigned b) {
    return align(received_offset(p, c, k, b) + 15 * 4 * (2 + 2 * (k + b)));
}
constexpr uint64_t block_output_offset(unsigned p, unsigned c, unsigned k, unsigned b) {
    return align(selected_offset(p, c, k, b) + 1025 * 4);
}
constexpr uint64_t workspace_bytes(unsigned p, unsigned c, unsigned k, unsigned b) {
    return align(block_output_offset(p, c, k, b) + (b ? 4097 * 4 : 4));
}
}  // namespace retrieval_layout
