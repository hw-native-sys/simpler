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
namespace sparse_attn_layout {
constexpr uint64_t META = 0;
constexpr uint64_t QUERY = 128;
constexpr uint64_t LOCAL_STAT = QUERY + 128 * 512 * 2;
constexpr uint64_t ALL_STATS = LOCAL_STAT + 128;
constexpr uint64_t PARTIAL_O = ALL_STATS + 5 * 32 * 4;
constexpr uint64_t GATHERED_O = PARTIAL_O + 64 * 512 * 4;
constexpr uint64_t OUTPUT = GATHERED_O + 20 * 512 * 4;
constexpr uint64_t KV_BLOCK = OUTPUT + 32 * 512 * 2;
constexpr uint64_t WORKSPACE_BYTES = KV_BLOCK + 128 * 512 * 2;
constexpr uint64_t QUERY_BYTES = 4 * 16 * 512 * 2;
constexpr unsigned FIELDS = 11;
}  // namespace sparse_attn_layout
