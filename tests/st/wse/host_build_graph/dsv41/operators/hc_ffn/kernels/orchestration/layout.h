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
#include <array>
#include <cstdint>
namespace hc_ffn_layout {
constexpr uint32_t owners = 80, local_owners = 20, arena_bytes = 60160;
constexpr std::array<uint32_t, 12> offsets = {0,     4096,  5120,  5888,  38656, 38784,
                                              38912, 49152, 53248, 57344, 58368, 59136};
constexpr std::array<uint32_t, 12> sizes = {4096, 1024, 768, 32768, 12, 96, 10240, 4096, 4096, 1024, 768, 1024};
}  // namespace hc_ffn_layout
