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

namespace dsv41::compressor_writeback {
inline constexpr unsigned FrameBytes = 1152;
inline constexpr unsigned Fields = 12;
inline constexpr uint32_t PubNotifyOff = 64;
inline constexpr uint32_t PubTblOff = 128;
inline constexpr uint32_t PubDstOff = 512;

struct WritebackHeader {
    uint32_t pub_count;
    uint32_t is_writer;
    uint32_t is_source;
};
static_assert(sizeof(WritebackHeader) == Fields);

}  // namespace dsv41::compressor_writeback
