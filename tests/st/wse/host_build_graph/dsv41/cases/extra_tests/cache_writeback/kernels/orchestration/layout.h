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
inline constexpr unsigned FrameBytes = 5120;
inline constexpr uint32_t PubNotifyOff = 0u;
inline constexpr uint32_t ProbeNotifyOff = 64u;
inline constexpr uint32_t HeaderOff = 128u;
inline constexpr uint32_t PackMetaOff = 192u;
inline constexpr uint32_t ProbePermOff = 256u;
inline constexpr uint32_t PubTblOff = 320u;
inline constexpr uint32_t GatherTblOff = 704u;
inline constexpr uint32_t GatherScratchOff = 1088u;
inline constexpr uint32_t ProbeSrcOff = 1664u;
inline constexpr uint32_t ProbeDstOff = 1856u;
inline constexpr uint32_t PubDstOff = 4096u;
inline constexpr uint32_t ProbeBytes = 136u;

struct WritebackHeader {
    uint32_t pub_count;
    uint32_t pub_bytes;
    uint32_t gather_count;
    uint32_t is_probe;
    uint32_t is_packer;
    uint32_t probe_out_off;
    uint32_t reserved[10];
};
static_assert(sizeof(WritebackHeader) == 64);

struct PackSlice {
    uint32_t src_off;
    uint32_t bytes;
};

}  // namespace dsv41::compressor_writeback
