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
#include <wse/collective_group.h>
#include <type_traits>
namespace dsv41_frontend {
inline constexpr unsigned QTensorSlots = 13;
struct QbOffsets {
    uint32_t output[8];
    uint32_t channel;
};
inline constexpr uint32_t PostCommBytes = 24576u;
inline constexpr uint32_t NotifyAreaBytes = 960u;

struct alignas(64) PostPlanHeader {
    uint32_t hop_recv_count;
    uint32_t send_pair_count;
    uint32_t recv_pair_count;
    uint32_t self_copy_count;
    uint32_t payload_sram_off;
};

struct SelfCopy {
    uint32_t src_offset;
    uint32_t dst_offset;
    uint32_t bytes;
};

struct PairSend {
    wse::CollectiveGroup<2> pair;
    uint32_t first_send;
    uint32_t send_count;
};

struct PairRecv {
    wse::CollectiveGroup<2> pair;
    uint32_t notify_offset;
    uint32_t bytes;
};

struct Projection {
    uint32_t count, width, channel, weight, scales, sine, cosine, reserved;
    uint32_t output[8];
};
struct Post {
    uint32_t count, heads, profile, rope, record;
    uint32_t reserved[11];
};
static_assert(sizeof(Projection) == 64 && sizeof(Post) == 64);
static_assert(std::is_trivially_copyable_v<Projection> && std::is_standard_layout_v<Projection>);
static_assert(std::is_trivially_copyable_v<Post> && std::is_standard_layout_v<Post>);
}  // namespace dsv41_frontend
