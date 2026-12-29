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
#include <type_traits>
#include <wse/collective_group.h>
#include <wse/collective_requirements.h>

namespace dsv41::c1_compressor {
enum class Mode : uint32_t { Project, Normalize, Cache };
inline constexpr uint32_t Missing = UINT32_MAX;

template <size_t N>
struct Table {
    wse::CollectiveGroup<N> group;
    std::array<wse::CollectiveBuffer, N> buffers;
};

struct Layout {
    uint32_t row, gathers;
    uint32_t partial[2], exchange, gamma, result[2], next_prefix, reserved[2];
    uint32_t rotation, rotated, slots[2], scratch;
};
static_assert(sizeof(Layout) == 64 && std::is_standard_layout_v<Layout> && std::is_trivially_copyable_v<Layout>);

inline constexpr uint32_t BatchStride = 73728u;
inline constexpr uint32_t InputPlanOff = 64u;
inline constexpr uint32_t ReducePayload = 16384u;
inline constexpr auto ReduceReq = wse::uniform_requirements(80, ReducePayload, wse::allreduce_requirements<float>);
inline constexpr uint32_t ReduceTblOff = 2048u;
inline constexpr uint32_t ReduceNotifyOff = 5376u;
inline constexpr uint32_t ColTblOff = 5504u;
inline constexpr uint32_t ColNotifyOff = 5888u;
inline constexpr uint32_t ReduceDstOff = 8192u;
inline constexpr uint32_t ReduceScratchOff = ReduceDstOff + ReducePayload;
static_assert(ReduceTblOff + sizeof(Table<80>) <= ReduceNotifyOff);
static_assert(
    ReduceNotifyOff + static_cast<uint32_t>(wse::collective_counter_bytes(ReduceReq.counter_count)) <= ColTblOff
);
static_assert(ColTblOff + sizeof(Table<8>) <= ColNotifyOff);
static_assert(ColNotifyOff + 64u <= ReduceDstOff);
static_assert(ReduceScratchOff + ReduceReq.scratch_bytes <= BatchStride);
}  // namespace dsv41::c1_compressor
