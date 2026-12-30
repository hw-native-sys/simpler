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
#include <wse/collective_group.h>
#include <wse/collective_requirements.h>

namespace dsv41::c2_compressor {
inline constexpr uint32_t Missing = UINT32_MAX;
inline constexpr unsigned Wk = 64, Wg = Wk + 65536, Partial = Wg + 65536;
struct Layout {
    uint32_t reducer, pool, state, latent;
    uint32_t exchange, gamma, carry, next_carry, rotation, rotated, normalized, reserved[2];
    uint32_t slots[2], flags;
};
static_assert(sizeof(Layout) == Wk);

template <size_t N>
struct Table {
    wse::CollectiveGroup<N> group;
    std::array<wse::CollectiveBuffer, N> buffers;
};

struct CommHeader {
    uint32_t device;
    uint32_t local_core;
    uint32_t scatter_n;
    uint32_t run_phase4_mask;
    uint32_t is_pool0;
    uint32_t has_latent;
    uint32_t reserved[2];
    uint8_t scatter_pos[8];
    uint8_t pad[24];
};
static_assert(sizeof(CommHeader) == 64);

inline constexpr uint32_t ExchangeBytes = 155648u;
inline constexpr uint32_t InputBatchStride = 2048u;
inline constexpr uint32_t InputPlanOff = 64u;
inline constexpr uint32_t ReducePayload = 32768u;
inline constexpr auto ReduceReq = wse::uniform_requirements(80, ReducePayload, wse::allreduce_requirements<float>);
inline constexpr uint32_t ReduceTblOff = 4096u;
inline constexpr uint32_t ReduceNotifyOff = 7424u;
inline constexpr uint32_t GatherTblOff = 7552u;
inline constexpr uint32_t GatherNotifyOff = 7808u;
inline constexpr uint32_t ScatterTblOff = 7872u;
inline constexpr uint32_t ScatterNotifyOff = 8320u;
inline constexpr uint32_t HeaderOff = 8384u;
inline constexpr uint32_t PoolPackOff = 8448u;
inline constexpr uint32_t GatherDstOff = 9472u;
inline constexpr uint32_t GatherScratchOff = 13568u;
inline constexpr uint32_t ScatterSrcOff = 15616u;
inline constexpr uint32_t ScatterScratchOff = 20224u;
inline constexpr uint32_t ScatterDstOff = 22784u;
inline constexpr uint32_t ArDstOff = 23296u;
inline constexpr uint32_t ArScratchOff = ArDstOff + ReducePayload;

static_assert(ReduceTblOff + sizeof(Table<80>) <= ReduceNotifyOff);
static_assert(
    ReduceNotifyOff + static_cast<uint32_t>(wse::collective_counter_bytes(ReduceReq.counter_count)) <= GatherTblOff
);
static_assert(GatherTblOff + sizeof(Table<4>) <= GatherNotifyOff);
static_assert(ScatterTblOff + sizeof(Table<9>) <= ScatterNotifyOff);
static_assert(
    wse::uniform_requirements(4, 1024, wse::gather_requirements).scratch_bytes <= ScatterSrcOff - GatherScratchOff
);
static_assert(
    wse::uniform_requirements(9, 512, wse::scatter_requirements).scratch_bytes <= ScatterDstOff - ScatterScratchOff
);
static_assert(ArScratchOff + ReduceReq.scratch_bytes <= ExchangeBytes);
}  // namespace dsv41::c2_compressor
