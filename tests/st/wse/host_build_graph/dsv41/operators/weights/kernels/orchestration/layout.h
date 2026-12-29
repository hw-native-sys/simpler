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

namespace dsv41::weights {
constexpr uint32_t align_up(uint32_t n) { return (n + 63u) & ~63u; }
template <size_t N>
struct Table {
    wse::CollectiveGroup<N> group;
    std::array<wse::CollectiveBuffer, N> buffers;
};
constexpr unsigned Ranks = 80;
constexpr unsigned Payload = 1024;
constexpr auto ReduceReq = wse::uniform_requirements(Ranks, Payload, wse::reduce_requirements<float>);
constexpr unsigned ReadyOff = 0;
constexpr unsigned TableOff = 64;
constexpr unsigned TableBytes = align_up(sizeof(Table<Ranks>));
constexpr unsigned ScratchOff = TableOff + TableBytes;
constexpr unsigned ScratchBytes = align_up(ReduceReq.scratch_bytes);
constexpr unsigned NotifyOff = ScratchOff + ScratchBytes;
constexpr unsigned NotifyBytes =
    align_up(static_cast<uint32_t>(wse::collective_counter_bytes(ReduceReq.counter_count)));
constexpr unsigned WorkspaceRequired = NotifyOff + NotifyBytes;
constexpr unsigned WorkspaceBytes = 16384;
static_assert(WorkspaceRequired <= WorkspaceBytes);

struct Control {
    uint32_t rank, owner, device, projection;
    uint32_t wt, partial, result, row;
    uint32_t lanes, comm, notify, extent;
    uint32_t reserved[4];
};
static_assert(sizeof(Control) == 64);
static_assert(std::is_trivially_copyable_v<Control> && std::is_standard_layout_v<Control>);
}  // namespace dsv41::weights
