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
#include <type_traits>

namespace wse {
enum class BarrierKind : uint32_t { START, BLOCK, GROUP, KERNEL };
enum class BarrierEventPhase : uint32_t { ARRIVE, READY, RELEASE, ABORT, BEGIN, END };
struct BarrierRecord {
    uint64_t monotonic_ns, task, epoch, group_generation;
    uint32_t block, core, pe, id, rank, count;
    BarrierKind kind;
    BarrierEventPhase phase;
    uint32_t group_root_device{}, group_device_count{};
    uint32_t resource{UINT32_MAX};
};
struct BarrierTracePort {
    void *context{};
    void (*record)(void *, const BarrierRecord *, const char *) noexcept {};
};
static_assert(std::is_trivially_copyable_v<BarrierRecord> && std::is_standard_layout_v<BarrierRecord>);
static_assert(std::is_trivially_copyable_v<BarrierTracePort> && std::is_standard_layout_v<BarrierTracePort>);
}  // namespace wse
