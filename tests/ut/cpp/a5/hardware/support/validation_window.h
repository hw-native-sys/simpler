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

#include <type_traits>

#include "scheduler/wire_types.h"

namespace simpler::percounter {
struct LaunchCalendar {
    CalendarHeader header;
    CalendarBarrierKind barrier;
    CalendarLane lanes[PLATFORM_NUM_DIES * PLATFORM_CORES_PER_BLOCKDIM];
    CalendarExecutionRow rows[2];
    CalendarDispatch replicas[CALENDAR_DISPATCH_REPLICAS][2];
};

struct WindowImage {
    struct alignas(64) KernelArgs {
        uint64_t args[3];
    };
    static_assert(std::is_trivially_copyable_v<KernelArgs> && std::is_standard_layout_v<KernelArgs>);

    PercounterControl control;
    pto2::resident::AsyncGroupData group;
    DeferredCompletionEntry entries[PERCOUNTER_ASYNC_CAPACITY];
    CalendarDispatch dispatch[3];
    CalendarExecutionRow rows[3];
    KernelArgs payload[3];
    uint64_t counter[3];
    uint32_t done[3];
    uint32_t entered[3];
    int64_t values[4];
    uint32_t bound;
    uint32_t completed;
    uint32_t staged;
    LaunchCalendar calendar;
};
}  // namespace simpler::percounter
