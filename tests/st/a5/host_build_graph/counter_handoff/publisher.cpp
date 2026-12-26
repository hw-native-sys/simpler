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

#if !defined(__CCE_AICORE__)
#include <chrono>
#endif

#include "device.h"
#include "scheduler/gm.h"
#include "scheduler/wire_types.h"

namespace {

inline __aicore__ uint64_t ticks() {
#if defined(__CCE_AICORE__)
    return get_sys_cnt();
#else
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
#endif
}

}  // namespace

extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
    using namespace simpler::percounter;
    auto *image = reinterpret_cast<__gm__ uint8_t *>(load_global_context(args).async_image_address);
    const auto *control = reinterpret_cast<const __gm__ PercounterControl *>(image);
    auto *counters = reinterpret_cast<__gm__ PercounterCounter *>(image + control->counters_offset);
    auto *groups = reinterpret_cast<__gm__ PercounterAsyncCompletion *>(image + control->async_completions_offset);
#if defined(__CCE_AICORE__)
    constexpr uint64_t timeout = PLATFORM_PROF_SYS_CNT_FREQ;
#else
    constexpr uint64_t timeout = 1'000'000'000;
#endif
    const auto start = ticks();
    int32_t claimed = -1;
    const uint64_t ref = counters[0].calendar_slot_base;
    do {
        // The producer has a single AIV block. Wait for its publication bit.
        if (ref == 0 || ref > control->async_completion_capacity) break;
        if (percounter_gm_read(counters[0].calendar_defer_head) != 1) continue;
        percounter_memory_barrier();
        if (percounter_gm_read(groups[ref - 1].calendar_defer_owner) != 0) {
            claimed = 1;
            break;
        }
    } while (ticks() - start < timeout);
    // Release even on timeout so the host can report the missing claim.
    auto *state = handoff_test::state(args);
    handoff_test::publish(state + handoff_test::kClaimed, claimed);
    handoff_test::publish(state + handoff_test::kSignal, 1);
}
