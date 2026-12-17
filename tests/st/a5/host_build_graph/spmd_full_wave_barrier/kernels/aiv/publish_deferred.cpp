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

#include "../stamp.h"
#include "scheduler/gm.h"
#include "scheduler/wire_types.h"

namespace {

inline __aicore__ uint64_t test_clock() {
#if defined(__CCE_AICORE__)
    return get_sys_cnt();
#else
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
#endif
}

}  // namespace

extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
    using namespace full_wave_test;
    using namespace simpler::percounter;
    auto *image = reinterpret_cast<__gm__ uint8_t *>(load_global_context(args).async_image_address);
    const auto *control = reinterpret_cast<const __gm__ PercounterControl *>(image);
    auto *counters = reinterpret_cast<__gm__ PercounterCounter *>(image + control->counters_offset);
    auto *records = reinterpret_cast<__gm__ PercounterAsyncCompletion *>(image + control->async_completions_offset);
    auto *output = output_words(args);
    const uint32_t task = args[1];
#if defined(__CCE_AICORE__)
    constexpr uint64_t timeout = PLATFORM_PROF_SYS_CNT_FREQ;
#else
    constexpr uint64_t timeout = 1'000'000'000;
#endif
    const uint64_t start = test_clock();
    int32_t claim = kBadInput;
    do {
        // The new head is published only after the record's owner is reset.
        const uint64_t head = percounter_gm_read(counters[task].calendar_defer_head);
        if (head == 0 || head > control->async_completion_capacity) continue;
        percounter_memory_barrier();
        const uint64_t owner = percounter_gm_read(records[head - 1].calendar_defer_owner);
        if (owner != 0 && (owner - 1) % kMixRoles == 0) {
            claim = kDeferredClaimed;
            break;
        }
    } while (test_clock() - start < timeout);
    // A failed handshake still releases the signal so the golden check can report it.
    write_slot(output + kDeferredClaimSlot, claim);
    write_slot(output + kSlotWords, kSideValue);
}
