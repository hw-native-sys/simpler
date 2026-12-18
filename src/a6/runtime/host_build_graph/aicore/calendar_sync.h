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

#include "scheduler/gm.h"
#include "scheduler/soc_sram.h"
#include "scheduler/wire_types.h"

#include "hscb.h"

namespace simpler::percounter::calendar_sync {

// All lanes, including the staged fast path, join the same ACSQ before issuing credits.
inline __aicore__ bool start(__gm__ PercounterControl *control, int worker, __gm__ volatile uint32_t &lifecycle) {
    const auto groups = control->completion_groups;
    if (groups == 0) return true;
    const uint64_t queue = static_cast<uint64_t>(get_acsqid());
    if (worker == 0) {
        if (groups > hscb::GROUP_COUNT || queue >= hscb::QUEUE_COUNT) {
            percounter_gm_store(control->groups_ready, UINT64_MAX);
            return false;
        }
        for (uint32_t group = 0; group < groups; ++group)
            hscb::reset(group);
        percounter_memory_barrier();
        percounter_gm_store(control->groups_ready, queue + 1);
        return true;
    }
    uint32_t polls = 0;
    for (;;) {
        const auto owner = percounter_gm_read(control->groups_ready);
        if (owner != 0) return queue < hscb::QUEUE_COUNT && owner == queue + 1;
        if (++polls % 256 == 0 && (percounter_soc_sram_read(lifecycle) & AICORE_LIFECYCLE_EXIT_BIT)) return false;
    }
}

inline __aicore__ void publish(uint64_t command) {
    if (command == 0) return;  // HWTS already covers this completion.
    percounter_memory_barrier();
    hscb::record(static_cast<uint32_t>(command - 1));
}

inline __aicore__ bool
wait_group(const __gm__ PercounterControl *control, uint64_t address, uint64_t target, bool range_exit) {
    const auto group = static_cast<uint32_t>(target >> 32);
    const auto threshold = static_cast<uint32_t>(target);
    if (!group || group > control->completion_groups || !threshold || threshold > CALENDAR_COUNT_MASK) return false;
    hscb::wait(group - 1, threshold);
    percounter_memory_barrier();
    // Only the exit lane reports completed thresholds to AICPU. No task polls this word.
    if (range_exit) atomicMax(reinterpret_cast<__gm__ uint32_t *>(address), threshold);
    return true;
}

}  // namespace simpler::percounter::calendar_sync
