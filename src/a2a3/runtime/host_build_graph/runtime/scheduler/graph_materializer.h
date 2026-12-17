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

#include <atomic>
#include <cstdint>
#include "aicpu/device_time.h"

class Runtime;
class SchedulerContext;

class GraphMaterializer {
public:
    void reset(bool enabled) {
        done_.store(!enabled, std::memory_order_relaxed);
        progress_.store(0, std::memory_order_relaxed);
    }
    bool done() const { return done_.load(std::memory_order_acquire); }
    void observe_progress(uint64_t &observed, uint64_t &last_progress_ts) const {
        const uint64_t current = progress();
        if (observed != current) {
            observed = current;
            last_progress_ts = get_sys_cnt_aicpu();
        }
    }
    uint64_t progress() const { return progress_.load(std::memory_order_acquire); }
    int32_t run(SchedulerContext &scheduler, Runtime *runtime, int32_t thread_idx);

private:
    std::atomic<bool> done_{true};
    std::atomic<uint64_t> progress_{0};
};
