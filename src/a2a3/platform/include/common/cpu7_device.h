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
#include "aicpu/platform_aicpu_affinity.h"
#include "cpu7_observer.h"
#include "cpu7_probe.h"

namespace cpu7 {
[[gnu::visibility("hidden")]] inline Mode mode = Mode::Off;
[[gnu::visibility("hidden")]] inline Probe probe{};

// Each loaded executor owns its observer and publishes eligibility at startup.
[[gnu::visibility("hidden")]] inline Observer observer;
[[gnu::visibility("hidden")]] inline std::atomic<bool> eligible{false};

inline void close() {
    if (eligible.load(std::memory_order_relaxed)) observer.close(observer.generation());
}
}  // namespace cpu7

AicpuEntryGateResult platform_aicpu_entry_gate_filter_cpu7(
    const int32_t *allowed_cpus, int32_t allowed_count, int32_t total_launched, AicpuEntryGateInitializer initialize,
    bool &confirmed
);
