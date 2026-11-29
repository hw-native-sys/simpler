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
#include "common/device_phase.h"
#include "common/platform_config.h"

namespace cpu7 {
struct alignas(64) Probe {
    uint64_t epoch;
    uint64_t mode;
    uint64_t topology;
    uint64_t orch_end;
    uint64_t open;
    uint64_t quiet;
    uint64_t helper_reads;
    uint64_t changes;
    uint64_t owner_reads[3];
    uint64_t hint_reads[3];
    uint64_t full_scans[3];
};

constexpr uint64_t probe_offset =
    (device_phase_buffer_bytes(PLATFORM_MAX_AICPU_THREADS_JUST_FOR_LAUNCH) + 63) & ~uint64_t{63};
}  // namespace cpu7
