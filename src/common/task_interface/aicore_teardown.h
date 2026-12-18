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

#include <cstddef>
#include <cstdint>
#include <type_traits>

constexpr uint32_t AICORE_EXIT_ACKNOWLEDGED = 1;
constexpr uint32_t AICORE_POST_CLOSE_RELEASE = 1;

// Only AICPU writes this line. Register paths clear the line before READY or EXIT
// and release a core by writing AICORE_POST_CLOSE_RELEASE after exit ACK, window
// close, readback and drain. A5 HBG Calendar uses a GM ACK, releases with the
// run's odd exit generation, and skips per-run clearing across monotonic
// retired runs on the same lifecycle slot and gate array. AICore bypass-loads
// this line.
struct alignas(64) AicoreTeardownControl {
    uint32_t post_close_release;
    uint32_t exit_request;
};

static_assert(sizeof(AicoreTeardownControl) == 64);
static_assert(offsetof(AicoreTeardownControl, post_close_release) == 0);
static_assert(offsetof(AicoreTeardownControl, exit_request) == 4);
static_assert(alignof(AicoreTeardownControl) == 64);
static_assert(std::is_standard_layout_v<AicoreTeardownControl>);
static_assert(std::is_trivially_copyable_v<AicoreTeardownControl>);

// AICore publishes aicore_done after writing its startup report. Register paths
// retain it until acknowledged retirement. An accepted A5 HBG Calendar lane
// clears it before publishing its retirement ACK. A rejected lane withdraws it.
template <typename Report>
inline bool aicore_report_accepted(const volatile Report *report) {
    return __atomic_load_n(&report->aicore_done, __ATOMIC_ACQUIRE) != 0;
}

template <typename Report>
inline void aicore_invalidate_retired_report(Report *report) {
    report->aicore_done = 0;
    report->aicpu_ready = 0;
}
