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

namespace simpler::percounter {

inline constexpr int32_t kCalendarZeroGraphAutoAicpuThreads = 2;

struct CalendarAicpuThreadPolicyInput {
    size_t graph_invocation_count = 0;
    size_t urma_domain_count = 0;
    bool args_dump_enabled = false;
};

// Graph preparation, URMA drain and resident argument capture use parallel workers.
// Otherwise two participants can share discovery and retirement. The platform
// keeps its normal collector shape whenever diagnostics are configured.
inline int32_t select_calendar_auto_aicpu_threads(const CalendarAicpuThreadPolicyInput &input) {
    if (input.graph_invocation_count != 0) return 0;
    if (input.urma_domain_count != 0) return 0;
    if (input.args_dump_enabled) return 0;
    return kCalendarZeroGraphAutoAicpuThreads;
}

}  // namespace simpler::percounter
