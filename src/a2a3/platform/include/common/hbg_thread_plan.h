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

#include <algorithm>
#include "common/platform_config.h"

namespace simpler::a2a3 {

struct HbgThreadPlan {
    int active_count{0};
    bool has_graphs{false};

    bool valid() const { return active_count >= (has_graphs ? 3 : 2) && active_count <= PLATFORM_MAX_AICPU_THREADS; }
    int scheduler_count() const { return active_count == 0 ? 0 : active_count - (has_graphs ? 2 : 1); }
    int resolution_thread() const { return active_count == 0 ? -1 : scheduler_count(); }
    int colocated_count() const { return has_graphs ? resolution_thread() + 1 : std::min(active_count, 4); }
    int materialization_thread() const { return has_graphs ? active_count - 1 : -1; }

    static HbgThreadPlan resolve(int requested, int usable, bool graphs) {
        const int desired = requested == 0 ? (graphs ? 5 : PLATFORM_DEFAULT_AICPU_THREAD_NUM) : requested;
        HbgThreadPlan plan{graphs ? desired : std::min(desired, usable), graphs};
        return plan.valid() && plan.active_count <= usable ? plan : HbgThreadPlan{};
    }
};

}  // namespace simpler::a2a3
