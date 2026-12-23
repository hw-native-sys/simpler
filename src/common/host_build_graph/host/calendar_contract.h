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
#include <stdint.h>

#include <vector>

namespace simpler::hbg {
struct CalendarResources {
    int32_t task;
    std::vector<int32_t> predecessors;
    bool operator==(const CalendarResources &other) const {
        return task == other.task && predecessors == other.predecessors;
    }
};

// One bind owns all storage. Nothing in this declaration enters a device image.
struct CalendarContract {
    std::vector<CalendarResources> resources;
};
}  // namespace simpler::hbg
