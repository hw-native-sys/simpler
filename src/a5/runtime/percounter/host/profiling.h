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
#include <map>

#include "host_build_graph/host/graph_cache.h"
#include "region_plan.h"
class Runtime;
struct HostApi;
namespace simpler::percounter {
struct RangeCalendarImage;
void retain_profile_state(
    Runtime *runtime, const HostApi *api, void *device, const PercounterLayout &layout,
    const std::vector<int64_t> &folded_task_indices, const std::vector<int64_t> &inline_completed_task_indices,
    const std::vector<GraphInvocationInput> &invocations,
    const std::map<int32_t, simpler::hbg::GraphCalendarHint> &hints, const RangeCalendarImage &calendar,
    const GraphPlanInput &graph_plan, const std::vector<TaskInput> *placement_tasks = nullptr
);
bool publish_calendar_profiling(Runtime *runtime, uint64_t recording_key);
void release_calendar_profiling(Runtime *runtime);
}  // namespace simpler::percounter
