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
#include "scheduler/scheduler_graph.h"
#include "scheduler/wire_types.h"

namespace simpler::percounter {

// Error publication must work even when the lane has no valid scalar trace binding.
template <typename PublishDetail = std::nullptr_t>
static inline __aicore__ __attribute__((noinline, cold)) void percounter_publish_lane_error(
    __gm__ PercounterControl *control, SchedulerGraphResult result, int64_t task_id = -1, uint64_t detail = 0,
    PublishDetail publish_detail = nullptr
) {
    if (percounter_gm_compare_exchange<false>(control->lane_error_claim, uint64_t{0}, uint64_t{1}) != 0) return;
    if constexpr (!std::is_same_v<PublishDetail, std::nullptr_t>) publish_detail();
    percounter_gm_store<false>(control->lane_error_task, static_cast<uint64_t>(task_id + 1));
    percounter_gm_store<false>(control->lane_error_detail, detail);
    if (percounter_gm_compare_exchange<false>(control->lane_error, uint64_t{0}, static_cast<uint64_t>(result)) == 0)
        percounter_gm_store<false>(control->lane_error_claim, uint64_t{2});
}

}  // namespace simpler::percounter
