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

#include "host_build_graph/host/orchestration/orchestration_base.h"
#include "host_build_graph/host/orchestration/calendar_graph_submit.h"
#include "calendar_costs.h"
#include "arg_with_deps.h"  // NOLINT(build/include_subdir)

// Declare read-only device views reached through a caller-owned table. Each
// address word receives the device view origin (including start_offset) at
// prepare. Keep the Host words writable until prepare finishes, then publish
// the table before launch. Only outer tasks may declare indirect inputs.
// Obtain each view from the current inputs or outputs on every Host bind.
// A saved view can pass validation when a later bind reuses the same layout.
// Replaying one capture reuses its binding. Keep that recording's table valid
// or restore its contents before each replay.
static inline TaskOutputTensors rt_submit_task(
    const MixedKernels &mixed_kernels, const CoreTaskArgs &args, const simpler::hbg::IndirectTensorInput *inputs,
    uint32_t count
) {
    OrchContext *ctx = current_orch_context();
    if (!ctx->ops->submit_indirect_task) {
        rt_report_fatal(SIMPLER_ERROR_INVALID_ARGS, "indirect inputs require A5 HBG");
        return {};
    }
    return ctx->ops->submit_indirect_task(ctx, mixed_kernels, args, inputs, count);
}

// Query after the last outer submission. An empty profile means this bind
// cannot accept offline costs (for example, it contains explicit Graphs).
static inline simpler::hbg::CalendarCostProfile rt_calendar_cost_profile() {
    auto *ctx = current_orch_context();
    if (!ctx->ops->calendar_cost_profile) return {};
    return ctx->ops->calendar_cost_profile(ctx);
}

// Copies a matching profile for initial placement. A cached plan wins.
static inline bool rt_set_calendar_costs(const simpler::hbg::CalendarCostProfile &profile) {
    auto *ctx = current_orch_context();
    return ctx->ops->set_calendar_costs && ctx->ops->set_calendar_costs(ctx, profile);
}
