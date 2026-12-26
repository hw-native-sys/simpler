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
#include "orchestration_api.h"

namespace {
void mixed(const GraphTaskArgs &args) {
    for (unsigned stage = 0; stage < 4; ++stage) {
        CoreTaskArgs task;
        task.add_inout(args.tensor(0).ref());
        task.add_scalar(args.scalar(stage % 2));
        WseLaunchSpec spec{.placement = {{2}}};
        if (stage == 0) spec.thread_num = 4;
        if (stage == 2) spec.placement[0].thread_pes = {3, 1};
        if (stage % 2) spec.mode = WseKernelMode::SINGLE_THREAD;
        rt_submit_wse_task(stage % 2, task, spec);
    }
}
}  // namespace

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 5}; }

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    const auto variant = args.scalar<int64_t>(2);
    if (variant > 1) {
        CoreTaskArgs task;
        task.add_inout(args.tensor(0).ref());
        task.add_scalar(1);
        WseLaunchSpec spec{.placement = {{2}}, .mode = WseKernelMode::SINGLE_THREAD};
        if (variant == 3) spec.mode = WseKernelMode::MULTI_THREAD;
        if (variant == 4) spec.thread_num = 2;
        if (variant == 5) spec.placement[0].thread_pes = {0};
        if (variant == 6) spec.mode = static_cast<WseKernelMode>(99);
        rt_submit_wse_task(variant == 2 ? 0 : 1, task, spec);
        return;
    }
    for (unsigned i = 0; i < 2; ++i) {
        GraphTaskArgs graph;
        graph.add_inout(args.tensor(i).ref());
        // The two instances exchange the PE scale and executor bias.
        graph.add_scalar(args.scalar(i), args.scalar(1 - i));
        if (variant == 0) {
            mixed(graph);
            continue;
        }
        const auto result = rt_submit_graph(mixed, graph, simpler::hbg::GraphSubmitOptions{0});
        if (result.has_error || result.recording != (i == 0)) {
            rt_report_fatal(SIMPLER_ERROR_INVALID_ARGS, "%s", "expected one mixed Graph recording per bind");
            return;
        }
    }
}
