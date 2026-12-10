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
void publish(const GraphTaskArgs &args) {
    CoreTaskArgs task;
    task.add_no_dep(args.tensor(0).ref(), args.tensor(1).ref());
    task.add_scalar(args.scalar(0), args.scalar(1), int64_t{1});
    rt_submit_aiv_task(0, task);
}
}  // namespace

extern "C" __attribute__((visibility("default"))) OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) {
    return OrchestrationConfig{.expected_arg_count = 4};
}

extern "C" __attribute__((visibility("default"))) void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    const auto &signal = args.tensor(0).ref();
    const auto &result = args.tensor(1).ref();
    const auto context = args.scalar<int64_t>(0);
    const auto rank = args.scalar<int64_t>(1);

    CoreTaskArgs pre;
    pre.add_no_dep(signal, result);
    pre.add_scalar(context, rank, int64_t{0});
    const auto preceding = rt_submit_aiv_task(0, pre).task_id();

    GraphTaskArgs graph;
    graph.add_no_dep(signal, result);
    graph.add_scalar(context, rank);
    graph.set_dependencies(&preceding, 1);
    rt_submit_graph(&publish, graph);

    CoreTaskArgs wait;
    wait.add_no_dep(signal, result);
    wait.add_scalar(context, rank, int64_t{2});
    // No local edge: only the remote Graph writes this rank's signal.
    wait.launch_spec.set_phase_anchor(true);
    rt_submit_aiv_task(0, wait);
}
