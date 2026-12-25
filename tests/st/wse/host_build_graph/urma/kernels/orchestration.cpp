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
template <class Args>
void submit_single(const Args &args) {
    CoreTaskArgs task;
    for (int i = 0; i < args.tensor_count(); ++i)
        task.add_inout(args.tensor(i).ref());
    for (int i = 0; i < args.scalar_count(); ++i)
        task.add_scalar(args.scalar(i));
    task.launch_spec.set_block_num(1);
    rt_submit_wse_task(0, task, {.thread_num = 1, .placement = {{2, {0}}}});
}
}  // namespace

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 8}; }

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    CoreTaskArgs task;
    task.add_inout(args.tensor(0).ref(), args.tensor(1).ref(), args.tensor(2).ref());
    for (int i = 0; i < args.scalar_count(); ++i)
        task.add_scalar(args.scalar(i));
    task.launch_spec.set_block_num(1);
    rt_submit_wse_task(0, task, {.thread_num = 2, .placement = {{2, {0, 1}}}});
}

extern "C" OrchestrationConfig single_config(const ChipTaskArgs &args) {
    return {.expected_arg_count = args.tensor_count() + args.scalar_count()};
}

extern "C" void single_entry(const ChipTaskArgs &args) { submit_single(args); }

extern "C" OrchestrationConfig tensor_graph_config(const ChipTaskArgs &) { return {.expected_arg_count = 2 * (2 + 3)}; }

extern "C" void tensor_graph_entry(const ChipTaskArgs &args) {
    for (int i = 0; i < 2; ++i) {
        GraphTaskArgs graph;
        graph.add_inout(args.tensor(2 * i).ref(), args.tensor(2 * i + 1).ref());
        for (int j = 0; j < 3; ++j)
            graph.add_scalar(args.scalar(3 * i + j));
        const auto result = rt_submit_graph(submit_single<GraphTaskArgs>, graph, simpler::hbg::GraphSubmitOptions{0});
        if (result.has_error || result.recording != (i == 0)) {
            rt_report_fatal(SIMPLER_ERROR_INVALID_ARGS, "%s", "expected one URMA Graph recording per bind");
            return;
        }
    }
}
