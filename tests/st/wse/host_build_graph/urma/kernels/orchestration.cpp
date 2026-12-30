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
void forward_scalars(CoreTaskArgs &task, const ChipTaskArgs &args, uint32_t count) {
    for (uint32_t i = 0; i < count; ++i)
        task.add_scalar(args.scalar(i));
}

void submit_single(CoreTaskArgs &task) {
    task.launch_spec.set_block_num(1);
    rt_submit_wse_task(0, task, {.thread_num = 1, .placement = {{2, {0}}}});
}
}  // namespace

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 7}; }

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    CoreTaskArgs task;
    task.add_inout(args.tensor(0).ref(), args.tensor(1).ref(), args.tensor(2).ref());
    task.add_scalar(rt_wse_device_id());
    forward_scalars(task, args, 4);
    task.launch_spec.set_block_num(2);
    rt_submit_wse_task(0, task, {.thread_num = 2, .placement = {{2, {0, 1}}, {8, {0, 1}}}});
}

extern "C" OrchestrationConfig gm_config(const ChipTaskArgs &) { return {.expected_arg_count = 18}; }

extern "C" void gm_entry(const ChipTaskArgs &args) {
    CoreTaskArgs task;
    task.add_inout(
        args.tensor(0).ref(), args.tensor(1).ref(), args.tensor(2).ref(), args.tensor(3).ref(), args.tensor(4).ref()
    );
    task.add_scalar(rt_wse_device_id());
    forward_scalars(task, args, 13);
    submit_single(task);
}

namespace {
constexpr uint32_t TensorScalars = 3 + 4 + 3;

template <class Target>
void bind_tensors(Target &target, const ChipTaskArgs &args, uint32_t index) {
    target.add_inout(args.tensor(2 * index).ref(), args.tensor(2 * index + 1).ref());
    const uint32_t first = index * TensorScalars;
    for (uint32_t i = 0; i < 3; ++i)
        target.add_scalar(args.scalar(first + i));
    rt_wse_add_peer_tensor(target, args, first + 3);
    rt_wse_add_peer_tensor(target, args, first + 7);
}

void tensor_graph_body(const GraphTaskArgs &args) {
    CoreTaskArgs task;
    task.add_inout(args.tensor(0).ref(), args.tensor(1).ref());
    for (uint32_t i = 0; i < 3; ++i)
        task.add_scalar(args.scalar(i));
    rt_wse_forward_peer_args(task, args, 3);
    submit_single(task);
}
}  // namespace

extern "C" OrchestrationConfig tensor_binding_config(const ChipTaskArgs &) {
    return {.expected_arg_count = 2 + TensorScalars};
}

extern "C" void tensor_binding_entry(const ChipTaskArgs &args) {
    CoreTaskArgs task;
    bind_tensors(task, args, 0);
    submit_single(task);
}

extern "C" OrchestrationConfig tensor_graph_config(const ChipTaskArgs &) {
    return {.expected_arg_count = 3 * (2 + TensorScalars)};
}

extern "C" void tensor_graph_entry(const ChipTaskArgs &args) {
    for (uint32_t i = 0; i < 2; ++i) {
        GraphTaskArgs graph;
        bind_tensors(graph, args, i);
        const auto result = rt_submit_graph(tensor_graph_body, graph, simpler::hbg::GraphSubmitOptions{0});
        if (result.has_error || result.recording != (i == 0)) {
            rt_report_fatal(SIMPLER_ERROR_INVALID_ARGS, "%s", "expected one URMA Graph recording per bind");
            return;
        }
    }
    // The ordinary task has its own operands outside both Graph instances.
    CoreTaskArgs task;
    bind_tensors(task, args, 2);
    submit_single(task);
}
