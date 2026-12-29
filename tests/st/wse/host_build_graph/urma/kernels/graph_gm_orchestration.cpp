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
constexpr uint64_t OFFSET = 65536;

// Each Graph invocation has its own actual GM boundary, including replays.
template <uint32_t Role>
void graph_body(const GraphTaskArgs &args) {
    CoreTaskArgs task;
    if constexpr (Role == 0) task.add_output(args.tensor(0).ref());
    if constexpr (Role == 1) task.add_input(args.tensor(0).ref());
    if constexpr (Role == 2) task.add_inout(args.tensor(0).ref());
    task.add_scalar(Role == 0);
    task.launch_spec.set_block_num(1);
    rt_submit_wse_task(Role, task, {.thread_num = 1, .placement = {{2, {0}}}});
}

template <uint32_t Role>
bool submit_graph(const simpler::hbg::Tensor &tensor) {
    GraphTaskArgs graph;
    if constexpr (Role == 0) graph.add_output(tensor);
    if constexpr (Role == 1) graph.add_input(tensor);
    if constexpr (Role == 2) graph.add_inout(tensor);
    return !rt_submit_graph(graph_body<Role>, graph, simpler::hbg::GraphSubmitOptions{0}).has_error;
}
}  // namespace

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 4}; }

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    const uint32_t rank = args.scalar(0), mode = args.scalar(1), shape[] = {16};
    const uint64_t peer = args.scalar(2), local_l2 = args.scalar(3);
    const auto local = rt_global_tensor(rt_wse_device_id(), OFFSET, shape, 1, DataType::UINT32);
    if (rt_is_fatal()) return;
    if (rank == 0) {
        const auto first = rt_global_tensor(rt_wse_device_id(), 2 * OFFSET, shape, 1, DataType::UINT32);
        // Same template is first recorded on a different GM address.
        if (mode == 0) {
            if (!submit_graph<0>(first) || !submit_graph<0>(local)) return;
        } else if (mode == 1) {
            if (!submit_graph<1>(first) || !submit_graph<1>(local)) return;
        } else {
            if (!submit_graph<2>(first) || !submit_graph<2>(local)) return;
        }
        // A local consumer of output-only data does not make it an entry input.
        if (mode == 0) {
            CoreTaskArgs consumer;
            consumer.add_input(local);
            consumer.add_scalar(0);
            consumer.launch_spec.set_block_num(1);
            rt_submit_wse_task(1, consumer, {.thread_num = 1, .placement = {{2, {0}}}});
        }
    } else {
        CoreTaskArgs request;
        request.add_output(local);
        request.add_scalar(peer);
        request.add_scalar(0);
        request.add_scalar(2);
        request.add_scalar(local_l2);
        request.launch_spec.set_block_num(1);
        rt_submit_wse_task(3, request, {.thread_num = 1, .placement = {{2, {0}}}});
    }
}
