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
TaskId fence(const Tensor &counters, uint64_t word, uint64_t target, const TaskId *deps, uint32_t count) {
    CoreTaskArgs task;
    task.add_inout(counters);
    task.add_scalar(word, target);
    task.set_dependencies(deps, count);
    return rt_submit_wse_task(2, task, {.placement = {{0, {0}}}}).task_id();
}
}  // namespace
extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 16}; }
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    const auto run = args.scalar(0), rank = args.scalar(1);
    auto counters = args.tensor(13).ref();
    counters.manual_dep = true;
    TaskId consumed;
    for (uint32_t round = 0; round < 2; ++round) {
        TaskId produced[2], pulled[2];
        for (uint32_t half = 0; half < 2; ++half) {
            const uint32_t core = half ? 29 : 0;
            const uint32_t shape[] = {4, 128}, offset[] = {half * 4, 0};
            auto input = args.tensor(0).ref().view(shape, offset, true);
            auto output = args.tensor(1 + half * 4 + rank).ref();
            output.manual_dep = true;
            CoreTaskArgs task;
            task.add_input(input);
            task.add_output(output);
            task.add_scalar(run * 2000000 + round * 1000000 + rt_wse_device_id() * 10000 + core * 1000);
            task.set_dependencies(&consumed, round ? 1 : 0);
            produced[half] = rt_submit_wse_task(0, task, {.placement = {{core, {0, 1, 2, 3}}}}).task_id();
        }
        const uint64_t target = 4 * (2 * run + round + 1);
        const auto ready = fence(counters, 0, target, produced, 2);
        for (uint32_t half = 0; half < 2; ++half) {
            const uint32_t core = half ? 0 : 29, output_index = half ? 0 : 1;
            CoreTaskArgs task;
            Tensor sources[4];
            for (uint32_t source = 0; source < 4; ++source) {
                sources[source] = args.tensor(1 + half * 4 + source).ref();
                sources[source].manual_dep = true;
                task.add_input(sources[source]);
            }
            const uint32_t shape[] = {1, 4, 4, 160}, offset[] = {round, 0, 0, 0};
            const uint32_t record_shape[] = {1, 4, 8}, record_offset[] = {round, 0, 0};
            auto output = args.tensor(9 + output_index).ref().view(shape, offset, true);
            auto record = args.tensor(11 + output_index).ref().view(record_shape, record_offset, true);
            task.add_inout(output);
            task.add_output(record);
            task.add_scalar(2 * run + round);
            task.set_dependencies(&ready, 1);
            pulled[half] = rt_submit_wse_task(1, task, {.placement = {{core, {0, 1, 2, 3}}}}).task_id();
        }
        consumed = fence(counters, 1, target, pulled, 2);
    }
}
