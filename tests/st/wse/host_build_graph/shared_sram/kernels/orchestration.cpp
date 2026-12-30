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
    task.add_scalar(word);
    task.add_scalar(target);
    task.set_dependencies(deps, count);
    return rt_submit_wse_task(2, task, {.placement = {{0, {0}}}}).task_id();
}
}  // namespace

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 12}; }

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    const auto run = args.scalar(0);
    const auto rank = args.scalar(1);
    auto counters = args.tensor(9).ref();
    // The two explicit fences, not overlap inference, own cross-Device ordering.
    counters.manual_dep = true;
    TaskId consumed;
    for (uint32_t round = 0; round < 2; ++round) {
        TaskId produced[2];
        for (uint32_t half = 0; half < 2; ++half) {
            const uint32_t core = half == 0 ? 0 : 29;
            const uint32_t gm_shape[] = {1, 1, 4, 128};
            const uint32_t gm_offset[] = {half, static_cast<uint32_t>(rank), 0, 0};
            Tensor outputs[4];
            auto gm = args.tensor(6).ref().view(gm_shape, gm_offset, true);
            CoreTaskArgs task;
            task.add_input(args.tensor(half).ref());
            for (uint32_t dest = 0; dest < 4; ++dest) {
                outputs[dest] = args.tensor(2 + dest).ref().view(gm_shape, gm_offset, true);
                outputs[dest].manual_dep = true;
                task.add_output(outputs[dest]);
            }
            task.add_output(gm);
            task.add_scalar(run * 2000000 + round * 1000000 + rt_wse_device_id() * 10000 + core * 1000);
            task.set_dependencies(&consumed, round == 0 ? 0 : 1);
            produced[half] = rt_submit_wse_task(0, task, {.placement = {{core, {0, 1, 2, 3}}}}).task_id();
        }
        const uint64_t target = 4 * (2 * run + round + 1);
        const auto ready = fence(counters, 0, target, produced, 2);
        CoreTaskArgs exchange;
        Tensor inputs[8];
        for (uint32_t source = 0; source < 8; ++source) {
            const uint32_t shape[] = {1, 1, 4, 128}, offset[] = {source / 4, source % 4, 0, 0};
            inputs[source] = args.tensor(2 + rank).ref().view(shape, offset, true);
            inputs[source].manual_dep = true;
            exchange.add_input(inputs[source]);
        }
        const uint32_t gm_shape[] = {1, 4, 4, 128}, gm_offset[] = {1, 0, 0, 0};
        const uint32_t result_shape[] = {1, 12, 4, 128}, result_offset[] = {round, 0, 0, 0};
        const uint32_t record_shape[] = {1, 4, 10}, record_offset[] = {round, 0, 0};
        auto gm = args.tensor(6).ref().view(gm_shape, gm_offset, true);
        auto result = args.tensor(7).ref().view(result_shape, result_offset, true);
        auto record = args.tensor(8).ref().view(record_shape, record_offset, true);
        exchange.add_input(gm);
        exchange.add_output(result);
        exchange.add_output(record);
        exchange.set_dependencies(&ready, 1);
        const auto done = rt_submit_wse_task(1, exchange, {.placement = {{29, {0, 1, 2, 3}}}}).task_id();
        consumed = fence(counters, 1, target, &done, 1);
    }
}
