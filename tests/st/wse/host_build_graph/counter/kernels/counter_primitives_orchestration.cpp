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
#include <limits>
#include <string>
extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 7}; }
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    const auto devices = args.scalar<uint32_t>(0), physical = args.scalar<uint32_t>(1);
    const auto rank = args.scalar<uint32_t>(2), mask = args.scalar<uint32_t>(3), mode = args.scalar<uint32_t>(4);
    std::vector<uint32_t> visible;
    for (uint32_t i = 0; i < 16; ++i)
        if (mask & (1u << i)) visible.push_back(i);
    if (mode == 3) visible.push_back(15);
    const uint64_t initial = mode == 5 ? std::numeric_limits<uint64_t>::max() : (mode == 2 && rank == 1 ? 1 : 0);
    WseCounterSpec spec{.initial_value = initial, .device_ids = visible, .wait_timeout_ms = 1000};
    auto ready = mode == 7 && rank == 1 ? wse::CounterHandle{UINT32_MAX} : rt_alloc_wse_counter("ready", spec);
    auto consumed = rt_alloc_wse_counter("consumed", spec);
    WseLaunchSpec launch;
    launch.placement = {{2, {1, 3}}};
    launch.counters = mode == 7 && rank == 1 ? std::vector<wse::CounterHandle>{consumed} :
                                               std::vector<wse::CounterHandle>{ready, consumed};
    if (mode == 1) {
        for (uint32_t i = 0; i < 12; ++i)
            launch.counters.push_back(
                rt_alloc_wse_counter("extra-" + std::to_string(i), {.initial_value = 5, .device_ids = visible})
            );
        for (uint32_t i = 0; i < 8; ++i) {
            rt_define_wse_group(i, {{physical, 2, 1}, {physical, 2, 3}});
            launch.group_ids.push_back(i);
        }
    }
    if (mode == 10) {
        for (uint32_t role = 0; role < 2; ++role) {
            CoreTaskArgs work;
            // The counters explicitly order this live, repeatedly reused buffer.
            work.add_no_dep(args.tensor(0).ref(), args.tensor(1).ref());
            work.add_scalar(rank, devices * 2, mode, role);
            launch.placement =
                role == 0 ? std::vector<WseBlockPlacement>{{2, {1}}} : std::vector<WseBlockPlacement>{{6, {3}}};
            rt_submit_wse_task(0, work, launch);
        }
        return;
    }
    CoreTaskArgs task;
    task.add_inout(args.tensor(0).ref(), args.tensor(1).ref());
    task.add_scalar(rank, devices * 2, mode, 0);
    rt_submit_wse_task(0, task, launch);
    if (mode == 9) {
        CoreTaskArgs next;
        next.add_inout(args.tensor(0).ref(), args.tensor(1).ref());
        next.add_scalar(rank, devices * 2, mode, 3);
        rt_submit_wse_task(0, next, launch);
    }
}
