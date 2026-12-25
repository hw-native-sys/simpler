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

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 5}; }

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    rt_wse_bind_sram(3);
    // Each round gathers two 64-byte halves into a different 128-byte slice.
    const auto mode = args.scalar<unsigned>(0);
    const auto &output = args.tensor(2).ref();
    WseCommResult first;
    for (unsigned round = 0; round < 2; ++round) {
        WseCommTaskSpec spec;
        const auto row = output.slice(0, 32 * round, 32 * round + 32);
        const auto ready = spec.arrival(row);
        const auto left = spec.block(0);
        spec.copy(left, args.tensor(0).ref(), row.slice(0, 0, 16), ready);
        if (round) spec.blocks[left].arrivals.push_back(first.arrived(0));
        if (!round || mode != 2) {
            const auto right = spec.block(round && mode == 4 ? 0 : 36);
            const unsigned start = round && mode == 3 ? 0 : 16;
            spec.copy(right, args.tensor(1).ref(), row.slice(0, start, start + 16), ready);
            // With only one ordered sender the second round needs its own counter.
            if (round && mode != 1) spec.blocks[right].arrivals.push_back(first.arrived(0));
        }
        if (round && mode == 5) spec.arrival(row);
        if (round && mode == 6) spec.arrivals.push_back({first.task_id(), 1});
        const auto delivery = rt_submit_wse_comm_task(spec);
        if (rt_is_fatal()) return;
        if (!round) first = delivery;
    }
}
