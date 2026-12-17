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
#include "../../../../common/core_placement.h"
#include <vector>
extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &a) {
    return {.expected_arg_count = 11 * a.scalar<unsigned>(0) + 8 + dsv41::CoreListWords};
}
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &a) {
    const dsv41::CoreList cores(a, 8);
    const unsigned count = a.scalar<unsigned>(0), pipeline = a.scalar<unsigned>(1), rows = a.scalar<unsigned>(2),
                   mode = a.scalar<unsigned>(3), owner = a.scalar<unsigned>(4);
    if (!count || count > 8) __builtin_trap();
    if (pipeline)
        for (unsigned pe = 0; pe < 4; ++pe) {
            std::vector<wse::GroupMember> members;
            for (unsigned rank = 0; rank < count; ++rank)
                members.push_back({rt_wse_device_id(), cores.core_at(rank), pe});
            rt_define_wse_group(pe, members);
        }
    std::vector<CoreTaskArgs> blocks(count);
    WseLaunchSpec launch;
    launch.thread_num = 4;
    if (pipeline) launch.group_ids = {0, 1, 2, 3};
    for (unsigned rank = 0; rank < count; ++rank) {
        for (unsigned field = 0; field < (pipeline ? 11 : 10); ++field) {
            if ((pipeline ?
                     (field == 0 || field == 1 || field == 3 || field == 4 || field == 5 || field == 6 || field == 10) :
                     field < 5))
                blocks[rank].add_input(a.tensor(rank * 11 + field).ref());
            else blocks[rank].add_inout(a.tensor(rank * 11 + field).ref());
        }
        if (pipeline)
            blocks[rank].add_scalar(
                rows, owner, rank, rt_wse_device_id(), mode, a.scalar<unsigned>(6), a.scalar<uint64_t>(7)
            );
        else blocks[rank].add_scalar(mode);
        launch.placement.emplace_back(cores.core_at(rank));
        launch.block_args.push_back(&blocks[rank]);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(count);
    if (pipeline) invocation.launch_spec.set_require_sync_start(true);
    rt_submit_wse_task(pipeline ? a.scalar<unsigned>(5) : 0, invocation, launch);
}
