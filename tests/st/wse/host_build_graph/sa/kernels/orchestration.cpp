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
#include "protocol.h"

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 2}; }

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    CoreTaskArgs task;
    const auto scenario = static_cast<Scenario>(args.scalar(0));
    task.add_scalar(args.scalar(0));
    task.add_scalar(args.scalar(1));
    if (scenario == Scenario::OrderedTasks) {
        CoreTaskArgs setup;
        setup.add_scalar(static_cast<int64_t>(Scenario::InitReceiver));
        setup.add_scalar(args.scalar(1));
        const auto ready = rt_submit_wse_task(0, setup, {.placement = {{6}}}).task_id();
        CoreTaskArgs writer;
        writer.add_scalar(args.scalar(0));
        writer.add_scalar(args.scalar(1));
        writer.set_dependencies(&ready, 1);
        const auto producer = rt_submit_wse_task(0, writer, {.placement = {{2}}}).task_id();
        task.set_dependencies(&producer, 1);
        rt_submit_wse_task(0, task, {.placement = {{6}}});
        return;
    }
    if (scenario == Scenario::PeerExit) {
        // The reader arms its event before the producer leaves. Only the successor can release the reader.
        rt_define_wse_group(0, {{2, 0}, {6, 0}});
        const auto producer = rt_submit_wse_task(0, task, {.placement = {{2}}, .group_ids = {0}}).task_id();
        rt_submit_wse_task(0, task, {.placement = {{6}}, .group_ids = {0}});
        task.set_dependencies(&producer, 1);
        rt_submit_wse_task(0, task, {.placement = {{10}}});
        return;
    }
    if (scenario == Scenario::SingleBlockLeak || scenario == Scenario::StoreBytes) {
        rt_submit_wse_task(0, task, {.placement = {{2}}});
        return;
    }
    task.launch_spec.set_block_num(2);
    if (scenario == Scenario::SameCoreBlocks) {
        rt_submit_wse_task(0, task, {.placement = {{2}, {2}}});
        return;
    }
    if (scenario == Scenario::DistributedLeafLeak) {
        rt_submit_wse_task(0, task, {.placement = {{2}, {6}}});
        return;
    }
    task.launch_spec.set_require_sync_start(true);
    rt_define_wse_group(0, {{2, 1}, {2, 3}, {6, 1}, {6, 3}});
    rt_submit_wse_task(0, task, {.placement = {{2, {1, 3}}, {6, {1, 3}}}, .group_ids = {0}});
}
