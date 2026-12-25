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
#include "../core_map.h"
#include <array>
#include <vector>

constexpr unsigned KernelIdIndex = 4 + dsv41::core_words(dsv41::PhysicalCoreCount);

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &args) {
    return {.expected_arg_count = 4 * args.scalar<unsigned>(0) + KernelIdIndex + 1};
}
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    const unsigned count = args.scalar<unsigned>(0), phase = args.scalar<unsigned>(1),
                   barriers = args.scalar<unsigned>(2), base = args.scalar<unsigned>(3);
    const auto available = rt_available_core_count();
    if (available <= 0 || !count || count > dsv41::PhysicalCoreCount || count > unsigned(available) || base > 4)
        __builtin_trap();
    const auto device = rt_wse_device_id();
    unsigned resident[dsv41::PhysicalCoreCount];
    std::array<bool, dsv41::PhysicalCoreCount> seen{};
    for (unsigned i = 0; i < count; ++i) {
        const unsigned core = dsv41::physical_core_id(args, 4, i, i);
        if (core >= dsv41::PhysicalCoreCount || core >= unsigned(available) || seen[core]) __builtin_trap();
        seen[core] = true;
        resident[i] = core;
    }
    if (barriers)
        for (unsigned pe = 0; pe < 4; ++pe) {
            std::vector<wse::GroupMember> members;
            for (unsigned i = 0; i < count; ++i)
                members.push_back({resident[i], pe});
            rt_define_wse_group(base + pe, members);
        }
    std::vector<CoreTaskArgs> blocks(count);
    WseLaunchSpec launch;
    launch.thread_num = 4;
    if (barriers) launch.group_ids = {base, base + 1, base + 2, base + 3};
    for (unsigned i = 0; i < count; ++i) {
        blocks[i].add_input(args.tensor(4 * i).ref());
        blocks[i].add_inout(args.tensor(4 * i + 1).ref());
        blocks[i].add_input(args.tensor(4 * i + 2).ref());
        blocks[i].add_input(args.tensor(4 * i + 3).ref());
        blocks[i].add_scalar(phase, device, barriers, base);
        launch.placement.emplace_back(resident[i]);
        launch.block_args.push_back(&blocks[i]);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(count);
    if (barriers) invocation.launch_spec.set_require_sync_start(true);
    rt_submit_wse_task(args.scalar<unsigned>(KernelIdIndex), invocation, launch);
}
