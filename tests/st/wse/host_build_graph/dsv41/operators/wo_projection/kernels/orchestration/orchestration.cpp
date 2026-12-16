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
#include <array>
#include <vector>
#include "orchestration_api.h"
#include "../../../../common/domain_fence.h"

namespace {
constexpr unsigned Windows = 30, Owners = 20, Inputs = 6;
constexpr unsigned PartialBytes = 8 * 5120 * 4, OutputBytes = 8 * 64 * 2;
constexpr unsigned ObserveOffset = PartialBytes + OutputBytes;
constexpr unsigned ObserveBytes = 1024 + 4 * 64 * 64;

TaskId project_wo(const ChipTaskArgs &args, unsigned child, unsigned phase, const TaskId *dependency) {
    const auto device = rt_wse_device_id();
    if (!phase) {
        for (unsigned pe = 0; pe < 4; ++pe) {
            std::vector<wse::GroupMember> members;
            for (unsigned core = 0; core < Owners; ++core)
                members.push_back({device, core, pe});
            rt_define_wse_group(pe, members);
        }
    }
    std::array<CoreTaskArgs, Owners> blocks;
    std::array<std::array<Tensor, 10>, Owners> views;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    if (!phase) launch.group_ids = {0, 1, 2, 3};
    // Source deploy partitions group, then out_tile / n / k / kg, in that order.
    for (unsigned group = 0; group < 8; ++group) {
        for (unsigned part = 0; part < 8; ++part) {
            const auto rank = 8 * group + part;
            if (rank % 4 != child) continue;
            const auto core = rank / 4;
            auto &v = views[core];
            v[0] = args.tensor(Windows).ref().slice(1, group, group + 1, 1, true);
            v[1] = args.tensor(Windows + 1).ref().slice(1, group, group + 1, 1, true);
            v[2] = args.tensor(Windows + 2)
                       .ref()
                       .slice(0, group, group + 1)
                       .slice(2, part * 128, (part + 1) * 128, 1, true);
            v[3] = args.tensor(Windows + 3)
                       .ref()
                       .slice(0, group, group + 1)
                       .slice(1, part * 128, (part + 1) * 128, 1, true);
            v[4] = args.tensor(Windows + 4)
                       .ref()
                       .slice(0, 1024 * group + 128 * part, 1024 * group + 128 * (part + 1), 1, true);
            v[5] = args.tensor(Windows + 5).ref().slice(1, 32 * group + 4 * part, 32 * group + 4 * (part + 1), 1, true);
        }
    }
    for (unsigned core = 0; core < Owners; ++core) {
        auto &v = views[core];
        if (core >= 16) {
            for (unsigned field = 0; field < Inputs; ++field) {
                v[field] = args.tensor(Windows + field).ref();
                v[field].manual_dep = true;
            }
        }
        const auto &arena = args.tensor(core).ref();
        v[6] = arena.slice(0, 0, PartialBytes, 1, true);
        v[7] = arena.slice(0, PartialBytes, PartialBytes + OutputBytes, 1, true);
        v[8] = args.tensor(Windows + Inputs).ref();
        v[8].manual_dep = true;
        v[9] = arena.slice(0, ObserveOffset, ObserveOffset + ObserveBytes, 1, true);
        for (unsigned field = 0; field < Inputs; ++field)
            blocks[core].add_input(v[field]);
        blocks[core].add_inout(v[6], v[7]);
        blocks[core].add_input(v[8]);
        blocks[core].add_inout(v[9]);
        blocks[core].add_scalar(4 * core + child, phase, device);
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&blocks[core]);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(Owners);
    if (!phase) invocation.launch_spec.set_require_sync_start(true);
    if (dependency) invocation.set_dependencies(dependency, 1);
    return rt_submit_wse_task(101, invocation, launch).task_id();
}
}  // namespace

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) {
    return {.expected_arg_count = Windows + Inputs + 2 + 2};
}
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    const auto child = args.scalar<unsigned>(0);
    const auto generation = args.scalar<uint64_t>(1);
    const auto produced = project_wo(args, child, 0, nullptr);
    const auto ready = domain_fence::submit(102, args.tensor(Windows + Inputs + 1).ref(), 0, 4 * generation, produced);
    const auto consumed = project_wo(args, child, 1, &ready);
    domain_fence::submit(102, args.tensor(Windows + Inputs + 1).ref(), 1, 4 * generation, consumed);
}
