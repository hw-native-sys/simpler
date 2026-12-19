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
#pragma once
#include "orchestration_api.h"
#include <vector>

namespace dsv41 {
struct Operand {
    unsigned index, offset, length;
};
struct Block {
    unsigned core;
    Operand tensors[11];
    unsigned scalars[7];
};

struct Stage {
    unsigned kernel, count, tensors, scalars, writes, groups, group_width;
    unsigned first, second;  // One-based producer indices, zero for no edge.
    const Block *blocks;
};

inline void run(const ChipTaskArgs &args, const Stage *stages, unsigned size, unsigned devices) {
    const auto device = uint32_t(rt_wse_device_id());
    std::vector<TaskId> tasks(size);
    bool defined = false;
    for (unsigned index = 0; index < size; ++index) {
        const Stage &stage = stages[index];
        CoreTaskArgs invocation;
        TaskId deps[2]{};
        if (stage.first) deps[0] = tasks[stage.first - 1];
        if (stage.second) deps[1] = tasks[stage.second - 1];
        if (stage.first) invocation.set_dependencies(deps, stage.second ? 2 : 1);
        WseLaunchSpec launch;
        if (!stage.count) {
            if (!defined) {
                std::vector<wse::GroupMember> members;
                for (unsigned i = 0; i < devices; ++i)
                    members.push_back({args.scalar<unsigned>(1 + i), 0, 0});
                rt_define_wse_group(7, members);
                defined = true;
            }
            launch.placement = {{0, {0}}};
            launch.group_ids = {7};
            tasks[index] = rt_submit_wse_task(stage.kernel, invocation, launch).task_id();
            continue;
        }
        std::vector<CoreTaskArgs> blocks(stage.count);
        std::vector<simpler::hbg::Tensor> views(stage.count * stage.tensors);
        launch.thread_num = 4;
        for (unsigned id = 0; id < stage.groups; ++id) {
            std::vector<wse::GroupMember> members;
            for (unsigned i = 0; i < stage.count; ++i) {
                if (stage.group_width) {
                    if (i / stage.group_width == id)
                        for (unsigned pe = 0; pe < 4; ++pe)
                            members.push_back({device, stage.blocks[i].core, pe});
                    continue;
                }
                if (stage.groups == 8 && i / 8 != id / 4) continue;
                members.push_back({device, stage.blocks[i].core, id % 4});
            }
            rt_define_wse_group(id, members);
            launch.group_ids.push_back(id);
        }
        for (unsigned i = 0; i < stage.count; ++i) {
            const auto &block = stage.blocks[i];
            for (unsigned j = 0; j < stage.tensors; ++j) {
                const auto &operand = block.tensors[j];
                const auto &source = args.tensor(operand.index).ref();
                auto &tensor = views[i * stage.tensors + j];
                tensor = operand.length ? source.view(&operand.length, &operand.offset) : source;
                if (stage.writes & (1u << j)) blocks[i].add_inout(tensor);
                else blocks[i].add_input(tensor);
            }
            for (unsigned j = 0; j < stage.scalars; ++j)
                blocks[i].add_scalar(block.scalars[j]);
            for (unsigned lane = 0; lane < stage.group_width; ++lane) {
                const auto &workspace = stage.blocks[i - i % stage.group_width + lane].tensors[0];
                const auto &base = args.tensor(workspace.index).ref();
                blocks[i].add_scalar(base.buffer.addr + base.start_offset + workspace.offset);
            }
            launch.placement.emplace_back(block.core);
            launch.block_args.push_back(&blocks[i]);
        }
        invocation.launch_spec.set_block_num(stage.count);
        if (stage.groups) invocation.launch_spec.set_require_sync_start(true);
        tasks[index] = rt_submit_wse_task(stage.kernel, invocation, launch).task_id();
    }
}
}  // namespace dsv41
