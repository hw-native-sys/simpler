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
#include <cstdint>
#include <vector>
#include "layout.h"
#include "../../../../common/orchestration/composition.h"
#include <algorithm>
#include <array>
#include <initializer_list>
#include <stdexcept>

namespace dsv41::ffn {
constexpr unsigned Tensors = 30, Scalars = 128;
inline void deploy(const ChipTaskArgs &args) {
    if (args.tensor_count() != Tensors || args.scalar_count() != Scalars) throw std::invalid_argument("ffn ABI");
    const unsigned child = args.scalar<unsigned>(0), groups = args.scalar<unsigned>(5),
                   capacity = args.scalar<unsigned>(6), extra = args.scalar<unsigned>(7);
    unsigned devices[4];
    for (unsigned i = 0; i < 4; ++i)
        devices[i] = args.scalar<unsigned>(i + 1);
    if (child >= 4 || devices[child] != rt_wse_device_id() || !capacity || capacity % 8)
        throw std::invalid_argument("ffn placement/capacity");
    std::array<bool, 120> seen{};
    std::array<CoreTaskArgs, 30> blocks;
    std::array<simpler::hbg::Tensor, 30> frames;
    std::vector<wse::GroupEndpoint> members;

    WseLaunchSpec launch;
    launch.thread_num = 4;
    for (unsigned rank = 0; rank < 120; ++rank) {
        const auto word = args.scalar<uint64_t>(8 + rank);
        const unsigned owner = word & 255, core = owner % 30;
        if (owner >= 120 || seen[owner]) throw std::invalid_argument("ffn duplicate owner");
        seen[owner] = true;
        for (unsigned pe = 0; pe < 4; ++pe) {
            members.push_back({devices[owner / 30], core, pe});
        }
        if (owner / 30 != child) continue;
        auto &frame = frames[core];
        frame = args.tensor(core).ref();
        if (!frame.is_contiguous || frame.dtype != DataType::UINT8 || frame.nbytes() < sizeof(Layout))
            throw std::invalid_argument("ffn frame");
        frame.manual_dep = true;
        blocks[core].add_inout(frame);
        blocks[core].add_scalar(capacity, extra, word, groups);
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&blocks[core]);
    }
    orchestration::define_group(groups, members, true);
    launch.group_ids = {groups};
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(30);
    invocation.launch_spec.set_require_sync_start(true);
    orchestration::submit(244, invocation, launch);
}

inline void deploy_combine(const ChipTaskArgs &args) {
    constexpr unsigned devices = 4, blocks = 20, total_cores = 30;
    if (args.tensor_count() != 2 * blocks + total_cores || args.scalar_count() != devices + 2)
        throw std::invalid_argument("Combine ABI");
    const auto child = args.scalar<unsigned>(0), group = args.scalar<unsigned>(1 + devices);
    if (child >= devices || args.scalar<unsigned>(1 + child) != rt_wse_device_id() || group >= 8)
        throw std::invalid_argument("Combine placement or Group");

    std::array<CoreTaskArgs, total_cores> tasks;
    std::array<simpler::hbg::Tensor, 2 * blocks + total_cores> views;
    std::vector<wse::GroupEndpoint> members;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {group};
    for (unsigned d = 0; d < devices; ++d) {
        const auto device = args.scalar<unsigned>(1 + d);
        for (unsigned core = 0; core < total_cores; ++core)
            for (unsigned pe = 0; pe < 4; ++pe)
                members.push_back({device, core, pe});
    }
    const auto local_device = args.scalar<unsigned>(1 + child);
    for (unsigned core = 0; core < total_cores; ++core) {
        auto &plan = views[2 * blocks + core];
        plan = args.tensor(2 * blocks + core).ref();
        if (args.tag(2 * blocks + core) != TensorArgType::INPUT || plan.ndims != 1 || !plan.is_contiguous ||
            plan.dtype != DataType::UINT8 || plan.nbytes() < 64)
            throw std::invalid_argument("Combine exchange plan");
        plan.manual_dep = true;
    }
    for (unsigned core = 0; core < blocks; ++core) {
        const unsigned rank = core * devices + child;
        const auto index = 2 * core;
        auto &frame = views[index];
        auto &table = views[index + 1];
        frame = args.tensor(index).ref();
        table = args.tensor(index + 1).ref();
        if (args.tag(index) != TensorArgType::INOUT || args.tag(index + 1) != TensorArgType::INPUT ||
            frame.ndims != 1 || table.ndims != 1 || !frame.is_contiguous || !table.is_contiguous ||
            frame.dtype != DataType::UINT8 || table.dtype != DataType::UINT8 ||
            table.nbytes() != sizeof(CombineSources) || frame.nbytes() < OutputBytes)
            throw std::invalid_argument("Combine frame or source table");
        frame.manual_dep = table.manual_dep = true;
        tasks[core].add_inout(frame);
        tasks[core].add_input(table);
        tasks[core].add_input(views[2 * blocks + core]);
        tasks[core].add_scalar(rank, local_device, group);
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&tasks[core]);
    }
    for (unsigned core = blocks; core < total_cores; ++core) {
        auto &plan = views[2 * blocks + core];
        // Senders return before reading the typed compute inputs. Only the local plan is live.
        tasks[core].add_inout(plan);
        tasks[core].add_input(views[1]);
        tasks[core].add_input(plan);
        tasks[core].add_scalar(blocks * devices, local_device, group);
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&tasks[core]);
    }
    orchestration::define_group(group, members, true);
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(total_cores);
    invocation.launch_spec.set_require_sync_start(true);
    orchestration::submit(136, invocation, launch);
}
}  // namespace dsv41::ffn
