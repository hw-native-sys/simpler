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
#include "../../../../common/orchestration/role_arguments.h"
#include "../../../../common/orchestration/composition.h"
#include <algorithm>
#include <array>
#include <initializer_list>
#include <stdexcept>
#include "../../../../common/core_map.h"

namespace dsv41::ffn {
template <class Args>
inline void bind_combine_block(
    const Args &args, unsigned index, unsigned rank, unsigned device, unsigned group, CoreTaskArgs &block,
    Tensor &frame, Tensor &table
) {
    frame = args.tensor(index).ref();
    table = args.tensor(index + 1).ref();
    if (args.tag(index) != TensorArgType::INOUT || args.tag(index + 1) != TensorArgType::INPUT || frame.ndims != 1 ||
        table.ndims != 1 || !frame.is_contiguous || !table.is_contiguous || frame.dtype != DataType::UINT8 ||
        table.dtype != DataType::UINT8 || table.nbytes() != sizeof(CombineSources) ||
        (frame.nbytes() != CombineFrameBytes && frame.nbytes() != CombineFrameBytes + CoefficientScratch))
        throw std::invalid_argument("Combine frame or source table");
    frame.manual_dep = table.manual_dep = true;
    block.add_inout(frame);
    block.add_input(table);
    block.add_scalar(rank, device, group);
}

template <class Args>
inline orchestration::Tasks
deploy(orchestration::Composition &graph, const Args &root, const orchestration::Tasks &incoming = {}) {
    constexpr unsigned Blocks = 120, Header = 3;
    if (unsigned(root.tensor_count()) < Blocks || unsigned(root.scalar_count()) < Header + Blocks / 2)
        throw std::invalid_argument("invalid ffn root arguments");
    const auto device = rt_wse_device_id(), groups = root.template scalar<unsigned>(0);
    const unsigned capacity = root.template scalar<unsigned>(1), extra = root.template scalar<unsigned>(2);
    if (!capacity || capacity % 8 || groups >= WSE_GROUP_COUNT)
        throw std::invalid_argument("invalid ffn Group or capacity");

    std::vector<CoreTaskArgs> blocks(Blocks);
    std::vector<std::array<Tensor, 1>> views(Blocks);
    std::vector<wse::GroupEndpoint> members;
    std::array<bool, 144> seen{};
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {groups};
    for (unsigned rank = 0; rank < Blocks; ++rank) {
        const auto word = orchestration::role_word(root, rank, Header);
        const unsigned core = static_cast<unsigned>(word & 255u);
        if (core >= seen.size() || seen[core]) throw std::invalid_argument("invalid ffn owner");
        seen[core] = true;
        for (unsigned pe = 0; pe < 4; ++pe)
            members.push_back({device, core, pe});
        auto &v = views[rank];
        v[0] = root.tensor(rank).ref();
        v[0].manual_dep = true;
        if (!v[0].is_contiguous || v[0].dtype != DataType::UINT8 || v[0].nbytes() < sizeof(Layout))
            throw std::invalid_argument("invalid ffn frame");
        auto &block = blocks[rank];
        block.add_inout(v[0]);
        block.add_scalar(capacity, extra, word, groups);
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&block);
    }
    return graph.call(
        root,
        [&](const ChipTaskArgs &) {
            orchestration::define_group(groups, members, true);
            CoreTaskArgs invocation;
            invocation.launch_spec.set_block_num(blocks.size());
            invocation.launch_spec.set_require_sync_start(true);
            orchestration::submit(244, invocation, launch);
        },
        incoming
    );
}

template <class Args>
inline orchestration::Tasks
deploy_combine(orchestration::Composition &graph, const Args &args, const orchestration::Tasks &incoming) {
    constexpr unsigned Blocks = 80;
    if (unsigned(args.tensor_count()) != 2 * Blocks || unsigned(args.scalar_count()) != 1)
        throw std::invalid_argument("invalid Combine arguments");
    const auto device = rt_wse_device_id(), group = args.template scalar<unsigned>(0);
    if (group >= WSE_GROUP_COUNT) throw std::invalid_argument("invalid Combine Group");
    std::vector<CoreTaskArgs> tasks(Blocks);
    std::vector<std::array<Tensor, 2>> views(Blocks);
    std::vector<wse::GroupEndpoint> members;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {group};
    for (unsigned rank = 0; rank < Blocks; ++rank) {
        const auto core = physical_core_id(interleaved_owner(rank));
        for (unsigned pe = 0; pe < 4; ++pe)
            members.push_back({device, core, pe});
        bind_combine_block(args, 2 * rank, rank, device, group, tasks[rank], views[rank][0], views[rank][1]);
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&tasks[rank]);
    }
    return graph.call(
        args,
        [&](const ChipTaskArgs &) {
            orchestration::define_group(group, members, true);
            CoreTaskArgs invocation;
            invocation.launch_spec.set_block_num(Blocks);
            invocation.launch_spec.set_require_sync_start(true);
            orchestration::submit(136, invocation, launch);
        },
        incoming
    );
}

}  // namespace dsv41::ffn
