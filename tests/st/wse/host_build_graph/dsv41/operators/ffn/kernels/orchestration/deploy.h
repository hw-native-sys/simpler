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
#include "wse/urma_types.h"
#include "../../../../common/orchestration/composition.h"
#include <algorithm>
#include <array>
#include <initializer_list>
#include <stdexcept>
#include "../../../../common/core_map.h"

namespace dsv41::ffn {
inline void bind_combine_block(
    const ChipTaskArgs &args, unsigned index, unsigned rank, unsigned device, uint64_t control, CoreTaskArgs &block,
    Tensor &frame, Tensor &table, unsigned core, Tensor &workspace
) {
    frame = args.tensor(index).ref();
    table = args.tensor(index + 1).ref();
    const unsigned round = epoch(control);
    const auto bytes = round ? OutputBytes : CombineFrameBytes;
    if (args.tag(index) != TensorArgType::INOUT || args.tag(index + 1) != TensorArgType::INPUT || frame.ndims != 1 ||
        table.ndims != 1 || !frame.is_contiguous || !table.is_contiguous || frame.dtype != DataType::UINT8 ||
        table.dtype != DataType::UINT8 || table.nbytes() != table_bytes(round != 0) ||
        (frame.nbytes() != bytes && frame.nbytes() != bytes + CoefficientScratch))
        throw std::invalid_argument("Combine frame or source table");
    if (round) {
        workspace = args.tensor(index + 2).ref();
        if (args.tag(index + 2) != TensorArgType::INOUT || workspace.ndims != 1 || !workspace.is_contiguous ||
            workspace.dtype != DataType::UINT8 || workspace.nbytes() != SharedScratch + ExchangeBytes)
            throw std::invalid_argument("invalid EP2 Combine workspace");
    } else {
        // Preserve the single-rank stage ABI; its shared scratch is the frame's suffix.
        const unsigned split = frame.nbytes() - SharedScratch;
        workspace = frame.slice(0, split, frame.nbytes());
        frame = frame.slice(0, 0, split);
    }
    frame.manual_dep = table.manual_dep = workspace.manual_dep = true;
    block.add_inout(frame);
    block.add_inout(workspace);
    block.add_input(table);
    if (round == 1) {
        using wse::UrmaAccess;
        const auto exchange = workspace.buffer.addr + workspace.start_offset + SharedScratch;
        const unsigned id = window_id(rank);
        rt_wse_register_urma_window({core, id, 1, UrmaAccess::Read, exchange, ReturnBytes});
        rt_wse_register_urma_window({core, id + 1, 1, UrmaAccess::Write, exchange + ReturnBytes, ReturnBytes});
        rt_wse_register_urma_window({core, id + 2, 1, UrmaAccess::Notify, exchange + 2 * ReturnBytes, 8});
    }
    block.add_scalar((uint64_t(device) << 32) | rank, control);
}

inline void deploy(const ChipTaskArgs &root) {
    constexpr unsigned Blocks = 120, Header = 3;
    if (unsigned(root.tensor_count()) < Blocks || unsigned(root.scalar_count()) != Header + Blocks)
        throw std::invalid_argument("invalid ffn root arguments");
    const auto device = rt_wse_device_id(), groups = root.scalar<unsigned>(0);
    const unsigned capacity = root.scalar<unsigned>(1), extra = root.scalar<unsigned>(2);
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
        const uint64_t word = root.scalar<uint64_t>(Header + rank);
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
    orchestration::define_group(groups, members, true);
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(blocks.size());
    invocation.launch_spec.set_require_sync_start(true);
    orchestration::submit(244, invocation, launch);
}

inline void deploy_combine(const ChipTaskArgs &args) {
    constexpr unsigned Blocks = 80;
    if (unsigned(args.scalar_count()) != 1) throw std::invalid_argument("invalid Combine arguments");
    const auto device = rt_wse_device_id();
    const auto control = args.scalar<uint64_t>(0);
    const unsigned group = control & 7, round = epoch(control);
    if (group >= WSE_GROUP_COUNT || control >> 41 || round > 40 || (!round && peer_device(control)) ||
        (round && peer_device(control) == device))
        throw std::invalid_argument("invalid Combine Group or EP2 configuration");
    const unsigned stride = round ? 3 : 2;
    if (unsigned(args.tensor_count()) != stride * Blocks) throw std::invalid_argument("invalid Combine tensors");
    std::vector<CoreTaskArgs> tasks(Blocks);
    std::vector<std::array<Tensor, 3>> views(Blocks);
    std::vector<wse::GroupEndpoint> members;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {group};
    for (unsigned rank = 0; rank < Blocks; ++rank) {
        const auto core = physical_core_id(interleaved_owner(rank));
        for (unsigned pe = 0; pe < 4; ++pe)
            members.push_back({device, core, pe});
        bind_combine_block(
            args, stride * rank, rank, device, control, tasks[rank], views[rank][0], views[rank][1], core,
            views[rank][2]
        );
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&tasks[rank]);
    }
    orchestration::define_group(group, members, true);
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(Blocks);
    invocation.launch_spec.set_require_sync_start(true);
    orchestration::submit(136, invocation, launch);
}

}  // namespace dsv41::ffn
