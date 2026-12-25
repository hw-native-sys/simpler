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
namespace dsv41::gate {

template <class Args>
inline orchestration::Tasks
deploy(orchestration::Composition &graph, const Args &root, const orchestration::Tasks &incoming = {}) {
    constexpr unsigned Blocks = 120, Header = 4;
    if (unsigned(root.tensor_count()) < Blocks || unsigned(root.scalar_count()) < Header + Blocks / 2)
        throw std::invalid_argument("invalid gate root arguments");
    const auto device = rt_wse_device_id(), groups = root.template scalar<unsigned>(0);
    const unsigned capacity = root.template scalar<unsigned>(1), extra = root.template scalar<unsigned>(2);
    const auto rows = root.template scalar<uint64_t>(3);
    const unsigned score_group = groups & 255, dispatch_group = groups >> 8;
    if (!capacity || capacity % 8 || score_group >= WSE_GROUP_COUNT || dispatch_group >= WSE_GROUP_COUNT ||
        score_group == dispatch_group || (rows >> 48))
        throw std::invalid_argument("invalid gate Group or capacity");

    std::vector<CoreTaskArgs> blocks(Blocks);
    std::vector<Tensor> views(Blocks);
    std::vector<wse::GroupEndpoint> members, scoring;
    std::array<bool, 144> seen{};
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {score_group, dispatch_group};
    for (unsigned rank = 0; rank < Blocks; ++rank) {
        uint64_t word = orchestration::role_word(root, rank, Header);
        const unsigned slot = static_cast<unsigned>((word >> 16) & 7u);
        const unsigned lane = static_cast<unsigned>((word >> 19) & 127u);
        if (slot > 4) throw std::invalid_argument("invalid gate role slot");
        if (slot >= 1 && slot <= 3 && lane == 0) word |= ((rows >> (16 * (slot - 1))) & 0xffffull) << 26;
        const unsigned core = static_cast<unsigned>(word & 255u);
        if (core >= seen.size() || seen[core]) throw std::invalid_argument("invalid gate owner");
        seen[core] = true;
        for (unsigned pe = 0; pe < 4; ++pe) {
            members.push_back({device, core, pe});
            if (((word >> 8) & 127) < 80) scoring.push_back(members.back());
        }
        auto &v = views[rank];
        v = root.tensor(rank).ref();
        v.manual_dep = true;
        if (!v.is_contiguous || v.dtype != DataType::UINT8 || v.nbytes() < sizeof(Layout))
            throw std::invalid_argument("invalid gate frame");
        auto &block = blocks[rank];
        block.add_inout(v);
        block.add_scalar(capacity, extra, device, word, groups);
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&block);
    }
    return graph.call(
        root,
        [&](const ChipTaskArgs &) {
            orchestration::define_group(score_group, scoring, true);
            orchestration::define_group(dispatch_group, members, true);
            CoreTaskArgs invocation;
            invocation.launch_spec.set_block_num(blocks.size());
            invocation.launch_spec.set_require_sync_start(true);
            orchestration::submit(238, invocation, launch);
        },
        incoming
    );
}
}  // namespace dsv41::gate
