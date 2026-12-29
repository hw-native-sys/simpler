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
namespace dsv41::gate {

inline void deploy(const ChipTaskArgs &root) {
    constexpr unsigned Blocks = 120, Header = 3, TxBase = Header + Blocks;
    const bool ep2 = root.scalar_count() == TxBase + 6;
    if (unsigned(root.tensor_count()) < Blocks || (!ep2 && root.scalar_count() != TxBase))
        throw std::invalid_argument("invalid gate root arguments");
    const auto device = rt_wse_device_id(), groups = root.scalar<unsigned>(0);
    const unsigned capacity = root.scalar<unsigned>(1);
    const auto control = root.scalar<uint64_t>(2);
    const unsigned peer_rank = control >> 32;
    unsigned routed_slots = 0;
    const unsigned score_group = groups & 7, dispatch_group = groups >> 3;
    if (!capacity || capacity % 8 || score_group >= WSE_GROUP_COUNT || dispatch_group >= WSE_GROUP_COUNT ||
        score_group == dispatch_group)
        throw std::invalid_argument("invalid gate Group or capacity");

    std::vector<CoreTaskArgs> blocks(Blocks);
    std::vector<Tensor> views(Blocks);
    std::vector<wse::GroupEndpoint> members, scoring;
    std::array<bool, 144> seen{};
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {score_group, dispatch_group};
    for (unsigned rank = 0; rank < Blocks; ++rank) {
        const uint64_t word = root.scalar<uint64_t>(Header + rank);
        const unsigned slot = static_cast<unsigned>((word >> 16) & 7u);
        if (slot > 4) throw std::invalid_argument("invalid gate role slot");
        const auto layer_tag = word >> 42;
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
        uint64_t local_tx = 0, remote_tx = 0;
        if (layer_tag) {
            if (!ep2 || layer_tag > 40 || !slot || slot > 3 || ((word >> 19) & 0x7fffff) || peer_rank > 1 ||
                capacity != 24 || v.nbytes() < sizeof(Layout) + ExchangeBytes || (routed_slots & (1u << slot)))
                throw std::invalid_argument("invalid gate EP2 root");
            routed_slots |= 1u << slot;
            const unsigned pair = TxBase + 2 * (slot - 1);
            local_tx = root.scalar<uint64_t>(pair);
            remote_tx = root.scalar<uint64_t>(pair + 1);
        }
        auto &block = blocks[rank];
        block.add_inout(v);
        block.add_scalar(capacity, control, device, word, groups, local_tx, remote_tx);
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&block);
    }
    if (ep2 && routed_slots != 0b1110) throw std::invalid_argument("missing gate EP2 root");
    orchestration::define_group(score_group, scoring, true);
    orchestration::define_group(dispatch_group, members, true);
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(blocks.size());
    invocation.launch_spec.set_require_sync_start(true);
    orchestration::submit(238, invocation, launch);
}
}  // namespace dsv41::gate
