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
namespace dsv41::gate {

inline void deploy(const ChipTaskArgs &root) {
    constexpr unsigned Blocks = 120, Header = 3;
    if (unsigned(root.tensor_count()) < Blocks || unsigned(root.scalar_count()) != Header + Blocks)
        throw std::invalid_argument("invalid gate root arguments");
    const auto device = rt_wse_device_id(), groups = root.scalar<unsigned>(0);
    const unsigned capacity = root.scalar<unsigned>(1);
    const auto control = root.scalar<uint64_t>(2);
    const unsigned peer = control >> 32;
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
        if (layer_tag) {
            if (layer_tag > 40 || !slot || slot > 3 || ((word >> 19) & 0x7fffff) || peer == device || capacity != 24 ||
                v.nbytes() < sizeof(Layout) + ExchangeBytes)
                throw std::invalid_argument("invalid gate EP2 root");
            const unsigned id = window_base(layer_tag - 1, slot - 1);
            const auto tx = v.buffer.addr + v.start_offset + v.nbytes() - ExchangeBytes;
            const auto rx = tx + PacketBytes;
            rt_wse_register_urma_window({core, id, 1, wse::UrmaAccess::Read, tx, PacketBytes});
            rt_wse_register_urma_window({core, id + 1, 1, wse::UrmaAccess::Write, rx, PacketBytes});
            rt_wse_register_urma_window({core, id + 2, 1, wse::UrmaAccess::Notify, rx + PacketBytes, 4});
        }
        auto &block = blocks[rank];
        block.add_inout(v);
        block.add_scalar(capacity, control, device, word, groups);
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&block);
    }
    orchestration::define_group(score_group, scoring, true);
    orchestration::define_group(dispatch_group, members, true);
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(blocks.size());
    invocation.launch_spec.set_require_sync_start(true);
    orchestration::submit(238, invocation, launch);
}
}  // namespace dsv41::gate
