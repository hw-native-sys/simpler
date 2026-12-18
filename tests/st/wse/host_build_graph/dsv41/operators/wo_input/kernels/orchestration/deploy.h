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
#include <stdexcept>
#include <vector>
#include <array>
#include "../../../../common/core_placement.h"
#include "../../../../common/orchestration/composition.h"

namespace dsv41::wo_input {
#include "layout.h"
inline constexpr unsigned Scalars = 8 + 4 * CoreListWords;
inline void deploy(const ChipTaskArgs &args) {
    const auto child = args.scalar<unsigned>(0), collect = args.scalar<unsigned>(5);
    const unsigned attention_count = args.scalar<unsigned>(6);
    const unsigned rotation_count = args.scalar<unsigned>(7);
    if (rotation_count != 1 && rotation_count != 64)
        throw std::invalid_argument("WO input rotation directory must have 1 or 64 descriptors");
    if (attention_count != 1 && attention_count != 16)
        throw std::invalid_argument("WO input attention directory must have 1 or 16 descriptors");
    if (args.scalar_count() != Scalars ||
        args.tensor_count() != static_cast<int>(64 + attention_count + rotation_count))
        throw std::invalid_argument("WO input ABI");
    const CoreList local(args, 8 + child * CoreListWords);
    std::vector<wse::GroupMember> members;
    for (unsigned device = 0; device < 4; ++device) {
        const CoreList row(args, 8 + device * CoreListWords);
        for (unsigned block = 0; block < 16; ++block)
            for (unsigned pe = 0; pe < 4; ++pe)
                members.push_back({args.scalar<unsigned>(1 + device), row.core_at(block), pe});
    }
    orchestration::define_group(collect, members, true);
    constexpr unsigned count = 16;
    std::array<CoreTaskArgs, count> blocks;
    std::array<std::array<Tensor, 18>, count> views;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {collect};
    for (unsigned block = 0; block < count; ++block) {
        const unsigned rank = (block / 8) * 32 + child * 8 + block % 8;
        auto &v = views[block];
        v[0] = args.tensor(child * 16 + block).ref();
        v[1] = args.tensor(64 + attention_count + (rotation_count == 1 ? 0 : rank)).ref();
        for (unsigned source = 0; source < 8; ++source) {
            const unsigned root = 2 * source + rank / 32;
            v[2 + source] = args.tensor(64 + (attention_count == 1 ? 0 : root)).ref();
            if (attention_count == 1) {
                const uint32_t shape[] = {32, 512};
                v[2 + source] = v[2 + source].slice(0, root, root + 1).reshape(shape, 2, true);
            }
            v[2 + source] = v[2 + source].slice(0, rank % 32, rank % 32 + 1, 1, true);
            const unsigned peer = child * 16 + (block / 8) * 8 + source;
            v[10 + source] = args.tensor(peer).ref().slice(0, layout::PACKET, layout::CODES, 1, true);
        }
        for (auto &view : v)
            view.manual_dep = true;
        blocks[block].add_inout(v[0]);
        for (unsigned field = 1; field < v.size(); ++field)
            blocks[block].add_input(v[field]);
        blocks[block].add_scalar(collect);
        launch.placement.emplace_back(local.core_at(block));
        launch.block_args.push_back(&blocks[block]);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(count);
    invocation.launch_spec.set_require_sync_start(true);
    orchestration::submit(26, invocation, launch);
}
}  // namespace dsv41::wo_input
