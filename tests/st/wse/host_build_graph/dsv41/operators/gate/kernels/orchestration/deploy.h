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
constexpr unsigned Tensors = 30, Scalars = 128;
inline void deploy(const ChipTaskArgs &args) {
    if (args.tensor_count() != Tensors || args.scalar_count() != Scalars) throw std::invalid_argument("gate ABI");
    const unsigned child = args.scalar<unsigned>(0), groups = args.scalar<unsigned>(5),
                   capacity = args.scalar<unsigned>(6), extra = args.scalar<unsigned>(7);
    unsigned devices[4];
    for (unsigned i = 0; i < 4; ++i)
        devices[i] = args.scalar<unsigned>(i + 1);
    if (child >= 4 || devices[child] != rt_wse_device_id() || !capacity || capacity % 8)
        throw std::invalid_argument("gate placement/capacity");
    std::array<bool, 120> seen{};
    std::array<CoreTaskArgs, 30> blocks;
    std::array<simpler::hbg::Tensor, 30> frames;
    std::vector<wse::GroupEndpoint> members;
    std::vector<wse::GroupEndpoint> scoring;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    for (unsigned rank = 0; rank < 120; ++rank) {
        const auto word = args.scalar<uint64_t>(8 + rank);
        const unsigned owner = word & 255, core = owner % 30;
        if (owner >= 120 || seen[owner]) throw std::invalid_argument("gate duplicate owner");
        seen[owner] = true;
        for (unsigned pe = 0; pe < 4; ++pe) {
            members.push_back({devices[owner / 30], core, pe});
            if (((word >> 8) & 127) < 80) scoring.push_back(members.back());
        }
        if (owner / 30 != child) continue;
        auto &frame = frames[core];
        frame = args.tensor(core).ref();
        if (!frame.is_contiguous || frame.dtype != DataType::UINT8 || frame.nbytes() < sizeof(Layout))
            throw std::invalid_argument("gate frame");
        frame.manual_dep = true;
        blocks[core].add_inout(frame);
        blocks[core].add_scalar(capacity, extra, devices[child], word, groups);
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&blocks[core]);
    }
    orchestration::define_group(groups & 7, scoring, true);
    orchestration::define_group(groups >> 3, members, true);
    launch.group_ids = {groups & 7, groups >> 3};
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(30);
    invocation.launch_spec.set_require_sync_start(true);
    orchestration::submit(238, invocation, launch);
}
}  // namespace dsv41::gate
