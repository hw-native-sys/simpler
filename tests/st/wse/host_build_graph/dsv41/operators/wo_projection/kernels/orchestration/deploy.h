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
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>
#include "../../../../common/core_placement.h"
#include "../../../../common/orchestration/composition.h"
#include <array>

namespace dsv41::wo_projection {
#include "layout.h"
inline constexpr unsigned Scalars = 6 + 4 * CoreListWords;
inline void deploy(const ChipTaskArgs &args) {
    if (args.tensor_count() != 212 || args.scalar_count() != Scalars) throw std::invalid_argument("WO ABI");
    const unsigned child = args.scalar<unsigned>(0), id = args.scalar<unsigned>(5);
    unsigned devices[4];
    for (unsigned i = 0; i < 4; ++i)
        devices[i] = args.scalar<unsigned>(1 + i);
    const auto physical = [&](unsigned device, unsigned block) {
        return core_at(args, 6 + device * CoreListWords, block);
    };
    std::vector<wse::GroupMember> members;
    for (unsigned rank = 0; rank < 80; ++rank)
        for (unsigned pe = 0; pe < 4; ++pe)
            members.push_back({devices[rank % 4], physical(rank % 4, rank / 4), pe});
    orchestration::define_group(id, members, true);
    constexpr unsigned Table = layout::ARENA, Frame = Table + 64 * 40;
    for (unsigned first = 0; first < 64; first += 20) {
        const unsigned count = std::min(20u, 64u - first);
        std::array<Tensor, 20> sources;
        uint64_t children = 0, cores[2]{};
        for (unsigned i = 0; i < 20; ++i) {
            const unsigned rank = first + (i < count ? i : 0);
            sources[i] =
                args.tensor(128 + 20 * (rank % 4) + rank / 4).ref().slice(0, layout::PARTIAL, layout::PARTIAL + 163840);
            if (i < count) {
                children |= uint64_t(rank % 4) << (2 * i);
                cores[i / 12] |= uint64_t(physical(rank % 4, rank / 4)) << (5 * (i % 12));
            }
        }
        std::array<Tensor, 20> targets;
        std::array<CoreTaskArgs, 20> blocks;
        WseLaunchSpec launch;
        launch.thread_num = 4;
        for (unsigned block = 0; block < 20; ++block) {
            targets[block] = args.tensor(128 + 20 * child + block).ref().slice(0, Table, Frame);
            targets[block].manual_dep = true;
            blocks[block].add_inout(targets[block]);
            for (auto &source : sources) {
                source.manual_dep = true;
                blocks[block].add_input(source);
            }
            blocks[block].add_scalar(
                first, count, children, devices[0], devices[1], devices[2], devices[3], cores[0], cores[1]
            );
            launch.placement.emplace_back(physical(child, block));
            launch.block_args.push_back(&blocks[block]);
        }
        CoreTaskArgs invocation;
        invocation.launch_spec.set_block_num(20);
        orchestration::submit(219, invocation, launch);
    }
    std::array<CoreTaskArgs, 20> blocks;
    const bool complete = args.tensor(0).ref().ndims == 3;
    auto activation = [&](unsigned field, unsigned rank, unsigned width) {
        const auto &input = args.tensor(complete ? field : rank + 64 * field).ref();
        const uint32_t shape[] = {8, complete ? 8 * width : width};
        auto rows = input.reshape(shape, 2, true);
        const unsigned first = complete ? rank / 8 * width : 0;
        return rows.slice(1, first, first + width, 1, true);
    };
    std::array<std::array<Tensor, 7>, 20> inputs;
    std::array<Tensor, 20> arenas;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {id};
    for (unsigned block = 0; block < 20; ++block) {
        arenas[block] = args.tensor(128 + 20 * child + block).ref();
        arenas[block].manual_dep = true;
        const unsigned rank = 4 * block + child;
        auto &view = inputs[block];
        view[0] = arenas[block].slice(0, Table, Frame, 1, true);
        // Reduction-only owners participate in the same launch without reading projection operands.
        if (rank < 64) {
            const unsigned group = rank / 8, col = 128 * (rank % 8);
            view[1] = activation(0, rank, 4096);
            view[2] = activation(1, rank, 128);
            view[3] = args.tensor(208).ref().slice(0, group, group + 1).slice(2, col, col + 128, 1, true);
            view[4] = args.tensor(209).ref().slice(0, group, group + 1).slice(1, col, col + 128, 1, true);
            view[5] = args.tensor(210).ref().slice(0, rank * 128, (rank + 1) * 128, 1, true);
            view[6] = args.tensor(211).ref().slice(1, rank * 4, (rank + 1) * 4, 1, true);
        }
        blocks[block].add_inout(arenas[block]);
        for (unsigned field = 0; field < view.size(); ++field)
            blocks[block].add_input(view[rank < 64 ? field : 0]);
        blocks[block].add_scalar(rank, devices[child], id);
        launch.placement.emplace_back(physical(child, block));
        launch.block_args.push_back(&blocks[block]);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(20);
    invocation.launch_spec.set_require_sync_start(true);
    orchestration::submit(101, invocation, launch);
}
}  // namespace dsv41::wo_projection
