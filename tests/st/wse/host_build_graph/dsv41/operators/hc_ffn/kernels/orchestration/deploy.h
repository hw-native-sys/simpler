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
#include <array>
#include <wse/collective_requirements.h>
#include <stdexcept>
#include <vector>
#include "../../../../common/orchestration/composition.h"
namespace dsv41::hc_ffn {
#include "layout.h"
inline constexpr unsigned Tensors = 20 + 60 + 30, Scalars = 6 + 80;

// Each rank word gives the physical owner and the three incoming peer transfers.
inline void deploy(const ChipTaskArgs &args) {
    if (args.tensor_count() != Tensors || args.scalar_count() != Scalars) throw std::invalid_argument("HC FFN ABI");
    const unsigned child = args.scalar<unsigned>(0), id = args.scalar<unsigned>(5);
    unsigned devices[4];
    for (unsigned i = 0; i < 4; ++i)
        devices[i] = args.scalar<unsigned>(1 + i);
    if (child >= 4 || devices[child] != rt_wse_device_id() || id >= 8)
        throw std::invalid_argument("HC FFN placement/Group");

    std::array<CoreTaskArgs, 30> blocks;
    std::array<simpler::hbg::Tensor, Tensors> views;
    std::array<bool, 120> seen{};
    std::vector<wse::GroupEndpoint> members;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {id};
    for (auto device : devices)
        for (unsigned core = 0; core < 30; ++core)
            for (unsigned pe = 0; pe < 4; ++pe)
                members.push_back({device, core, pe});
    for (unsigned core = 0; core < 30; ++core) {
        views[80 + core] = args.tensor(80 + core).ref();
        views[80 + core].manual_dep = true;
    }
    unsigned slot = 0;
    for (unsigned rank = 0; rank < 80; ++rank) {
        const unsigned word = args.scalar<unsigned>(6 + rank), owner = word & 255, mask = word >> 8;
        if (owner >= seen.size() || seen[owner] || mask >= 8) throw std::invalid_argument("HC owner");
        seen[owner] = true;
        if (owner / 30 != child) continue;
        if (slot >= 20) throw std::invalid_argument("HC Block count");
        auto &block = blocks[slot];
        auto &frame = views[slot];
        frame = args.tensor(slot).ref();
        frame.manual_dep = true;
        block.add_inout(frame);
        unsigned extent = layout::INPUTS;
        constexpr unsigned bytes[] = {4096, 1024, 768};
        for (unsigned field = 0; field < 3; ++field) {
            const auto index = 20 + 3 * slot + field;
            auto &source = views[index];
            source = args.tensor(index).ref();
            if (!source.is_contiguous || source.nbytes() != bytes[field] ||
                source.dtype != (field == 2 ? DataType::FLOAT32 : DataType::BFLOAT16))
                throw std::invalid_argument("HC activation");
            if (mask & (1u << field)) extent += bytes[field];
            source.manual_dep = true;
            block.add_input(source);
        }
        if (frame.nbytes() != extent || frame.dtype != DataType::UINT8 || !frame.is_contiguous)
            throw std::invalid_argument("HC frame");
        block.add_input(views[80 + owner % 30]);
        block.add_scalar(rank, id, mask);
        launch.placement.emplace_back(owner % 30);
        launch.block_args.push_back(&block);
        ++slot;
    }
    if (slot != 20) throw std::invalid_argument("HC local Block count");
    for (unsigned core = 0; core < 30; ++core) {
        if (seen[30 * child + core]) continue;
        auto &block = blocks[slot++];
        auto &plan = views[80 + core];
        block.add_inout(plan);
        for (unsigned i = 0; i < 3; ++i)
            block.add_input(views[20 + i]);
        block.add_input(plan);
        block.add_scalar(80u, id, 0u);
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&block);
    }
    orchestration::define_group(id, members, true);
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(30);
    orchestration::submit(234, invocation, launch);
}
}  // namespace dsv41::hc_ffn
