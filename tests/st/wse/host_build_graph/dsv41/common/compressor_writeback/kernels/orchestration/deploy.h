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
#include <stdexcept>
#include <vector>

#include "../../../orchestration/composition.h"

namespace dsv41::compressor_writeback {
inline constexpr unsigned Kernel = 62, Cores = 30, Group = 4, Scalars = 12;

inline void submit(const ChipTaskArgs &args) {
    if (args.scalar_count() != Scalars) throw std::invalid_argument("invalid cache exchange argument count");
    const auto device = rt_wse_device_id();
    const unsigned child = args.scalar<unsigned>(0), rows = args.scalar<unsigned>(5);
    const unsigned first = args.scalar<unsigned>(6);
    const auto split = args.scalar<uint64_t>(7), combined = args.scalar<uint64_t>(8);
    const auto writers = args.scalar<unsigned>(9), local = args.scalar<unsigned>(10);
    const auto probe = args.scalar<unsigned>(11);
    if (child >= 4 || args.scalar<unsigned>(1 + child) != device || first >= 128 ||
        (rows != 0 && rows != 4 && rows != 8) || (!rows && writers) || (writers >> Cores) || (local & ~writers) ||
        probe > Cores || args.tensor_count() != 4 * __builtin_popcount(writers) + int(probe < Cores) + 2 * int(Cores))
        throw std::invalid_argument("invalid cache exchange ownership");

    std::vector<wse::GroupEndpoint> members;
    for (unsigned c = 0; c < 4; ++c)
        for (unsigned core = 0; core < Cores; ++core)
            for (unsigned pe = 0; pe < 4; ++pe)
                members.push_back({args.scalar<unsigned>(1 + c), core, pe});
    orchestration::define_group(Group, members, true);

    std::array<std::array<Tensor, 2>, Cores> plans;
    unsigned next = 0;
    const auto resolve = [&](unsigned bytes, TensorArgType tag) {
        const auto slot = next++;
        const auto &v = args.tensor(slot).ref();
        if (v.dtype != DataType::UINT8 || v.nbytes() != bytes || !v.is_contiguous || args.tag(slot) != tag)
            throw std::invalid_argument("cache exchange field has a wrong extent or direction");
        return v.buffer.addr + v.start_offset;
    };
    const auto page = [](uint64_t pages, unsigned position) {
        return uint64_t(uint32_t(pages >> (32 * (position / 128)))) * 128 + position % 128;
    };
    const unsigned plan_base = 4 * __builtin_popcount(writers) + int(probe < Cores);
    std::array<CoreTaskArgs, Cores> blocks;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {Group};
    for (unsigned core = 0; core < Cores; ++core) {
        const auto bit = 1u << core;
        uint64_t source = 0, codes = 0, scales = 0, packed = 0;
        if (writers & bit) {
            source = resolve(68 * rows, TensorArgType::INPUT);
            const auto &k = args.tensor(next).ref();
            const auto &s = args.tensor(next + 1).ref();
            const auto &c = args.tensor(next + 2).ref();
            if (k.ndims != 2 || s.ndims != 2 || c.ndims != 2 || k.shapes[1] != 64 || s.shapes[1] != 4 ||
                c.shapes[1] != 544 || k.shapes[0] != s.shapes[0])
                throw std::invalid_argument("cache exchange requires split and grouped records");
            for (unsigned t = first; t < first + rows; ++t)
                if (page(split, t) >= k.shapes[0] || page(combined, t) / 8 >= c.shapes[0])
                    throw std::invalid_argument("cache exchange exceeds its mapped page");
            codes = resolve(k.shapes[0] * 64, TensorArgType::INOUT);
            scales = resolve(s.shapes[0] * 4, TensorArgType::INOUT);
            packed = resolve(c.shapes[0] * 544, TensorArgType::INOUT);
        }
        if (core == probe) {
            resolve(16 * 68, TensorArgType::INOUT);
        }
        const auto &p1 = args.tensor(plan_base + core).ref();
        const auto &p2 = args.tensor(plan_base + Cores + core).ref();
        auto &views = plans[core];
        views = {p1, p2};
        views[0].manual_dep = views[1].manual_dep = true;
        blocks[core].add_input(views[0], views[1]);
        blocks[core].add_scalar(device, rows, first, split, combined, source, codes, scales, packed);
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&blocks[core]);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(Cores);
    invocation.launch_spec.set_require_sync_start(true);
    orchestration::submit(Kernel, invocation, launch);
}

inline orchestration::Tasks
deploy(orchestration::Composition &graph, const ChipTaskArgs &args, const orchestration::Tasks &incoming) {
    return graph.call(args, submit, incoming);
}
}  // namespace dsv41::compressor_writeback
