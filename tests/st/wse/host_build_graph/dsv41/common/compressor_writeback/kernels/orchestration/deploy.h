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
#include "../../../core_map.h"

namespace dsv41::compressor_writeback {
inline constexpr unsigned Kernel = 62, Cores = 30, Group = 4, Scalars = 12;

template <class Args>
inline void bind_block(
    const Args &args, CoreTaskArgs &block, unsigned &next, unsigned device, unsigned rows, unsigned first,
    uint64_t split, uint64_t combined, bool writer, bool remote, bool observe
) {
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
    uint64_t source = 0, codes = 0, scales = 0, packed = 0, table = 0, out = 0;
    if (writer) {
        source = resolve(remote ? 40 : 68 * rows, TensorArgType::INPUT);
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
    if (observe) {
        table = resolve(32 * 40, TensorArgType::INPUT);
        out = resolve(16 * 68, TensorArgType::INOUT);
    }
    // Empty members only participate in the original ready and consumed rounds.
    block.add_scalar(device, rows, first, split, combined, source, codes, scales, packed, table, out, unsigned(remote));
}

template <class Args>
inline orchestration::Tasks
deploy(orchestration::Composition &graph, const Args &args, const orchestration::Tasks &incoming) {
    constexpr unsigned Count = 120, PhysicalCount = 144;
    const auto device = rt_wse_device_id();
    const unsigned rows = args.template scalar<unsigned>(0), first = args.template scalar<unsigned>(1);
    const auto split = args.template scalar<uint64_t>(2), combined = args.template scalar<uint64_t>(3);
    const auto probe = args.template scalar<unsigned>(4), writers = unsigned(args.scalar_count()) - 5;
    if (first >= 128 || (rows != 0 && rows != 4 && rows != 8) || writers != (rows ? 8u : 0u) ||
        unsigned(args.tensor_count()) != 4 * writers + 2 || probe >= PhysicalCount)
        throw std::invalid_argument("invalid direct cache exchange");
    std::array<unsigned, PhysicalCount> ordinal{};
    std::array<bool, PhysicalCount> local{};
    for (unsigned i = 0; i < writers; ++i) {
        const auto entry = args.template scalar<unsigned>(5 + i), core = entry & 255;
        if (core >= PhysicalCount || ordinal[core] || entry >> 9) throw std::invalid_argument("invalid cache writer");
        ordinal[core] = i + 1;
        local[core] = entry >> 8;
    }
    std::vector<wse::GroupEndpoint> members;
    std::vector<CoreTaskArgs> blocks(Count);
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {Group};
    for (unsigned owner = 0; owner < Count; ++owner) {
        const auto core = physical_core_id(owner);
        for (unsigned pe = 0; pe < 4; ++pe)
            members.push_back({device, core, pe});
        // Writers are packed first. Read the observer fields after the writer fields.
        unsigned next = ordinal[core] ? (ordinal[core] - 1) * 4 : 4 * writers;
        const bool writer = ordinal[core] != 0;
        auto &block = blocks[owner];
        if (writer && core == probe && ordinal[core] != writers)
            throw std::invalid_argument("the observer writer must follow the other writers");
        bind_block(
            args, block, next, device, rows, first, split, combined, writer, writer && !local[core], core == probe
        );
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&block);
    }
    return graph.call(
        args,
        [&](const ChipTaskArgs &) {
            orchestration::define_group(Group, members, true);
            CoreTaskArgs invocation;
            invocation.launch_spec.set_block_num(Count);
            invocation.launch_spec.set_require_sync_start(true);
            orchestration::submit(Kernel, invocation, launch);
        },
        incoming
    );
}
}  // namespace dsv41::compressor_writeback
