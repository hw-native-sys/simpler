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

#include "../../../../common/core_placement.h"
#include "../../../../common/orchestration/composition.h"

namespace dsv41::c2_compressor {
inline constexpr unsigned Kernel = 61;
inline constexpr unsigned Blocks = 20;
inline constexpr unsigned Scalars = 8 + 4 * CoreListWords + 3;

inline void submit(const ChipTaskArgs &args) {
    const bool indirect = args.scalar_count() == Scalars + 1 + Blocks;
    if ((!indirect && args.scalar_count() != Scalars) || (indirect && args.tensor_count() != 40))
        throw std::invalid_argument("invalid C2 arguments");
    const unsigned child = args.scalar<unsigned>(0), group = args.scalar<unsigned>(1);
    const unsigned start = args.scalar<unsigned>(2), batches = args.scalar<unsigned>(3);
    const unsigned device = rt_wse_device_id();
    const unsigned prefix_begin = Blocks * (1 + batches);
    if (child >= 4 || group >= 8 || args.scalar<unsigned>(4 + child) != device || !batches || batches > 2 ||
        (!indirect && unsigned(args.tensor_count()) != prefix_begin + (child ? 0 : 9)))
        throw std::invalid_argument("invalid C2 physical placement");
    std::vector<wse::GroupEndpoint> members;
    for (unsigned c = 0; c < 4; ++c) {
        const CoreList row(args, 8 + c * CoreListWords);
        for (unsigned i = 0; i < Blocks; ++i)
            for (unsigned pe = 0; pe < 4; ++pe)
                members.push_back({args.scalar<unsigned>(4 + c), row.core_at(i), pe});
    }
    orchestration::define_group(group, members, true);
    const CoreList cores(args, 8 + child * CoreListWords);
    const uint64_t last = args.scalar<uint64_t>(Scalars - 1);
    constexpr uint64_t allowed = (uint64_t{0xfffff} << 16) | 0x3fff;
    if ((last & ~allowed) || args.scalar<uint64_t>(Scalars - 3) >> 63 || args.scalar<uint64_t>(Scalars - 2) >> 63)
        throw std::invalid_argument("C2 reserved rank bits must be zero");
    const auto writers = unsigned(last >> 16);
    if ((!indirect && ((child != 0 && writers) || (!child && __builtin_popcount(writers) != 4))) ||
        (indirect && bool(writers) != bool(args.scalar<uint64_t>(Scalars))) || start > 131072 - 8 * batches)
        throw std::invalid_argument("invalid C2 physical writers or batch range");
    bool directories = false;
    if (indirect) {
        for (unsigned i = 0; i < Blocks; ++i)
            directories |= args.tensor(2 * i + 1).ref().dtype == DataType::UINT8;
    }
    std::array<CoreTaskArgs, Blocks> blocks;
    std::array<std::array<simpler::hbg::Tensor, 2>, Blocks> views;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {group};
    for (unsigned i = 0; i < Blocks; ++i) {
        auto &v = views[i];
        for (unsigned j = 0; j < 2; ++j) {
            v[j] = args.tensor(2 * i + j).ref();
            v[j].manual_dep = true;
        }
        const bool tile =
            v[1].dtype == DataType::BFLOAT16 && v[1].ndims == 2 && v[1].shapes[0] == 8 && v[1].shapes[1] == 64;
        const bool table = indirect && v[1].dtype == DataType::UINT8 && v[1].nbytes() == 320;
        if (v[0].dtype != DataType::UINT8 || (!tile && !table))
            throw std::invalid_argument("invalid C2 workspace or activation");
        if (directories && tile) {
            // A mixed launch has one Block dtype per slot. Preserve the local BF16 payload and its byte range.
            if (!v[1].is_contiguous) throw std::invalid_argument("C2 local activation must be contiguous");
            const auto base = v[1].buffer.addr + v[1].start_offset * sizeof(uint16_t);
            constexpr uint32_t size = 8 * 64 * sizeof(uint16_t), stride = 1;
            v[1].copy(
                simpler::hbg::make_tensor_strided(reinterpret_cast<void *>(base), &size, &stride, 1, DataType::UINT8)
            );
            v[1].manual_dep = true;
        }
        auto &b = blocks[i];
        b.add_inout(v[0]);
        b.add_input(v[1]);
        const auto word = args.scalar<uint64_t>(8 + 4 * CoreListWords + i / 9);
        const auto rank = unsigned((word >> (7 * (i % 9))) & 127);
        const auto core = cores.core_at(i);
        if (rank >= 80 || (writers & (1u << i) && !indirect && core >= 8))
            throw std::invalid_argument("invalid C2 logical member or write location");
        uint64_t following = 0, prefix = 0, home = 0;
        if (indirect) {
            following = args.scalar<uint64_t>(Scalars + 1 + i);
            if (bool(following) != (batches == 2))
                throw std::invalid_argument("C2 following input must match the batch count");
            if (writers & (1u << i)) home = args.scalar<uint64_t>(Scalars);
        } else if (batches == 2) {
            const auto &second = args.tensor(2 * Blocks + i).ref();
            if (second.dtype != DataType::BFLOAT16 || second.ndims != 2 || second.shapes[0] != 8 ||
                second.shapes[1] != 64 || !second.is_contiguous)
                throw std::invalid_argument("invalid C2 following activation");
            following = second.buffer.addr + second.start_offset * sizeof(uint16_t);
        }
        if (!indirect && child == 0 && core < 8) {
            const auto &target = args.tensor(prefix_begin + core).ref();
            if (target.dtype != DataType::BFLOAT16 || target.ndims != 2 || target.shapes[0] != 4 ||
                target.shapes[1] != 64)
                throw std::invalid_argument("invalid C2 K prefix");
            prefix = target.buffer.addr + target.start_offset * sizeof(uint16_t);
            if (writers & (1u << i)) {
                const auto &pool = args.tensor(prefix_begin + 8).ref();
                if (pool.dtype != DataType::UINT8 || pool.ndims != 2 || pool.shapes[1] != 320)
                    throw std::invalid_argument("invalid C2 main cache tensor");
                home = pool.buffer.addr + pool.start_offset;
            }
        }
        b.add_scalar(rank, device, group, start, batches, following, prefix, home);
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&b);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(Blocks);
    invocation.launch_spec.set_require_sync_start(true);
    orchestration::submit(Kernel, invocation, launch);
}

inline orchestration::Tasks
deploy(orchestration::Composition &graph, const ChipTaskArgs &args, const orchestration::Tasks &incoming = {}) {
    return graph.call(args, submit, incoming);
}
}  // namespace dsv41::c2_compressor
