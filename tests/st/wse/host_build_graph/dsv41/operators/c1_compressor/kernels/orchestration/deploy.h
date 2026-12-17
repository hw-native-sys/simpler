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
#include "layout.h"

namespace dsv41::c1_compressor {
inline constexpr unsigned Kernel = 60, Blocks = 20, Scalars = 8 + 4 * CoreListWords + 3;

inline void submit(const ChipTaskArgs &args) {
    if (args.scalar_count() != Scalars) throw std::invalid_argument("invalid C1 argument count");
    const auto child = args.scalar<unsigned>(0), group = args.scalar<unsigned>(1);
    const unsigned mode = args.scalar<unsigned>(2), batches = args.scalar<unsigned>(3);
    const auto device = rt_wse_device_id();
    const bool cache = mode == unsigned(Mode::Cache);
    const bool local_cache = cache && !child;
    const unsigned tensor_end = Blocks * (1 + batches);
    if (child >= 4 || group >= 8 || mode > unsigned(Mode::Cache) || !batches || batches > 2 ||
        device != args.scalar<unsigned>(4 + child) ||
        unsigned(args.tensor_count()) != tensor_end + (local_cache ? 9 : 0))
        throw std::invalid_argument("invalid C1 placement or mode");

    const auto last = args.scalar<uint64_t>(Scalars - 1);
    const auto writers = unsigned(last >> 16);
    if ((last & 0xc000) || (last >> 36) || args.scalar<uint64_t>(Scalars - 2) >> 63 ||
        args.scalar<uint64_t>(Scalars - 3) >> 63 || __builtin_popcount(writers) != (local_cache ? 8 : 0))
        throw std::invalid_argument("invalid C1 rank bits or writer mask");

    std::vector<wse::GroupEndpoint> members;
    for (unsigned c = 0; c < 4; ++c) {
        const CoreList row(args, 8 + c * CoreListWords);
        for (unsigned i = 0; i < Blocks; ++i)
            for (unsigned pe = 0; pe < 4; ++pe)
                members.push_back({args.scalar<unsigned>(4 + c), row.core_at(i), pe});
    }
    orchestration::define_group(group, members, true);

    const auto check_input = [](const auto &v) -> uint64_t {
        const bool tile = v.dtype == DataType::BFLOAT16 && v.ndims == 2 && v.shapes[0] == 8 && v.shapes[1] == 64;
        const bool table = v.dtype == DataType::UINT8 && v.nbytes() == 40;
        if (!v.is_contiguous || (!tile && !table)) throw std::invalid_argument("invalid C1 activation or table");
        return v.buffer.addr + v.start_offset * (tile ? 2 : 1);
    };
    bool mixed = false;
    for (unsigned i = 0; i < Blocks; ++i)
        mixed |= args.tensor(2 * i + 1).ref().dtype == DataType::UINT8;
    const CoreList cores(args, 8 + child * CoreListWords);
    std::array<CoreTaskArgs, Blocks> blocks;
    std::array<std::array<simpler::hbg::Tensor, 2>, Blocks> fields;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {group};
    unsigned next = tensor_end;
    for (unsigned i = 0; i < Blocks; ++i) {
        auto &b = blocks[i];
        auto &v = fields[i];
        v[0] = args.tensor(2 * i).ref();
        v[1] = args.tensor(2 * i + 1).ref();
        if (v[0].dtype != DataType::UINT8 || v[0].nbytes() < 64 + 65536 + 16384)
            throw std::invalid_argument("invalid C1 projection frame");
        const auto x = check_input(v[1]);
        if (mixed && v[1].dtype == DataType::BFLOAT16) {
            // One Block field has one wire dtype, including in a mixed local/indirect launch.
            constexpr uint32_t size = 1024, stride = 1;
            v[1].copy(
                simpler::hbg::make_tensor_strided(reinterpret_cast<void *>(x), &size, &stride, 1, DataType::UINT8)
            );
        }
        v[0].manual_dep = v[1].manual_dep = true;
        b.add_inout(v[0]);
        b.add_input(v[1]);
        const auto word = args.scalar<uint64_t>(Scalars - 3 + i / 9);
        const auto rank = unsigned((word >> (7 * (i % 9))) & 127);
        if (rank >= 80) throw std::invalid_argument("invalid C1 logical projection rank");
        const uint64_t second_input = batches == 2 ? check_input(args.tensor(2 * Blocks + i).ref()) : 0;
        uint64_t prefix = 0, home = 0;
        if (writers & (1u << i)) {
            const auto &dest = args.tensor(next++).ref();
            const auto &pool = args.tensor(tensor_end + 8).ref();
            if (dest.dtype != DataType::BFLOAT16 || dest.ndims != 2 || dest.shapes[0] != 8 || dest.shapes[1] != 64 ||
                !dest.is_contiguous || pool.dtype != DataType::UINT8 || pool.ndims != 2 || pool.shapes[1] != 320 ||
                !pool.is_contiguous)
                throw std::invalid_argument("invalid C1 cache destination");
            prefix = dest.buffer.addr + 2 * dest.start_offset;
            home = pool.buffer.addr + pool.start_offset;
        }
        b.add_scalar(rank, device, group, mode, batches, second_input, prefix, home);
        launch.placement.emplace_back(cores.core_at(i));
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
}  // namespace dsv41::c1_compressor
