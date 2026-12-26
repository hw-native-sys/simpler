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

namespace dsv41::k {
inline constexpr unsigned Kernel = 132;
inline constexpr unsigned Scalars = 9 + CoreListWords;

inline void submit_post(const ChipTaskArgs &args) {
    if (args.tensor_count() != 10 || args.scalar_count() != 1 + CoreListWords)
        throw std::invalid_argument("invalid K postprocess arguments");
    const CoreList cores(args, 1);
    CoreTaskArgs block, invocation;
    for (unsigned i = 0; i < 5; ++i)
        block.add_input(args.tensor(i).ref());
    for (unsigned i = 5; i < 10; ++i)
        block.add_inout(args.tensor(i).ref());
    block.add_scalar(args.scalar<unsigned>(0));
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.placement.emplace_back(cores.core_at(0));
    launch.block_args.push_back(&block);
    invocation.launch_spec.set_block_num(1);
    orchestration::submit(0, invocation, launch);
}

inline void submit_pipeline(const ChipTaskArgs &args) {
    if (args.scalar_count() != Scalars || args.scalar<unsigned>(0) != 8)
        throw std::invalid_argument("invalid K pipeline arity");
    const unsigned rows = args.scalar<unsigned>(1), mode = args.scalar<unsigned>(2), owner = args.scalar<unsigned>(3);
    const auto group = args.scalar<unsigned>(4), kernel = args.scalar<unsigned>(5), cache = args.scalar<unsigned>(6);
    const auto delay = args.scalar<uint64_t>(8);
    if (delay > 16777216 || (delay && !cache) || !rows || rows > 8 || owner >= 8 || mode > 2 || group >= 8 ||
        cache > 1 || args.scalar<uint64_t>(7) > 131072 - rows || args.tensor_count() != int(16 + 24 * cache) ||
        (cache && ((rows != 4 && rows != 8) || kernel != Kernel)))
        throw std::invalid_argument("invalid K pipeline placement or writeback");
    const auto device = rt_wse_device_id();
    const CoreList cores(args, 9);
    std::vector<wse::GroupEndpoint> members;
    for (unsigned rank = 0; rank < 8; ++rank)
        for (unsigned pe = 0; pe < 4; ++pe)
            members.push_back({device, cores.core_at(rank), pe});
    orchestration::define_group(group, members, true);
    std::array<CoreTaskArgs, 8> blocks;
    std::array<std::array<simpler::hbg::Tensor, 2>, 8> fields;
    WseLaunchSpec launch;
    launch.group_ids = {group};
    launch.thread_num = 4;
    for (unsigned rank = 0; rank < 8; ++rank) {
        auto &b = blocks[rank];
        auto &v = fields[rank];
        for (unsigned i = 0; i < 2; ++i) {
            v[i] = args.tensor(2 * rank + i).ref();
            v[i].manual_dep = true;
        }
        if (v[0].dtype != DataType::UINT8 || v[1].dtype != DataType::BFLOAT16 || v[1].nbytes() != 16384)
            throw std::invalid_argument("invalid K workspace or padded input");
        b.add_inout(v[0]);
        b.add_input(v[1]);
        b.add_scalar(rank, owner, rows, mode, device, group, cache);
        for (unsigned i = 0; i < 3; ++i) {
            uint64_t base = 0;
            if (cache) {
                const auto &target = args.tensor(16 + 3 * rank + i).ref();
                constexpr unsigned widths[3] = {64, 4, 544};
                if (target.dtype != DataType::UINT8 || target.ndims != 2 || !target.shapes[0] ||
                    target.shapes[1] != widths[i])
                    throw std::invalid_argument("invalid K cache destination");
                base = target.buffer.addr + target.start_offset;
            }
            b.add_scalar(base);
        }
        b.add_scalar(delay);
        launch.placement.emplace_back(cores.core_at(rank));
        launch.block_args.push_back(&b);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(8);
    invocation.launch_spec.set_require_sync_start(true);
    orchestration::submit(kernel, invocation, launch);
}

inline orchestration::Tasks
deploy(orchestration::Composition &graph, const ChipTaskArgs &args, const orchestration::Tasks &incoming = {}) {
    return graph.call(args, args.tensor_count() == 10 ? submit_post : submit_pipeline, incoming);
}
}  // namespace dsv41::k
