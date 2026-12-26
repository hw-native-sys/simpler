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
#include <vector>

#include "../../../../common/core_map.h"
#include "../../../../common/orchestration/composition.h"

namespace dsv41::c2_compressor {
inline constexpr unsigned Kernel = 61, Blocks = 80, Header = 7, Scalars = Header + core_words(Blocks);

inline uint64_t activation(const Tensor &tensor) {
    const auto dtype = tensor.dtype;
    if (!tensor.is_contiguous ||
        !((dtype == DataType::UINT8 && tensor.nbytes() == 320) ||
          (dtype == DataType::BFLOAT16 && tensor.ndims == 2 && tensor.shapes[0] == 8 && tensor.shapes[1] == 64)))
        throw std::invalid_argument("invalid direct compressor activation");
    return tensor.buffer.addr + tensor.start_offset * get_element_size(dtype);
}

inline uint64_t destination(const Tensor &tensor) {
    if (!tensor.is_contiguous || tensor.dtype != DataType::BFLOAT16 || tensor.ndims != 2 || tensor.shapes[0] != 4 ||
        tensor.shapes[1] != 64)
        throw std::invalid_argument("invalid direct compressor destination");
    return tensor.buffer.addr + tensor.start_offset * sizeof(uint16_t);
}

inline void deploy(const ChipTaskArgs &args, uint64_t home = 0) {
    if (args.scalar_count() != Header && args.scalar_count() != Scalars)
        throw std::invalid_argument("invalid C2 scalars");
    const auto group = args.scalar<unsigned>(0);
    const auto mode = args.scalar<unsigned>(1), batches = args.scalar<unsigned>(2);
    const auto prefix_lo = args.scalar<uint64_t>(3), prefix_hi = args.scalar<uint64_t>(4);
    const auto writer_lo = args.scalar<uint64_t>(5), writer_hi = args.scalar<uint64_t>(6);
    if (writer_hi >> 16) throw std::invalid_argument("invalid C2 writer mask");

    if (group >= WSE_GROUP_COUNT || batches == 0 || batches > 2 || prefix_hi >> 16 || mode > 131072 - 8 * batches)
        throw std::invalid_argument("invalid C2 header");

    const unsigned prefix_count = __builtin_popcountll(prefix_lo) + __builtin_popcountll(prefix_hi);
    const unsigned prefix_begin = Blocks * (1 + batches);
    const unsigned pool_index = prefix_begin + prefix_count;
    const bool has_home_tensor = !home && (writer_lo | writer_hi);
    if (unsigned(args.tensor_count()) < pool_index + has_home_tensor)
        throw std::invalid_argument("invalid C2 tensor count");

    if (has_home_tensor) {
        const auto &pool = args.tensor(pool_index).ref();
        if (pool.dtype != DataType::UINT8 || pool.ndims != 2 || pool.shapes[1] != 320 || !pool.is_contiguous)
            throw std::invalid_argument("invalid C2 main pool");
        home = pool.buffer.addr + pool.start_offset;
    }

    bool mixed = false;
    for (unsigned rank = 0; rank < Blocks; ++rank)
        mixed |= args.tensor(2 * rank + 1).ref().dtype == DataType::UINT8;
    const auto has_bit = [](uint64_t lo, uint64_t hi, unsigned rank) {
        return rank < 64 ? ((lo >> rank) & 1ull) != 0 : ((hi >> (rank - 64)) & 1ull) != 0;
    };

    const auto device = rt_wse_device_id();
    std::array<std::array<Tensor, 2>, Blocks> fields;
    std::array<CoreTaskArgs, Blocks> blocks;
    std::array<bool, PhysicalCoreCount> seen{};
    std::vector<wse::GroupEndpoint> members;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {group};
    unsigned next_prefix = prefix_begin;
    for (unsigned rank = 0; rank < Blocks; ++rank) {
        const auto core = physical_core_id(args, Header, rank, interleaved_owner(rank));
        if (seen[core]) throw std::invalid_argument("repeated C2 Core");
        seen[core] = true;
        auto &[workspace, input] = fields[rank];
        workspace = args.tensor(2 * rank).ref();
        input = args.tensor(2 * rank + 1).ref();
        if (workspace.dtype != DataType::UINT8 || !workspace.is_contiguous)
            throw std::invalid_argument("invalid C2 workspace");
        const auto x = activation(input);
        if (mixed && input.dtype == DataType::BFLOAT16) {
            constexpr uint32_t size = 1024, stride = 1;
            input.copy(
                simpler::hbg::make_tensor_strided(reinterpret_cast<void *>(x), &size, &stride, 1, DataType::UINT8)
            );
        }
        workspace.manual_dep = input.manual_dep = true;
        const auto following = batches == 2 ? activation(args.tensor(2 * Blocks + rank).ref()) : 0;
        const bool has_prefix = has_bit(prefix_lo, prefix_hi, rank);
        const uint64_t prefix = has_prefix ? destination(args.tensor(next_prefix++).ref()) : 0;
        const bool writes_pool = has_bit(writer_lo, writer_hi, rank);
        auto &block = blocks[rank];
        block.add_inout(workspace);
        block.add_input(input);
        block.add_scalar(rank, device, group, mode, batches, following, prefix, writes_pool ? home : 0);
        for (unsigned pe = 0; pe < 4; ++pe)
            members.push_back({device, core, pe});
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&block);
    }
    orchestration::define_group(group, members, true);
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(Blocks);
    invocation.launch_spec.set_require_sync_start(true);
    orchestration::submit(Kernel, invocation, launch);
}
}  // namespace dsv41::c2_compressor
