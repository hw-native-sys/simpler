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

#include "core_map.h"
#include "orchestration/composition.h"

namespace dsv41::compressor {
struct Format {
    unsigned kernel;
    unsigned source_directory_bytes;
    unsigned prefix_rows;
};

struct RankArgs {
    Tensor workspace;
    Tensor source;
    unsigned core;
    uint64_t following;
    uint64_t prefix;
    uint64_t home;
};

inline orchestration::Tasks submit(
    orchestration::Composition &graph, const ChipTaskArgs &root, unsigned kernel, unsigned group, unsigned mode,
    unsigned batches, std::vector<RankArgs> &ranks, const orchestration::Tasks &incoming
) {
    const auto device = rt_wse_device_id();
    std::vector<wse::GroupEndpoint> members;
    std::vector<CoreTaskArgs> blocks(ranks.size());
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {group};
    for (unsigned rank = 0; rank < ranks.size(); ++rank) {
        auto &value = ranks[rank];
        value.workspace.manual_dep = value.source.manual_dep = true;
        auto &block = blocks[rank];
        block.add_inout(value.workspace);
        block.add_input(value.source);
        block.add_scalar(rank, device, group, mode, batches, value.following, value.prefix, value.home);
        for (unsigned pe = 0; pe < 4; ++pe)
            members.push_back({device, value.core, pe});
        launch.placement.emplace_back(value.core);
        launch.block_args.push_back(&block);
    }
    return graph.call(
        root,
        [&](const ChipTaskArgs &) {
            orchestration::define_group(group, members, true);
            CoreTaskArgs invocation;
            invocation.launch_spec.set_block_num(ranks.size());
            invocation.launch_spec.set_require_sync_start(true);
            orchestration::submit(kernel, invocation, launch);
        },
        incoming
    );
}

inline uint64_t activation(const Tensor &tensor, unsigned table_bytes) {
    const auto dtype = tensor.dtype;
    if (!tensor.is_contiguous ||
        !((dtype == DataType::UINT8 && tensor.nbytes() == table_bytes) ||
          (dtype == DataType::BFLOAT16 && tensor.ndims == 2 && tensor.shapes[0] == 8 && tensor.shapes[1] == 64)))
        throw std::invalid_argument("invalid direct compressor activation");
    return tensor.buffer.addr + tensor.start_offset * get_element_size(dtype);
}

inline orchestration::Tasks deploy_root(
    orchestration::Composition &graph, const ChipTaskArgs &root, Format format,
    const orchestration::Tasks &incoming = {}
) {
    constexpr unsigned Blocks = 80, Header = 5, PlacementWords = 10, SourceStart = Header + PlacementWords;
    static_assert(SourceStart + Blocks <= CHIP_MAX_SCALAR_ARGS);
    if (unsigned(root.scalar_count()) != SourceStart + Blocks)
        throw std::invalid_argument("invalid direct compressor root scalars");
    const auto group = root.scalar<unsigned>(0), mode = root.scalar<unsigned>(1), batches = root.scalar<unsigned>(2);
    const auto writer_lo = root.scalar<uint64_t>(3), writer_hi = root.scalar<uint64_t>(4);
    const bool has_home = writer_lo || writer_hi;
    if (group >= WSE_GROUP_COUNT || batches == 0 || batches > 2 || writer_hi >> 16 ||
        unsigned(root.tensor_count()) < Blocks + has_home ||
        unsigned(root.tensor_count()) > wse::MAX_CORE_COUNT + has_home)
        throw std::invalid_argument("invalid direct compressor root");
    uint64_t home = 0;
    if (has_home) {
        const auto &pool = root.tensor(Blocks).ref();
        if (pool.dtype != DataType::UINT8 || pool.ndims != 2 || pool.shapes[1] != 320 || !pool.is_contiguous)
            throw std::invalid_argument("invalid compressor main pool");
        home = pool.buffer.addr + pool.start_offset;
    }

    const auto source = [](uint64_t address, uint32_t size, bool directory, bool as_bytes) {
        const uint32_t shape[2] = {8, 64}, strides[2] = {64, 1}, step = 1;
        auto *base = reinterpret_cast<void *>(address);
        return directory || as_bytes ? simpler::hbg::make_tensor_strided(base, &size, &step, 1, DataType::UINT8) :
                                       simpler::hbg::make_tensor_strided(base, shape, strides, 2, DataType::BFLOAT16);
    };
    bool mixed = false;
    for (unsigned rank = 0; rank < Blocks; ++rank)
        mixed |= (root.scalar<uint64_t>(SourceStart + rank) >> 60) & 1u;

    std::vector<RankArgs> ranks(Blocks);
    std::array<bool, wse::MAX_CORE_COUNT> seen{};
    for (unsigned rank = 0; rank < Blocks; ++rank) {
        const auto core = physical_core_id(root, Header, rank, interleaved_owner(rank));
        const auto &frame = root.tensor(rank).ref();
        if (core >= seen.size() || seen[core] || frame.dtype != DataType::UINT8 || !frame.is_contiguous ||
            frame.ndims != 1 || !frame.nbytes())
            throw std::invalid_argument("invalid direct compressor workspace");
        seen[core] = true;
        const auto word = root.scalar<uint64_t>(SourceStart + rank);
        const unsigned workspace = (word >> 32) & 0xffffffu;
        const unsigned first = (word >> 56) & 3u, last = (word >> 58) & 3u;
        const unsigned directories = word >> 60;
        const unsigned middle = static_cast<uint32_t>(word);
        if (!workspace || first > batches || last > batches || first == last || directories >> batches ||
            (batches == 1 && middle))
            throw std::invalid_argument("invalid compressor carrier descriptor");
        const std::array<unsigned, 3> lengths{
            workspace, (directories & 1u) ? format.source_directory_bytes : 1024u,
            (directories & 2u) ? format.source_directory_bytes : 1024u
        };
        const auto extent = frame.nbytes();
        if (lengths[last] > extent) throw std::invalid_argument("invalid compressor carrier extent");
        std::array<uint32_t, 3> offsets{};
        offsets[last] = extent - lengths[last];
        if (batches == 2) offsets[3 - first - last] = middle;
        const auto base = frame.buffer.addr + frame.start_offset;
        for (unsigned index = 0; index <= batches; ++index) {
            const auto alignment = !index || (directories & (1u << (index - 1))) ? 8u : 2u;
            if (offsets[index] > extent || lengths[index] > extent - offsets[index] ||
                (base + offsets[index]) % alignment)
                throw std::invalid_argument("invalid compressor carrier view");
        }
        const uint64_t following = batches == 2 ? base + offsets[2] : 0;
        const auto writer = rank < 64 ? (writer_lo >> rank) & 1u : (writer_hi >> (rank - 64)) & 1u;
        ranks[rank] = {
            frame.slice(0, offsets[0], offsets[0] + workspace),
            source(base + offsets[1], lengths[1], directories & 1u, mixed),
            core,
            following,
            0,
            writer ? home : 0
        };
    }
    return submit(graph, root, format.kernel, group, mode, batches, ranks, incoming);
}

inline uint64_t destination(const Tensor &tensor, unsigned rows) {
    if (!tensor.is_contiguous || tensor.dtype != DataType::BFLOAT16 || tensor.ndims != 2 || tensor.shapes[0] != rows ||
        tensor.shapes[1] != 64)
        throw std::invalid_argument("invalid direct compressor destination");
    return tensor.buffer.addr + tensor.start_offset * sizeof(uint16_t);
}

inline orchestration::Tasks deploy(
    orchestration::Composition &graph, const orchestration::RootViewArguments &args, Format format, uint64_t home,
    const orchestration::Tasks &incoming = {}
) {
    constexpr unsigned BlockCount = 80, Header = 7, PlacementWords = 10;
    if (args.scalar_count() != Header && args.scalar_count() != Header + PlacementWords)
        throw std::invalid_argument("invalid compressor stage scalars");
    const auto group = args.scalar<unsigned>(0);
    const auto mode = args.scalar<unsigned>(1), batches = args.scalar<unsigned>(2);
    const auto prefix_lo = args.scalar<uint64_t>(3), prefix_hi = args.scalar<uint64_t>(4);
    const auto writer_lo = args.scalar<uint64_t>(5), writer_hi = args.scalar<uint64_t>(6);
    if (group >= WSE_GROUP_COUNT || batches == 0 || batches > 2 || (prefix_hi | writer_hi) >> 16 ||
        (!home && (writer_lo || writer_hi)))
        throw std::invalid_argument("invalid compressor stage header");

    const unsigned stride = 1 + batches, prefix_start = BlockCount * stride;
    const unsigned prefix_count = __builtin_popcountll(prefix_lo) + __builtin_popcountll(prefix_hi);
    if (args.tensor_count() != prefix_start + prefix_count)
        throw std::invalid_argument("invalid compressor stage tensor count");

    bool directions_mixed = false;
    for (unsigned rank = 0; rank < BlockCount; ++rank)
        directions_mixed |= args.tensor(stride * rank + 1).ref().dtype == DataType::UINT8;

    auto has_bit = [](uint64_t lo, uint64_t hi, unsigned rank) {
        return rank < 64 ? ((lo >> rank) & 1ull) != 0 : ((hi >> (rank - 64)) & 1ull) != 0;
    };

    std::vector<RankArgs> ranks(BlockCount);
    unsigned next_prefix = prefix_start;
    for (unsigned rank = 0; rank < BlockCount; ++rank) {
        const auto core = physical_core_id(args, Header, rank, interleaved_owner(rank));
        const auto prefix =
            has_bit(prefix_lo, prefix_hi, rank) ? destination(args.tensor(next_prefix++).ref(), format.prefix_rows) : 0;
        const unsigned index = stride * rank;
        Tensor workspace = args.tensor(index).ref(), input = args.tensor(index + 1).ref();
        if (workspace.dtype != DataType::UINT8 || !workspace.is_contiguous)
            throw std::invalid_argument("invalid compressor workspace");
        const auto x = activation(input, format.source_directory_bytes);
        const auto following =
            batches == 2 ? activation(args.tensor(index + 2).ref(), format.source_directory_bytes) : 0;
        if (directions_mixed && input.dtype == DataType::BFLOAT16) {
            constexpr uint32_t size = 1024, step = 1;
            input.copy(
                simpler::hbg::make_tensor_strided(reinterpret_cast<void *>(x), &size, &step, 1, DataType::UINT8)
            );
        }
        ranks[rank] = {workspace, input, core, following, prefix, has_bit(writer_lo, writer_hi, rank) ? home : 0};
    }
    return submit(graph, args.root(), format.kernel, group, mode, batches, ranks, incoming);
}
}  // namespace dsv41::compressor
