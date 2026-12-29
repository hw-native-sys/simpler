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
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "../../../../common/core_map.h"
#include "../../../../common/orchestration/composition.h"
#include "../../../../common/orchestration/native_arguments.h"
#include "layout.h"

namespace dsv41::sparse_attn {
inline constexpr unsigned Kernel = 134;
inline constexpr unsigned Blocks = 80;

inline void
bind_paged_fields(orchestration::NativeArguments &bound, const ChipTaskArgs &args, unsigned shard, bool graph_query) {
    using namespace sparse_attn_layout;
    constexpr auto input = TensorArgType::INPUT;
    const auto roles = args.scalar<uint64_t>(1 + shard);
    const bool reuse = roles & REUSE, dynamic = roles & DYNAMIC_COUNTS;
    if (roles >> 42 || (dynamic && !reuse)) throw std::invalid_argument("invalid paged attention roles");
    for (unsigned local = 0; local < 20; ++local) {
        const unsigned block = 20 * shard + local;
        const unsigned work = block * (PAGED_FIELDS - graph_query);
        const unsigned window = work + (graph_query ? 1 : 2);
        const unsigned lane = local % 5, half = (local / 5) % 2, token = local / 10;
        const unsigned output = (roles >> (20 + 3 * (local / 5))) & 7;
        const bool active = (roles >> local) & 1;
        if (output >= 5 || (active && !lane)) throw std::invalid_argument("invalid attention lane");
        const bool primary = active && ((roles >> (32 + 4 * token + lane - 1)) & 1) == half;
        const auto end = lane == output ? WORKSPACE_BYTES : GATHERED_O;
        const bool variable = active && dynamic;
        const auto extra = end + SINK_BYTES + (variable ? 0 : MASK_BYTES);
        const auto size = args.tensor(work).ref().nbytes();
        const auto base = extra + (lane ? (primary ? PAIR_BYTES : 0) : 512);
        if (reuse && active) {
            const auto prefix = base + (variable ? 4 : 0);
            if (size <= prefix || size > prefix + 128 * 320 || (size - prefix) % 320)
                throw std::invalid_argument("invalid selected record extent");
        } else if (size < base || size > base + (lane ? 0 : 512) || (size - base) % 4) {
            throw std::invalid_argument("paged attention workspace differs from its role");
        }
        const auto unique = lane ? 0u : static_cast<uint32_t>((size - base) / 4);
        unsigned slot = block * (FIELDS - graph_query);
        bound.tensor_ref(slot++, args, work, TensorArgType::INOUT);
        if (!graph_query) bound.tensor_ref(slot++, args, work + 1, input);
        bound.tensor(slot++, args, work, end, DataType::FLOAT32, {32}, {1}, input);
        bound.tensor(slot++, args, work, unique ? base : 0, DataType::INT32, {unique ? unique : 1u}, {1}, input);
        bound.tensor_ref(slot++, args, window, input);
        bound.tensor_ref(slot++, args, args.tensor_count() - 1, input);
        bound.tensor(slot++, args, variable && !primary ? window : work, 0, DataType::INT32, {1}, {1}, input);
        bound.tensor(slot++, args, work, lane ? 0 : extra, DataType::INT32, {lane ? 1u : 128u}, {1}, input);
        bound.tensor(slot++, args, work, primary ? extra : 0, DataType::UINT8, {primary ? PAIR_BYTES : 1u}, {1}, input);
        const auto count = variable ? size - 4 : (reuse && lane ? 40 : 0);
        bound.tensor(slot++, args, work, count, DataType::UINT32, {1}, {1}, input);
        bound.tensor_ref(slot, args, window + 1, input);
    }
}

template <bool Publish>
inline void launch_attention(const ChipTaskArgs &args, const std::vector<Tensor> &query) {
    constexpr unsigned Fields = sparse_attn_layout::FIELDS;
    constexpr unsigned HeadCores = sparse_attn_layout::HEAD_CORES;
    constexpr unsigned HeadGroups = Blocks / HeadCores;
    constexpr unsigned HeadBase = sparse_attn_layout::HEAD_GROUP_BASE;
    constexpr unsigned FirstPair = 16;
    static_assert(HeadBase + HeadGroups <= WSE_GROUP_COUNT);
    const auto device = rt_wse_device_id();
    // K216 supplies Query directly, so the host omits its Tensor slot.
    const bool graph_query = !query.empty();
    const unsigned stride = Fields - graph_query;
    const bool paged = args.tensor_count() == Blocks * (sparse_attn_layout::PAGED_FIELDS - graph_query) + 1;
    const unsigned placement_start = paged ? 5 : 1;
    const unsigned rank_start = placement_start + core_words(Blocks);
    const bool routed = graph_query && args.scalar_count() == rank_start + core_words(Blocks);
    if ((graph_query && query.size() != Blocks) || (!paged && args.tensor_count() != Blocks * stride) ||
        (!routed && args.scalar_count() != placement_start && args.scalar_count() != rank_start))
        throw std::invalid_argument("invalid Attention arguments");
    const unsigned group = args.scalar<unsigned>(0);
    if (group >= WSE_GROUP_COUNT) throw std::invalid_argument("invalid Attention Group ID");

    orchestration::NativeArguments expanded(paged ? Blocks * stride : 0);
    if (paged) {
        for (unsigned shard = 0; shard < 4; ++shard)
            bind_paged_fields(expanded, args, shard, graph_query);
    }
    const ChipTaskArgs &fields = paged ? expanded.value : args;

    std::vector<CoreTaskArgs> blocks(Blocks);
    std::vector<std::array<Tensor, Fields>> views(Blocks);
    std::vector<wse::GroupEndpoint> members;
    std::array<std::vector<wse::GroupEndpoint>, HeadGroups> heads;
    std::array<std::vector<wse::GroupEndpoint>, 8> pairs;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    if constexpr (Publish) launch.group_ids.push_back(group);
    for (unsigned head = 0; head < HeadGroups; ++head)
        launch.group_ids.push_back(HeadBase + head);
    for (unsigned index = 0; index < Blocks; ++index) {
        const unsigned shard = index / 20, local = index % 20, lane = local % HeadCores;
        const unsigned head = index / HeadCores;
        const unsigned owner = region_owner(shard, 3 * (local / 10) + (local / HeadCores) % 2 + 6 * lane);
        const auto core = physical_core_id(args, placement_start, index, owner);
        const unsigned token = index / 10;
        const uint64_t roles = paged ? args.scalar<uint64_t>(1 + shard) : 0;
        const bool active = roles & (1ull << local);
        if (active && (!lane || !(roles & (1ull << (local % 10 < 5 ? local + 5 : local - 5)))))
            throw std::invalid_argument("incomplete paged Attention pair");
        for (unsigned pe = 0; pe < 4; ++pe) {
            const wse::GroupEndpoint ep{device, core, pe};
            if constexpr (Publish) members.push_back(ep);
            heads[head].push_back(ep);
            if (active) pairs[token].push_back(ep);
        }
        for (unsigned field = 0; field < stride; ++field) {
            views[index][field] = fields.tensor(index * stride + field).ref();
            views[index][field].manual_dep = true;
        }
        auto &block = blocks[index];
        block.add_inout(views[index][0]);
        if (graph_query) {
            // K216 orders replicas by lane, then local head, then reticle.
            const auto rank = routed ? physical_core_id(args, rank_start, index, 0) :
                                       lane * HeadGroups + (local / HeadCores) * ReticleCount + shard;
            block.add_input(query.at(rank));
        }
        for (unsigned field = 1; field < stride; ++field)
            block.add_input(views[index][field]);
        const unsigned reduction = HeadBase + head;
        const unsigned publication = Publish ? group : reduction;
        block.add_scalar(reduction, publication | ((FirstPair + token) << 8));
        for (unsigned i = 0; i < HeadCores; ++i) {
            const auto &peer = fields.tensor((HeadCores * head + i) * stride).ref();
            block.add_scalar(peer.buffer.addr + peer.start_offset);
        }
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&block);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(Blocks);
    invocation.launch_spec.set_require_sync_start(true);
    if constexpr (Publish) orchestration::define_group(group, members, true);
    for (unsigned head = 0; head < HeadGroups; ++head)
        orchestration::define_group(HeadBase + head, heads[head]);
    for (unsigned token = 0; token < pairs.size(); ++token) {
        if (pairs[token].empty()) continue;
        orchestration::define_group(FirstPair + token, pairs[token], true);
        launch.group_ids.push_back(FirstPair + token);
    }
    orchestration::submit(sparse_attn::Kernel, invocation, launch);
}

template <bool Publish = true>
inline void deploy(const ChipTaskArgs &args) {
    launch_attention<Publish>(args, {});
}

inline void deploy_with_query(const ChipTaskArgs &args, const std::vector<Tensor> &query) {
    launch_attention<true>(args, query);
}
}  // namespace dsv41::sparse_attn
