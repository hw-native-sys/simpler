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
#include "../../../../common/core_map.h"
#include "../../../../common/orchestration/native_arguments.h"
#include "../../../hc_qa/kernels/orchestration/deploy.h"
#include "../../../qa_norm/kernels/orchestration/deploy.h"
#include "../../../window_qkv/kernels/orchestration/deploy.h"
#include "../../../window_cache/kernels/orchestration/deploy.h"
#include <array>
#include <vector>
namespace dsv41::mla_prolog {
inline orchestration::Tasks deploy_delivery(
    orchestration::Composition &graph, const orchestration::RootViewArguments &args, unsigned kernel,
    const orchestration::Tasks &incoming
) {
    const bool qr = kernel == 226;
    const unsigned per_shard_recv = qr ? 16 : 20, total_recv = 4 * per_shard_recv;
    const unsigned per_shard_count = qr ? 20 : 30, total_count = 4 * per_shard_count;
    const auto device = rt_wse_device_id();
    if (args.tensor_count() != 2 * total_recv ||
        (args.scalar_count() != 1 && args.scalar_count() != 1 + (total_count + 7) / 8))
        throw std::invalid_argument("invalid direct MLA delivery arguments");
    const auto group = args.scalar<unsigned>(0);
    if (group >= WSE_GROUP_COUNT) throw std::invalid_argument("invalid direct MLA delivery Group");
    std::vector<wse::GroupEndpoint> members;
    std::vector<CoreTaskArgs> blocks(total_count);
    std::vector<std::array<Tensor, 2>> views(total_count);
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {group};
    for (unsigned block_id = 0; block_id < total_count; ++block_id) {
        const unsigned reticle = block_id / per_shard_count, local = block_id % per_shard_count;
        const unsigned owner = qr ? 4 * local + reticle : region_owner(reticle, local);
        const unsigned index = qr ? local % per_shard_recv : 2 * (local / 3) + (local % 3 == 1);
        const unsigned tensor_index = 4 * index + reticle;
        const auto core = physical_core_id(args, 1, block_id, region_owner(reticle, local));
        for (unsigned pe = 0; pe < 4; ++pe)
            members.push_back({device, core, pe});
        auto &v = views[block_id];
        v[0] = args.tensor(tensor_index).ref();
        v[1] = args.tensor(total_recv + tensor_index).ref();
        v[0].manual_dep = v[1].manual_dep = true;
        auto &block = blocks[block_id];
        block.add_inout(v[0]);
        block.add_input(v[1]);
        block.add_scalar(owner, group);
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&block);
    }
    return graph.call(
        args,
        [&](const ChipTaskArgs &) {
            orchestration::define_group(group, members, true);
            CoreTaskArgs launch_args;
            launch_args.launch_spec.set_block_num(blocks.size());
            launch_args.launch_spec.set_require_sync_start(true);
            orchestration::submit(kernel, launch_args, launch);
        },
        incoming
    );
}

inline orchestration::Tasks deploy_hidden(
    orchestration::Composition &graph, const orchestration::RootViewArguments &args,
    const orchestration::Tasks &incoming
) {
    // K229 launches on the 40 KV receivers and joins the same KV Group as K18.
    // QA Cores keep the K201 NORM shards in SRAM and stay outside this Group.
    constexpr unsigned receivers = 40;
    const auto device = rt_wse_device_id();
    if (args.tensor_count() != 2 * receivers ||
        (args.scalar_count() != 1 && args.scalar_count() != 1 + (receivers + 7) / 8))
        throw std::invalid_argument("invalid direct MLA hidden delivery arguments");
    const auto group = args.scalar<unsigned>(0);
    if (group >= WSE_GROUP_COUNT) throw std::invalid_argument("invalid direct MLA hidden delivery Group");
    std::vector<wse::GroupEndpoint> members;
    std::vector<CoreTaskArgs> blocks(receivers);
    std::vector<std::array<Tensor, 2>> views(receivers);
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {group};
    for (unsigned rank = 0; rank < receivers; ++rank) {
        const auto core = physical_core_id(args, 1, rank, region_owner(rank % ReticleCount, 20 + rank / ReticleCount));
        for (unsigned pe = 0; pe < 4; ++pe)
            members.push_back({device, core, pe});
        auto &v = views[rank];
        v[0] = args.tensor(rank).ref();
        v[1] = args.tensor(receivers + rank).ref();
        v[0].manual_dep = v[1].manual_dep = true;
        auto &block = blocks[rank];
        block.add_inout(v[0]);
        block.add_input(v[1]);
        block.add_scalar(group);
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&block);
    }
    return graph.call(
        args,
        [&](const ChipTaskArgs &) {
            orchestration::define_group(group, members, true);
            CoreTaskArgs launch_args;
            launch_args.launch_spec.set_block_num(blocks.size());
            launch_args.launch_spec.set_require_sync_start(true);
            orchestration::submit(229, launch_args, launch);
        },
        incoming
    );
}

inline orchestration::Tasks deploy(
    orchestration::Composition &graph, const orchestration::RootViewArguments &hc,
    const orchestration::RootViewArguments &qa, const orchestration::RootViewArguments &qkv,
    const orchestration::RootViewArguments &cache, const orchestration::RootViewArguments &hidden,
    const orchestration::RootViewArguments &qr, const orchestration::RootViewArguments &query,
    const orchestration::Tasks &incoming = {}
) {
    const auto norm = hc_qa::deploy_phase(graph, hc, true, incoming);
    const auto delivered = deploy_hidden(graph, hidden, norm);
    // K1 reads local CUBE_A/CUBE_AS from K201 and does not consume the gathered Hidden.
    const auto front = hc_qa::deploy_phase(graph, hc, false, norm);
    const auto normalized = graph.call(qa, qa_norm::deploy, front);
    const auto kv = window_qkv::deploy_phase(graph, qkv, false, delivered);
    const auto cached = window_cache::deploy_phase(graph, cache, false, kv);
    const auto qr_ready = deploy_delivery(graph, qr, 226, normalized);
    const auto q = window_qkv::deploy_phase(graph, qkv, true, qr_ready);
    const auto query_ready = deploy_delivery(graph, query, 216, q);
    const auto window_ready = window_cache::deploy_phase(graph, cache, true, cached);
    return orchestration::joined(query_ready, window_ready);
}
}  // namespace dsv41::mla_prolog
