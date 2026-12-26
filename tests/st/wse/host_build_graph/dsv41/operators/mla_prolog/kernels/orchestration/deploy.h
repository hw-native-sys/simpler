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
#include "../../../../common/core_placement.h"
#include "../../../../common/orchestration/native_arguments.h"
#include "../../../hc_qa/kernels/orchestration/deploy.h"
#include "../../../qa_norm/kernels/orchestration/deploy.h"
#include "../../../window_qkv/kernels/orchestration/deploy.h"
#include "../../../window_cache/kernels/orchestration/deploy.h"
namespace dsv41::mla_prolog {
inline void delivery(const ChipTaskArgs &args, unsigned kernel) {
    const bool qr = kernel == 226;
    const unsigned receivers = qr ? 16 : kernel == 229 ? 10 : 20;
    const unsigned count = qr ? 20 : 30;
    const unsigned rows = qr ? 4 : kernel == 229 ? 2 : 0;
    if (args.tensor_count() != static_cast<int>(receivers + count) ||
        args.scalar_count() != static_cast<int>(6 + CoreListWords * rows))
        throw std::invalid_argument("invalid MLA delivery arguments");
    const unsigned child = args.scalar<unsigned>(0), group = args.scalar<unsigned>(1);
    if (child >= 4 || group >= 8 || args.scalar<unsigned>(2 + child) != rt_wse_device_id())
        throw std::invalid_argument("invalid MLA delivery Device or Group");
    std::vector<wse::GroupEndpoint> members;
    for (unsigned owner = 0; owner < (qr ? 80u : 120u); ++owner) {
        const unsigned device = owner % 4;
        const unsigned core = qr ? CoreList(args, 6 + CoreListWords * device).core_at(owner / 4) : owner / 4;
        for (unsigned pe = 0; pe < 4; ++pe)
            members.push_back({args.scalar<unsigned>(2 + device), core, pe});
    }
    orchestration::define_group(group, members, true);
    std::array<CoreTaskArgs, 30> blocks;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {group};
    std::array<std::array<Tensor, 2>, 30> views;
    for (unsigned core = 0; core < count; ++core) {
        const unsigned owner = kernel == 216 ? 30 * child + core : 4 * core + child;
        const unsigned physical = kernel == 216 ? core :
                                  core < 20     ? CoreList(args, qr ? 6 + CoreListWords * child : 6).core_at(core) :
                                                  CoreList(args, 6 + CoreListWords).core_at(core - 20);
        const unsigned index = kernel == 216 ? 2 * (core / 3) + (core % 3 == 1) : core % receivers;
        auto &v = views[core];
        // Sender-only Blocks use the same signature. Delivery reads only the local plan in slot 1.
        v[0] = args.tensor(index).ref();
        v[1] = args.tensor(receivers + core).ref();
        v[0].manual_dep = v[1].manual_dep = true;
        blocks[core].add_inout(v[0]);
        blocks[core].add_input(v[1]);
        blocks[core].add_scalar(owner, group);
        launch.placement.emplace_back(physical);
        launch.block_args.push_back(&blocks[core]);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(count);
    invocation.launch_spec.set_require_sync_start(true);
    orchestration::submit(kernel, invocation, launch);
}
inline void deploy_hidden(const ChipTaskArgs &args) { delivery(args, 229); }
inline void deploy_qr(const ChipTaskArgs &args) { delivery(args, 226); }
inline void deploy_query(const ChipTaskArgs &args) { delivery(args, 216); }
}  // namespace dsv41::mla_prolog

namespace dsv41::mla_prolog {
struct Arguments {
    const ChipTaskArgs &hc, &qa, &qkv, &cache, &hidden, &qr, &query;
};
inline orchestration::Tasks
deploy(orchestration::Composition &graph, const Arguments &args, const orchestration::Tasks &dependencies = {}) {
    const auto norm = graph.call(args.hc, hc_qa::deploy_norm, dependencies);
    const auto delivered = graph.call(args.hidden, deploy_hidden, norm);
    const auto front = graph.call(args.hc, hc_qa::deploy_projection, delivered);
    const auto qa_tasks = graph.call(args.qa, qa_norm::deploy, front);
    const auto kv = graph.call(args.qkv, window_qkv::deploy_kv, delivered);
    const auto cache_prepared = graph.call(args.cache, window_cache::deploy_prepare, kv);
    const auto qr_tasks = graph.call(args.qr, deploy_qr, qa_tasks);
    const auto q = graph.call(args.qkv, window_qkv::deploy_query, qr_tasks);
    const auto query_tasks = graph.call(args.query, deploy_query, q);
    const auto window = graph.call(args.cache, window_cache::deploy_replicas, cache_prepared);
    return orchestration::joined(query_tasks, window);
}
}  // namespace dsv41::mla_prolog
