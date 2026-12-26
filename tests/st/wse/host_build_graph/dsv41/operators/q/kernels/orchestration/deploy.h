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
#include "../../../../common/indexer_exchange.h"

namespace dsv41::q {
inline constexpr unsigned Fields = 3, Scalars = 3 + CoreListWords;

inline void submit(const ChipTaskArgs &a) {
    const auto count = a.scalar<unsigned>(0), stage = a.scalar<unsigned>(1);
    const bool rendezvous = a.scalar_count() == Scalars + 6;
    if (count > 30 || (stage != 1 && stage != 2) || a.tensor_count() != count * Fields ||
        (!rendezvous && a.scalar_count() != Scalars) || (rendezvous && (stage != 2 || count != 30)))
        throw std::invalid_argument("invalid Q projection or postprocessing arguments");
    if (!count) return;
    const CoreList cores(a, 3);
    std::array<CoreTaskArgs, 30> blocks;
    std::array<std::array<Tensor, Fields>, 30> views;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    unsigned command = stage, receivers = 0;
    if (rendezvous) {
        const auto id = a.scalar<unsigned>(Scalars);
        receivers = a.scalar<unsigned>(Scalars + 5);
        if (receivers >> 30 || id >= 8) throw std::invalid_argument("invalid Indexer Post Group");
        std::vector<wse::GroupEndpoint> members;
        for (unsigned child = 0; child < 4; ++child)
            for (unsigned core = 0; core < 30; ++core)
                for (unsigned pe = 0; pe < 4; ++pe)
                    members.push_back({a.scalar<unsigned>(Scalars + 1 + child), core, pe});
        orchestration::define_group(id, members, true);
        launch.group_ids = {id};
        command |= (id + 1) << 8;
    }
    for (unsigned i = 0; i < count; ++i) {
        auto &v = views[i];
        for (unsigned f = 0; f < Fields; ++f) {
            v[f] = a.tensor(Fields * i + f).ref();
            v[f].manual_dep = true;
        }
        blocks[i].add_inout(v[0]);
        blocks[i].add_input(v[1]);
        blocks[i].add_input(v[2]);
        // An inactive stripe binds only its counter as the output and still sends QB shards.
        const bool send_only = rendezvous && !(receivers & (1u << cores.core_at(i)));
        blocks[i].add_scalar(send_only ? command + 1 : command);
        launch.placement.emplace_back(cores.core_at(i));
        launch.block_args.push_back(&blocks[i]);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(count);
    invocation.launch_spec.set_require_sync_start(rendezvous);
    orchestration::submit(a.scalar<unsigned>(2), invocation, launch);
}

inline orchestration::Tasks
deploy(orchestration::Composition &graph, const ChipTaskArgs &args, const orchestration::Tasks &incoming = {}) {
    if (!args.scalar<unsigned>(0)) {
        submit(args);
        return {};
    }
    return graph.call(args, submit, incoming);
}
struct Route {
    const ChipTaskArgs &qr;
    const ChipTaskArgs &projection;
    const ChipTaskArgs &rope;
    const ChipTaskArgs &post;
    const ChipTaskArgs &latent;
    const ChipTaskArgs &weight;
};

inline orchestration::Tasks
deploy(orchestration::Composition &graph, const Route &route, const orchestration::Tasks &incoming = {}) {
    auto ready = indexer_exchange::deploy(graph, route.qr, incoming);
    if (route.projection.scalar_count() && route.projection.scalar<unsigned>(0))
        ready = deploy(graph, route.projection, ready);
    ready = indexer_exchange::deploy(graph, route.rope, ready);
    if (route.post.scalar_count() && route.post.scalar<unsigned>(0)) ready = deploy(graph, route.post, ready);
    ready = indexer_exchange::deploy(graph, route.latent, ready);
    return indexer_exchange::deploy(graph, route.weight, ready);
}
}  // namespace dsv41::q
