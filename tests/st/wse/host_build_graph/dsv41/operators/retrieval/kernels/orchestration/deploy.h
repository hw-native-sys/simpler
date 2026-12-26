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

namespace dsv41::retrieval {
inline constexpr unsigned Kernel = 138;
inline constexpr unsigned TensorCount = Blocks * Fields;
inline constexpr unsigned Scalars = CoreListWords + 4;
inline constexpr unsigned BoundArgs = TensorCount + Scalars;

template <bool Layer>
inline void submit_scan(const ChipTaskArgs &args) {
    if (args.tensor_count() != TensorCount || args.scalar_count() != Scalars)
        throw std::invalid_argument("Scan argument count differs from its Block table");
    const CoreList row(args, 0);
    std::array<CoreTaskArgs, Blocks> tasks;
    std::array<std::array<Tensor, Fields>, Blocks> views;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    const auto device = rt_wse_device_id();
    for (unsigned token = 0; token < 2; ++token) {
        std::vector<wse::GroupEndpoint> members;
        for (unsigned s = 0; s < Stripes; ++s) {
            const unsigned block = Stripes * token + s;
            const auto core = row.core_at(block);
            for (unsigned pe = 0; pe < 4; ++pe)
                members.push_back({device, core, pe});
            auto &v = views[block];
            for (unsigned f = 0; f < Fields; ++f) {
                v[f] = args.tensor(Fields * block + f).ref();
                v[f].manual_dep = true;
            }
            tasks[block].add_inout(v[0]);
            for (unsigned f = 1; f < Fields; ++f)
                tasks[block].add_input(v[f]);
            tasks[block].add_scalar(token | (LayerGroup << 1));
            launch.placement.emplace_back(core);
            launch.block_args.push_back(&tasks[block]);
        }
        orchestration::define_group(token, members);
        launch.group_ids.push_back(token);
    }
    std::vector<wse::GroupEndpoint> die_members;
    for (unsigned c = 0; c < 4; ++c) {
        const auto d = args.scalar<unsigned>(CoreListWords + c);
        for (unsigned core = 0; core < Blocks; ++core)
            for (unsigned pe = 0; pe < 4; ++pe)
                die_members.push_back({d, core, pe});
    }
    orchestration::define_group(LayerGroup, die_members, true);
    launch.group_ids.push_back(LayerGroup);
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(Blocks);
    invocation.launch_spec.set_require_sync_start(true);
    orchestration::submit(Kernel, invocation, launch);
}

inline orchestration::Tasks
deploy(orchestration::Composition &graph, const ChipTaskArgs &args, const orchestration::Tasks &incoming = {}) {
    return graph.call(args, submit_scan<false>, incoming);
}

inline orchestration::Tasks
deploy_layer(orchestration::Composition &graph, const ChipTaskArgs &args, const orchestration::Tasks &incoming) {
    return graph.call(args, submit_scan<true>, incoming);
}
}  // namespace dsv41::retrieval
