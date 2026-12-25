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

#include "../../../../common/core_map.h"
#include "../../../../common/orchestration/composition.h"
#include "layout.h"

namespace dsv41::retrieval {
inline constexpr unsigned Kernel = 138;
inline constexpr unsigned TensorCount = Blocks * Fields;

inline orchestration::Tasks deploy(
    orchestration::Composition &graph, const orchestration::RootViewArguments &args,
    const orchestration::Tasks &incoming = {}, bool layer = false
) {
    constexpr unsigned TokenCount = 8, CoreCount = TokenCount * Stripes, FirstGroup = 8;
    if (args.tensor_count() != CoreCount * Fields || (args.scalar_count() != 0 && args.scalar_count() != CoreCount / 8))
        throw std::invalid_argument("invalid Scan stage views");
    const auto device = rt_wse_device_id();
    std::vector<CoreTaskArgs> tasks(CoreCount);
    std::vector<std::array<Tensor, Fields>> views(CoreCount);
    std::array<std::vector<wse::GroupEndpoint>, TokenCount> groups;
    std::vector<wse::GroupEndpoint> layer_members;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    for (unsigned token = 0; token < TokenCount; ++token) {
        const unsigned group = FirstGroup + token;
        launch.group_ids.push_back(group);
        for (unsigned stripe = 0; stripe < Stripes; ++stripe) {
            const unsigned block = token * Stripes + stripe;
            const unsigned owner = (token / 2) * 30 + 3 * (token % 2) + stripe / 5 + 6 * (stripe % 5);
            const auto core = physical_core_id(args, 0, block, owner);
            for (unsigned pe = 0; pe < 4; ++pe)
                groups[token].push_back({device, core, pe});
            auto &v = views[block];
            auto &task = tasks[block];
            for (unsigned f = 0; f < Fields; ++f) {
                v[f] = args.tensor(Fields * block + f).ref();
                v[f].manual_dep = true;
            }
            task.add_inout(v[0]);
            for (unsigned f = 1; f < Fields; ++f)
                task.add_input(v[f]);
            task.add_scalar(group | (layer ? DirectLayerGroup << 8 : 0));
            launch.placement.emplace_back(core);
            launch.block_args.push_back(&task);
        }
        if (layer) layer_members.insert(layer_members.end(), groups[token].begin(), groups[token].end());
    }
    if (layer) launch.group_ids.push_back(DirectLayerGroup);
    return graph.call(
        args,
        [&](const ChipTaskArgs &) {
            for (unsigned t = 0; t < TokenCount; ++t)
                orchestration::define_group(FirstGroup + t, groups[t]);
            if (layer) orchestration::define_group(DirectLayerGroup, layer_members, true);
            CoreTaskArgs invocation;
            invocation.launch_spec.set_block_num(CoreCount);
            invocation.launch_spec.set_require_sync_start(true);
            orchestration::submit(Kernel, invocation, launch);
        },
        incoming
    );
}
}  // namespace dsv41::retrieval
