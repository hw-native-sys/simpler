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

namespace dsv41::hc_qa {
inline constexpr unsigned Owners = 80, Tensors = 4 * Owners, Projection = 1, Norm = 201;

inline orchestration::Tasks deploy_phase(
    orchestration::Composition &graph, const orchestration::RootViewArguments &args, bool normalizing,
    const orchestration::Tasks &incoming = {}
) {
    return graph.call(
        args,
        [&](const ChipTaskArgs &) {
            if (args.tensor_count() != Tensors || (args.scalar_count() != 3 && args.scalar_count() != 3 + Owners / 8))
                throw std::invalid_argument("invalid HC QA stage views");
            const auto device = rt_wse_device_id();
            const auto group = args.scalar<unsigned>(0), mask = args.scalar<unsigned>(2);
            if (group >= WSE_GROUP_COUNT || mask & ~3u) throw std::invalid_argument("invalid HC QA Group or mask");
            std::vector<CoreTaskArgs> norms(Owners), projections(Owners);
            std::vector<std::array<Tensor, 4>> views(Owners);
            std::vector<wse::GroupEndpoint> members;
            WseLaunchSpec norm, projection;
            norm.thread_num = projection.thread_num = 4;
            norm.group_ids = projection.group_ids = {group};
            for (unsigned rank = 0; rank < Owners; ++rank) {
                const unsigned core = physical_core_id(args, 3, rank, interleaved_owner(rank));
                for (unsigned pe = 0; pe < 4; ++pe)
                    members.push_back({device, core, pe});
                auto &v = views[rank];
                v[0] = args.tensor(rank).ref();
                v[1] = args.tensor(Owners + rank).ref();
                v[2] = args.tensor(2 * Owners + 2 * rank).ref();
                v[3] = args.tensor(2 * Owners + 2 * rank + 1).ref();
                for (auto &field : v)
                    field.manual_dep = true;
                norms[rank].add_inout(v[0]);
                projections[rank].add_inout(v[0]);
                projections[rank].add_input(v[1]);
                norms[rank].add_input(v[1], v[2], v[3]);
                projections[rank].add_scalar(rank, device, group);
                norms[rank].add_scalar(rank, device, group, args.scalar<uint32_t>(1), mask);
                norm.placement.emplace_back(core);
                norm.block_args.push_back(&norms[rank]);
                projection.placement.emplace_back(core);
                projection.block_args.push_back(&projections[rank]);
            }
            orchestration::define_group(group, members, true);
            CoreTaskArgs normalize_args, project_args;
            normalize_args.launch_spec.set_block_num(Owners);
            project_args.launch_spec.set_block_num(Owners);
            normalize_args.launch_spec.set_require_sync_start(true);
            project_args.launch_spec.set_require_sync_start(true);
            if (normalizing) orchestration::submit(Norm, normalize_args, norm);
            else orchestration::submit(Projection, project_args, projection);
        },
        incoming
    );
}

}  // namespace dsv41::hc_qa
