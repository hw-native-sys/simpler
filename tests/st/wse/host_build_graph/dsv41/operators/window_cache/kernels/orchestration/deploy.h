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
#include "../../../../common/orchestration/composition.h"
#include <array>
#include <vector>

namespace dsv41::window_cache {
inline constexpr unsigned Tensors = 368, Kernel = 20, ReplicaKernel = 221;
inline bool receiver(unsigned core) { return core % 3 != 2; }
template <class Args>
inline Tensor view(const Args &args, unsigned index) {
    auto tensor = args.tensor(index).ref();
    tensor.manual_dep = true;
    return tensor;
}

inline orchestration::Tasks deploy_phase(
    orchestration::Composition &graph, const orchestration::RootViewArguments &args, bool replicas_phase,
    const orchestration::Tasks &incoming = {}
) {
    return graph.call(
        args,
        [&](const ChipTaskArgs &) {
            if (args.tensor_count() != Tensors ||
                (args.scalar_count() != 2 && args.scalar_count() != 17 && args.scalar_count() != 21))
                throw std::invalid_argument("invalid Window Cache stage views");
            const auto device = rt_wse_device_id();
            const unsigned group = args.scalar<unsigned>(1);
            if (group >= WSE_GROUP_COUNT) throw std::invalid_argument("invalid Window Cache Group");
            std::vector<CoreTaskArgs> computation(32), replicas(120);
            std::vector<std::array<Tensor, 4>> compute_views(32);
            std::vector<std::array<Tensor, 3>> replica_views(120);
            std::vector<wse::GroupEndpoint> members;
            WseLaunchSpec prepare, gather;
            prepare.thread_num = gather.thread_num = 4;
            gather.group_ids = {group};
            auto physical = [&](unsigned owner) {
                return physical_core_id(args, 2, owner, owner);
            };
            for (unsigned index = 0; index < 32; ++index) {
                const unsigned reticle = index / 8, local = index % 8, rank = 4 * local + reticle;
                auto &v = compute_views[rank];
                for (unsigned i = 0; i < 3; ++i)
                    v[i] = window_cache::view(args, 112 + i * 32 + index);
                v[3] = window_cache::view(args, index);
                auto &op = computation[rank];
                op.add_input(v[0], v[1], v[2]);
                op.add_inout(v[3]);
                op.add_scalar(rank, args.scalar<uint32_t>(0));
                const auto core = args.scalar_count() == 21 ?
                                      physical_core_id(args, 17, index, region_owner(reticle, 20 + local)) :
                                      physical(region_owner(reticle, 20 + local));
                prepare.placement.emplace_back(core);
                prepare.block_args.push_back(&op);
            }
            for (unsigned slot = 0; slot < 120; ++slot) {
                const unsigned reticle = slot / LogicalCoresPerRegion, local = slot % LogicalCoresPerRegion;
                const auto core = physical(slot);
                const unsigned receiver_idx = reticle * 20 + 2 * (local / 3) + (local % 3 == 1);
                for (unsigned pe = 0; pe < 4; ++pe)
                    members.push_back({device, core, pe});
                auto &v = replica_views[slot];
                v[0] = window_cache::view(args, 32 + receiver_idx);
                v[1] = window_cache::view(args, 208 + receiver_idx);
                v[2] = window_cache::view(args, 288 + receiver_idx);
                auto &op = replicas[slot];
                op.add_inout(v[0]);
                op.add_input(v[1], v[2]);
                op.add_scalar(group, window_cache::receiver(local));
                gather.placement.emplace_back(core);
                gather.block_args.push_back(&op);
            }
            CoreTaskArgs compute, replicate;
            compute.launch_spec.set_block_num(computation.size());
            replicate.launch_spec.set_block_num(replicas.size());
            replicate.launch_spec.set_require_sync_start(true);
            orchestration::define_group(group, members, true);
            if (replicas_phase) orchestration::submit(ReplicaKernel, replicate, gather);
            else orchestration::submit(Kernel, compute, prepare);
        },
        incoming
    );
}

}  // namespace dsv41::window_cache
