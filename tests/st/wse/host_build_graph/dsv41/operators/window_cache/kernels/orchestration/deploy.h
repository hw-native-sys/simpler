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
#include "../../../../common/orchestration/collective_plan.h"
#include "layout.h"
#include <array>
#include <vector>

namespace dsv41::window_cache {
inline constexpr unsigned Tensors = 408, Kernel = 20, ReplicaKernel = 221;
inline bool receiver(unsigned core) { return core % 3 != 2; }
inline Tensor view(const ChipTaskArgs &args, unsigned index) {
    auto tensor = args.tensor(index).ref();
    tensor.manual_dep = true;
    return tensor;
}

inline void validate(const ChipTaskArgs &args) {
    if (args.tensor_count() != Tensors || args.scalar_count() != 22 || args.scalar<unsigned>(21) == 0 ||
        args.scalar<unsigned>(21) > 8 || args.scalar<unsigned>(1) >= WSE_GROUP_COUNT)
        throw std::invalid_argument("invalid Window Cache arguments");
}

inline void deploy_compute(const ChipTaskArgs &args) {
    validate(args);
    std::vector<CoreTaskArgs> computation(32);
    std::vector<std::array<Tensor, 4>> compute_views(32);
    WseLaunchSpec prepare;
    prepare.thread_num = 4;
    for (unsigned index = 0; index < 32; ++index) {
        const unsigned reticle = index / 8, local = index % 8, rank = 4 * local + reticle;
        auto &v = compute_views[rank];
        for (unsigned i = 0; i < 3; ++i)
            v[i] = window_cache::view(args, 232 + i * 32 + index);
        v[3] = window_cache::view(args, index);
        auto &op = computation[rank];
        op.add_input(v[0], v[1], v[2]);
        op.add_inout(v[3]);
        op.add_scalar(rank, args.scalar<uint32_t>(0), args.scalar<unsigned>(21));
        const auto core = physical_core_id(args, 17, index, region_owner(reticle, 20 + local));
        prepare.placement.emplace_back(core);
        prepare.block_args.push_back(&op);
    }
    CoreTaskArgs compute;
    compute.launch_spec.set_block_num(computation.size());
    orchestration::submit(Kernel, compute, prepare);
}

inline void prepare_exchange(const ChipTaskArgs &args) {
    validate(args);
    const auto device = rt_wse_device_id();
    const unsigned active = 4 * args.scalar<unsigned>(21);
    std::array<ReplicaScratch *, 120> scratch;
    std::array<uint32_t, 120> offsets{};
    wse::CollectiveGroup<120> group;
    std::array<bool, 144> used{};
    for (unsigned rank = 0; rank < 120; ++rank) {
        const auto core = physical_core_id(args, 2, rank, rank);
        if (core >= used.size() || used[core]) throw std::invalid_argument("invalid Window Cache Core");
        used[core] = true;
        group.members[rank] = {device, core};
        auto &workspace = args.tensor(112 + rank).ref();
        const auto local = rt_wse_local_sram(core);
        if (workspace.dtype != DataType::UINT8 || !workspace.is_contiguous)
            throw std::invalid_argument("invalid Window Cache workspace");
        const uint64_t start = workspace.buffer.addr + workspace.start_offset;
        offsets[rank] = orchestration::frame_offset(
            local.base, local.bytes, start, workspace.nbytes(), sizeof(ReplicaScratch), alignof(ReplicaScratch)
        );
        scratch[rank] = reinterpret_cast<ReplicaScratch *>(start);
        if (receiver(rank)) {
            const auto index = rank / 3 * 2 + rank % 3;
            const auto &window = args.tensor(32 + index).ref();
            const auto &slots = args.tensor(328 + index).ref();
            if (window.dtype != DataType::UINT8 || !window.is_contiguous || window.nbytes() != 256 * 544 ||
                slots.dtype != DataType::UINT32 || !slots.is_contiguous || slots.nbytes() != 32)
                throw std::invalid_argument("invalid Window Cache receiver buffers");
            const auto base = orchestration::frame_offset(
                local.base, local.bytes, window.buffer.addr + window.start_offset, window.nbytes(), 256 * 544, 4
            );
            const auto table = orchestration::frame_offset(
                local.base, local.bytes, slots.buffer.addr + 4 * slots.start_offset, slots.nbytes(), 32, 4
            );
            if (wse::detail::overlaps(offsets[rank], workspace.nbytes(), base, window.nbytes()) ||
                wse::detail::overlaps(offsets[rank], workspace.nbytes(), table, slots.nbytes()) ||
                wse::detail::overlaps(base, window.nbytes(), table, slots.nbytes()))
                throw std::invalid_argument("overlapping Window Cache receive buffers");
        }
    }
    for (unsigned rank = 0; rank < 120; ++rank) {
        auto &state = *scratch[rank];
        state.group = group;
        state.group.local_rank = rank;
        state.count = 0;
        state.receive = {offsets[rank], 0};
    }
    std::array<bool, 120> assigned{};
    for (unsigned source = 0; source < active; ++source) {
        const unsigned index = (source % 4) * 8 + source / 4;
        const auto core = physical_core_id(args, 17, index, region_owner(source % 4, 20 + source / 4));
        unsigned rank = 0;
        while (rank < 120 && group.members[rank].core_id != core)
            ++rank;
        if (rank == 120 || assigned[rank]) throw std::invalid_argument("invalid Window Cache shard placement");
        assigned[rank] = true;
        const auto &shard = args.tensor(index).ref();
        const auto local = rt_wse_local_sram(core);
        const auto read = orchestration::frame_offset(
            local.base, local.bytes, shard.buffer.addr + shard.start_offset, shard.nbytes(), 136, 4
        );
        if (shard.dtype != DataType::UINT8 || !shard.is_contiguous || shard.nbytes() != 136 ||
            wse::detail::overlaps(read, 136, offsets[rank], args.tensor(112 + rank).ref().nbytes()))
            throw std::invalid_argument("invalid Window Cache shard");
        auto &sender = *scratch[rank];
        // The unique logical source owns exactly one 136-byte staging row on every receiver.
        for (unsigned dst = 0; dst < 120; ++dst) {
            if (!receiver(dst)) continue;
            auto &target = *scratch[dst];
            const auto output = offsets[dst] + offsetof(ReplicaScratch, staging) + 136 * source;
            if (sender.count >= sender.sends.size() || output + 136 > offsets[dst] + offsetof(ReplicaScratch, group))
                throw std::invalid_argument("Window Cache staging capacity");
            sender.sends[sender.count++] = {
                dst, read, static_cast<uint32_t>(output), 136, target.receive.notify_offset
            };
            if (rank != dst) target.receive.remote_bytes += 136;
        }
    }
}

inline void submit_replicas(const ChipTaskArgs &args) {
    const auto device = rt_wse_device_id();
    const auto group = args.scalar<unsigned>(1);
    std::vector<CoreTaskArgs> replicas(120);
    std::vector<std::array<Tensor, 4>> views(120);
    std::vector<wse::GroupEndpoint> members;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {group};
    for (unsigned rank = 0; rank < 120; ++rank) {
        const auto core = physical_core_id(args, 2, rank, rank);
        for (unsigned pe = 0; pe < 4; ++pe)
            members.push_back({device, core, pe});
        const auto index = rank / 3 * 2 + unsigned(rank % 3 == 1);
        auto &v = views[rank];
        v[0] = view(args, 32 + index);
        v[1] = view(args, 328 + index);
        v[2] = view(args, 0);
        v[3] = view(args, 112 + rank);
        const auto *state = reinterpret_cast<const ReplicaScratch *>(v[3].buffer.addr + v[3].start_offset);
        if (state->count) {
            for (unsigned i = 0; i < 32; ++i)
                if (core == physical_core_id(args, 17, i, region_owner(i / 8, 20 + i % 8))) v[2] = view(args, i);
        }
        auto &op = replicas[rank];
        op.add_inout(v[0]);
        op.add_input(v[1], v[2]);
        op.add_inout(v[3]);
        op.add_scalar(group, receiver(rank) ? 1u : 0u, args.scalar<unsigned>(21));
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&op);
    }
    CoreTaskArgs replicate;
    replicate.launch_spec.set_block_num(replicas.size());
    replicate.launch_spec.set_require_sync_start(true);
    orchestration::define_group(group, members, true);
    orchestration::submit(ReplicaKernel, replicate, launch);
}

inline void deploy_replicas(const ChipTaskArgs &args) {
    prepare_exchange(args);
    submit_replicas(args);
}
}  // namespace dsv41::window_cache
