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

#include "../../../../common/core_placement.h"
#include "../../../../common/orchestration/composition.h"
#include "../../../../common/orchestration/native_arguments.h"
#include "layout.h"

namespace dsv41::sparse_attn {
inline constexpr unsigned Kernel = 134;
inline constexpr unsigned BoundScalars = 6 + 4 * CoreListWords;
inline constexpr unsigned BoundArgs = 20 * sparse_attn_layout::FIELDS + BoundScalars;
inline constexpr unsigned PagedTensors = 20 * sparse_attn_layout::PAGED_FIELDS + 1;
inline constexpr unsigned PagedScalars = BoundScalars + 1;
using AttentionFields = std::array<std::array<Tensor, sparse_attn_layout::FIELDS>, 20>;
inline void submit_attention(
    AttentionFields &fields, const std::array<std::array<unsigned, 20>, 4> &cores,
    const std::array<unsigned, 4> &devices, unsigned child, unsigned group, uint64_t roles, bool publish
) {
    std::array<CoreTaskArgs, 20> tasks;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    std::vector<wse::GroupEndpoint> members;
    if (publish) {
        // WO reads roots from all four Devices. Its publication Group spans every attention Block.
        for (unsigned device = 0; device < 4; ++device)
            for (const auto core : cores[device])
                for (unsigned pe = 0; pe < 4; ++pe)
                    members.push_back({devices[device], core, pe});
        orchestration::define_group(group, members, true);
        launch.group_ids.push_back(group);
    }
    // Standalone callers supply the first local ID. Composed layers reserve IDs 0-7.
    constexpr unsigned head_cores = sparse_attn_layout::HEAD_CORES;
    const unsigned head_base = publish ? sparse_attn_layout::HEAD_GROUP_BASE : group;
    for (unsigned head = 0; head < 4; ++head) {
        members.clear();
        for (unsigned lane = 0; lane < head_cores; ++lane) {
            const auto core = cores[child][head_cores * head + lane];
            for (unsigned pe = 0; pe < 4; ++pe)
                members.push_back({devices[child], core, pe});
        }
        orchestration::define_group(head_base + head, members);
        launch.group_ids.push_back(head_base + head);
    }
    for (unsigned token = 0; token < 2; ++token) {
        members.clear();
        for (unsigned local = 10 * token; local < 10 * (token + 1); ++local) {
            if (!(roles & (1ull << local))) continue;
            if (local % 5 == 0 || !(roles & (1ull << (local % 10 < 5 ? local + 5 : local - 5))))
                throw std::invalid_argument("incomplete cache delivery pair");
            for (unsigned pe = 0; pe < 4; ++pe)
                members.push_back({devices[child], cores[child][local], pe});
        }
        if (!members.empty()) {
            const auto id = sparse_attn_layout::PAIR_GROUP + token;
            orchestration::define_group(id, members, true);
            launch.group_ids.push_back(id);
        }
    }
    for (unsigned local = 0; local < 20; ++local) {
        for (auto &view : fields[local])
            view.manual_dep = true;
        tasks[local].add_inout(fields[local][0]);
        for (unsigned field = 1; field < sparse_attn_layout::FIELDS; ++field)
            tasks[local].add_input(fields[local][field]);
        const unsigned head = local / head_cores;
        const unsigned reduction = head_base + head;
        tasks[local].add_scalar(reduction, publish ? group : reduction);
        for (unsigned lane = 0; lane < head_cores; ++lane) {
            const auto &peer = fields[head_cores * head + lane][0];
            tasks[local].add_scalar(peer.buffer.addr + peer.start_offset);
        }
        launch.placement.emplace_back(cores[child][local]);
        launch.block_args.push_back(&tasks[local]);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(20);
    invocation.launch_spec.set_require_sync_start(true);
    orchestration::submit(Kernel, invocation, launch);
}
template <bool Publish>
inline void deploy_bound(const ChipTaskArgs &args) {
    if (args.tensor_count() != 20 * sparse_attn_layout::FIELDS ||
        (args.scalar_count() != BoundScalars && args.scalar_count() != PagedScalars))
        throw std::invalid_argument("invalid attention arguments");
    const uint64_t roles = args.scalar_count() == PagedScalars ? args.scalar<uint64_t>(BoundScalars) : 0;
    const unsigned child = args.scalar<unsigned>(0), group = args.scalar<unsigned>(1);
    if (child >= 4 || group >= 8 || args.scalar<unsigned>(2 + child) != rt_wse_device_id()) __builtin_trap();
    std::array<unsigned, 4> devices;
    std::array<std::array<unsigned, 20>, 4> cores;
    for (unsigned device = 0; device < 4; ++device) {
        devices[device] = args.scalar<unsigned>(2 + device);
        const CoreList row(args, 6 + CoreListWords * device);
        for (unsigned local = 0; local < 20; ++local)
            cores[device][local] = row.core_at(local);
    }
    AttentionFields fields;
    for (unsigned local = 0; local < 20; ++local)
        for (unsigned field = 0; field < sparse_attn_layout::FIELDS; ++field)
            fields[local][field] = args.tensor(local * sparse_attn_layout::FIELDS + field).ref();
    submit_attention(fields, cores, devices, child, group, roles, Publish);
}
// Expand the paged input fields to the same eleven typed views as every K134 launch.
// The metadata word is initialized and local, so it also supplies all unused read-only slots.
inline void bind_paged(
    orchestration::NativeArguments &bound, const ChipTaskArgs &root, unsigned first_tensor, unsigned first_scalar
) {
    using namespace sparse_attn_layout;
    constexpr auto input = TensorArgType::INPUT;
    if (first_tensor + PagedTensors != static_cast<unsigned>(root.tensor_count()) ||
        first_scalar + PagedScalars != static_cast<unsigned>(root.scalar_count()))
        throw std::invalid_argument("invalid paged attention argument count");
    const uint64_t roles = root.scalar<uint64_t>(first_scalar + BoundScalars);
    const bool reuse = roles & REUSE, dynamic = roles & DYNAMIC_COUNTS;
    if (roles >> 42 || (dynamic && !reuse) || root.scalar<uint64_t>(first_scalar + 1) != 2)
        throw std::invalid_argument("invalid paged attention roles or Group");
    for (unsigned local = 0; local < 20; ++local) {
        const unsigned slot = local * FIELDS, work = first_tensor + local * PAGED_FIELDS;
        const unsigned lane = local % 5, half = (local / 5) % 2, token = local / 10;
        const unsigned output = (roles >> (20 + 3 * (local / 5))) & 7;
        const bool active = (roles >> local) & 1;
        if (output >= 5 || (active && !lane)) throw std::invalid_argument("invalid attention lane");
        const bool primary = active && ((roles >> (32 + 4 * token + lane - 1)) & 1) == half;
        const auto end = lane == output ? WORKSPACE_BYTES : GATHERED_O;
        const bool variable = active && dynamic;
        const auto extra = end + SINK_BYTES + (variable ? 0 : MASK_BYTES);
        const auto size = root.tensor(work).ref().nbytes();
        const auto base = extra + (lane ? (primary ? PAIR_BYTES : 0) : 512);
        if (reuse && active) {
            const auto prefix = base + (variable ? 4 : 0);
            if (size <= prefix || size > prefix + 128 * 320 || (size - prefix) % 320)
                throw std::invalid_argument("invalid selected record extent");
        } else if (size < base || size > base + (lane ? 0 : 512) || (size - base) % 4) {
            throw std::invalid_argument("paged attention workspace differs from its role");
        }
        const auto unique = lane ? 0u : static_cast<uint32_t>((size - base) / 4);
        bound.tensor_ref(slot, root, work, TensorArgType::INOUT);
        bound.tensor_ref(slot + 1, root, work + 1, input);
        bound.tensor(slot + 2, root, work, end, DataType::FLOAT32, {32}, {1}, input);
        bound.tensor(slot + 3, root, work, unique ? base : 0, DataType::INT32, {unique ? unique : 1u}, {1}, input);
        bound.tensor_ref(slot + 4, root, work + 2, input);
        bound.tensor_ref(slot + 5, root, first_tensor + PagedTensors - 1, input);
        bound.tensor(slot + 6, root, variable && !primary ? work + 2 : work, 0, DataType::INT32, {1}, {1}, input);
        bound.tensor(slot + 7, root, work, lane ? 0 : extra, DataType::INT32, {lane ? 1u : 128u}, {1}, input);
        bound.tensor(
            slot + 8, root, work, primary ? extra : 0, DataType::UINT8, {primary ? PAIR_BYTES : 1u}, {1}, input
        );
        const auto count = variable ? size - 4 : (reuse && lane ? 40 : 0);
        bound.tensor(slot + 9, root, work, count, DataType::UINT32, {1}, {1}, input);
        bound.tensor_ref(slot + 10, root, work + 3, input);
    }
    for (unsigned i = 0; i < PagedScalars; ++i)
        bound.value.add_scalar(root.scalar<uint64_t>(first_scalar + i));
    if (bound.value.has_error()) throw std::invalid_argument("invalid paged attention arguments");
}

inline orchestration::Tasks
deploy(orchestration::Composition &graph, const ChipTaskArgs &storage, const orchestration::Tasks &dependencies) {
    return graph.call(storage, deploy_bound<true>, dependencies);
}

template <bool Publish>
inline orchestration::Tasks deploy_paged(
    orchestration::Composition &graph, const ChipTaskArgs &args, unsigned first_tensor, unsigned first_scalar,
    const orchestration::Tasks &dependencies = {}
) {
    orchestration::NativeArguments storage(20 * sparse_attn_layout::FIELDS);
    bind_paged(storage, args, first_tensor, first_scalar);
    return graph.call(storage.value, deploy_bound<Publish>, dependencies);
}
}  // namespace dsv41::sparse_attn
