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
    (void)publish;
    // A remapped MLA input uses rank-local exchange plans in the Q slots.
    const bool exchange = fields[0][1].dtype == DataType::UINT8;
    const unsigned blocks = exchange ? 30 : 20;
    std::vector<wse::GroupEndpoint> members;
    for (unsigned device = 0; device < 4; ++device)
        for (unsigned local = 0; local < blocks; ++local)
            for (unsigned pe = 0; pe < 4; ++pe)
                members.push_back({devices[device], exchange ? local : cores[device][local], pe});
    orchestration::define_group(group, members, true);
    std::array<CoreTaskArgs, 30> tasks;
    std::array<bool, 30> seen{};
    // Extract sender-only plans before building typed compute arguments.
    // A dynamic secondary needs its window slot for the TopK header, so
    // the Host uses its otherwise empty page slot for the plan instead.
    std::array<Tensor, 10> helpers;
    if (exchange) {
        unsigned helper = 0;
        for (unsigned local = 0; helper < helpers.size(); ++local) {
            if (local % 5 == 0) continue;
            auto &view = fields[local];
            const unsigned slot = view[10].dtype == DataType::UINT8 ? 10 : 4;
            helpers[helper] = view[slot];
            helpers[helper++].manual_dep = true;
            if (slot == 10) view[10] = fields[0][10];
        }
    }
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {group};
    for (unsigned token = 0; token < 2; ++token) {
        for (unsigned local = 10 * token; local < 10 * (token + 1); ++local) {
            if (!(roles & (1ull << local))) continue;
            if (local % 5 == 0 || !(roles & (1ull << (local % 10 < 5 ? local + 5 : local - 5))))
                throw std::invalid_argument("incomplete cache delivery pair");
        }
    }
    for (unsigned local = 0; local < 20; ++local) {
        for (auto &view : fields[local])
            view.manual_dep = true;
        seen[cores[child][local]] = true;
        tasks[local].add_inout(fields[local][0]);
        for (unsigned field = 1; field < sparse_attn_layout::FIELDS; ++field)
            tasks[local].add_input(fields[local][field]);
        tasks[local].add_scalar(local % 5, group);
        launch.placement.emplace_back(cores[child][local]);
        launch.block_args.push_back(&tasks[local]);
    }
    CoreTaskArgs invocation;
    if (exchange) {
        // Ten unused cache-lane inputs carry plans for non-computing MLA senders.
        unsigned helper = 0;
        for (unsigned core = 0; core < 30; ++core) {
            if (seen[core]) continue;
            auto &plan = helpers[helper];
            if (plan.nbytes() < 128) throw std::invalid_argument("missing attention sender plan");
            auto &task = tasks[20 + helper++];
            task.add_inout(plan);
            task.add_input(plan);
            // Sender-only Blocks return after the exchange. The unused
            // arguments must still match the dtype of each compute slot.
            for (unsigned field = 2; field < sparse_attn_layout::FIELDS; ++field)
                task.add_input(fields[0][field]);
            task.add_scalar(5u, group);
            launch.placement.emplace_back(core);
            launch.block_args.push_back(&task);
        }
    }
    invocation.launch_spec.set_block_num(blocks);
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
