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
#include <functional>
#include <algorithm>
#include "orchestration_api.h"
#include "layout.h"
#include <array>
#include <vector>

#include "../../../qa_norm/kernels/orchestration/orchestration.h"
#include "../../../window_cache/kernels/orchestration/orchestration.h"
namespace dsv41::window_qkv {

// ── Business Types ────────────────────
using window_cache::frame_offset;
using window_cache::interleaved_owner;
struct Placement {
    uint32_t device, core, offset;
    auto key() const { return std::tie(device, core); }
};

using Tasks = std::vector<TaskId>;
using Groups = std::function<void(uint32_t, const std::vector<wse::GroupEndpoint> &, bool)>;

namespace L = ::layout;
// Layer entries supply the first tensor index of each contiguous column.
struct Columns {
    unsigned window, slots, mask, packet, query, kv, shard, rotation;
};

struct Fields : qa_norm::Fields,
                window_cache::Fields {
    bool compensated = true, separate = false, managed = false, track_hidden = false;
    std::array<Tensor, 80> qa_gamma;
    std::array<Tensor, 64> query_weight;
    std::array<Tensor, 40> kv_weight;
    std::array<Tensor, 32> gamma;
    unsigned kv_group = 7;
    std::array<Tensor, 64> query;
    std::array<Tensor, 40> kv;
    std::array<Tensor, 96> rotation;
    std::array<Tensor, 120> models;
};
inline constexpr unsigned QueryColumns[] = {0, 3, 6, 9, 12, 15, 18, 8, 1, 4, 7, 10, 13, 16, 19, 17};
inline constexpr unsigned KvColumns[] = {21, 22, 24, 25, 27, 28, 26, 29, 20, 23};
inline unsigned weight_bytes(const window_cache::Deployment &d, unsigned o) {
    if (o % 30 < 20) return 256 + (std::find(d.query.begin(), d.query.end(), o) != d.query.end() ? 675840 : 0);
    return 67584 + (std::find(d.kv.begin(), d.kv.begin() + 32, o) != d.kv.begin() + 32 ? 256 : 0);
}
constexpr unsigned workspace_bytes(unsigned) { return window_cache::layout::WorkspaceBytes; }

// ── Business Orchestration ────────────

// MLA supplies the graph edges. K14 packets feed QR delivery on the query branch.
inline Tasks normalize(const Groups &, const Fields &f, const std::array<Tensor, 80> &qa, const Tasks &deps) {
    std::array<Tensor, 80> gamma;
    for (unsigned r = 0; r < 80; ++r) {
        if (f.separate) gamma[r] = f.qa_gamma[r];
        else {
            auto it = std::find(f.deployment.cores.begin(), f.deployment.cores.end(), f.cores[r]);
            if (it == f.deployment.cores.end()) throw std::invalid_argument("missing K14 owner");
            gamma[r] = f.models[it - f.deployment.cores.begin()].slice(0, 0, 256);
        }
    }
    return qa_norm::normalize(f, qa, gamma, deps);
}

// K18 copies the reduced sum back into each KV record. The first 32 projection
// ranks borrow that slice for K20 along with core-ordered rotation and local gamma.
inline Tasks compute(const Groups &, const Fields &f, const Tasks &deps) {
    std::array<Tensor, 32> sums, rotations, gamma;
    for (unsigned rank = 0; rank < 32; ++rank) {
        sums[rank] = f.kv[f.deployment.kv_index(rank)].slice(0, L::SumOffset, L::CommOffset);
        rotations[rank] = f.rotation[24 * (rank % 4) + 16 + f.deployment.shard_index(rank) % 8];
        gamma[rank] = f.separate ? f.gamma[rank] : f.models[f.deployment.kv[rank]].slice(0, 67584, 67840);
    }
    return window_cache::compute(f, sums, rotations, gamma, deps);
}

// K221 consumes the K20 shards. FA waits for replication and query gather
// before reading the same window views through MLA's receiver permutation.
inline Tasks replicate(const Groups &graph, const Fields &f, const Tasks &deps) {
    return window_cache::replicate(graph, f, deps);
}

// ── Field Decoding ────────────────────

// L2 and L3 share these Entry columns. MLA binds model and workspace slices separately.
inline void decode_fields(Fields &f, const ChipTaskArgs &root, const Columns &columns, bool rotation_bytes = false) {
    auto column = [&](auto &fields, unsigned first, DataType dtype, unsigned bytes) {
        for (auto &v : fields) {
            v = root.tensor(first++).ref();
            if (v.dtype != dtype || !v.is_contiguous || v.nbytes() != bytes)
                throw std::invalid_argument("invalid Window field");
            v.manual_dep = true;
        }
    };
    column(f.window, columns.window, DataType::UINT8, 139264);
    column(f.slots, columns.slots, DataType::UINT32, 32);
    column(f.mask, columns.mask, DataType::UINT32, 4);
    column(f.packet, columns.packet, DataType::UINT8, 132);
    column(f.query, columns.query, DataType::BFLOAT16, 8192);
    column(f.kv, columns.kv, DataType::UINT8, 70720);
    column(f.shard, columns.shard, DataType::UINT8, 136);
    column(f.rotation, columns.rotation, rotation_bytes ? DataType::UINT8 : DataType::FLOAT32, 2048);
}

// ── Leaf Tasks ────────────────────────

// K137 consumes the delivered QR packets and publishes BF16 rows for query gather.
inline Tasks
project_query(const Groups &, const Fields &f, const std::array<Tensor, 64> &delivered, const Tasks &deps) {
    std::vector<CoreTaskArgs> blocks(64);
    std::vector<std::array<Tensor, 4>> views(64);
    WseLaunchSpec launch;
    launch.thread_num = 4;
    for (unsigned rank = 0; rank < 64; ++rank) {
        auto &v = views[rank];
        const auto o = f.deployment.query[rank];
        v = {
            f.query[f.deployment.query_index(rank)], delivered[rank],
            f.separate ? f.query_weight[rank] : f.models[o].slice(0, 256, 676096),
            f.rotation[f.deployment.rotation_index(rank)]
        };
        for (auto &x : v)
            x.manual_dep = true;
        if (f.managed) v[1].manual_dep = false;
        blocks[rank].add_output(v[0]);
        blocks[rank].add_input(v[1], v[2], v[3]);
        launch.placement.emplace_back(f.deployment.cores[o]);
        launch.block_args.push_back(&blocks[rank]);
    }
    CoreTaskArgs args;
    args.launch_spec.set_block_num(blocks.size());
    args.set_dependencies(deps.data(), deps.size());
    auto task = rt_submit_wse_task(f.compensated ? 137 : 17, args, launch);
    if (rt_is_fatal()) throw std::runtime_error("failed to submit window_qkv task");
    return {task.task_id()};
}

inline void prepare_kv_reduce(
    unsigned device, const std::array<Placement, 40> &placements, const std::array<uint8_t *, 40> &frames
);

// K18 consumes hidden delivery on 40 cores. PE 0 reduces 16 KiB per rank,
// then all four PEs copy their quarters back before K20 can read the sums.
inline Tasks
project_kv(const Groups &graph, const Fields &f, const std::array<Tensor, 40> &delivered, const Tasks &deps) {
    const auto device = rt_wse_device_id();
    const auto group = f.kv_group;
    std::vector<CoreTaskArgs> blocks(40);
    std::vector<std::array<Tensor, 3>> views(40);
    constexpr unsigned kv_body = L::CommOffset;
    std::array<Placement, 40> placements{};
    std::array<uint8_t *, 40> frames{};
    std::vector<wse::GroupEndpoint> members;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {group};
    // Register all four PEs in projection rank order. Each communication frame
    // follows the FP32 sum in the same request-local KV record.
    for (unsigned rank = 0; rank < 40; ++rank) {
        const auto core = f.deployment.cores[f.deployment.kv[rank]];
        for (unsigned pe = 0; pe < 4; ++pe)
            members.push_back({device, core, pe});
        auto &v = views[rank];
        v = {
            f.kv[f.deployment.kv_index(rank)], delivered[rank],
            f.separate ? f.kv_weight[rank] : f.models[f.deployment.kv[rank]].slice(0, 0, 67584)
        };
        for (auto &x : v)
            x.manual_dep = true;
        const auto &key = v[0];
        const auto win = rt_wse_local_sram(core);
        const auto addr = key.buffer.addr + key.start_offset;
        const auto offset = frame_offset(win.base, win.bytes, addr, key.nbytes(), kv_body + L::KV_REQUIRED, 64);
        placements[rank] = {device, core, static_cast<uint32_t>(offset + kv_body)};
        frames[rank] = reinterpret_cast<uint8_t *>(addr + kv_body);
        if (f.managed || f.track_hidden) v[1].manual_dep = false;
        blocks[rank].add_inout(v[0]);
        blocks[rank].add_input(v[1], v[2]);
        blocks[rank].add_scalar(rank, device, group);
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&blocks[rank]);
    }
    CoreTaskArgs args;
    args.launch_spec.set_block_num(blocks.size());
    args.launch_spec.set_require_sync_start(true);
    prepare_kv_reduce(device, placements, frames);
    graph(group, members, true);
    args.set_dependencies(deps.data(), deps.size());
    auto task = rt_submit_wse_task(18, args, launch);
    if (rt_is_fatal()) throw std::runtime_error("failed to submit window_qkv task");
    return {task.task_id()};
}

inline void prepare_kv_reduce(
    unsigned device, const std::array<Placement, 40> &placements, const std::array<uint8_t *, 40> &frames
) {
    constexpr unsigned kv_body = L::CommOffset;
    // Validate every rank before installing tables. Only fresh frames reset counters.
    wse::CollectiveGroup<40> grp{};
    std::array<wse::CollectiveBuffer, 40> bufs{};
    bool need_init = false;
    for (unsigned rank = 0; rank < 40; ++rank) {
        const auto comm_off = placements[rank].offset;
        const auto base_off = comm_off - kv_body;
        const auto win = rt_wse_local_sram(placements[rank].core);
        grp.members[rank] = {device, placements[rank].core};
        bufs[rank] = {
            base_off + static_cast<uint32_t>(L::SumOffset),
            L::KV_PAYLOAD,
            comm_off + L::KV_DST,
            L::KV_PAYLOAD,
            comm_off + L::KV_SCRATCH,
            L::KV_REDUCE_REQ.scratch_bytes,
            comm_off + L::KV_NOTIFY,
            L::KV_REDUCE_REQ.counter_count
        };
        if (!wse::detail::valid_buffers(bufs[rank], win.bytes, false))
            throw std::invalid_argument("invalid KV AllReduce buffer");
        if (!frames[rank][L::KV_READY]) {
            need_init = true;
            std::memset(frames[rank] + L::KV_NOTIFY, 0, L::KV_NOTIFY_BYTES);
        }
    }
    if (need_init) {
        for (unsigned rank = 0; rank < 40; ++rank) {
            if (frames[rank][L::KV_READY]) continue;
            grp.local_rank = rank;
            auto &tbl = *reinterpret_cast<L::Table<40> *>(frames[rank] + L::KV_TABLE);
            tbl.group = grp;
            tbl.buffers = bufs;
            frames[rank][L::KV_READY] = 1;
        }
    }
}

}  // namespace dsv41::window_qkv
