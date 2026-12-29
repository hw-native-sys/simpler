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
#include "../../../../common/orchestration/native_arguments.h"
#include "../../../hc_qa/kernels/orchestration/deploy.h"
#include "../../../qa_norm/kernels/orchestration/deploy.h"
#include "../../../window_qkv/kernels/orchestration/deploy.h"
#include "../../../window_cache/kernels/orchestration/deploy.h"
#include "../../../../common/orchestration/collective_plan.h"
#include <array>
#include <cstring>
#include <stdexcept>
#include <vector>
#include <wse/collective_group.h>
#include <wse/collective_requirements.h>

namespace dsv41::mla_prolog {
namespace detail {
inline uint32_t sram_off(unsigned core, uint64_t addr, uint32_t bytes) {
    const auto win = rt_wse_local_sram(core);
    return orchestration::frame_offset(win.base, win.bytes, addr, bytes, bytes, 1);
}

template <size_t N>
inline void write_table(
    uint8_t *dst, const wse::CollectiveGroup<N> &base_group, uint32_t rank,
    const std::array<wse::CollectiveBuffer, N> &bufs
) {
    auto grp = base_group;
    grp.local_rank = rank;
    constexpr size_t BufOff = (sizeof(wse::CollectiveGroup<N>) + 3u) & ~3u;
    std::memcpy(dst, &grp, sizeof(grp));
    std::memcpy(dst + BufOff, bufs.data(), sizeof(bufs));
}
}  // namespace detail

inline void deploy_hidden(const ChipTaskArgs &args, std::vector<Tensor> &outputs) {
    constexpr size_t N = 120;
    constexpr unsigned Targets = 40, Sources = 80;
    const bool managed = args.tensor_count() == Sources + N;
    const bool has_kv = managed && args.scalar_count() == 1 + core_words(N) + core_words(Targets);
    if ((!managed && args.tensor_count() != Targets + Sources + N) ||
        (!has_kv && args.scalar_count() != 1 && args.scalar_count() != 1 + core_words(N)))
        throw std::invalid_argument("invalid MLA hidden delivery arguments");
    const unsigned src_base = managed ? 0u : Targets;
    const unsigned ws_base = src_base + Sources;
    const auto group = args.scalar<unsigned>(0);
    if (group >= WSE_GROUP_COUNT) throw std::invalid_argument("invalid MLA hidden Group");
    const auto device = rt_wse_device_id();
    std::vector<wse::GroupEndpoint> members;
    std::vector<CoreTaskArgs> blocks(N);
    std::vector<Tensor> frames(N), stubs;
    stubs.reserve(N);
    std::array<uint8_t *, N> plan_ptrs{};
    std::array<uint64_t, N> ws_addrs{};
    std::array<uint32_t, N> notifies{}, cap_bytes{}, incoming{};
    std::array<int, N> dst_target;
    dst_target.fill(-1);
    std::array<std::vector<wse::AllToAllVSend>, N> sends{};
    wse::CollectiveGroup<N> cgroup{};
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {group};
    std::array<unsigned, N> cores{};
    std::array<unsigned, Targets> managed_dst{};
    for (unsigned i = 0; i < N; ++i) {
        cores[i] = physical_core_id(args, 1, i, i);
        cgroup.members[i] = {device, cores[i]};
    }
    if (managed) {
        outputs.resize(Targets);
        for (unsigned r = 0; r < Targets; ++r) {
            unsigned dst = region_owner(r % 4, 20 + r / 4);
            if (has_kv) {
                const auto kv_core = physical_core_id(args, 1 + core_words(N), r, 0);
                dst = N;
                for (unsigned i = 0; i < N; ++i)
                    if (cores[i] == kv_core) {
                        dst = i;
                        break;
                    }
                if (dst == N) throw std::invalid_argument("MLA hidden KV Core outside launch Cores");
            }
            if (dst_target[dst] >= 0) throw std::invalid_argument("duplicate MLA hidden KV Core");
            dst_target[dst] = static_cast<int>(r);
            managed_dst[r] = dst;
        }
    }
    for (unsigned i = 0; i < N; ++i) {
        const auto core = cores[i];
        for (unsigned pe = 0; pe < 4; ++pe)
            members.push_back({device, core, pe});
        auto &ws = frames[i];
        ws = args.tensor(ws_base + i).ref();
        ws.manual_dep = true;
        const auto base = ws_addrs[i] = ws.buffer.addr + ws.start_offset;
        const uint32_t min_ws = managed ? 4096u : static_cast<uint32_t>(64 + sizeof(wse::CollectiveGroup<N>) + 16);
        if (ws.nbytes() < min_ws) throw std::invalid_argument("short MLA hidden workspace");
        std::memset(reinterpret_cast<uint8_t *>(base), 0, 8);
        notifies[i] = detail::sram_off(core, base, 8);
        std::memset(reinterpret_cast<uint8_t *>(base + 56), 0, 8);
        plan_ptrs[i] = reinterpret_cast<uint8_t *>(base + 64);
        cap_bytes[i] = managed ? 2048u - 64u : static_cast<uint32_t>(ws.nbytes() - 64);
        blocks[i].add_inout(ws);
        if (dst_target[i] >= 0) {
            const unsigned r = static_cast<unsigned>(dst_target[i]);
            const uint32_t bytes[]{2048u};
            outputs[r] = rt_wse_tensor(core, TensorCreateInfo(bytes, 1, DataType::UINT8));
            if (rt_is_fatal()) throw std::runtime_error("MLA input allocation failed");
            const uint32_t managed_copy = 1u;
            std::memcpy(reinterpret_cast<uint8_t *>(base + 56), &managed_copy, sizeof(managed_copy));
            blocks[i].add_output(outputs[r]);
        } else {
            const uint32_t one = 1u;
            auto &stub = stubs.emplace_back(
                simpler::hbg::make_tensor_external(reinterpret_cast<void *>(base), &one, 1, DataType::UINT8, true)
            );
            blocks[i].add_input(stub);
        }
        blocks[i].add_scalar(group);
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&blocks[i]);
    }
    auto resolve = [&](unsigned index, unsigned bytes) {
        const auto &v = args.tensor(index).ref();
        const auto addr = v.buffer.addr + v.start_offset * get_element_size(v.dtype);
        if (v.is_contiguous && v.nbytes() >= bytes) {
            for (unsigned i = 0; i < N; ++i) {
                const auto win = rt_wse_local_sram(cgroup.members[i].core_id);
                if (addr >= win.base && addr - win.base < win.bytes) return std::make_pair(i, addr);
            }
        }
        throw std::invalid_argument("invalid MLA hidden tensor");
    };
    std::array<std::vector<std::pair<uint32_t, uint32_t>>, N> dst_spans{};
    auto overlaps = [](uint32_t a, uint32_t n, uint32_t b, uint32_t m) {
        return n && m && uint64_t(a) < uint64_t(b) + m && uint64_t(b) < uint64_t(a) + n;
    };
    std::vector<std::pair<unsigned, uint64_t>> inputs;
    inputs.reserve(Sources);
    for (unsigned i = 0; i < Sources; ++i)
        inputs.push_back(resolve(src_base + i, 1024));
    for (unsigned r = 0; r < Targets; ++r) {
        const auto [dst, out] =
            managed ? std::make_pair(managed_dst[r], ws_addrs[managed_dst[r]] + 2048u) : resolve(r, 2048);
        for (unsigned j = 0; j < 2; ++j) {
            const auto [src, in] = inputs[2 * r + j];
            const auto src_off = detail::sram_off(cgroup.members[src].core_id, in, 1024);
            const auto dst_off = detail::sram_off(cgroup.members[dst].core_id, out + j * 1024, 1024);
            for (const auto &prev : dst_spans[dst])
                if (overlaps(dst_off, 1024, prev.first, prev.second))
                    throw std::invalid_argument("MLA hidden destinations overlap");
            dst_spans[dst].push_back({dst_off, 1024});
            if (src != dst) incoming[dst] += 1024;
            sends[src].push_back({dst, src_off, dst_off, 1024, notifies[dst]});
        }
    }
    for (unsigned i = 0; i < N; ++i) {
        const uint64_t needed = sizeof(wse::CollectiveGroup<N>) + 12 + sends[i].size() * sizeof(wse::AllToAllVSend);
        if (needed > cap_bytes[i]) throw std::invalid_argument("MLA hidden plan exceeds workspace");
        cgroup.local_rank = i;
        const uint32_t send_count = static_cast<uint32_t>(sends[i].size());
        const wse::AllToAllVReceive recv{notifies[i], incoming[i]};
        std::memcpy(plan_ptrs[i], &cgroup, sizeof(cgroup));
        std::memcpy(plan_ptrs[i] + sizeof(cgroup), &send_count, 4);
        std::memcpy(plan_ptrs[i] + sizeof(cgroup) + 4, &recv, 8);
        if (send_count)
            std::memcpy(plan_ptrs[i] + sizeof(cgroup) + 12, sends[i].data(), send_count * sizeof(wse::AllToAllVSend));
    }
    orchestration::define_group(group, members, true);
    CoreTaskArgs launch_args;
    launch_args.launch_spec.set_block_num(N);
    launch_args.launch_spec.set_require_sync_start(true);
    orchestration::submit(229, launch_args, launch);
}

// K226 QR: wse::gather(80, 132 B) -> root un-permute -> wse::broadcast(64, 10,560 B).
inline void deploy_qr(const ChipTaskArgs &args, std::vector<Tensor> &outputs) {
    constexpr unsigned Targets = 64, Sources = 80, N = 80;
    constexpr uint32_t GatherPayload = 132u, BcastPayload = 10560u;
    constexpr uint32_t GatherNotifyOff = 0u, BcastNotifyOff = 64u, HeaderOff = 128u, PermOff = 192u;
    constexpr uint32_t GatherTblOff = 320u, BcastTblOff = 3584u, ScratchOff = 6208u;
    constexpr uint32_t RootDstOff = 8384u, RootReorderedOff = 19008u, MinWs = 32768u;
    struct QrHeader {
        uint32_t is_query;
        uint32_t is_root;
        uint32_t managed;
        uint32_t reserved[13];
    };
    static_assert(sizeof(QrHeader) == 64);
    const bool managed = args.tensor_count() == Sources + N;
    if ((!managed && args.tensor_count() != Targets + Sources + N) ||
        (args.scalar_count() != 1 && args.scalar_count() != 1 + core_words(N)))
        throw std::invalid_argument("invalid MLA QR arguments");
    const unsigned src_base = managed ? 0u : Targets;
    const unsigned ws_base = src_base + Sources;
    const auto group = args.scalar<unsigned>(0);
    if (group >= WSE_GROUP_COUNT) throw std::invalid_argument("invalid MLA QR Group");
    const auto device = rt_wse_device_id();
    std::vector<wse::GroupEndpoint> members;
    std::vector<CoreTaskArgs> blocks(N);
    std::vector<Tensor> stubs;
    stubs.reserve(N);
    std::array<Tensor, N> frames;
    std::array<unsigned, N> cores{};
    std::array<uint8_t *, N> ws_ptrs{};
    std::array<uint32_t, N> ws_offs{};
    std::array<int, PhysicalCoreCount> core_to_rank;
    core_to_rank.fill(-1);
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {group};
    for (unsigned i = 0; i < N; ++i) {
        const unsigned owner = region_owner(i / 20, i % 20);
        const auto core = cores[i] = physical_core_id(args, 1, i, owner);
        if (core >= PhysicalCoreCount || core_to_rank[core] >= 0) throw std::invalid_argument("duplicate MLA QR Core");
        core_to_rank[core] = static_cast<int>(i);
        for (unsigned pe = 0; pe < 4; ++pe)
            members.push_back({device, core, pe});
        frames[i] = args.tensor(ws_base + i).ref();
        frames[i].manual_dep = true;
        if (frames[i].nbytes() < MinWs) throw std::invalid_argument("short MLA QR workspace");
        const auto addr = frames[i].buffer.addr + frames[i].start_offset;
        const auto win = rt_wse_local_sram(core);
        ws_offs[i] = orchestration::frame_offset(win.base, win.bytes, addr, frames[i].nbytes(), MinWs, 64);
        ws_ptrs[i] = reinterpret_cast<uint8_t *>(addr);
        std::memset(ws_ptrs[i], 0, HeaderOff + sizeof(QrHeader) + 80u);
        blocks[i].add_inout(frames[i]);
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&blocks[i]);
    }
    auto find_owner = [&](unsigned index, uint32_t bytes) -> std::pair<unsigned, uint32_t> {
        const auto &v = args.tensor(index).ref();
        const auto addr = v.buffer.addr + v.start_offset * get_element_size(v.dtype);
        if (!v.is_contiguous || v.nbytes() < bytes) throw std::invalid_argument("invalid MLA QR tensor");
        for (unsigned i = 0; i < N; ++i) {
            const auto win = rt_wse_local_sram(cores[i]);
            if (addr >= win.base && addr - win.base < win.bytes)
                return {i, orchestration::frame_offset(win.base, win.bytes, addr, bytes, bytes, 1)};
        }
        throw std::invalid_argument("MLA QR tensor outside QA Cores");
    };
    std::array<uint32_t, N> src_offs{}, perm{};
    std::array<bool, N> has_src{}, is_query{};
    std::array<uint32_t, Targets> q_ranks{}, q_dst_offs{};
    for (unsigned j = 0; j < Sources; ++j) {
        const auto [r, off] = find_owner(src_base + j, GatherPayload);
        if (has_src[r]) throw std::invalid_argument("duplicate MLA QR source Core");
        has_src[r] = true;
        src_offs[r] = off;
        perm[r] = j;
    }
    if (managed) {
        outputs.resize(Targets);
        for (unsigned q = 0; q < Targets; ++q) {
            const unsigned shard = q % 4, local = q / 4, i = 20 * shard + local;
            const uint32_t bytes[]{BcastPayload};
            outputs[q] = rt_wse_tensor(cores[i], TensorCreateInfo(bytes, 1, DataType::UINT8));
            if (rt_is_fatal()) throw std::runtime_error("MLA input allocation failed");
            is_query[i] = true;
            q_ranks[q] = i;
            q_dst_offs[q] = ws_offs[i] + RootDstOff;
            blocks[i].add_output(outputs[q]);
        }
    } else {
        for (unsigned q = 0; q < Targets; ++q) {
            const auto [r, off] = find_owner(q, BcastPayload);
            if (is_query[r]) throw std::invalid_argument("duplicate MLA QR target Core");
            is_query[r] = true;
            q_ranks[q] = r;
            q_dst_offs[q] = off;
        }
    }
    for (unsigned i = 0; i < N; ++i) {
        if (!managed || !is_query[i]) {
            const uint32_t one = 1u;
            auto &stub =
                stubs.emplace_back(simpler::hbg::make_tensor_external(ws_ptrs[i], &one, 1, DataType::UINT8, true));
            blocks[i].add_input(stub);
        }
        blocks[i].add_scalar(group);
    }
    const unsigned root = q_ranks[0];
    std::vector<unsigned> gather_order;
    gather_order.reserve(N);
    gather_order.push_back(root);
    for (unsigned i = 0; i < N; ++i)
        if (i != root) gather_order.push_back(i);
    wse::CollectiveGroup<N> g_group{};
    std::array<wse::CollectiveBuffer, N> g_bufs{};
    for (unsigned r = 0; r < N; ++r) {
        const unsigned i = gather_order[r];
        if (!has_src[i]) throw std::invalid_argument("missing MLA QR source");
        g_group.members[r] = {device, cores[i]};
        const auto req = wse::gather_requirements(N, r, GatherPayload);
        g_bufs[r] = {
            src_offs[i],
            GatherPayload,
            r ? 0u : ws_offs[i] + RootDstOff,
            r ? 0u : N * GatherPayload,
            req.scratch_bytes ? ws_offs[i] + ScratchOff : 0u,
            req.scratch_bytes,
            req.counter_count ? ws_offs[i] + GatherNotifyOff : 0u,
            req.counter_count
        };
        const auto win = rt_wse_local_sram(cores[i]);
        if (!wse::detail::valid_buffers(g_bufs[r], win.bytes, false))
            throw std::invalid_argument("invalid MLA QR gather buffer");
    }
    for (unsigned r = 0; r < N; ++r) {
        const unsigned i = gather_order[r];
        detail::write_table(ws_ptrs[i] + GatherTblOff, g_group, r, g_bufs);
    }
    uint8_t *root_perm = ws_ptrs[root] + PermOff;
    for (unsigned r = 0; r < N; ++r)
        root_perm[r] = static_cast<uint8_t>(perm[gather_order[r]]);

    wse::CollectiveGroup<Targets> b_group{};
    std::array<wse::CollectiveBuffer, Targets> b_bufs{};
    for (unsigned q = 0; q < Targets; ++q) {
        const unsigned i = q_ranks[q];
        b_group.members[q] = {device, cores[i]};
        const auto req = wse::broadcast_requirements(Targets, q, BcastPayload);
        b_bufs[q] = {
            q ? 0u : ws_offs[i] + RootReorderedOff,
            q ? 0u : BcastPayload,
            q_dst_offs[q],
            BcastPayload,
            0u,
            0u,
            req.counter_count ? ws_offs[i] + BcastNotifyOff : 0u,
            req.counter_count
        };
        const auto win = rt_wse_local_sram(cores[i]);
        if (!wse::detail::valid_buffers(b_bufs[q], win.bytes, false))
            throw std::invalid_argument("invalid MLA QR broadcast buffer");
    }
    for (unsigned q = 0; q < Targets; ++q) {
        const unsigned i = q_ranks[q];
        detail::write_table(ws_ptrs[i] + BcastTblOff, b_group, q, b_bufs);
        QrHeader hdr{1u, q == 0 ? 1u : 0u, managed ? 1u : 0u, {}};
        std::memcpy(ws_ptrs[i] + HeaderOff, &hdr, sizeof(hdr));
    }
    orchestration::define_group(group, members, true);
    CoreTaskArgs launch_args;
    launch_args.launch_spec.set_block_num(N);
    launch_args.launch_spec.set_require_sync_start(true);
    orchestration::submit(226, launch_args, launch);
}

// K216 Query: 16x gather(4, 8,192 B) -> 2x alltoall(8, 4,096 B) -> 16x broadcast(5 or 6, 32,768 B).
inline void deploy_query(const ChipTaskArgs &args, std::vector<Tensor> &outputs) {
    constexpr unsigned Targets = 80, Sources = 64, N = 120;
    constexpr uint32_t GatherPayload = 8192u, A2APayload = 4096u, BcastPayload = 32768u;
    constexpr uint32_t Buf0Off = 0u, Buf1Off = Buf0Off + 32768u, Buf2Off = Buf1Off + 32768u;
    constexpr uint32_t BufScrOff = Buf1Off, MetaBase = Buf2Off + 32768u, MetaBytes = 1472u, MinWs = 100352u;
    constexpr uint32_t GatherNotifyOff = MetaBase + 0u, A2ANotifyOff = MetaBase + 64u, BcastNotifyOff = MetaBase + 128u;
    constexpr uint32_t HeaderOff = MetaBase + 256u;
    constexpr uint32_t GatherTblOff = MetaBase + 320u, A2ATblOff = MetaBase + 512u;
    constexpr uint32_t BcastRootTblOff = MetaBase + 896u, BcastRecvTblOff = MetaBase + 1152u;
    constexpr uint32_t Absent = 0xffffffffu;
    struct QueryHeader {
        uint32_t in_gather;
        uint32_t is_rep;
        uint32_t bcast_root_g;
        uint32_t bcast_recv_g;
        uint32_t bcast_root_n;
        uint32_t bcast_recv_n;
        uint32_t managed_dst;
        uint32_t reserved[9];
    };
    static_assert(sizeof(QueryHeader) == 64);
    const bool managed = args.tensor_count() == Sources + N;
    if ((!managed && args.tensor_count() != Targets + Sources + N) ||
        (args.scalar_count() != 1 && args.scalar_count() != 1 + core_words(N)))
        throw std::invalid_argument("invalid MLA query arguments");
    const unsigned src_base = managed ? 0u : Targets;
    const unsigned ws_base = src_base + Sources;
    const auto group = args.scalar<unsigned>(0);
    if (group >= WSE_GROUP_COUNT) throw std::invalid_argument("invalid MLA query Group");
    const auto device = rt_wse_device_id();
    std::vector<wse::GroupEndpoint> members;
    std::vector<CoreTaskArgs> blocks(N);
    std::vector<Tensor> stubs;
    stubs.reserve(N);
    std::array<Tensor, N> frames;
    std::array<unsigned, N> cores{};
    std::array<uint8_t *, N> ws_ptrs{};
    std::array<uint32_t, N> ws_offs{};
    std::array<QueryHeader, N> headers{};
    std::array<int, PhysicalCoreCount> core_to_rank;
    core_to_rank.fill(-1);
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {group};
    if (managed) outputs.resize(Targets);
    for (unsigned i = 0; i < N; ++i) {
        const auto core = cores[i] = physical_core_id(args, 1, i, i);
        if (core >= PhysicalCoreCount || core_to_rank[core] >= 0)
            throw std::invalid_argument("duplicate MLA query Core");
        core_to_rank[core] = static_cast<int>(i);
        for (unsigned pe = 0; pe < 4; ++pe)
            members.push_back({device, core, pe});
        frames[i] = args.tensor(ws_base + i).ref();
        frames[i].manual_dep = true;
        if (frames[i].nbytes() < MinWs) throw std::invalid_argument("short MLA query workspace");
        const auto addr = frames[i].buffer.addr + frames[i].start_offset;
        const auto win = rt_wse_local_sram(core);
        ws_offs[i] = orchestration::frame_offset(win.base, win.bytes, addr, frames[i].nbytes(), MinWs, 64);
        ws_ptrs[i] = reinterpret_cast<uint8_t *>(addr);
        std::memset(ws_ptrs[i] + MetaBase, 0, MetaBytes);
        headers[i] = {0u, 0u, Absent, Absent, 0u, 0u, 0u, {}};
        blocks[i].add_inout(frames[i]);
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&blocks[i]);
    }
    auto find_owner = [&](unsigned index, uint32_t bytes) -> std::pair<unsigned, uint32_t> {
        const auto &v = args.tensor(index).ref();
        const auto addr = v.buffer.addr + v.start_offset * get_element_size(v.dtype);
        if (!v.is_contiguous || v.nbytes() < bytes) throw std::invalid_argument("invalid MLA query tensor");
        for (unsigned i = 0; i < N; ++i) {
            const auto win = rt_wse_local_sram(cores[i]);
            if (addr >= win.base && addr - win.base < win.bytes)
                return {i, orchestration::frame_offset(win.base, win.bytes, addr, bytes, bytes, 1)};
        }
        throw std::invalid_argument("MLA query tensor outside launch Cores");
    };
    std::array<unsigned, Sources> src_ranks{};
    std::array<uint32_t, Sources> src_offs{};
    for (unsigned s = 0; s < Sources; ++s) {
        const auto [r, off] = find_owner(src_base + s, GatherPayload);
        src_ranks[s] = r;
        src_offs[s] = off;
    }
    std::array<unsigned, Targets> dst_ranks{};
    std::array<uint32_t, Targets> dst_offs{};
    std::array<std::vector<unsigned>, 16> bcast_targets;
    if (managed) {
        for (unsigned i = 0; i < N; ++i) {
            const unsigned shard = i / 30, local = i % 30;
            const bool writes = local % 3 != 2;
            if (writes) {
                const unsigned t = 4 * (2 * (local / 3) + (local % 3 == 1)) + shard;
                const uint32_t shape[]{32, 512};
                outputs[t] = rt_wse_tensor(cores[i], TensorCreateInfo(shape, 2, DataType::BFLOAT16));
                if (rt_is_fatal()) throw std::runtime_error("MLA input allocation failed");
                dst_ranks[t] = i;
                dst_offs[t] = ws_offs[i] + Buf2Off;
                headers[i].managed_dst = 1u;
                const unsigned token = 2 * (t % 4) + (t / 8) % 2;
                const unsigned domain = (t / 4) % 2;
                bcast_targets[domain * 8 + token].push_back(t);
                blocks[i].add_output(outputs[t]);
            } else {
                const uint32_t one = 1u;
                auto &stub = stubs.emplace_back(
                    simpler::hbg::make_tensor_external(ws_ptrs[i], &one, 1, DataType::BFLOAT16, true)
                );
                blocks[i].add_input(stub);
            }
            blocks[i].add_scalar(group);
        }
    } else {
        for (unsigned i = 0; i < N; ++i) {
            const uint32_t one = 1u;
            auto &stub =
                stubs.emplace_back(simpler::hbg::make_tensor_external(ws_ptrs[i], &one, 1, DataType::BFLOAT16, true));
            blocks[i].add_input(stub);
            blocks[i].add_scalar(group);
        }
        for (unsigned t = 0; t < Targets; ++t) {
            const auto [r, off] = find_owner(t, BcastPayload);
            dst_ranks[t] = r;
            dst_offs[t] = off;
            const unsigned token = 2 * (t % 4) + (t / 8) % 2;
            const unsigned domain = (t / 4) % 2;
            bcast_targets[domain * 8 + token].push_back(t);
        }
    }

    for (unsigned domain = 0; domain < 2; ++domain) {
        std::array<unsigned, 8> rep_ranks{};
        for (unsigned s = 0; s < 8; ++s) {
            const unsigned d = s / 2, h = s % 2;
            wse::CollectiveGroup<4> g_grp{};
            std::array<wse::CollectiveBuffer, 4> g_bufs{};
            std::array<unsigned, 4> members_r{};
            for (unsigned m = 0; m < 4; ++m) {
                const unsigned head = 4 * (4 * h + m) + d;
                const unsigned s_idx = 32 * domain + head;
                const unsigned r = members_r[m] = src_ranks[s_idx];
                g_grp.members[m] = {device, cores[r]};
                const auto req = wse::gather_requirements(4, m, GatherPayload);
                g_bufs[m] = {
                    src_offs[s_idx],
                    GatherPayload,
                    m ? 0u : ws_offs[r] + Buf0Off,
                    m ? 0u : 4u * GatherPayload,
                    req.scratch_bytes ? ws_offs[r] + BufScrOff : 0u,
                    req.scratch_bytes,
                    req.counter_count ? ws_offs[r] + GatherNotifyOff : 0u,
                    req.counter_count
                };
                if (!wse::detail::valid_buffers(g_bufs[m], rt_wse_local_sram(cores[r]).bytes, false))
                    throw std::invalid_argument("invalid MLA query gather buffer");
            }
            for (unsigned m = 0; m < 4; ++m) {
                const unsigned r = members_r[m];
                headers[r].in_gather = 1u;
                detail::write_table(ws_ptrs[r] + GatherTblOff, g_grp, m, g_bufs);
            }
            rep_ranks[s] = members_r[0];
        }
        wse::CollectiveGroup<8> a_grp{};
        std::array<wse::CollectiveBuffer, 8> a_bufs{};
        for (unsigned s = 0; s < 8; ++s) {
            const unsigned r = rep_ranks[s];
            a_grp.members[s] = {device, cores[r]};
            const auto req = wse::alltoall_requirements(8, s, A2APayload);
            a_bufs[s] = {ws_offs[r] + Buf1Off,      8u * A2APayload,  ws_offs[r] + Buf2Off, 8u * A2APayload, 0u, 0u,
                         ws_offs[r] + A2ANotifyOff, req.counter_count};
            if (!wse::detail::valid_buffers(a_bufs[s], rt_wse_local_sram(cores[r]).bytes, false))
                throw std::invalid_argument("invalid MLA query alltoall buffer");
        }
        for (unsigned s = 0; s < 8; ++s) {
            const unsigned r = rep_ranks[s];
            headers[r].is_rep = 1u;
            detail::write_table(ws_ptrs[r] + A2ATblOff, a_grp, s, a_bufs);
        }
        for (unsigned token = 0; token < 8; ++token) {
            const unsigned g = domain * 8 + token;
            const auto &tgts = bcast_targets[g];
            if (tgts.size() != 5) throw std::invalid_argument("unexpected MLA query FA group size");
            const unsigned rep = rep_ranks[token];
            unsigned rep_dst = Absent;
            std::vector<unsigned> order{rep};
            std::vector<uint32_t> order_dst{0u};
            for (unsigned t : tgts) {
                if (dst_ranks[t] == rep) {
                    rep_dst = dst_offs[t];
                } else {
                    order.push_back(dst_ranks[t]);
                    order_dst.push_back(dst_offs[t]);
                }
            }
            order_dst[0] = rep_dst != Absent ? rep_dst : ws_offs[rep] + Buf1Off;
            auto install_bcast = [&](auto tag) {
                constexpr size_t K = decltype(tag)::value;
                wse::CollectiveGroup<K> b_grp{};
                std::array<wse::CollectiveBuffer, K> b_bufs{};
                for (size_t k = 0; k < K; ++k) {
                    const unsigned r = order[k];
                    b_grp.members[k] = {device, cores[r]};
                    const auto req =
                        wse::broadcast_requirements(static_cast<uint32_t>(K), static_cast<uint32_t>(k), BcastPayload);
                    b_bufs[k] = {
                        k ? 0u : ws_offs[r] + Buf0Off,
                        k ? 0u : BcastPayload,
                        order_dst[k],
                        BcastPayload,
                        0u,
                        0u,
                        req.counter_count ? ws_offs[r] + BcastNotifyOff + g * 8u : 0u,
                        req.counter_count
                    };
                    if (!wse::detail::valid_buffers(b_bufs[k], rt_wse_local_sram(cores[r]).bytes, false))
                        throw std::invalid_argument("invalid MLA query broadcast buffer");
                }
                for (size_t k = 0; k < K; ++k) {
                    const unsigned r = order[k];
                    if (k == 0) {
                        if (headers[r].bcast_root_g != Absent)
                            throw std::invalid_argument("duplicate MLA query broadcast root");
                        headers[r].bcast_root_g = g;
                        headers[r].bcast_root_n = static_cast<uint32_t>(K);
                        detail::write_table(ws_ptrs[r] + BcastRootTblOff, b_grp, 0u, b_bufs);
                    } else {
                        if (headers[r].bcast_recv_g != Absent)
                            throw std::invalid_argument("duplicate MLA query broadcast receiver");
                        headers[r].bcast_recv_g = g;
                        headers[r].bcast_recv_n = static_cast<uint32_t>(K);
                        detail::write_table(ws_ptrs[r] + BcastRecvTblOff, b_grp, static_cast<uint32_t>(k), b_bufs);
                    }
                }
            };
            if (order.size() == 5) install_bcast(std::integral_constant<size_t, 5>{});
            else if (order.size() == 6) install_bcast(std::integral_constant<size_t, 6>{});
            else throw std::invalid_argument("unexpected MLA query broadcast size");
        }
    }
    for (unsigned i = 0; i < N; ++i)
        std::memcpy(ws_ptrs[i] + HeaderOff, &headers[i], sizeof(headers[i]));
    orchestration::define_group(group, members, true);
    CoreTaskArgs launch_args;
    launch_args.launch_spec.set_block_num(N);
    launch_args.launch_spec.set_require_sync_start(true);
    orchestration::submit(216, launch_args, launch);
}

struct Arguments {
    const ChipTaskArgs &hc, &qa, &qkv, &cache, &hidden, &qr, &query;
};
inline auto deploy(
    orchestration::Composition &graph, const Arguments &args, const orchestration::Tasks &dependencies = {},
    const std::array<Tensor, 80> *x = nullptr, const std::array<Tensor, 80> *pre_mix = nullptr,
    void (*replicas)(const ChipTaskArgs &) = window_cache::deploy_replicas
) {
    std::vector<Tensor> hidden, qr, query;
    const auto norm = graph.call(
        args.hc,
        [=](const ChipTaskArgs &hc) {
            hc_qa::deploy_phase(hc, true, x, pre_mix);
        },
        dependencies
    );
    const auto delivered = graph.call(args.hidden, deploy_hidden, norm, hidden);
    // K1 reads local CUBE_A/CUBE_AS from K201 and does not consume the gathered Hidden.
    const auto front = graph.call(args.hc, hc_qa::deploy_projection, norm);
    const auto qa_tasks = graph.call(args.qa, qa_norm::deploy, front);
    const auto kv = graph.call(args.qkv, window_qkv::project_kv, delivered, hidden);
    const auto cache_prepared = graph.call(args.cache, window_cache::deploy_compute, kv);
    const auto qr_tasks = graph.call(args.qr, deploy_qr, qa_tasks, qr);
    const auto q = graph.call(args.qkv, window_qkv::project_query, qr_tasks, qr);
    const auto query_tasks = graph.call(args.query, deploy_query, q, query);
    const auto window = graph.call(args.cache, replicas, cache_prepared);
    return std::pair{orchestration::joined(query_tasks, window), std::move(query)};
}
}  // namespace dsv41::mla_prolog
