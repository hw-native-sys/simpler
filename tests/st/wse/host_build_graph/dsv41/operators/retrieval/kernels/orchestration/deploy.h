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

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "../../../../common/core_map.h"
#include "../../../../common/orchestration/composition.h"
#include "../../../../common/orchestration/collective_plan.h"
#include "../../../../common/peer_binding.h"
#include "layout.h"

namespace dsv41::retrieval {
inline constexpr unsigned Kernel = 138;
inline constexpr unsigned TensorCount = Blocks * Fields;

template <bool Layer = false>
inline void deploy(const ChipTaskArgs &args) {
    constexpr unsigned TokenCount = 8, CoreCount = TokenCount * Stripes, FirstGroup = 8;
    if (args.tensor_count() != CoreCount * Fields || (args.scalar_count() != 0 && args.scalar_count() != CoreCount / 8))
        throw std::invalid_argument("invalid Scan arguments");
    const auto device = rt_wse_device_id();
    std::array<CoreTaskArgs, PhysicalCoreCount> tasks;
    unsigned next_block = CoreCount;
    std::array<std::array<Tensor, Fields>, CoreCount> views;
    std::array<Tensor, PhysicalCoreCount> ext_views{};
    struct ExtCoreRole {
        bool is_cache_server = false;
        uint64_t server_arena_addr = 0;
        bool is_fa_receiver = false;
        unsigned fa_src_core = 0;
        uint64_t fa_dst_sram = 0;
        uint32_t fa_notify_off = 0;
        uint32_t fa_bytes = 0;
    };
    std::array<ExtCoreRole, PhysicalCoreCount> ext_roles{};
    std::array<uint64_t, PhysicalCoreCount> srv_arena_addrs{};
    std::array<uint32_t, PhysicalCoreCount> srv_arena_offs{};
    std::array<std::vector<wse::GroupEndpoint>, TokenCount> groups;
    std::vector<wse::GroupEndpoint> layer_members;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    std::array<const Plan *, CoreCount> plans{};
    std::array<uint32_t, CoreCount> roles_arr{};
    std::array<unsigned, CoreCount> cores{};
    std::array<uint64_t, CoreCount> bases{}, comm_addrs{};
    std::array<uint32_t, CoreCount> frame_offs{}, comm_offs{};
    std::array<int, PhysicalCoreCount> core_to_block;
    core_to_block.fill(-1);
    bool publish = false;
    for (unsigned token = 0; token < TokenCount; ++token) {
        const unsigned group = FirstGroup + token;
        launch.group_ids.push_back(group);
        for (unsigned stripe = 0; stripe < Stripes; ++stripe) {
            const unsigned block = token * Stripes + stripe;
            const unsigned owner = (token / 2) * 30 + 3 * (token % 2) + stripe / 5 + 6 * (stripe % 5);
            const auto core = physical_core_id(args, 0, block, owner);
            if (core >= PhysicalCoreCount || core_to_block[core] >= 0)
                throw std::invalid_argument("duplicate or invalid Scan Core");
            core_to_block[core] = static_cast<int>(block);
            cores[block] = core;
            for (unsigned pe = 0; pe < 4; ++pe)
                groups[token].push_back({device, core, pe});
            auto &v = views[block];
            auto &task = tasks[block];
            for (unsigned f = 0; f < Fields; ++f) {
                v[f] = args.tensor(Fields * block + f).ref();
                v[f].manual_dep = true;
            }
            const auto base = v[0].buffer.addr + v[0].start_offset;
            const auto win = rt_wse_local_sram(core);
            const auto &member = *reinterpret_cast<const Participant *>(base);
            if (member.token != token || member.stripe != stripe)
                throw std::invalid_argument("Scan participant order mismatch");
            const uint32_t comm_bytes = CommLeafBytes;
            if (v[0].nbytes() < comm_bytes) throw std::invalid_argument("short Scan comm arena");
            const uint64_t comm_addr = base + v[0].nbytes() - comm_bytes;
            const uint32_t frame_off =
                orchestration::frame_offset(win.base, win.bytes, base, v[0].nbytes(), comm_bytes, 1);
            const uint32_t comm_off =
                orchestration::frame_offset(win.base, win.bytes, comm_addr, comm_bytes, comm_bytes, 64);
            std::memset(reinterpret_cast<void *>(comm_addr), 0, C1ArenaOffset + C1ArenaBytes);
            bases[block] = base;
            comm_addrs[block] = comm_addr;
            frame_offs[block] = frame_off;
            comm_offs[block] = comm_off;
            roles_arr[block] = member.roles;
            if (member.roles & (Active | Root | Merge | C1 | Observe | FaReplica))
                plans[block] = reinterpret_cast<const Plan *>(base);
            if (member.roles & C1) publish = true;
            task.add_inout(v[0]);
            for (unsigned f = 1; f < Fields; ++f)
                task.add_input(v[f]);
            task.add_scalar(group | (Layer ? DirectLayerGroup << 8 : 0));
            task.add_scalar(comm_addr);
            launch.placement.emplace_back(core);
            launch.block_args.push_back(&task);
        }
        if constexpr (Layer) layer_members.insert(layer_members.end(), groups[token].begin(), groups[token].end());
    }

    // Bind each (Server, Reader) pair to an independent 2-rank group and disjoint Server counter slots.
    for (unsigned block = 0; block < CoreCount; ++block) {
        const auto *plan = plans[block];
        if (!plan || plan->cache == Absent || (roles_arr[block] & LocalCache)) continue;
        const auto *cache = reinterpret_cast<const peer::Endpoint *>(bases[block] + plan->cache);
        if (!cache[0].sram_visible || !cache[1].sram_visible || !cache[2].sram_visible || !cache[0].sram ||
            !cache[1].sram || !cache[2].sram || cache[0].published || cache[1].published || cache[2].published ||
            cache[0].core_id != cache[1].core_id || cache[0].core_id != cache[2].core_id ||
            cache[0].core_id >= PhysicalCoreCount || cache[2].extent < ServerArenaBytes)
            throw std::invalid_argument("invalid Scan remote cache endpoint");
        const unsigned srv_core = cache[0].core_id;
        const int srv_idx = core_to_block[srv_core];
        if (srv_idx >= 0 && static_cast<unsigned>(srv_idx) == block)
            throw std::invalid_argument("Scan remote reader unexpectedly local");
        const auto srv_win = rt_wse_local_sram(srv_core);
        if (!srv_arena_addrs[srv_core]) {
            const uint32_t arena_off = orchestration::frame_offset(
                srv_win.base, srv_win.bytes, cache[2].sram, cache[2].extent, ServerArenaBytes, 64
            );
            std::memset(reinterpret_cast<void *>(cache[2].sram), 0, ServerArenaBytes);
            srv_arena_addrs[srv_core] = cache[2].sram;
            srv_arena_offs[srv_core] = arena_off;
            if (srv_idx >= 0) {
                reinterpret_cast<CommArena *>(comm_addrs[srv_idx])->config.server_arena_addr = cache[2].sram;
            } else {
                ext_roles[srv_core].is_cache_server = true;
                ext_roles[srv_core].server_arena_addr = cache[2].sram;
            }
        } else if (srv_arena_addrs[srv_core] != cache[2].sram) {
            throw std::invalid_argument("mismatched Scan server arena on cache Core");
        }
        if (plan->codes == Absent || plan->scales == Absent)
            throw std::invalid_argument("Scan remote reader missing local staging buffers");
        auto *srv = reinterpret_cast<ServerArena *>(srv_arena_addrs[srv_core]);
        const uint32_t srv_off = srv_arena_offs[srv_core];
        auto *rdr_comm = reinterpret_cast<CommArena *>(comm_addrs[block]);
        const uint32_t idx = srv->reader_count++;
        if (idx >= MaxCacheReaders) throw std::invalid_argument("too many Scan cache readers");
        const uint32_t k_off =
            orchestration::frame_offset(srv_win.base, srv_win.bytes, cache[0].sram, cache[0].extent, 1, 1);
        const uint32_t s_off =
            orchestration::frame_offset(srv_win.base, srv_win.bytes, cache[1].sram, cache[1].extent, 1, 1);
        srv->split_k_offset = k_off;
        srv->split_s_offset = s_off;
        const uint32_t count_notify_off = srv_off + ServerArena::CountNotifiesOffset + 8u * idx;
        const uint32_t req_notify_off = srv_off + ServerArena::ReqNotifiesOffset + 8u * idx;
        const uint32_t count_dst_off = srv_off + ServerArena::PanelCountsOffset + 4u * idx;
        const uint32_t req_dst_off = srv_off + ServerArena::ServerReqsOffset + idx * PanelReqStride;
        const uint32_t data_notify_off = comm_offs[block] + static_cast<uint32_t>(offsetof(CommArena, cache_notify));
        wse::CollectiveGroup<2> pair_srv{}, pair_rdr{};
        pair_srv.members[0] = {device, srv_core};
        pair_srv.members[1] = {device, cores[block]};
        pair_srv.local_rank = 0;
        pair_rdr = pair_srv;
        pair_rdr.local_rank = 1;
        srv->entries()[idx] = {
            pair_srv,
            count_notify_off,
            req_notify_off,
            frame_offs[block] + plan->codes,
            frame_offs[block] + plan->scales,
            data_notify_off,
        };
        auto &rcfg = rdr_comm->config;
        rcfg.is_remote_reader = 1;
        rcfg.cache_pair = pair_rdr;
        rcfg.server_count_offset = count_dst_off;
        rcfg.server_count_notify = count_notify_off;
        rcfg.server_req_offset = req_dst_off;
        rcfg.server_req_notify = req_notify_off;
        rcfg.self_count_offset = comm_offs[block] + offsetof(CommArena, reader_panel_count);
        rcfg.self_req_offset = comm_offs[block] + offsetof(CommArena, reader_req);
        rcfg.self_data_notify = data_notify_off;
    }

    // Bind per-token 15-rank Gather and 2-rank Return collectives.
    for (unsigned token = 0; token < TokenCount; ++token) {
        const unsigned base_block = token * Stripes;
        unsigned merge_block = CoreCount, root_block = CoreCount;
        wse::CollectiveGroup<Stripes> tok_group{};
        for (unsigned s = 0; s < Stripes; ++s) {
            const unsigned b = base_block + s;
            tok_group.members[s] = {device, cores[b]};
            if (roles_arr[b] & Merge) merge_block = b;
            if (roles_arr[b] & Root) root_block = b;
        }
        if (merge_block < CoreCount && plans[merge_block] && (roles_arr[merge_block] & Gather)) {
            const auto *mp = plans[merge_block];
            if (mp->compact_ids == Absent || mp->compact_scores == Absent)
                throw std::invalid_argument("Scan merge missing compact summary buffers");
            const uint32_t m_ids_off = frame_offs[merge_block] + mp->compact_ids;
            const uint32_t m_scores_off = frame_offs[merge_block] + mp->compact_scores;
            const uint32_t m_notify_off = comm_offs[merge_block] + offsetof(CommArena, gather_notify);
            for (unsigned s = 0; s < Stripes; ++s) {
                const unsigned b = base_block + s;
                auto &cfg = reinterpret_cast<CommArena *>(comm_addrs[b])->config;
                cfg.has_gather = 1;
                cfg.gather_group = tok_group;
                cfg.gather_group.local_rank = s;
                cfg.merge_compact_ids_offset = m_ids_off;
                cfg.merge_compact_scores_offset = m_scores_off;
                cfg.merge_gather_notify = m_notify_off;
                if (plans[b] && plans[b]->ids != Absent) cfg.self_ids_offset = frame_offs[b] + plans[b]->ids;
                if (plans[b] && plans[b]->values != Absent) cfg.self_values_offset = frame_offs[b] + plans[b]->values;
            }
        }
        if (merge_block < CoreCount && root_block < CoreCount && plans[merge_block] &&
            (roles_arr[merge_block] & Return)) {
            const auto *mp = plans[merge_block];
            if (mp->returned == Absent || mp->header == Absent)
                throw std::invalid_argument("Scan return missing header endpoint");
            const auto &target = *reinterpret_cast<const peer::Endpoint *>(bases[merge_block] + mp->returned);
            const uint32_t bytes = 4u * (1u + mp->count);
            if (!target.sram_visible || !target.sram || target.published || target.core_id != cores[root_block] ||
                bytes > target.extent)
                throw std::invalid_argument("invalid Scan return target");
            const auto root_win = rt_wse_local_sram(cores[root_block]);
            const uint32_t src_off = frame_offs[merge_block] + mp->header;
            const uint32_t dst_off =
                orchestration::frame_offset(root_win.base, root_win.bytes, target.sram, target.extent, bytes, 4);
            const uint32_t notify_off = comm_offs[root_block] + offsetof(CommArena, return_notify);
            wse::CollectiveGroup<2> ret_pair{};
            ret_pair.members[0] = {device, cores[merge_block]};
            ret_pair.members[1] = {device, cores[root_block]};
            auto setup = [&](unsigned b, uint32_t rank) {
                auto &cfg = reinterpret_cast<CommArena *>(comm_addrs[b])->config;
                cfg.has_return = 1;
                cfg.return_pair = ret_pair;
                cfg.return_pair.local_rank = rank;
                cfg.return_src_offset = src_off;
                cfg.return_dst_offset = dst_off;
                cfg.return_notify_offset = notify_off;
                cfg.return_bytes = bytes;
            };
            setup(merge_block, 0);
            setup(root_block, 1);
        }
        if (publish) {
            for (unsigned s = 0; s < Stripes; ++s) {
                const unsigned b = base_block + s;
                auto *comm = reinterpret_cast<CommArena *>(comm_addrs[b]);
                comm->config.has_c1 = 1;
                std::memset(&comm->c1(), 0, sizeof(C1Arena));
            }
            auto endpoint_of = [&](unsigned idx, uint32_t Plan::*field) -> const peer::Endpoint & {
                const auto *record = plans[idx];
                if (!record || record->*field == Absent) throw std::invalid_argument("missing C1 output");
                return *reinterpret_cast<const peer::Endpoint *>(reinterpret_cast<uint64_t>(record) + (record->*field));
            };
            auto build_bcast = [&](const std::vector<unsigned> &order, uint32_t Plan::*field, unsigned limit,
                                   uint32_t root_dst_rel, uint32_t notify_rel, auto &&assign) {
                const unsigned root_b = base_block + order[0];
                const auto &src = endpoint_of(root_b, field);
                const uint32_t extent = static_cast<uint32_t>(src.extent);
                if (src.core_id != cores[root_b] || src.extent < 4 || src.extent > limit || src.extent % 4)
                    throw std::invalid_argument("invalid C1 output span");
                const auto src_win = rt_wse_local_sram(cores[root_b]);
                const uint32_t src_off =
                    orchestration::frame_offset(src_win.base, src_win.bytes, src.sram, extent, extent, 4);
                const uint32_t root_dst_off = comm_offs[root_b] + root_dst_rel;
                const size_t n = order.size();
                std::vector<wse::CollectiveBuffer> bufs(n);
                for (size_t r = 0; r < n; ++r) {
                    const unsigned b = base_block + order[r];
                    const auto win = rt_wse_local_sram(cores[b]);
                    const auto req =
                        wse::broadcast_requirements(static_cast<uint32_t>(n), static_cast<uint32_t>(r), extent);
                    if (r == 0) {
                        bufs[0] = {src_off, extent, root_dst_off, extent, 0u, 0u, 0u, req.counter_count};
                    } else {
                        const auto &dst = endpoint_of(b, field);
                        if (dst.core_id != cores[b] || dst.extent != src.extent)
                            throw std::invalid_argument("invalid C1 output span");
                        const uint32_t dst_off =
                            orchestration::frame_offset(win.base, win.bytes, dst.sram, extent, extent, 4);
                        bufs[r] = {0u, 0u, dst_off, extent, 0u, 0u, comm_offs[b] + notify_rel, req.counter_count};
                    }
                    if (!wse::detail::valid_buffers(bufs[r], win.bytes, false))
                        throw std::invalid_argument("invalid C1 broadcast buffer");
                }
                assign(order, bufs, extent);
            };
            unsigned fa_root = Stripes, pool_root = Stripes;
            std::vector<unsigned> fa_order, pool_order;
            for (unsigned s = 0; s < Stripes; ++s) {
                const auto *p = plans[base_block + s];
                if (!p || p->root_stripe >= Stripes) throw std::invalid_argument("invalid C1 replica group");
                if (p->member.roles & FaReplica) {
                    if (fa_root == Stripes) fa_root = p->root_stripe;
                    else if (fa_root != p->root_stripe) throw std::invalid_argument("mismatched C1 FA root");
                }
                if (p->member.roles & PoolReplica) {
                    if (pool_root == Stripes) pool_root = p->root_stripe;
                    else if (pool_root != p->root_stripe) throw std::invalid_argument("mismatched C1 pool root");
                }
            }
            if (fa_root < Stripes) {
                fa_order.push_back(fa_root);
                for (unsigned s = 0; s < Stripes; ++s) {
                    if (s != fa_root && (plans[base_block + s]->member.roles & FaReplica)) fa_order.push_back(s);
                }
                if (fa_order.size() != 10 && fa_order.size() != 11)
                    throw std::invalid_argument("unexpected C1 FA broadcast group size");
                build_bcast(
                    fa_order, &Plan::header, 2052, FaRootDstOffset,
                    static_cast<uint32_t>(offsetof(CommArena, fa_notify)),
                    [&](const std::vector<unsigned> &order, const std::vector<wse::CollectiveBuffer> &bufs,
                        uint32_t bytes) {
                        auto install = [&](auto tag) {
                            constexpr size_t N = decltype(tag)::value;
                            BroadcastTable<N> tbl{};
                            for (size_t r = 0; r < N; ++r) {
                                tbl.group.members[r] = {device, cores[base_block + order[r]]};
                                tbl.buffers[r] = bufs[r];
                            }
                            for (size_t r = 0; r < N; ++r) {
                                tbl.group.local_rank = static_cast<uint32_t>(r);
                                auto &c1 = reinterpret_cast<CommArena *>(comm_addrs[base_block + order[r]])->c1();
                                c1.fa_count = static_cast<uint32_t>(N);
                                c1.fa_bytes = bytes;
                                if constexpr (N == 10) c1.fa10 = tbl;
                                else c1.fa11 = tbl;
                            }
                        };
                        if (order.size() == 10) install(std::integral_constant<size_t, 10>{});
                        else install(std::integral_constant<size_t, 11>{});
                    }
                );
            }
            if (pool_root < Stripes) {
                pool_order.push_back(pool_root);
                for (unsigned s = 0; s < Stripes; ++s) {
                    if (s != pool_root && (plans[base_block + s]->member.roles & PoolReplica)) pool_order.push_back(s);
                }
                if (pool_order.size() != Stripes) throw std::invalid_argument("unexpected C1 pool broadcast size");
                build_bcast(
                    pool_order, &Plan::block_output, 8196, PoolRootDstOffset,
                    static_cast<uint32_t>(offsetof(CommArena, pool_notify)),
                    [&](const std::vector<unsigned> &order, const std::vector<wse::CollectiveBuffer> &bufs,
                        uint32_t bytes) {
                        BroadcastTable<Stripes> tbl{};
                        for (size_t r = 0; r < Stripes; ++r) {
                            tbl.group.members[r] = {device, cores[base_block + order[r]]};
                            tbl.buffers[r] = bufs[r];
                        }
                        for (size_t r = 0; r < Stripes; ++r) {
                            tbl.group.local_rank = static_cast<uint32_t>(r);
                            auto &c1 = reinterpret_cast<CommArena *>(comm_addrs[base_block + order[r]])->c1();
                            c1.pool_bytes = bytes;
                            c1.pool = tbl;
                        }
                    }
                );
            }
        } else {
            bool token_has_fa = false;
            for (unsigned s = 0; s < Stripes; ++s) {
                const unsigned b = base_block + s;
                if (plans[b] && (plans[b]->member.roles & FaReplica)) token_has_fa = true;
            }
            if (token_has_fa) {
                if (root_block >= CoreCount || !plans[root_block])
                    throw std::invalid_argument("missing C2 FA publication root");
                for (unsigned s = 0; s < Stripes; ++s)
                    reinterpret_cast<CommArena *>(comm_addrs[base_block + s])->config.has_c2_fa = 1;
                auto &root_c2 = reinterpret_cast<CommArena *>(comm_addrs[root_block])->c2_fa();
                const auto root_win = rt_wse_local_sram(cores[root_block]);
                for (unsigned s = 0; s < Stripes; ++s) {
                    const unsigned b = base_block + s;
                    const auto *p = plans[b];
                    if (!p || !(p->member.roles & FaReplica)) continue;
                    if (p->returned == Absent) throw std::invalid_argument("missing C2 FA return directory");
                    const uint32_t off =
                        p->returned + ((p->member.roles & Merge) && (p->member.roles & Return) ? 40u : 0u);
                    const auto *eps = reinterpret_cast<const peer::Endpoint *>(bases[b] + off);
                    const auto &dst = eps[0], &src = eps[1];
                    if (!src.sram_visible || !dst.sram_visible || !src.sram || !dst.sram || src.published ||
                        dst.published || src.core_id != cores[root_block] || dst.core_id >= PhysicalCoreCount ||
                        src.extent != dst.extent || src.extent < 4 || src.extent > 2052 || src.extent % 4)
                        throw std::invalid_argument("invalid C2 FA output span");
                    const uint32_t src_off =
                        orchestration::frame_offset(root_win.base, root_win.bytes, src.sram, src.extent, src.extent, 4);
                    const auto dst_win = rt_wse_local_sram(dst.core_id);
                    const uint32_t dst_off =
                        orchestration::frame_offset(dst_win.base, dst_win.bytes, dst.sram, dst.extent, dst.extent, 4);
                    if (root_c2.send_count >= 10) throw std::invalid_argument("too many C2 FA replicas");
                    const uint32_t extent = static_cast<uint32_t>(src.extent);
                    if (dst.core_id == cores[root_block]) {
                        if (src.sram != dst.sram) {
                            if (root_c2.self_bytes) throw std::invalid_argument("duplicate local C2 FA destination");
                            root_c2.self_src_addr = src.sram;
                            root_c2.self_dst_addr = dst.sram;
                            root_c2.self_bytes = extent;
                        }
                    } else if (core_to_block[dst.core_id] >= 0) {
                        const unsigned dst_block = static_cast<unsigned>(core_to_block[dst.core_id]);
                        auto *dst_comm = reinterpret_cast<CommArena *>(comm_addrs[dst_block]);
                        dst_comm->config.has_c2_fa = 1;
                        auto &dst_c2 = dst_comm->c2_fa();
                        if (dst_c2.recv_bytes) throw std::invalid_argument("duplicate C2 FA destination");
                        const uint32_t notify_off = comm_offs[dst_block] + offsetof(CommArena, fa_notify);
                        wse::CollectiveGroup<2> pair_send{0u, {{{device, cores[root_block]}, {device, dst.core_id}}}};
                        wse::CollectiveGroup<2> pair_recv{1u, {{{device, cores[root_block]}, {device, dst.core_id}}}};
                        root_c2.sends[root_c2.send_count++] = {pair_send, {1u, src_off, dst_off, extent, notify_off}};
                        dst_c2.recv_pair = pair_recv;
                        dst_c2.recv_notify_offset = notify_off;
                        dst_c2.recv_bytes = extent;
                    } else {
                        const uint32_t notify_off = dst_off + 2052u;
                        if (uint64_t(dst_off) + 2052u + 64u > dst_win.bytes)
                            throw std::invalid_argument("external C2 FA notify outside SRAM");
                        if (cores[root_block] >= 256 || dst.core_id >= 256)
                            throw std::invalid_argument("external C2 FA Core ID out of encoding range");
                        if (ext_roles[dst.core_id].is_fa_receiver)
                            throw std::invalid_argument("duplicate external C2 FA destination");
                        std::memset(reinterpret_cast<void *>(dst.sram + 2052u), 0, 8u);
                        wse::CollectiveGroup<2> pair_send{0u, {{{device, cores[root_block]}, {device, dst.core_id}}}};
                        root_c2.sends[root_c2.send_count++] = {pair_send, {1u, src_off, dst_off, extent, notify_off}};
                        auto &er = ext_roles[dst.core_id];
                        er.is_fa_receiver = true;
                        er.fa_src_core = cores[root_block];
                        er.fa_dst_sram = dst.sram;
                        er.fa_notify_off = notify_off;
                        er.fa_bytes = extent;
                    }
                }
            }
        }
    }

    // Emit at most one merged communication block per external physical Core.
    for (unsigned c = 0; c < PhysicalCoreCount; ++c) {
        const auto &er = ext_roles[c];
        if (!er.is_cache_server && !er.is_fa_receiver) continue;
        if (core_to_block[c] >= 0 || next_block >= PhysicalCoreCount)
            throw std::invalid_argument("invalid or overflowing external Scan block");
        auto &ext_view = ext_views[c];
        ext_view = views[0][0];
        ext_view.start_offset = 0;
        ext_view.ndims = 1;
        ext_view.strides[0] = 1;
        ext_view.is_contiguous = true;
        ext_view.manual_dep = true;
        auto &ext_task = tasks[next_block++];
        if (er.is_cache_server) {
            ext_view.buffer.addr = er.server_arena_addr;
            ext_view.buffer.size = ServerArenaBytes;
            ext_view.shapes[0] = ServerArenaBytes;
            ext_task.add_inout(ext_view);
            for (unsigned f = 1; f < Fields; ++f)
                ext_task.add_input(views[0][f]);
            if (er.is_fa_receiver) {
                auto *srv = reinterpret_cast<ServerArena *>(er.server_arena_addr);
                srv->fa_recv_bytes = er.fa_bytes;
                srv->fa_recv_notify_offset = er.fa_notify_off;
                srv->fa_recv_pair = {1u, {{{device, er.fa_src_core}, {device, c}}}};
                ext_task.add_scalar(0xC0000000u);
            } else {
                ext_task.add_scalar(0x40000000u);
            }
            ext_task.add_scalar(er.server_arena_addr);
        } else {
            ext_view.buffer.addr = er.fa_dst_sram;
            ext_view.buffer.size = 2052u + 64u;
            ext_view.shapes[0] = 2052u + 64u;
            ext_task.add_inout(ext_view);
            for (unsigned f = 1; f < Fields; ++f)
                ext_task.add_input(views[0][f]);
            ext_task.add_scalar(
                uint64_t(0x80000000u) | (uint64_t(er.fa_src_core & 0xffu) << 8) | (uint64_t(c & 0xffu) << 16) |
                    (uint64_t(device) << 32),
                uint64_t(er.fa_notify_off) | (uint64_t(er.fa_bytes) << 32)
            );
        }
        launch.placement.emplace_back(c);
        launch.block_args.push_back(&ext_task);
    }

    if constexpr (Layer) launch.group_ids.push_back(DirectLayerGroup);
    for (unsigned t = 0; t < TokenCount; ++t)
        orchestration::define_group(FirstGroup + t, groups[t]);
    if constexpr (Layer) orchestration::define_group(DirectLayerGroup, layer_members, true);
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(launch.placement.size());
    invocation.launch_spec.set_require_sync_start(true);
    orchestration::submit(Kernel, invocation, launch);
}
}  // namespace dsv41::retrieval
