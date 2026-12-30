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
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>
#include <wse/collective_group.h>
#include <wse/collective_requirements.h>
#include "../../../../common/orchestration/collective_plan.h"
#include "../../../../common/orchestration/composition.h"
#include "../../../../common/peer_binding.h"
#include "layout.h"

namespace dsv41::gate {

struct PeerSend {
    uint32_t dst_core, src_off, dst_off, bytes, notify_off;
};
struct InputPhase {
    uint32_t has_recv, recv_bytes, recv_src_core, recv_notify_off, send_count;
};

template <size_t N>
inline void write_gate_table(
    uint8_t *dst, const wse::CollectiveGroup<N> &base, uint32_t rank, const std::array<wse::CollectiveBuffer, N> &bufs
) {
    auto grp = base;
    grp.local_rank = rank;
    constexpr size_t BufOff = (sizeof(wse::CollectiveGroup<N>) + 3u) & ~3u;
    std::memcpy(dst, &grp, sizeof(grp));
    std::memcpy(dst + BufOff, bufs.data(), sizeof(bufs));
}

inline void deploy(const ChipTaskArgs &root) {
    constexpr unsigned Blocks = 120, Header = 3, TxBase = Header + Blocks;
    const bool ep2 = unsigned(root.scalar_count()) == TxBase + 6;
    if (unsigned(root.tensor_count()) < Blocks || (!ep2 && unsigned(root.scalar_count()) != TxBase))
        throw std::invalid_argument("invalid gate root arguments");
    const auto device = rt_wse_device_id(), groups = root.scalar<unsigned>(0);
    const unsigned capacity = root.scalar<unsigned>(1);
    const auto control = root.scalar<uint64_t>(2);
    const unsigned peer_rank = control >> 32;
    unsigned routed_slots = 0;
    const unsigned score_group = groups & 7, dispatch_group = groups >> 3;
    if (!capacity || capacity % 8 || score_group >= WSE_GROUP_COUNT || dispatch_group >= WSE_GROUP_COUNT ||
        score_group == dispatch_group)
        throw std::invalid_argument("invalid gate Group or capacity");

    auto addr_off = [&](unsigned core, uint64_t addr, uint32_t bytes) {
        const auto win = rt_wse_local_sram(core);
        return orchestration::frame_offset(win.base, win.bytes, addr, bytes, bytes, 1);
    };

    std::vector<CoreTaskArgs> blocks(144);
    unsigned next_block = Blocks;
    std::array<Tensor, Blocks> views;
    std::vector<wse::GroupEndpoint> members, scoring;
    std::array<bool, 144> seen{};
    std::array<int, 144> core_to_rank;
    core_to_rank.fill(-1);
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {score_group, dispatch_group};
    std::array<unsigned, 5> roots{};
    std::array<unsigned, 80> shards{};
    std::array<std::vector<unsigned>, 5> slot_members;
    std::array<uint64_t, Blocks> bases{};
    std::array<uint8_t *, Blocks> ws_ptrs{};
    std::array<uint32_t, Blocks> ws_offs{};
    std::array<unsigned, Blocks> cores{};
    std::array<const Layout *, Blocks> frames{};
    std::array<CommHeader, Blocks> comm_hdrs{};
    std::array<InputPhase, Blocks> in_phases{};
    std::array<std::vector<PeerSend>, Blocks> in_sends;
    constexpr unsigned MaxExtSends = 2;
    std::array<std::vector<PeerSend>, 144> ext_sends;

    for (unsigned rank = 0; rank < Blocks; ++rank) {
        const uint64_t word = root.scalar<uint64_t>(Header + rank);
        const unsigned slot = static_cast<unsigned>((word >> 16) & 7u);
        if (slot > 4) throw std::invalid_argument("invalid gate role slot");
        const auto layer_tag = word >> 42;
        const unsigned core = static_cast<unsigned>(word & 255u);
        if (core >= seen.size() || seen[core]) throw std::invalid_argument("invalid gate owner");
        seen[core] = true;
        core_to_rank[core] = static_cast<int>(rank);
        cores[rank] = core;
        comm_hdrs[rank].device = device;
        comm_hdrs[rank].local_core = core;
        for (unsigned pe = 0; pe < 4; ++pe) {
            members.push_back({device, core, pe});
            if (((word >> 8) & 127) < 80) scoring.push_back(members.back());
        }
        auto &v = views[rank];
        v = root.tensor(rank).ref();
        v.manual_dep = true;
        if (!v.is_contiguous || v.dtype != DataType::UINT8 || v.nbytes() < sizeof(Layout))
            throw std::invalid_argument("invalid gate frame");
        const auto base = v.buffer.addr + v.start_offset;
        bases[rank] = base;
        const auto *l = frames[rank] = reinterpret_cast<const Layout *>(base);
        const auto arena = base + l->workspace;
        const bool is_root = slot && !((word >> 19) & 127);
        const uint64_t need_ws =
            is_root ? (DispBcastSrcOff + (slot == 4 ? HiddenFullBytes : 8u + capacity * 5288u)) : BaseWsBytes;
        if (l->workspace < sizeof(Layout) || l->workspace + need_ws + (layer_tag ? ExchangeBytes : 0) > v.nbytes())
            throw std::invalid_argument("invalid Gate exchange workspace");
        if (layer_tag) {
            if (!ep2 || layer_tag > 40 || !slot || slot > 3 || ((word >> 19) & 0x7fffff) || peer_rank > 1 ||
                capacity != 16 || (routed_slots & (1u << slot)))
                throw std::invalid_argument("invalid gate EP2 root");
            routed_slots |= 1u << slot;
        }
        const auto win = rt_wse_local_sram(core);
        ws_ptrs[rank] = reinterpret_cast<uint8_t *>(arena);
        ws_offs[rank] = orchestration::frame_offset(win.base, win.bytes, arena, v.nbytes() - l->workspace, need_ws, 64);
        std::memset(ws_ptrs[rank], 0, 64);
        std::memset(ws_ptrs[rank] + NotifyOff, 0, HeaderOff - NotifyOff);
        std::memset(ws_ptrs[rank] + PermOff, 0, 128);
        if (is_root) {
            std::memset(ws_ptrs[rank] + DummyHiddenSrcOff, 0, HiddenChunkBytes);
            std::memset(ws_ptrs[rank] + DummySelSrcOff, 0, 64);
        }
        const unsigned score = (word >> 8) & 127;
        if (score < 80) {
            shards[score] = rank;
            if (l->source && l->x) {
                const auto &ep = *reinterpret_cast<const peer::Endpoint *>(base + l->source);
                if (ep.core_id >= 144 || ep.core_id == core) throw std::invalid_argument("invalid Gate input source");
                in_phases[rank].recv_src_core = ep.core_id;
                in_phases[rank].recv_bytes = 1024u;
                in_phases[rank].recv_notify_off = ws_offs[rank];
                in_phases[rank].has_recv = 2u;
            }
        }
        if (slot) {
            slot_members[slot].push_back(rank);
            if (is_root) {
                roots[slot] = rank;
                comm_hdrs[rank].is_slot_root = 1u;
            }
        }
    }
    if (ep2 && routed_slots != 0b1110) throw std::invalid_argument("missing gate EP2 root");
    if (scoring.size() != 80 * 4) throw std::invalid_argument("invalid Gate scoring members");

    for (unsigned rank = 0; rank < Blocks; ++rank) {
        const auto *l = frames[rank];
        if (!l->source || !l->x) continue;
        const auto &ep = *reinterpret_cast<const peer::Endpoint *>(bases[rank] + l->source);
        if (in_phases[rank].has_recv == 2u) {
            const uint32_t src_off = addr_off(ep.core_id, ep.sram, 1024);
            const uint32_t dst_off = addr_off(cores[rank], bases[rank] + l->x, 1024);
            const uint32_t notify_off = in_phases[rank].recv_notify_off;
            in_phases[rank].has_recv = 1u;
            if (core_to_rank[ep.core_id] >= 0) {
                in_sends[core_to_rank[ep.core_id]].push_back({cores[rank], src_off, dst_off, 1024u, notify_off});
            } else {
                if (ext_sends[ep.core_id].size() >= MaxExtSends)
                    throw std::invalid_argument("Gate external sender exceeds scalar send capacity");
                ext_sends[ep.core_id].push_back({cores[rank], src_off, dst_off, 1024u, notify_off});
            }
        }
    }
    for (unsigned r = 0; r < Blocks; ++r) {
        in_phases[r].send_count = static_cast<uint32_t>(in_sends[r].size());
        const size_t needed = sizeof(InputPhase) + in_sends[r].size() * sizeof(PeerSend);
        if (needed > NotifyOff - InputPlanOff) throw std::invalid_argument("Gate input phase exceeds capacity");
        auto *dst_ptr = ws_ptrs[r] + InputPlanOff;
        std::memcpy(dst_ptr, &in_phases[r], sizeof(InputPhase));
        if (!in_sends[r].empty())
            std::memcpy(dst_ptr + sizeof(InputPhase), in_sends[r].data(), in_sends[r].size() * sizeof(PeerSend));
    }

    // Phase 1a: 4 x gather(20 or 21, 1024 B) -> allgather(4, 20480 B) for X hidden.
    for (unsigned g = 0; g < 4; ++g) {
        const unsigned rep = roots[1 + g];
        comm_hdrs[rep].hidden_rep_slot = g + 1u;
        std::vector<unsigned> order;
        std::vector<uint32_t> src_offs;
        auto find_shard = [&](unsigned r) -> int {
            for (unsigned local = 0; local < 20; ++local)
                if (shards[20 * g + local] == r) return static_cast<int>(local);
            return -1;
        };
        auto shard_src_off = [&](unsigned s_idx) {
            const unsigned r = shards[s_idx];
            const auto &l = *frames[r];
            const auto x = l.x ? bases[r] + l.x : reinterpret_cast<const peer::Endpoint *>(bases[r] + l.source)->sram;
            return addr_off(cores[r], x, HiddenChunkBytes);
        };
        const int rep_local = find_shard(rep);
        order.push_back(rep);
        src_offs.push_back(rep_local >= 0 ? shard_src_off(20 * g + rep_local) : ws_offs[rep] + DummyHiddenSrcOff);
        for (unsigned local = 0; local < 20; ++local) {
            const unsigned r = shards[20 * g + local];
            if (r == rep) continue;
            order.push_back(r);
            src_offs.push_back(shard_src_off(20 * g + local));
        }
        uint8_t perm[20]{};
        for (unsigned local = 0; local < 20; ++local) {
            for (size_t pos = 0; pos < order.size(); ++pos) {
                if (order[pos] == shards[20 * g + local]) {
                    perm[local] = static_cast<uint8_t>(pos);
                    break;
                }
            }
        }
        std::memcpy(ws_ptrs[rep] + PermOff, perm, sizeof(perm));
        auto install_hg = [&](auto tag) {
            constexpr size_t N = decltype(tag)::value;
            wse::CollectiveGroup<N> grp{};
            std::array<wse::CollectiveBuffer, N> bufs{};
            for (size_t i = 0; i < N; ++i) {
                const unsigned r = order[i];
                grp.members[i] = {device, cores[r]};
                const auto req =
                    wse::gather_requirements(static_cast<uint32_t>(N), static_cast<uint32_t>(i), HiddenChunkBytes);
                bufs[i] = {
                    src_offs[i],
                    HiddenChunkBytes,
                    i ? 0u : ws_offs[r] + HiddenGatherDstOff,
                    i ? 0u : static_cast<uint32_t>(N) * HiddenChunkBytes,
                    req.scratch_bytes ? ws_offs[r] + HiddenGatherScratchOff : 0u,
                    req.scratch_bytes,
                    req.counter_count ? ws_offs[r] + NotifyOff + g * HiddenGatherNotifyStride : 0u,
                    req.counter_count
                };
                if (!wse::detail::valid_buffers(bufs[i], rt_wse_local_sram(cores[r]).bytes, false))
                    throw std::invalid_argument("invalid Gate hidden gather buffer");
            }
            for (size_t i = 0; i < N; ++i) {
                const unsigned r = order[i];
                comm_hdrs[r].hidden_gather_mask |= 1u << g;
                comm_hdrs[r].hidden_gather_n[g] = static_cast<uint32_t>(N);
                write_gate_table(
                    ws_ptrs[r] + HiddenGatherTblBase + g * HiddenGatherTblStride, grp, static_cast<uint32_t>(i), bufs
                );
            }
        };
        if (order.size() == 20) install_hg(std::integral_constant<size_t, 20>{});
        else if (order.size() == 21) install_hg(std::integral_constant<size_t, 21>{});
        else throw std::invalid_argument("unexpected Gate hidden gather size");
    }
    {
        wse::CollectiveGroup<4> ag_grp{};
        std::array<wse::CollectiveBuffer, 4> ag_bufs{};
        for (size_t g = 0; g < 4; ++g) {
            const unsigned rep = roots[1 + g];
            ag_grp.members[g] = {device, cores[rep]};
            const auto req = wse::allgather_requirements(4, static_cast<uint32_t>(g), HiddenRetBytes);
            ag_bufs[g] = {
                ws_offs[rep] + HiddenRetSrcOff,
                HiddenRetBytes,
                ws_offs[rep] + HiddenAgDstOff,
                HiddenFullBytes,
                0u,
                0u,
                req.counter_count ? ws_offs[rep] + HiddenAgNotifyOff : 0u,
                req.counter_count
            };
            if (!wse::detail::valid_buffers(ag_bufs[g], rt_wse_local_sram(cores[rep]).bytes, false))
                throw std::invalid_argument("invalid Gate hidden allgather buffer");
        }
        for (size_t g = 0; g < 4; ++g)
            write_gate_table(ws_ptrs[roots[1 + g]] + HiddenAgTblOff, ag_grp, static_cast<uint32_t>(g), ag_bufs);
    }

    // Phase 1b: gather(8 or 9, 48 B) -> broadcast(3, 384 B) for Selection.
    {
        const unsigned sel_root = roots[1];
        comm_hdrs[sel_root].sel_is_root = 1u;
        std::vector<unsigned> order;
        std::vector<uint32_t> src_offs;
        int root_local = -1;
        for (unsigned i = 0; i < 8; ++i)
            if (shards[i] == sel_root) root_local = static_cast<int>(i);
        order.push_back(sel_root);
        src_offs.push_back(
            root_local >= 0 ? addr_off(cores[sel_root], bases[sel_root] + frames[sel_root]->selection, SelBytes) :
                              ws_offs[sel_root] + DummySelSrcOff
        );
        for (unsigned i = 0; i < 8; ++i) {
            const unsigned r = shards[i];
            if (r == sel_root) continue;
            order.push_back(r);
            src_offs.push_back(addr_off(cores[r], bases[r] + frames[r]->selection, SelBytes));
        }
        uint8_t sel_perm[8]{};
        for (unsigned i = 0; i < 8; ++i) {
            for (size_t pos = 0; pos < order.size(); ++pos) {
                if (order[pos] == shards[i]) {
                    sel_perm[i] = static_cast<uint8_t>(pos);
                    break;
                }
            }
        }
        std::memcpy(ws_ptrs[sel_root] + PermOff + 32, sel_perm, sizeof(sel_perm));
        auto install_sg = [&](auto tag) {
            constexpr size_t N = decltype(tag)::value;
            wse::CollectiveGroup<N> grp{};
            std::array<wse::CollectiveBuffer, N> bufs{};
            for (size_t i = 0; i < N; ++i) {
                const unsigned r = order[i];
                grp.members[i] = {device, cores[r]};
                const auto req = wse::gather_requirements(static_cast<uint32_t>(N), static_cast<uint32_t>(i), SelBytes);
                bufs[i] = {
                    src_offs[i],
                    SelBytes,
                    i ? 0u : ws_offs[r] + SelGatherDstOff,
                    i ? 0u : static_cast<uint32_t>(N) * SelBytes,
                    req.scratch_bytes ? ws_offs[r] + SelGatherScratchOff : 0u,
                    req.scratch_bytes,
                    req.counter_count ? ws_offs[r] + SelGatherNotifyOff : 0u,
                    req.counter_count
                };
                if (!wse::detail::valid_buffers(bufs[i], rt_wse_local_sram(cores[r]).bytes, false))
                    throw std::invalid_argument("invalid Gate selection gather buffer");
            }
            for (size_t i = 0; i < N; ++i) {
                const unsigned r = order[i];
                comm_hdrs[r].sel_gather_n = static_cast<uint32_t>(N);
                write_gate_table(ws_ptrs[r] + SelGatherTblOff, grp, static_cast<uint32_t>(i), bufs);
            }
        };
        if (order.size() == 8) install_sg(std::integral_constant<size_t, 8>{});
        else if (order.size() == 9) install_sg(std::integral_constant<size_t, 9>{});
        else throw std::invalid_argument("unexpected Gate selection gather size");

        wse::CollectiveGroup<3> sb_grp{};
        std::array<wse::CollectiveBuffer, 3> sb_bufs{};
        const unsigned targets[3] = {roots[1], roots[2], roots[3]};
        for (size_t i = 0; i < 3; ++i) {
            const unsigned r = targets[i];
            sb_grp.members[i] = {device, cores[r]};
            const auto req = wse::broadcast_requirements(3, static_cast<uint32_t>(i), SelFullBytes);
            sb_bufs[i] = {
                i ? 0u : ws_offs[r] + SelBcastSrcOff,
                i ? 0u : SelFullBytes,
                addr_off(cores[r], bases[r] + frames[r]->selected, SelFullBytes),
                SelFullBytes,
                0u,
                0u,
                req.counter_count ? ws_offs[r] + SelBcastNotifyOff : 0u,
                req.counter_count
            };
            if (!wse::detail::valid_buffers(sb_bufs[i], rt_wse_local_sram(cores[r]).bytes, false))
                throw std::invalid_argument("invalid Gate selection broadcast buffer");
        }
        for (size_t i = 0; i < 3; ++i)
            write_gate_table(ws_ptrs[targets[i]] + SelBcastTblOff, sb_grp, static_cast<uint32_t>(i), sb_bufs);
    }

    // Phase 2: 4 x wse::broadcast(24/24/24/36) for slot dispatch (Root src != dst).
    auto write_slot = [&](unsigned slot, auto tag) {
        constexpr size_t N = decltype(tag)::value;
        const auto &members_idx = slot_members[slot];
        if (members_idx.size() != N) throw std::invalid_argument("unexpected Gate slot member count");
        const unsigned leader = roots[slot];
        const bool shared = slot == 4;
        const uint32_t bytes = shared ? HiddenFullBytes : 8u + capacity * 5288u;
        std::vector<unsigned> order;
        order.push_back(leader);
        for (unsigned r : members_idx)
            if (r != leader) order.push_back(r);
        wse::CollectiveGroup<N> b_grp{};
        std::array<wse::CollectiveBuffer, N> b_bufs{};
        for (size_t i = 0; i < N; ++i) {
            const unsigned r = order[i];
            b_grp.members[i] = {device, cores[r]};
            const auto req = wse::broadcast_requirements(static_cast<uint32_t>(N), static_cast<uint32_t>(i), bytes);
            const uint64_t field = bases[r] + (shared ? frames[r]->full : frames[r]->dispatch);
            b_bufs[i] = {
                i ? 0u : ws_offs[r] + DispBcastSrcOff,
                i ? 0u : bytes,
                addr_off(cores[r], field, bytes),
                bytes,
                0u,
                0u,
                req.counter_count ? ws_offs[r] + DispBcastNotifyOff : 0u,
                req.counter_count
            };
            if (!wse::detail::valid_buffers(b_bufs[i], rt_wse_local_sram(cores[r]).bytes, false))
                throw std::invalid_argument("invalid Gate dispatch broadcast buffer");
        }
        for (size_t i = 0; i < N; ++i) {
            const unsigned r = order[i];
            comm_hdrs[r].disp_bcast_n = static_cast<uint32_t>(N);
            comm_hdrs[r].disp_bcast_bytes = bytes;
            write_gate_table(ws_ptrs[r] + DispBcastTblOff, b_grp, static_cast<uint32_t>(i), b_bufs);
        }
    };
    write_slot(1, std::integral_constant<size_t, 24>{});
    write_slot(2, std::integral_constant<size_t, 24>{});
    write_slot(3, std::integral_constant<size_t, 24>{});
    write_slot(4, std::integral_constant<size_t, 36>{});

    for (unsigned r = 0; r < Blocks; ++r)
        std::memcpy(ws_ptrs[r] + HeaderOff, &comm_hdrs[r], sizeof(CommHeader));

    // Write 80-rank AllReduce table directly using platform types.
    wse::CollectiveGroup<80> score_group_tbl{};
    std::array<wse::CollectiveBuffer, 80> score_bufs{};
    std::array<uint8_t *, 80> table_dests{};
    constexpr uint32_t payload = 12288;
    constexpr auto req = wse::uniform_requirements(80, payload, wse::allreduce_requirements<float>);
    constexpr auto scratch = req.scratch_bytes, counters = req.counter_count;
    static_assert(scratch + wse::collective_counter_bytes(counters) <= 24576);
    static_assert(sizeof(wse::CollectiveGroup<80>) + 80 * sizeof(wse::CollectiveBuffer) <= 3264);
    for (unsigned r = 0; r < 80; ++r) {
        const unsigned core = scoring[r * 4].core_id;
        const int owner = core_to_rank[core];
        if (owner < 0) throw std::invalid_argument("invalid Gate score owner");
        const auto win = rt_wse_local_sram(core);
        const auto &frame = views[owner];
        const auto off =
            orchestration::frame_offset(win.base, win.bytes, bases[owner], frame.nbytes(), frame.nbytes(), 64);
        const auto *l = frames[owner];
        score_group_tbl.members[r] = {device, core};
        const auto ws = off + l->collective;
        std::memset(reinterpret_cast<uint8_t *>(win.base + ws + scratch), 0, wse::collective_counter_bytes(counters));
        score_bufs[r] = {off + l->scores, payload, off + l->reduced, payload, ws, scratch, ws + scratch, counters};
        if (!wse::detail::valid_buffers(score_bufs[r], win.bytes, false))
            throw std::invalid_argument("invalid Gate AllReduce buffer layout");
        table_dests[r] = reinterpret_cast<uint8_t *>(bases[owner] + l->collective_table);
    }
    for (unsigned r = 0; r < 80; ++r) {
        score_group_tbl.local_rank = r;
        std::memcpy(table_dests[r], &score_group_tbl, sizeof(score_group_tbl));
        std::memcpy(table_dests[r] + sizeof(score_group_tbl), score_bufs.data(), sizeof(score_bufs));
    }

    for (unsigned rank = 0; rank < Blocks; ++rank) {
        const uint64_t word = root.scalar<uint64_t>(Header + rank);
        auto &block = blocks[rank];
        block.add_inout(views[rank]);
        block.add_scalar(capacity, control, device, word, groups);
        // EP2 roots reuse the first two external-send scalar slots for TX addresses.
        if (word >> 42) {
            const unsigned slot = (word >> 16) & 7u;
            const unsigned pair = TxBase + 2 * (slot - 1);
            block.add_scalar(root.scalar<uint64_t>(pair), root.scalar<uint64_t>(pair + 1));
        } else {
            block.add_scalar(0ull, 0ull);
        }
        block.add_scalar(0ull, 0ull);
        launch.placement.emplace_back(cores[rank]);
        launch.block_args.push_back(&block);
    }

    std::array<Tensor, 144> ext_src_views{};
    for (unsigned sc = 0; sc < 144; ++sc) {
        if (seen[sc] || ext_sends[sc].empty()) continue;
        if (next_block >= blocks.size()) throw std::invalid_argument("too many Gate blocks");
        auto &sender = blocks[next_block++];
        const auto src_win = rt_wse_local_sram(sc);
        const uint64_t need_addr = src_win.base + ext_sends[sc][0].src_off;
        const uint32_t need_bytes = ext_sends[sc][0].bytes;
        bool found_src = false;
        auto &src_view = ext_src_views[sc];
        for (int ti = Blocks; ti < root.tensor_count(); ++ti) {
            const auto candidate = root.tensor(ti).ref();
            const uint64_t caddr = candidate.buffer.addr + candidate.start_offset;
            if (caddr <= need_addr && need_addr + need_bytes <= caddr + candidate.nbytes()) {
                src_view = candidate;
                found_src = true;
                break;
            }
        }
        if (!found_src) {
            src_view = views[0];
            src_view.buffer.addr = need_addr;
            src_view.buffer.size = need_bytes;
            src_view.start_offset = 0;
            src_view.ndims = 1;
            src_view.shapes[0] = need_bytes;
            src_view.strides[0] = 1;
            src_view.is_contiguous = true;
        }
        src_view.manual_dep = true;
        sender.add_inout(src_view);
        const unsigned count = static_cast<unsigned>(ext_sends[sc].size());
        sender.add_scalar(
            capacity, control, device, uint64_t(127u << 8) | (uint64_t(sc & 0xffu) << 40) | (uint64_t(count) << 48),
            groups
        );
        for (unsigned i = 0; i < MaxExtSends; ++i) {
            if (i < count) {
                const auto &s = ext_sends[sc][i];
                sender.add_scalar(
                    uint64_t(s.src_off) | (uint64_t(s.dst_off) << 32),
                    uint64_t(s.notify_off) | (uint64_t(s.dst_core) << 32) | (uint64_t(s.bytes) << 40)
                );
            } else {
                sender.add_scalar(0ull, 0ull);
            }
        }
        launch.placement.emplace_back(sc);
        launch.block_args.push_back(&sender);
    }

    orchestration::define_group(score_group, scoring, true);
    orchestration::define_group(dispatch_group, members, true);
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(next_block);
    invocation.launch_spec.set_require_sync_start(true);
    orchestration::submit(238, invocation, launch);
}
}  // namespace dsv41::gate
