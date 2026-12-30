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
#include <map>
#include <stdexcept>
#include <tuple>
#include <vector>
#include <wse/collective_group.h>
#include <wse/collective_requirements.h>
#include "../../../../common/core_map.h"
#include "../../../../common/orchestration/collective_plan.h"
#include "../../../../common/orchestration/composition.h"
#include "layout.h"

namespace dsv41::ffn {

struct TransferEdge {
    uint32_t src_rank, src_off, dst_rank, dst_off, bytes;
};

template <size_t N>
inline void write_group_alltoallv(
    const std::array<orchestration::Placement, N> &places, const std::array<uint8_t *, N> &dests,
    const std::array<uint32_t, N> &notifies, const std::vector<TransferEdge> &edges, const std::array<uint32_t, N> &caps
) {
    struct Span {
        uint32_t start, bytes;
    };
    std::array<std::vector<wse::AllToAllVSend>, N> sends{};
    std::array<uint32_t, N> incoming{};
    std::array<std::vector<Span>, N> dst_spans{};
    auto overlaps = [](uint32_t a, uint32_t n, uint32_t b, uint32_t m) {
        return n && m && uint64_t(a) < uint64_t(b) + m && uint64_t(b) < uint64_t(a) + n;
    };
    for (const auto &e : edges) {
        if (!e.bytes) continue;
        if (e.src_rank >= N || e.dst_rank >= N) throw std::invalid_argument("FFN transfer rank out of range");
        for (const auto &prev : dst_spans[e.dst_rank]) {
            if (overlaps(e.dst_off, e.bytes, prev.start, prev.bytes))
                throw std::invalid_argument("FFN transfer destinations overlap");
        }
        dst_spans[e.dst_rank].push_back({e.dst_off, e.bytes});
        if (overlaps(e.dst_off, e.bytes, notifies[e.dst_rank], 8u))
            throw std::invalid_argument("FFN transfer overlaps notify counter");
        if (e.src_rank != e.dst_rank) {
            if (overlaps(e.src_off, e.bytes, notifies[e.src_rank], 8u))
                throw std::invalid_argument("FFN transfer overlaps notify counter");
            incoming[e.dst_rank] += e.bytes;
        }
        sends[e.src_rank].push_back({e.dst_rank, e.src_off, e.dst_off, e.bytes, notifies[e.dst_rank]});
    }
    wse::CollectiveGroup<N> group{};
    for (size_t r = 0; r < N; ++r)
        group.members[r] = {places[r].device, places[r].core};
    for (size_t r = 0; r < N; ++r) {
        if (!dests[r]) continue;
        const uint64_t needed = sizeof(GroupHeader<N>) + sends[r].size() * sizeof(wse::AllToAllVSend);
        if (needed > caps[r]) throw std::invalid_argument("FFN alltoallv plan exceeds slot capacity");
        group.local_rank = static_cast<uint32_t>(r);
        GroupHeader<N> hdr{group, static_cast<uint32_t>(sends[r].size()), {notifies[r], incoming[r]}};
        std::memcpy(dests[r], &hdr, sizeof(hdr));
        if (!sends[r].empty()) {
            std::memcpy(dests[r] + sizeof(hdr), sends[r].data(), sends[r].size() * sizeof(wse::AllToAllVSend));
        }
    }
}

template <size_t N>
inline void write_ffn_table(
    uint8_t *dst, const wse::CollectiveGroup<N> &base, uint32_t rank, const std::array<wse::CollectiveBuffer, N> &bufs
) {
    auto grp = base;
    grp.local_rank = rank;
    constexpr size_t BufOff = (sizeof(wse::CollectiveGroup<N>) + 3u) & ~3u;
    std::memcpy(dst, &grp, sizeof(grp));
    std::memcpy(dst + BufOff, bufs.data(), sizeof(bufs));
}

inline void bind_combine_block(
    const ChipTaskArgs &args, unsigned index, unsigned rank, uint64_t dev_core, uint64_t control, CoreTaskArgs &block,
    Tensor &frame, Tensor &table, Tensor &workspace
) {
    frame = args.tensor(index).ref();
    table = args.tensor(index + 1).ref();
    const unsigned round = epoch(control);
    const auto bytes = round ? OutputBytes : CombineFrameBytes;
    if (args.tag(index) != TensorArgType::INOUT || args.tag(index + 1) != TensorArgType::INPUT || frame.ndims != 1 ||
        table.ndims != 1 || !frame.is_contiguous || !table.is_contiguous || frame.dtype != DataType::UINT8 ||
        table.dtype != DataType::UINT8 || table.nbytes() != table_bytes(round != 0) ||
        (frame.nbytes() != bytes && frame.nbytes() != bytes + CoefficientScratch))
        throw std::invalid_argument("Combine frame or source table");
    if (round) {
        workspace = args.tensor(index + 2).ref();
        if (args.tag(index + 2) != TensorArgType::INOUT || workspace.ndims != 1 || !workspace.is_contiguous ||
            workspace.dtype != DataType::UINT8 || workspace.nbytes() != SharedScratch + ExchangeBytes)
            throw std::invalid_argument("invalid EP2 Combine workspace");
    } else {
        // Preserve the single-rank stage ABI; its shared scratch is the frame's suffix.
        const unsigned split = frame.nbytes() - SharedScratch;
        workspace = frame.slice(0, split, frame.nbytes());
    }
    frame.manual_dep = table.manual_dep = true;
    block.add_inout(frame);
    block.add_input(table);
    block.add_scalar(uint64_t(rank), dev_core, control);
}

inline void prepare_transfers(
    const std::vector<std::array<Tensor, 2>> &views, std::vector<CoreTaskArgs> &blocks,
    std::array<Tensor, 144> &ext_src_views, WseLaunchSpec &launch, uint32_t capacity, bool keep
) {
    constexpr unsigned Owners = 120;
    const auto device = rt_wse_device_id();
    std::array<orchestration::Placement, Owners> places{};
    std::array<int, 144> core_to_rank;
    core_to_rank.fill(-1);
    std::array<const Layout *, Owners> layouts{};
    std::array<uint64_t, Owners> bases{};
    std::array<uint8_t *, Owners> ws_ptrs{};
    std::array<uint32_t, Owners> ws_offs{};
    std::array<uint8_t *, Owners> in_dests{};
    std::array<uint32_t, Owners> in_notifies{}, in_caps{};
    std::array<CommHeader, Owners> comm_hdrs{};
    std::vector<TransferEdge> in_edges;

    auto core_of = [&](unsigned r) {
        return launch.placement[r].core_id;
    };
    auto sram_off = [&](unsigned r, uint64_t addr, uint32_t bytes) {
        const auto win = rt_wse_local_sram(core_of(r));
        return orchestration::frame_offset(win.base, win.bytes, addr, bytes, bytes, 1);
    };
    const uint32_t pack_off = DynBaseOff;
    const uint32_t ag_dst_off = pack_off + PackCapStride * capacity;
    const uint32_t bc_dst_off = ag_dst_off + AgDstCapStride * capacity;
    const uint32_t g_scratch_off = DynBaseOff;
    const uint32_t g_dst_off = DynBaseOff;
    const uint32_t ag_dst_cap = AgDstCapStride * capacity;
    const uint32_t bc_dst_cap = BcDstCapStride * capacity;
    const uint32_t g_scratch_cap = GScratchCapStride * capacity;

    for (unsigned r = 0; r < Owners; ++r) {
        const auto c = core_of(r);
        core_to_rank[c] = static_cast<int>(r);
        places[r] = {device, c, 0u};
        const auto &v = views[r][0];
        const auto base = bases[r] = v.buffer.addr + v.start_offset;
        const auto *l = layouts[r] = reinterpret_cast<const Layout *>(base);
        const auto workspace = base + l->workspace;
        const bool is_root = (r == 0 || r == 30 || r == 60 || r == 90);
        const uint32_t need_ws = ffn_ws_bytes(capacity, is_root);
        if (l->workspace < sizeof(Layout) || l->workspace + need_ws > v.nbytes())
            throw std::invalid_argument("short FFN communication frame");
        ws_ptrs[r] = reinterpret_cast<uint8_t *>(workspace);
        const auto win = rt_wse_local_sram(c);
        ws_offs[r] =
            orchestration::frame_offset(win.base, win.bytes, workspace, v.nbytes() - l->workspace, need_ws, 64);
        std::memset(ws_ptrs[r], 0, 8);
        std::memset(ws_ptrs[r] + ExtNotifyOff, 0, DispatchPlan - ExtNotifyOff);
        std::memset(ws_ptrs[r] + NotifyOff, 0, AgTblOff - NotifyOff);
        std::memset(ws_ptrs[r] + GPermOff, 0, 4 * 80);
        in_notifies[r] = ws_offs[r];
        in_dests[r] = ws_ptrs[r] + 64;
        in_caps[r] = ExtNotifyOff - 64;
        auto *local_inputs = reinterpret_cast<uint64_t *>(workspace + 16);
        for (unsigned slot = 0; slot < 4; ++slot) {
            const auto &part = l->slots[slot];
            const unsigned root = 30 * slot;
            const bool projects = slot == 3 ? r >= 90 || r % 30 == 24 || r % 30 == 25 : r >= root && r < root + 24;
            local_inputs[slot] = base + part.input;
            if (!part.source) continue;
            const auto &ep = *reinterpret_cast<const peer::Endpoint *>(base + part.source);
            const unsigned bytes = (projects ? capacity * 5280 : 0) + 8 + (keep && part.local ? capacity * 8 : 0);
            if (ep.device_id != device || !ep.sram_visible || ep.extent != bytes)
                throw std::invalid_argument("invalid Gate dispatch span");
            if (c == ep.core_id) local_inputs[slot] = ep.sram;
        }
    }
    struct RawExtGate {
        uint32_t src_core, src_off, dst_rank, dst_off, bytes;
    };
    std::vector<RawExtGate> raw_ext;
    for (unsigned r = 0; r < Owners; ++r) {
        const auto &l = *layouts[r];
        const unsigned c = core_of(r);
        for (unsigned slot = 0; slot < 4; ++slot) {
            const auto &part = l.slots[slot];
            if (!part.source) continue;
            const auto &ep = *reinterpret_cast<const peer::Endpoint *>(bases[r] + part.source);
            if (ep.core_id >= 144) throw std::invalid_argument("Gate dispatch source Core out of range");
            if (c == ep.core_id) continue;
            const bool projects =
                slot == 3 ? r >= 90 || r % 30 == 24 || r % 30 == 25 : r >= 30 * slot && r < 30 * slot + 24;
            const unsigned bytes = (projects ? capacity * 5280 : 0) + 8 + (keep && part.local ? capacity * 8 : 0);
            const uint32_t dst_off = sram_off(r, bases[r] + part.input, bytes);
            if (core_to_rank[ep.core_id] >= 0) {
                const auto src_rank = static_cast<unsigned>(core_to_rank[ep.core_id]);
                in_edges.push_back({src_rank, sram_off(src_rank, ep.sram, bytes), r, dst_off, bytes});
            } else {
                const auto src_win = rt_wse_local_sram(ep.core_id);
                const uint32_t src_off =
                    orchestration::frame_offset(src_win.base, src_win.bytes, ep.sram, bytes, bytes, 1);
                raw_ext.push_back({ep.core_id, src_off, r, dst_off, bytes});
            }
        }
    }
    std::sort(raw_ext.begin(), raw_ext.end(), [](const RawExtGate &a, const RawExtGate &b) {
        return std::tie(a.src_core, b.bytes, a.src_off, a.dst_rank) <
               std::tie(b.src_core, a.bytes, b.src_off, b.dst_rank);
    });
    struct ExtRelay {
        uint32_t src_off, bytes, relay_rank, relay_dst_off;
    };
    struct ExtGateSend {
        uint32_t src_off, dst_off, bytes, notify_off, dst_core;
    };
    std::map<uint32_t, std::vector<ExtRelay>> ext_relays;
    std::map<uint32_t, std::vector<ExtGateSend>> ext_sends;
    std::array<ExtDispatchTable, Owners> ext_tables{};
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> ext_pair_slot;
    for (const auto &e : raw_ext) {
        auto &relays = ext_relays[e.src_core];
        bool covered = false;
        for (const auto &rl : relays) {
            if (rl.src_off <= e.src_off && uint64_t(e.src_off) + e.bytes <= uint64_t(rl.src_off) + rl.bytes) {
                in_edges.push_back(
                    {rl.relay_rank, rl.relay_dst_off + (e.src_off - rl.src_off), e.dst_rank, e.dst_off, e.bytes}
                );
                covered = true;
                break;
            }
        }
        if (covered) continue;
        relays.push_back({e.src_off, e.bytes, e.dst_rank, e.dst_off});
        const auto key = std::make_pair(e.src_core, e.dst_rank);
        uint32_t notify_off = 0;
        if (auto it = ext_pair_slot.find(key); it != ext_pair_slot.end()) {
            notify_off = ext_tables[e.dst_rank].entries[it->second].notify_offset;
            ext_tables[e.dst_rank].entries[it->second].bytes += e.bytes;
        } else {
            auto &tbl = ext_tables[e.dst_rank];
            if (tbl.count >= MaxExtGateSenders) throw std::invalid_argument("too many external Gate senders");
            const uint32_t slot = tbl.count++;
            notify_off = ws_offs[e.dst_rank] + ExtNotifyOff + slot * 8u;
            tbl.entries[slot] = {e.src_core, e.bytes, notify_off};
            ext_pair_slot[key] = slot;
        }
        ext_sends[e.src_core].push_back({e.src_off, e.dst_off, e.bytes, notify_off, core_of(e.dst_rank)});
    }
    const uint32_t has_any_ext = ext_sends.empty() ? 0u : 1u;
    for (unsigned r = 0; r < Owners; ++r) {
        ext_tables[r].device = device;
        ext_tables[r].self_core = core_of(r);
        ext_tables[r].has_any_ext = has_any_ext;
        std::memcpy(ws_ptrs[r] + ExtRecvOff, &ext_tables[r], sizeof(ExtDispatchTable));
    }
    unsigned next_block = Owners;
    for (const auto &[src_core, sends] : ext_sends) {
        if (sends.size() > MaxExtGateSendsPerCore)
            throw std::invalid_argument("external Gate sender exceeds scalar descriptor capacity");
        if (next_block >= blocks.size() || device >= 256 || src_core >= 256)
            throw std::invalid_argument("too many FFN external Gate sender blocks");
        auto &sender = blocks[next_block++];
        auto &src_view = ext_src_views[src_core];
        const auto src_win = rt_wse_local_sram(src_core);
        src_view = views[0][0];
        src_view.buffer.addr = src_win.base + sends[0].src_off;
        src_view.buffer.size = sends[0].bytes;
        src_view.start_offset = 0;
        src_view.ndims = 1;
        src_view.shapes[0] = sends[0].bytes;
        src_view.strides[0] = 1;
        src_view.is_contiguous = true;
        src_view.manual_dep = true;
        sender.add_inout(views[0][0]);
        sender.add_input(src_view);
        sender.add_scalar(
            0ull, uint64_t(device & 0xffu) | (uint64_t(src_core & 0xffu) << 8) | (uint64_t(sends.size() & 0xffu) << 16)
        );
        for (size_t i = 0; i < MaxExtGateSendsPerCore; ++i) {
            if (i < sends.size()) {
                const auto &s = sends[i];
                if (s.bytes >= (1u << 24) || s.dst_core >= 256)
                    throw std::invalid_argument("external Gate dispatch exceeds scalar encoding");
                const uint64_t s0 = uint64_t(s.src_off) | (uint64_t(s.dst_off) << 32);
                const uint64_t s1 = uint64_t(s.bytes) | (uint64_t(s.notify_off) << 24) | (uint64_t(s.dst_core) << 56);
                sender.add_scalar(s0, s1);
            } else {
                sender.add_scalar(0ull, 0ull);
            }
        }
        launch.placement.emplace_back(src_core);
        launch.block_args.push_back(&sender);
    }
    write_group_alltoallv<Owners>(places, in_dests, in_notifies, in_edges, in_caps);

    for (unsigned slot = 0; slot < 4; ++slot) {
        const unsigned root = 30 * slot;
        const unsigned first = slot == 3 ? 80 : 0;
        const unsigned columns = slot == 3 ? 40 : 80;
        const unsigned out_bytes = 2 * (5120 / columns);
        const unsigned up_count = slot == 3 ? 36 : 24;
        const uint32_t pack_stride = slot == 3 ? SharedPackStride : RoutedPackStride;
        std::vector<unsigned> up_order;
        std::vector<unsigned> inter;
        std::vector<unsigned> non_inter;
        auto is_down = [&](unsigned r) {
            return r >= first && r < first + columns;
        };
        for (unsigned i = 0; i < up_count; ++i) {
            const unsigned u = i < 30 ? root + i : 30 * ((i - 30) / 2) + 24 + i % 2;
            up_order.push_back(u);
            if (is_down(u)) inter.push_back(u);
        }
        if (inter.empty()) throw std::invalid_argument("empty FFN Up/Down intersection");
        auto in_up = [&](unsigned r) {
            return std::find(up_order.begin(), up_order.end(), r) != up_order.end();
        };
        for (unsigned d = first; d < first + columns; ++d)
            if (!in_up(d)) non_inter.push_back(d);

        // Up allgather(24 or 36, rows * pack_stride).
        auto install_ag = [&](auto tag) {
            constexpr size_t N = decltype(tag)::value;
            wse::CollectiveGroup<N> grp{};
            std::array<wse::CollectiveBuffer, N> bufs{};
            for (size_t i = 0; i < N; ++i) {
                const unsigned r = up_order[i];
                grp.members[i] = {device, core_of(r)};
                const auto req = wse::allgather_requirements(
                    static_cast<uint32_t>(N), static_cast<uint32_t>(i), capacity * pack_stride
                );
                bufs[i] = {
                    ws_offs[r] + pack_off,
                    capacity * pack_stride,
                    ws_offs[r] + ag_dst_off,
                    ag_dst_cap,
                    0u,
                    0u,
                    req.counter_count ? ws_offs[r] + NotifyOff + slot * 192u : 0u,
                    req.counter_count
                };
                if (!wse::detail::valid_buffers(bufs[i], rt_wse_local_sram(core_of(r)).bytes, false))
                    throw std::invalid_argument("invalid FFN Up allgather buffer");
            }
            for (size_t i = 0; i < N; ++i) {
                const unsigned r = up_order[i];
                comm_hdrs[r].ag_n[slot] = static_cast<uint32_t>(N);
                comm_hdrs[r].ag_stride[slot] = pack_stride;
                write_ffn_table(ws_ptrs[r] + AgTblOff, grp, static_cast<uint32_t>(i), bufs);
            }
        };
        if (up_count == 24) install_ag(std::integral_constant<size_t, 24>{});
        else install_ag(std::integral_constant<size_t, 36>{});

        // Concurrent intersection-root broadcasts (size 2..4) to Down \ Up.
        std::vector<std::vector<unsigned>> groups(inter.size());
        for (size_t i = 0; i < inter.size(); ++i)
            groups[i].push_back(inter[i]);
        for (size_t k = 0; k < non_inter.size(); ++k)
            groups[k % inter.size()].push_back(non_inter[k]);
        for (const auto &g : groups) {
            if (g.size() == 1) {
                comm_hdrs[g[0]].bc_is_root[slot] = 1u;
                continue;
            }
            comm_hdrs[g[0]].bc_is_root[slot] = 1u;
            auto install_bc = [&](auto tag) {
                constexpr size_t N = decltype(tag)::value;
                wse::CollectiveGroup<N> grp{};
                std::array<wse::CollectiveBuffer, N> bufs{};
                for (size_t i = 0; i < N; ++i) {
                    const unsigned r = g[i];
                    grp.members[i] = {device, core_of(r)};
                    const auto req = wse::broadcast_requirements(
                        static_cast<uint32_t>(N), static_cast<uint32_t>(i), up_count * capacity * pack_stride
                    );
                    bufs[i] = {
                        i ? 0u : ws_offs[r] + ag_dst_off,
                        i ? 0u : ag_dst_cap,
                        ws_offs[r] + bc_dst_off,
                        bc_dst_cap,
                        0u,
                        0u,
                        req.counter_count ? ws_offs[r] + NotifyOff + slot * 192u + AgNotifyStride : 0u,
                        req.counter_count
                    };
                    if (!wse::detail::valid_buffers(bufs[i], rt_wse_local_sram(core_of(r)).bytes, false))
                        throw std::invalid_argument("invalid FFN Up->Down broadcast buffer");
                }
                for (size_t i = 0; i < N; ++i) {
                    const unsigned r = g[i];
                    comm_hdrs[r].bc_n[slot] = static_cast<uint32_t>(N);
                    write_ffn_table(
                        ws_ptrs[r] + BcTblBaseOff + slot * BcTblStride, grp, static_cast<uint32_t>(i), bufs
                    );
                }
            };
            if (g.size() == 2) install_bc(std::integral_constant<size_t, 2>{});
            else if (g.size() == 3) install_bc(std::integral_constant<size_t, 3>{});
            else if (g.size() == 4) install_bc(std::integral_constant<size_t, 4>{});
            else throw std::invalid_argument("unexpected FFN Up->Down broadcast fanout");
        }

        // Down -> Root gather(80 or 40, rows * out_bytes).
        std::vector<unsigned> g_order;
        g_order.push_back(root);
        for (unsigned d = first; d < first + columns; ++d)
            if (d != root) g_order.push_back(d);
        std::vector<uint8_t> perm(columns);
        for (size_t pos = 0; pos < columns; ++pos) {
            const unsigned dst = g_order[pos];
            const unsigned shard = keep ? dst - first : (dst == root ? 0 : dst - first + (dst < root));
            perm[pos] = static_cast<uint8_t>(shard);
        }
        std::memcpy(ws_ptrs[root] + GPermOff + slot * 80u, perm.data(), columns);
        comm_hdrs[root].g_is_root[slot] = 1u;
        comm_hdrs[root].g_columns[slot] = columns;
        auto install_g = [&](auto tag) {
            constexpr size_t N = decltype(tag)::value;
            wse::CollectiveGroup<N> grp{};
            std::array<wse::CollectiveBuffer, N> bufs{};
            for (size_t i = 0; i < N; ++i) {
                const unsigned r = g_order[i];
                const auto &part = layouts[r]->slots[slot];
                const auto req =
                    wse::gather_requirements(static_cast<uint32_t>(N), static_cast<uint32_t>(i), capacity * out_bytes);
                if (req.scratch_bytes > g_scratch_cap)
                    throw std::invalid_argument("FFN Down gather scratch exceeds budget");
                grp.members[i] = {device, core_of(r)};
                bufs[i] = {
                    sram_off(r, bases[r] + part.local, capacity * out_bytes),
                    capacity * out_bytes,
                    i ? 0u : ws_offs[r] + g_dst_off,
                    i ? 0u : static_cast<uint32_t>(N) * capacity * out_bytes,
                    req.scratch_bytes ? ws_offs[r] + g_scratch_off : 0u,
                    req.scratch_bytes,
                    req.counter_count ? ws_offs[r] + NotifyOff + slot * 192u + AgNotifyStride + BcNotifyStride : 0u,
                    req.counter_count
                };
                if (!wse::detail::valid_buffers(bufs[i], rt_wse_local_sram(core_of(r)).bytes, false))
                    throw std::invalid_argument("invalid FFN Down gather buffer");
            }
            for (size_t i = 0; i < N; ++i) {
                const unsigned r = g_order[i];
                comm_hdrs[r].g_n[slot] = static_cast<uint32_t>(N);
                comm_hdrs[r].g_out_bytes[slot] = out_bytes;
                write_ffn_table(ws_ptrs[r] + GTblBaseOff + slot * GTblStride, grp, static_cast<uint32_t>(i), bufs);
            }
        };
        if (columns == 80) install_g(std::integral_constant<size_t, 80>{});
        else install_g(std::integral_constant<size_t, 40>{});
    }
    for (unsigned r = 0; r < Owners; ++r)
        std::memcpy(ws_ptrs[r] + CommHeaderOff, &comm_hdrs[r], sizeof(CommHeader));
}

inline void deploy(const ChipTaskArgs &root) {
    constexpr unsigned Header = 3;
    constexpr unsigned Blocks = 120;
    if (unsigned(root.scalar_count()) != Header + Blocks || unsigned(root.tensor_count()) < Blocks)
        throw std::invalid_argument("invalid ffn root arguments");
    const auto device = rt_wse_device_id(), groups = root.scalar<unsigned>(0);
    const unsigned capacity = root.scalar<unsigned>(1), extra = root.scalar<unsigned>(2);
    if (!capacity || capacity % 8 || groups >= WSE_GROUP_COUNT)
        throw std::invalid_argument("invalid ffn Group or capacity");

    std::vector<CoreTaskArgs> blocks(144);
    std::vector<std::array<Tensor, 2>> views(Blocks);
    std::array<Tensor, 144> ext_src_views{};
    std::vector<wse::GroupEndpoint> members;
    std::array<bool, 144> seen{};
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {groups};
    for (unsigned rank = 0; rank < Blocks; ++rank) {
        const uint64_t word = root.scalar<uint64_t>(Header + rank);
        const unsigned core = static_cast<unsigned>(word & 255u);
        if (core >= seen.size() || seen[core]) throw std::invalid_argument("invalid ffn owner");
        seen[core] = true;
        for (unsigned pe = 0; pe < 4; ++pe)
            members.push_back({device, core, pe});
        auto &v = views[rank];
        v[0] = root.tensor(rank).ref();
        v[0].manual_dep = true;
        if (!v[0].is_contiguous || v[0].dtype != DataType::UINT8 || v[0].nbytes() < sizeof(Layout))
            throw std::invalid_argument("invalid ffn frame");
        v[1] = v[0].slice(0, 0, 1);
        v[1].manual_dep = true;
        auto &block = blocks[rank];
        block.add_inout(v[0]);
        block.add_input(v[1]);
        block.add_scalar(capacity, extra, word, groups);
        for (unsigned pad = 0; pad < 10; ++pad)
            block.add_scalar(0ull);
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&block);
    }
    prepare_transfers(views, blocks, ext_src_views, launch, capacity, extra);
    orchestration::define_group(groups, members, true);
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(launch.placement.size());
    invocation.launch_spec.set_require_sync_start(true);
    orchestration::submit(244, invocation, launch);
}

inline void deploy_combine(const ChipTaskArgs &args) {
    constexpr unsigned Blocks = 80;
    if (!args.scalar_count()) throw std::invalid_argument("missing Combine control");
    const auto device = rt_wse_device_id();
    const auto control = args.scalar<uint64_t>(0);
    const unsigned group = control & 7, round = epoch(control);
    if (group >= WSE_GROUP_COUNT || control >> 41 || round > 40 || (!round && peer_rank(control)) ||
        unsigned(args.scalar_count()) != (round ? 1 + 2 * Blocks : 1))
        throw std::invalid_argument("invalid Combine Group or EP2 configuration");
    const unsigned stride = round ? 3 : 2;
    if (unsigned(args.tensor_count()) != (stride + 1) * Blocks) throw std::invalid_argument("invalid Combine tensors");
    std::vector<CoreTaskArgs> tasks(144);
    unsigned next_task = Blocks;
    std::vector<std::array<Tensor, 3>> views(Blocks);
    std::vector<wse::GroupEndpoint> members;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {group};
    std::array<orchestration::Placement, Blocks> receivers{};
    std::array<uint8_t *, Blocks> arena_ptrs{};
    std::array<uint64_t, Blocks> landing_addrs{};
    std::array<int, 144> core_to_rank;
    core_to_rank.fill(-1);
    std::array<uint8_t *, Blocks> plan_dests{};
    std::array<uint32_t, Blocks> plan_notifies{};
    std::vector<TransferEdge> internal_edges;

    struct RawExtSend {
        uint32_t src_core, src_off, dst_core, dst_rank, dst_off, bytes;
    };
    std::vector<RawExtSend> raw_ext;

    auto sram_off = [&](unsigned core, uint64_t addr, uint32_t bytes) {
        const auto win = rt_wse_local_sram(core);
        return orchestration::frame_offset(win.base, win.bytes, addr, bytes, bytes, 1);
    };

    std::array<const CombineSources *, Blocks> srcs{};
    std::array<uint64_t, Blocks> cursors{};
    std::array<uint64_t, Blocks> arena_bases{};
    uint64_t selection = 0;
    unsigned root = 0;

    for (unsigned rank = 0; rank < Blocks; ++rank) {
        auto arena = args.tensor(stride * Blocks + rank).ref();
        const auto base = arena.buffer.addr + arena.start_offset;
        const unsigned core = physical_core_id(interleaved_owner(rank));
        const auto win = rt_wse_local_sram(core);
        if (base < win.base || base - win.base >= win.bytes || arena.nbytes() != 32768)
            throw std::invalid_argument("invalid Combine workspace");
        core_to_rank[core] = static_cast<int>(rank);
        arena_bases[rank] = base;
        arena_ptrs[rank] = reinterpret_cast<uint8_t *>(base);
        cursors[rank] = base + LandingOffset;
        receivers[rank] = {
            device, core, orchestration::frame_offset(win.base, win.bytes, base, arena.nbytes(), 32768, 64)
        };
        std::memset(arena_ptrs[rank] + PlanOffset, 0, 8);
        std::memset(arena_ptrs[rank] + ExtInfoOffset, 0, sizeof(ExtRecvTable));
        std::memset(arena_ptrs[rank] + ExtNotifyOffset, 0, MaxExtRecvs * 8);
        plan_notifies[rank] = receivers[rank].offset + PlanOffset;
        plan_dests[rank] = arena_ptrs[rank] + PlanOffset + 64;
        std::memset(arena_ptrs[rank] + SelGatherNotifyOff, 0, 64);
        std::memset(arena_ptrs[rank] + SelGatherDummyOff, 0, 64);
        std::memset(arena_ptrs[rank] + SelGatherHdrOff, 0, sizeof(SelGatherHeader));
        for (unsigned pe = 0; pe < 4; ++pe)
            members.push_back({device, core, pe});
        auto &task = tasks[rank];
        auto &v = views[rank];
        bind_combine_block(
            args, stride * rank, rank, uint64_t(device) | (uint64_t(core & 0xffu) << 32), control, task, v[0], v[1],
            v[2]
        );
        srcs[rank] = reinterpret_cast<const CombineSources *>(v[1].buffer.addr + v[1].start_offset);
        landing_addrs[rank] = v[2].buffer.addr + v[2].start_offset;
        sram_off(core, landing_addrs[rank], v[2].nbytes());
        if (!selection && srcs[rank]->selection[0].core_id == core) {
            bool replica = true;
            for (unsigned i = 0; i < 8; ++i) {
                const auto &ep = srcs[rank]->selection[i];
                replica &= ep.sram_visible && ep.device_id == device && ep.core_id == core && ep.extent == 48 &&
                           ep.sram == srcs[rank]->selection[0].sram + 48 * i;
            }
            if (replica) {
                root = rank;
                selection = srcs[rank]->selection[0].sram;
            }
        }
        launch.placement.emplace_back(core);
    }

    auto schedule_move = [&](unsigned src_core, uint64_t src_addr, unsigned dst_rank, uint64_t dst_addr,
                             uint32_t bytes) {
        const unsigned dst_core = receivers[dst_rank].core;
        if (src_core == dst_core && src_addr == dst_addr) return false;
        const auto src_off = sram_off(src_core, src_addr, bytes);
        const auto dst_off = sram_off(dst_core, dst_addr, bytes);
        const int src_rank = src_core < 144 ? core_to_rank[src_core] : -1;
        if (src_rank >= 0) {
            internal_edges.push_back({static_cast<uint32_t>(src_rank), src_off, dst_rank, dst_off, bytes});
        } else {
            raw_ext.push_back({src_core, src_off, dst_core, dst_rank, dst_off, bytes});
        }
        return true;
    };

    for (unsigned rank = 0; rank < Blocks; ++rank) {
        const auto core = receivers[rank].core;
        const auto &src = *srcs[rank];
        auto &local = *reinterpret_cast<CombineInputs *>(arena_ptrs[rank]);
        auto deliver = [&](const peer::Endpoint &ep, unsigned bytes) {
            if (ep.device_id != device || !ep.sram_visible || ep.extent != bytes)
                throw std::invalid_argument("invalid Combine source");
            if (ep.core_id == core) return ep.sram;
            const auto dst = cursors[rank];
            cursors[rank] = (dst + bytes + 63) & ~63ull;
            if (cursors[rank] > arena_bases[rank] + BroadcastOffset)
                throw std::invalid_argument("short Combine landing");
            schedule_move(ep.core_id, ep.sram, rank, dst, bytes);
            return dst;
        };
        for (unsigned slot = 0; slot < 3; ++slot)
            local.packed[slot] = deliver(src.packed[slot], round ? 2048 : 1024);
        local.post_z = deliver(src.post_z, XBytes);
        local.coefficients = deliver(src.coefficients, 768);
        local.shared = landing_addrs[rank];
        if (round) {
            local.remote = local.shared + SharedScratch + ReturnBytes;
        } else {
            const auto *remote = reinterpret_cast<const peer::Endpoint *>(srcs[rank] + 1);
            local.remote = deliver(*remote, ReturnBytes);
        }
        const auto &shared = src.packed[3];
        if (shared.extent != 2048 || shared.device_id != device || !shared.sram_visible)
            throw std::invalid_argument("invalid shared Down shard");
        const int shared_rank = shared.core_id < 144 ? core_to_rank[shared.core_id] : -1;
        if (shared_rank >= 0) {
            for (unsigned token = 0; token < 8; ++token) {
                schedule_move(
                    shared.core_id, shared.sram + (2 * token + rank % 2) * 128, rank, landing_addrs[rank] + token * 128,
                    128
                );
            }
        } else if (rank % 2 == 0) {
            // Relay the whole 2048 B shared shard once to the even owner, then fan out the odd slices inside the 80.
            const uint64_t stage = arena_bases[rank] + SharedStageOffset;
            schedule_move(shared.core_id, shared.sram, rank, stage, 2048);
            const unsigned odd_rank = rank + 1;
            for (unsigned token = 0; token < 8; ++token) {
                internal_edges.push_back(
                    {rank, sram_off(core, stage + (2 * token) * 128, 128), rank,
                     sram_off(core, landing_addrs[rank] + token * 128, 128), 128}
                );
                internal_edges.push_back(
                    {rank, sram_off(core, stage + (2 * token + 1) * 128, 128), odd_rank,
                     sram_off(receivers[odd_rank].core, landing_addrs[odd_rank] + token * 128, 128), 128}
                );
            }
        }
    }

    if (!selection) {
        selection = arena_bases[root] + GatherOffset;
        bool all_internal = true;
        std::array<unsigned, 8> sel_ranks{};
        std::array<uint32_t, 8> sel_offs{};
        for (unsigned token = 0; token < 8; ++token) {
            const auto &ep = srcs[0]->selection[token];
            if (!ep.sram_visible || ep.device_id != device || ep.extent != 48)
                throw std::invalid_argument("invalid Combine selection");
            const int sr = ep.core_id < 144 ? core_to_rank[ep.core_id] : -1;
            if (sr < 0) {
                all_internal = false;
            } else {
                sel_ranks[token] = static_cast<unsigned>(sr);
                sel_offs[token] = sram_off(ep.core_id, ep.sram, 48);
            }
        }
        if (all_internal) {
            std::vector<unsigned> order;
            std::vector<uint32_t> src_offs;
            int root_tok = -1;
            for (unsigned t = 0; t < 8; ++t)
                if (sel_ranks[t] == root) root_tok = static_cast<int>(t);
            order.push_back(root);
            src_offs.push_back(root_tok >= 0 ? sel_offs[root_tok] : receivers[root].offset + SelGatherDummyOff);
            for (unsigned t = 0; t < 8; ++t) {
                if (std::find(order.begin(), order.end(), sel_ranks[t]) != order.end()) continue;
                order.push_back(sel_ranks[t]);
                src_offs.push_back(sel_offs[t]);
            }
            SelGatherHeader root_hdr{};
            root_hdr.is_root = 1u;
            for (unsigned t = 0; t < 8; ++t) {
                for (size_t pos = 0; pos < order.size(); ++pos) {
                    if (order[pos] == sel_ranks[t]) {
                        root_hdr.perm[t] = static_cast<uint8_t>(pos);
                        break;
                    }
                }
            }
            auto install_sg = [&](auto tag) {
                constexpr size_t N = decltype(tag)::value;
                wse::CollectiveGroup<N> grp{};
                std::array<wse::CollectiveBuffer, N> bufs{};
                for (size_t i = 0; i < N; ++i) {
                    const unsigned r = order[i];
                    const auto req = wse::gather_requirements(static_cast<uint32_t>(N), static_cast<uint32_t>(i), 48);
                    grp.members[i] = {device, receivers[r].core};
                    bufs[i] = {
                        src_offs[i],
                        48u,
                        i ? 0u : receivers[r].offset + SelGatherDstOff,
                        i ? 0u : static_cast<uint32_t>(N) * 48u,
                        req.scratch_bytes ? receivers[r].offset + SelGatherScratchOff : 0u,
                        req.scratch_bytes,
                        req.counter_count ? receivers[r].offset + SelGatherNotifyOff : 0u,
                        req.counter_count
                    };
                    if (!wse::detail::valid_buffers(bufs[i], rt_wse_local_sram(receivers[r].core).bytes, false))
                        throw std::invalid_argument("invalid Combine selection gather buffer");
                }
                for (size_t i = 0; i < N; ++i) {
                    const unsigned r = order[i];
                    SelGatherHeader h = (r == root) ? root_hdr : SelGatherHeader{};
                    h.gather_n = static_cast<uint32_t>(N);
                    std::memcpy(arena_ptrs[r] + SelGatherHdrOff, &h, sizeof(h));
                    write_ffn_table(arena_ptrs[r] + SelGatherTblOff, grp, static_cast<uint32_t>(i), bufs);
                }
            };
            if (order.size() >= 2 && order.size() <= 9) {
                switch (order.size()) {
                case 2:
                    install_sg(std::integral_constant<size_t, 2>{});
                    break;
                case 3:
                    install_sg(std::integral_constant<size_t, 3>{});
                    break;
                case 4:
                    install_sg(std::integral_constant<size_t, 4>{});
                    break;
                case 5:
                    install_sg(std::integral_constant<size_t, 5>{});
                    break;
                case 6:
                    install_sg(std::integral_constant<size_t, 6>{});
                    break;
                case 7:
                    install_sg(std::integral_constant<size_t, 7>{});
                    break;
                case 8:
                    install_sg(std::integral_constant<size_t, 8>{});
                    break;
                case 9:
                    install_sg(std::integral_constant<size_t, 9>{});
                    break;
                }
            } else if (order.size() == 1) {
                for (unsigned token = 0; token < 8; ++token) {
                    const auto &ep = srcs[0]->selection[token];
                    schedule_move(ep.core_id, ep.sram, root, selection + token * 48, 48);
                }
            } else {
                throw std::invalid_argument("unexpected Combine selection gather size");
            }
        } else {
            for (unsigned token = 0; token < 8; ++token) {
                const auto &ep = srcs[0]->selection[token];
                schedule_move(ep.core_id, ep.sram, root, selection + token * 48, 48);
            }
        }
    }

    // Coalesce contiguous external pushes per (src_core, dst_rank) and assign disjoint notify slots per receiver.
    std::sort(raw_ext.begin(), raw_ext.end(), [](const RawExtSend &a, const RawExtSend &b) {
        return std::tie(a.src_core, a.dst_rank, a.dst_off, a.src_off) <
               std::tie(b.src_core, b.dst_rank, b.dst_off, b.src_off);
    });
    struct PackedExtSend {
        uint32_t src_off, dst_off, bytes, notify_off, dst_core;
    };
    std::map<uint32_t, std::vector<PackedExtSend>> by_sender;
    std::array<ExtRecvTable, Blocks> ext_tables{};
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> pair_slot;
    for (const auto &e : raw_ext) {
        const auto key = std::make_pair(e.src_core, e.dst_rank);
        uint32_t notify_off = 0;
        if (auto it = pair_slot.find(key); it != pair_slot.end()) {
            notify_off = ext_tables[e.dst_rank].entries[it->second].notify_offset;
            ext_tables[e.dst_rank].entries[it->second].bytes += e.bytes;
        } else {
            auto &tbl = ext_tables[e.dst_rank];
            if (tbl.count >= MaxExtRecvs) throw std::invalid_argument("too many external Combine senders");
            const uint32_t slot = tbl.count++;
            notify_off = receivers[e.dst_rank].offset + ExtNotifyOffset + slot * 8u;
            tbl.entries[slot] = {e.src_core, e.bytes, notify_off};
            pair_slot[key] = slot;
        }
        auto &vec = by_sender[e.src_core];
        if (!vec.empty() && vec.back().dst_core == e.dst_core && vec.back().notify_off == notify_off &&
            vec.back().src_off + vec.back().bytes == e.src_off && vec.back().dst_off + vec.back().bytes == e.dst_off) {
            vec.back().bytes += e.bytes;
        } else {
            vec.push_back({e.src_off, e.dst_off, e.bytes, notify_off, e.dst_core});
        }
    }
    for (unsigned rank = 0; rank < Blocks; ++rank) {
        std::memcpy(arena_ptrs[rank] + ExtInfoOffset, &ext_tables[rank], sizeof(ExtRecvTable));
        auto &task = tasks[rank];
        task.add_scalar(
            reinterpret_cast<uint64_t>(arena_ptrs[rank] + PlanOffset + 64u),
            reinterpret_cast<uint64_t>(arena_ptrs[rank])
        );
        // URMA endpoints are TX addresses, not the local pointers used by the collectives.
        task.add_scalar(
            round ? args.scalar<uint64_t>(1 + 2 * rank) : 0ull, round ? args.scalar<uint64_t>(2 + 2 * rank) : 0ull
        );
        for (unsigned i = 0; i < 9; ++i)
            task.add_scalar(0ull);
        launch.block_args.push_back(&task);
    }
    std::array<Tensor, 144> ext_src_views{};
    for (const auto &[src_core, sends] : by_sender) {
        if (sends.size() > MaxExtSendsPerCore)
            throw std::invalid_argument("external Combine sender exceeds scalar descriptor capacity");
        if (next_task >= tasks.size()) throw std::invalid_argument("too many Combine blocks");
        auto &sender = tasks[next_task++];
        auto &v0 = views[0][0];
        auto &v1 = ext_src_views[src_core];
        v1 = views[0][1];
        const auto src_win = rt_wse_local_sram(src_core);
        v1.buffer.addr = src_win.base + sends[0].src_off;
        v1.buffer.size = sends[0].bytes;
        v1.start_offset = 0;
        v1.ndims = 1;
        v1.shapes[0] = sends[0].bytes;
        v1.strides[0] = 1;
        v1.is_contiguous = true;
        v1.manual_dep = true;
        sender.add_inout(v0);
        sender.add_input(v1);
        sender.add_scalar(
            uint64_t(Blocks), uint64_t(device) | (uint64_t(src_core & 0xffu) << 32), uint64_t(group),
            uint64_t(sends.size())
        );
        for (size_t i = 0; i < MaxExtSendsPerCore; ++i) {
            if (i < sends.size()) {
                const auto &s = sends[i];
                const uint64_t s0 = uint64_t(s.src_off) | (uint64_t(s.dst_off) << 32);
                // The 160 MiB profile needs offsets beyond bit 26. Match the K244 sender ABI.
                if (s.bytes >= (1u << 24) || s.dst_core >= 256)
                    throw std::invalid_argument("Combine external send exceeds descriptor capacity");
                const uint64_t s1 = uint64_t(s.bytes) | (uint64_t(s.notify_off) << 24) | (uint64_t(s.dst_core) << 56);
                sender.add_scalar(s0, s1);
            } else {
                sender.add_scalar(0ull, 0ull);
            }
        }
        launch.placement.emplace_back(src_core);
        launch.block_args.push_back(&sender);
    }

    std::array<uint32_t, Blocks> plan_caps{};
    plan_caps.fill(ExtInfoOffset - PlanOffset - 64);
    write_group_alltoallv<Blocks>(receivers, plan_dests, plan_notifies, internal_edges, plan_caps);

    // Native CollectiveGroup<80> + CollectiveBuffer[80] broadcast table for selection.
    std::array<orchestration::Placement, Blocks> bcast_places = receivers;
    std::array<uint8_t *, Blocks> bcast_ptrs{};
    for (unsigned rank = 0; rank < Blocks; ++rank)
        bcast_ptrs[rank] = arena_ptrs[rank] + BroadcastOffset;
    std::swap(bcast_places[0], bcast_places[root]);
    std::swap(bcast_ptrs[0], bcast_ptrs[root]);
    const auto leader = bcast_places[0].core;
    const auto leader_win = rt_wse_local_sram(leader);
    const auto start =
        orchestration::frame_offset(leader_win.base, leader_win.bytes, selection, SelectionBytes, SelectionBytes, 1);
    wse::CollectiveGroup<Blocks> bcast_group{};
    std::array<wse::CollectiveBuffer, Blocks> bcast_bufs{};
    for (unsigned r = 0; r < Blocks; ++r) {
        bcast_group.members[r] = {bcast_places[r].device, bcast_places[r].core};
        const auto req = wse::broadcast_requirements(Blocks, r, SelectionBytes);
        std::memset(
            bcast_ptrs[r] + SelectionNotify - BroadcastOffset, 0, wse::collective_counter_bytes(req.counter_count)
        );
        bcast_bufs[r] = {
            r ? 0u : start,
            r ? 0u : SelectionBytes,
            bcast_places[r].offset + SelectionOffset,
            SelectionBytes,
            0u,
            0u,
            bcast_places[r].offset + SelectionNotify,
            req.counter_count
        };
        if (!wse::detail::valid_buffers(bcast_bufs[r], uint64_t(bcast_places[r].offset) + 32768u, false))
            throw std::invalid_argument("invalid Combine broadcast buffer");
    }
    constexpr size_t BufOff = (sizeof(wse::CollectiveGroup<Blocks>) + 3u) & ~3u;
    static_assert(BufOff + sizeof(bcast_bufs) <= GatherOffset - BroadcastOffset);
    for (unsigned r = 0; r < Blocks; ++r) {
        bcast_group.local_rank = r;
        std::memcpy(bcast_ptrs[r], &bcast_group, sizeof(bcast_group));
        std::memcpy(bcast_ptrs[r] + BufOff, bcast_bufs.data(), sizeof(bcast_bufs));
    }

    orchestration::define_group(group, members, true);
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(launch.placement.size());
    invocation.launch_spec.set_require_sync_start(true);
    orchestration::submit(136, invocation, launch);
}

}  // namespace dsv41::ffn
