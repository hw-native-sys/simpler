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

#include <cstdint>
#include <wse/collective_group.h>
#include <wse/collective_requirements.h>

namespace dsv41::indexer_exchange {

inline constexpr uint32_t ModeIdle = 0;
inline constexpr uint32_t ModeBroadcast = 1;
inline constexpr uint32_t ModePairs = 2;
inline constexpr uint32_t NotifyAreaBytes = 1280u;  // 160 * 8 B notify slots, 64 B aligned

struct alignas(64) PlanHeader {
    uint32_t mode;
    uint32_t n_ranks;
    uint32_t bytes;
    uint32_t extra_copy_count;
    uint32_t send_pair_count;
    uint32_t recv_pair_count;
    uint32_t self_copy_count;
    uint32_t reserved;
};
static_assert(sizeof(PlanHeader) == 64);

struct PairSend {
    wse::CollectiveGroup<2> pair;
    uint32_t first_send;
    uint32_t send_count;
};

struct PairRecv {
    wse::CollectiveGroup<2> pair;
    uint32_t notify_offset;
    uint32_t bytes;
};

struct CopySpan {
    uint32_t src_offset;
    uint32_t dst_offset;
    uint32_t bytes;
};

}  // namespace dsv41::indexer_exchange

#ifndef DSV41_INDEXER_EXCHANGE_INCORE
#include <algorithm>
#include <array>
#include <cstring>
#include <map>
#include <stdexcept>
#include <tuple>
#include <vector>

#include "core_map.h"
#include "orchestration/collective_plan.h"
#include "orchestration/composition.h"
#include "peer_binding.h"

namespace dsv41::indexer_exchange {

inline bool supported_bcast_size(size_t n) {
    switch (n) {
    case 2:
    case 3:
    case 4:
    case 5:
    case 6:
    case 7:
    case 8:
    case 9:
    case 10:
    case 11:
    case 15:
    case 16:
    case 20:
    case 24:
    case 32:
    case 36:
    case 40:
    case 64:
    case 80:
    case 120:
        return true;
    default:
        return false;
    }
}

template <size_t N>
inline bool try_write_broadcast(
    const std::vector<unsigned> &cores, unsigned device, const std::vector<uint8_t *> &plan_ptrs,
    const std::vector<uint32_t> &notify_base_offs, const std::vector<uint32_t> &ws_offs,
    const std::vector<uint32_t> &caps, const std::vector<unsigned> &order, uint32_t src_off, uint32_t bytes,
    const std::vector<uint32_t> &dst0_offs, const std::vector<std::vector<uint32_t>> &extra_dst_offs
) {
    if (order.size() != N) return false;
    const size_t table_bytes = ((sizeof(wse::CollectiveGroup<N>) + 3u) & ~3u) + N * sizeof(wse::CollectiveBuffer);
    const unsigned root_r = order[0];
    bool root_is_recv = false;
    for (size_t i = 0; i < N; ++i)
        if (order[i] == root_r && dst0_offs[i] != UINT32_MAX) root_is_recv = true;
    const uint32_t root_needed = static_cast<uint32_t>(((table_bytes + 63u) & ~63u) + (root_is_recv ? 0u : bytes));
    if (root_needed > caps[root_r]) return false;

    std::array<wse::CollectiveBuffer, N> bufs{};
    wse::CollectiveGroup<N> grp{};
    uint32_t root_dst_off =
        root_is_recv ? dst0_offs[0] : ws_offs[root_r] + static_cast<uint32_t>((table_bytes + 63u) & ~63u);
    for (size_t i = 0; i < N; ++i) {
        const unsigned r = order[i];
        grp.members[i] = {device, cores[r]};
        for (size_t j = 0; j < i; ++j)
            if (order[j] == r || cores[order[j]] == cores[r])
                throw std::invalid_argument("duplicate Indexer broadcast member");
        const auto req = wse::broadcast_requirements(static_cast<uint32_t>(N), static_cast<uint32_t>(i), bytes);
        if (wse::collective_counter_bytes(req.counter_count) > NotifyAreaBytes) return false;
        const uint32_t notify_off = req.counter_count ? notify_base_offs[r] : 0u;
        const uint32_t d_off = i == 0 ? root_dst_off : dst0_offs[i];
        bufs[i] = {i == 0 ? src_off : 0u, i == 0 ? bytes : 0u, d_off, bytes, 0u, 0u, notify_off, req.counter_count};
        const auto win = rt_wse_local_sram(cores[r]);
        if (!wse::detail::valid_buffers(bufs[i], win.bytes, false)) return false;
        const uint64_t need = ((table_bytes + 63u) & ~63u) + extra_dst_offs[i].size() * sizeof(CopySpan) +
                              (i == 0 && !root_is_recv ? bytes : 0u);
        if (need > caps[r]) return false;
    }
    constexpr size_t BufOff = (sizeof(wse::CollectiveGroup<N>) + 3u) & ~3u;
    for (size_t i = 0; i < N; ++i) {
        const unsigned r = order[i];
        PlanHeader hdr{};
        hdr.mode = ModeBroadcast;
        hdr.n_ranks = static_cast<uint32_t>(N);
        hdr.bytes = bytes;
        hdr.extra_copy_count = static_cast<uint32_t>(extra_dst_offs[i].size());
        std::memcpy(plan_ptrs[r] - 64, &hdr, sizeof(hdr));
        grp.local_rank = static_cast<uint32_t>(i);
        std::memcpy(plan_ptrs[r], &grp, sizeof(grp));
        std::memcpy(plan_ptrs[r] + BufOff, bufs.data(), sizeof(bufs));
        if (!extra_dst_offs[i].empty()) {
            const size_t copy_base = (table_bytes + 63u) & ~63u;
            std::vector<CopySpan> copies;
            copies.reserve(extra_dst_offs[i].size());
            for (uint32_t dst_off : extra_dst_offs[i])
                copies.push_back({i == 0 ? root_dst_off : dst0_offs[i], dst_off, bytes});
            std::memcpy(plan_ptrs[r] + copy_base, copies.data(), copies.size() * sizeof(CopySpan));
        }
    }
    return true;
}

inline void write_pair_plans(
    const std::vector<unsigned> &cores, unsigned device, const std::vector<uint8_t *> &plan_ptrs,
    const std::vector<uint32_t> &notify_base_offs, const std::vector<uint32_t> &caps,
    const std::vector<std::array<uint32_t, 5>> &edges, const std::vector<uint32_t> &notify_caps
) {
    struct Span {
        uint32_t start, bytes;
    };
    auto overlaps = [](uint32_t a, uint32_t n, uint32_t b, uint32_t m) {
        return n && m && uint64_t(a) < uint64_t(b) + m && uint64_t(b) < uint64_t(a) + n;
    };
    const unsigned count = static_cast<unsigned>(cores.size());
    std::vector<std::vector<Span>> dst_spans(count);
    std::vector<std::vector<CopySpan>> self_copies(count);
    std::map<std::pair<unsigned, unsigned>, std::vector<std::array<uint32_t, 3>>> grouped;
    for (const auto &e : edges) {
        const auto [src_r, src_off, dst_r, dst_off, bytes] = e;
        if (!bytes) continue;
        for (const auto &prev : dst_spans[dst_r])
            if (overlaps(dst_off, bytes, prev.start, prev.bytes))
                throw std::invalid_argument("Indexer exchange destinations overlap");
        dst_spans[dst_r].push_back({dst_off, bytes});
        if (src_r == dst_r) {
            self_copies[dst_r].push_back({src_off, dst_off, bytes});
        } else {
            grouped[{src_r, dst_r}].push_back({src_off, dst_off, bytes});
        }
    }
    std::vector<std::vector<PairSend>> send_pairs(count);
    std::vector<std::vector<wse::AllToAllVSend>> sends(count);
    std::vector<std::vector<PairRecv>> recv_pairs(count);
    for (const auto &[key, items] : grouped) {
        const auto [src_r, dst_r] = key;
        const uint32_t slot = static_cast<uint32_t>(recv_pairs[dst_r].size());
        if (uint64_t(slot + 1) * 8u > notify_caps[dst_r])
            throw std::invalid_argument("Indexer exchange notify slots exceed workspace");
        const uint32_t notify_off = notify_base_offs[dst_r] + slot * 8u;
        uint64_t total_bytes = 0;
        const uint32_t first = static_cast<uint32_t>(sends[src_r].size());
        for (const auto &it : items) {
            sends[src_r].push_back({1u, it[0], it[1], it[2], notify_off});
            total_bytes += it[2];
        }
        if (total_bytes > UINT32_MAX) throw std::invalid_argument("Indexer exchange pair bytes overflow");
        wse::CollectiveGroup<2> spair{0u, {{{device, cores[src_r]}, {device, cores[dst_r]}}}};
        wse::CollectiveGroup<2> rpair{1u, {{{device, cores[src_r]}, {device, cores[dst_r]}}}};
        send_pairs[src_r].push_back({spair, first, static_cast<uint32_t>(items.size())});
        recv_pairs[dst_r].push_back({rpair, notify_off, static_cast<uint32_t>(total_bytes)});
    }
    for (unsigned r = 0; r < count; ++r) {
        const uint64_t needed = send_pairs[r].size() * sizeof(PairSend) + sends[r].size() * sizeof(wse::AllToAllVSend) +
                                recv_pairs[r].size() * sizeof(PairRecv) + self_copies[r].size() * sizeof(CopySpan);
        if (needed > caps[r]) throw std::invalid_argument("Indexer exchange plan exceeds workspace");
        PlanHeader hdr{};
        hdr.mode = (send_pairs[r].empty() && recv_pairs[r].empty() && self_copies[r].empty()) ? ModeIdle : ModePairs;
        hdr.send_pair_count = static_cast<uint32_t>(send_pairs[r].size());
        hdr.recv_pair_count = static_cast<uint32_t>(recv_pairs[r].size());
        hdr.self_copy_count = static_cast<uint32_t>(self_copies[r].size());
        std::memcpy(plan_ptrs[r] - 64, &hdr, sizeof(hdr));
        uint8_t *cursor = plan_ptrs[r];
        if (!send_pairs[r].empty()) {
            std::memcpy(cursor, send_pairs[r].data(), send_pairs[r].size() * sizeof(PairSend));
            cursor += send_pairs[r].size() * sizeof(PairSend);
        }
        if (!sends[r].empty()) {
            std::memcpy(cursor, sends[r].data(), sends[r].size() * sizeof(wse::AllToAllVSend));
            cursor += sends[r].size() * sizeof(wse::AllToAllVSend);
        }
        if (!recv_pairs[r].empty()) {
            std::memcpy(cursor, recv_pairs[r].data(), recv_pairs[r].size() * sizeof(PairRecv));
            cursor += recv_pairs[r].size() * sizeof(PairRecv);
        }
        if (!self_copies[r].empty()) {
            std::memcpy(cursor, self_copies[r].data(), self_copies[r].size() * sizeof(CopySpan));
        }
    }
}

inline void submit(const ChipTaskArgs &args) {
    constexpr unsigned HeaderWords = 4 + (PhysicalCoreCount + 63) / 64;
    if (args.scalar_count() < HeaderWords) throw std::invalid_argument("missing Indexer exchange placement");
    const unsigned group = args.scalar<unsigned>(1), fields = args.scalar<unsigned>(2);
    const unsigned count = args.scalar<unsigned>(3);
    if (group >= WSE_GROUP_COUNT || (fields != 2 && fields != 3) || !count || count > PhysicalCoreCount ||
        unsigned(args.scalar_count()) != HeaderWords + (count + 7) / 8)
        throw std::invalid_argument("invalid Indexer exchange placement");
    const unsigned last_receiver_word = 4 + count / 64;
    if (args.scalar<uint64_t>(last_receiver_word) >> (count % 64))
        throw std::invalid_argument("exchange table mask exceeds the active receivers");
    for (unsigned word = last_receiver_word + 1; word < HeaderWords; ++word) {
        if (args.scalar<uint64_t>(word))
            throw std::invalid_argument("exchange table mask exceeds the active receivers");
    }

    const auto device = rt_wse_device_id();
    std::vector<wse::GroupEndpoint> members;
    std::vector<CoreTaskArgs> blocks(count);
    std::vector<Tensor> frames(count);
    std::vector<unsigned> cores(count);
    std::array<int, PhysicalCoreCount> core_to_rank;
    core_to_rank.fill(-1);
    std::vector<uint8_t *> plan_ptrs(count);
    std::vector<uint32_t> notify_base_offs(count), ws_offs(count), caps(count), notify_caps(count);
    std::vector<std::array<uint32_t, 5>> edges;
    struct Record {
        uint32_t src_r, src_off, dst_r, bytes;
        uint32_t dst_offs[2];
    };
    std::vector<Record> records;
    auto sram_off = [](unsigned core, uint64_t addr, uint32_t bytes) {
        const auto win = rt_wse_local_sram(core);
        return orchestration::frame_offset(win.base, win.bytes, addr, bytes, bytes, 1);
    };
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {group};
    if (args.tensor_count() < count) throw std::invalid_argument("missing exchange workspace");
    for (unsigned i = 0; i < count; ++i) {
        const auto core = cores[i] = physical_core_id(args, HeaderWords, i, i);
        if (core >= PhysicalCoreCount || core_to_rank[core] >= 0)
            throw std::invalid_argument("duplicate exchange Core");
        core_to_rank[core] = static_cast<int>(i);
        for (unsigned pe = 0; pe < 4; ++pe)
            members.push_back({device, core, pe});
        auto &ws = frames[i];
        ws = args.tensor(i).ref();
        ws.manual_dep = true;
        if (ws.dtype != DataType::UINT8 || !ws.is_contiguous || ws.nbytes() < NotifyAreaBytes + 64u)
            throw std::invalid_argument("invalid exchange frame");
        const auto base = ws.buffer.addr + ws.start_offset;
        std::memset(reinterpret_cast<uint8_t *>(base), 0, NotifyAreaBytes + 64u);
        notify_base_offs[i] = sram_off(core, base, NotifyAreaBytes);
        ws_offs[i] = notify_base_offs[i] + NotifyAreaBytes + 64u;
        notify_caps[i] = NotifyAreaBytes;
        plan_ptrs[i] = reinterpret_cast<uint8_t *>(base + NotifyAreaBytes + 64u);
        caps[i] = static_cast<uint32_t>(ws.nbytes() - NotifyAreaBytes - 64u);
        blocks[i].add_inout(ws);
        blocks[i].add_scalar(group);
        blocks[i].add_scalar(uint64_t(NotifyAreaBytes) | (uint64_t(notify_base_offs[i]) << 32));
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&blocks[i]);
    }
    unsigned cursor = count;
    for (unsigned i = 0; i < count; ++i) {
        if (args.scalar<uint64_t>(4 + i / 64) & (uint64_t{1} << (i % 64))) {
            if (cursor >= args.tensor_count()) throw std::invalid_argument("missing exchange table");
            const auto &view = args.tensor(cursor++).ref();
            if (view.dtype != DataType::UINT8 || !view.nbytes() || view.nbytes() % (fields * sizeof(peer::Endpoint)))
                throw std::invalid_argument("invalid exchange directory length");
            const auto *table = reinterpret_cast<const peer::Endpoint *>(view.buffer.addr + view.start_offset);
            for (size_t j = 0; j < view.nbytes() / sizeof(*table); j += fields) {
                const auto &src = table[j];
                if (src.device_id != device || src.extent > UINT32_MAX || src.core_id >= PhysicalCoreCount ||
                    core_to_rank[src.core_id] < 0)
                    throw std::invalid_argument("invalid exchange source");
                const auto src_rank = static_cast<uint32_t>(core_to_rank[src.core_id]);
                const uint32_t src_off = sram_off(src.core_id, src.sram, src.extent);
                Record rec{src_rank, src_off, i, static_cast<uint32_t>(src.extent), {UINT32_MAX, UINT32_MAX}};
                for (unsigned k = 1; k < fields; ++k) {
                    const auto &dst = table[j + k];
                    if (dst.device_id != device || dst.core_id != cores[i] || dst.extent != src.extent)
                        throw std::invalid_argument("invalid exchange destination");
                    const uint32_t dst_off = sram_off(cores[i], dst.sram, src.extent);
                    rec.dst_offs[k - 1] = dst_off;
                    edges.push_back({src_rank, src_off, i, dst_off, static_cast<uint32_t>(src.extent)});
                }
                records.push_back(rec);
            }
        }
    }
    if (cursor != args.tensor_count()) throw std::invalid_argument("exchange table mask differs from its receivers");

    // Detect static 1->N identical-payload broadcast and use exact-size wse::broadcast (zero fake ranks).
    bool used_bcast = false;
    if (!records.empty() && records[0].bytes > 0) {
        const uint32_t src_r = records[0].src_r;
        const uint32_t src_off = records[0].src_off;
        const uint32_t bytes = records[0].bytes;
        bool uniform = true;
        std::vector<unsigned> order{src_r};
        std::vector<uint32_t> dst0_offs{UINT32_MAX};
        std::vector<std::vector<uint32_t>> extra_dst_offs(1);
        std::map<unsigned, size_t> pos{{src_r, 0}};
        for (const auto &rec : records) {
            if (rec.src_r != src_r || rec.src_off != src_off || rec.bytes != bytes) {
                uniform = false;
                break;
            }
            if (auto it = pos.find(rec.dst_r); it != pos.end()) {
                if (dst0_offs[it->second] != UINT32_MAX) {
                    uniform = false;
                    break;
                }
                dst0_offs[it->second] = rec.dst_offs[0];
                if (fields == 3) extra_dst_offs[it->second].push_back(rec.dst_offs[1]);
            } else {
                const size_t idx = order.size();
                pos[rec.dst_r] = idx;
                order.push_back(rec.dst_r);
                dst0_offs.push_back(rec.dst_offs[0]);
                extra_dst_offs.emplace_back();
                if (fields == 3) extra_dst_offs.back().push_back(rec.dst_offs[1]);
            }
        }
        if (uniform && supported_bcast_size(order.size())) {
            auto dispatch = [&](auto tag) {
                return try_write_broadcast<decltype(tag)::value>(
                    cores, device, plan_ptrs, notify_base_offs, ws_offs, caps, order, src_off, bytes, dst0_offs,
                    extra_dst_offs
                );
            };
            switch (order.size()) {
            case 2:
                used_bcast = dispatch(std::integral_constant<size_t, 2>{});
                break;
            case 3:
                used_bcast = dispatch(std::integral_constant<size_t, 3>{});
                break;
            case 4:
                used_bcast = dispatch(std::integral_constant<size_t, 4>{});
                break;
            case 5:
                used_bcast = dispatch(std::integral_constant<size_t, 5>{});
                break;
            case 6:
                used_bcast = dispatch(std::integral_constant<size_t, 6>{});
                break;
            case 7:
                used_bcast = dispatch(std::integral_constant<size_t, 7>{});
                break;
            case 8:
                used_bcast = dispatch(std::integral_constant<size_t, 8>{});
                break;
            case 9:
                used_bcast = dispatch(std::integral_constant<size_t, 9>{});
                break;
            case 10:
                used_bcast = dispatch(std::integral_constant<size_t, 10>{});
                break;
            case 11:
                used_bcast = dispatch(std::integral_constant<size_t, 11>{});
                break;
            case 15:
                used_bcast = dispatch(std::integral_constant<size_t, 15>{});
                break;
            case 16:
                used_bcast = dispatch(std::integral_constant<size_t, 16>{});
                break;
            case 20:
                used_bcast = dispatch(std::integral_constant<size_t, 20>{});
                break;
            case 24:
                used_bcast = dispatch(std::integral_constant<size_t, 24>{});
                break;
            case 32:
                used_bcast = dispatch(std::integral_constant<size_t, 32>{});
                break;
            case 36:
                used_bcast = dispatch(std::integral_constant<size_t, 36>{});
                break;
            case 40:
                used_bcast = dispatch(std::integral_constant<size_t, 40>{});
                break;
            case 64:
                used_bcast = dispatch(std::integral_constant<size_t, 64>{});
                break;
            case 80:
                used_bcast = dispatch(std::integral_constant<size_t, 80>{});
                break;
            case 120:
                used_bcast = dispatch(std::integral_constant<size_t, 120>{});
                break;
            default:
                break;
            }
        }
    }
    if (!used_bcast) {
        write_pair_plans(cores, device, plan_ptrs, notify_base_offs, caps, edges, notify_caps);
    }

    orchestration::define_group(group, members, true);
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(count);
    invocation.launch_spec.set_require_sync_start(count > 1);
    orchestration::submit(args.scalar<unsigned>(0), invocation, launch);
}

inline orchestration::Tasks
deploy(orchestration::Composition &graph, const ChipTaskArgs &args, const orchestration::Tasks &ready = {}) {
    if (!args.scalar_count()) {
        if (args.tensor_count()) throw std::invalid_argument("exchange has no placement");
        return ready;
    }
    return graph.call(args, submit, ready);
}

}  // namespace dsv41::indexer_exchange
#endif
