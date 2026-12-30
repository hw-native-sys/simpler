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

// ── Business Types ────────────────────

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

#include "orchestration_api.h"

namespace dsv41::indexer_exchange {

using simpler::hbg::Tensor;

struct Region {
    unsigned rank;
    uint32_t offset;
    uint32_t bytes;
};

struct Record {
    uint32_t src_r, src_off, dst_r, bytes;
    uint32_t dst_offs[2];
};

struct Exchange {
    unsigned kernel, group, fields;
    std::vector<unsigned> cores;
    std::vector<Tensor> frames;
    std::vector<Record> records;
};

inline Exchange decode(
    const ChipTaskArgs &args, unsigned &tensor, unsigned &scalar, const std::vector<Tensor> &inputs,
    const std::vector<Tensor> &outputs
);
inline TaskId launch_exchange(Exchange &exchange, const std::vector<TaskId> &ready);

// ── Business Orchestration ────────────

// Q, K and Weights supply one nonempty exchange and its actual producers.
// The final group barrier covers all copies before downstream readers can run.
inline TaskId submit(
    const ChipTaskArgs &args, unsigned &tensor, unsigned &scalar, const std::vector<TaskId> &ready = {},
    const std::vector<Tensor> &sources = {}, const std::vector<Tensor> &destinations = {}
) {
    auto exchange = decode(args, tensor, scalar, sources, destinations);
    return launch_exchange(exchange, ready);
}

// ── Field Decoding ────────────────────

inline uint32_t local_offset(unsigned core, const Tensor &view, DataType type, unsigned alignment) {
    const auto window = rt_wse_local_sram(core);
    const uint64_t unit = get_element_size(type);
    if (view.address_space != decltype(view.address_space)::DEVICE || !view.is_contiguous || view.dtype != type ||
        !unit || !view.nbytes() || view.start_offset > view.buffer.size / unit ||
        view.nbytes() > view.buffer.size - view.start_offset * unit)
        throw std::invalid_argument("invalid Indexer exchange view");
    const auto base = view.buffer.addr + view.start_offset * unit;
    if (base < view.buffer.addr || base < window.base || base % alignment || base - window.base > window.bytes ||
        view.nbytes() > window.bytes - (base - window.base))
        throw std::invalid_argument("Indexer view outside its physical Core");
    return static_cast<uint32_t>(base - window.base);
}

inline Exchange decode(
    const ChipTaskArgs &args, unsigned &tensor, unsigned &scalar, const std::vector<Tensor> &inputs,
    const std::vector<Tensor> &outputs
) {
    auto word = [&]() {
        if (scalar >= unsigned(args.scalar_count())) throw std::invalid_argument("missing exchange placement");
        return args.scalar<uint64_t>(scalar++);
    };
    // The ChipCallable validates directions. Entry storage exposes every root as an input.
    auto next = [&]() -> const Tensor & {
        if (tensor >= unsigned(args.tensor_count())) throw std::invalid_argument("missing exchange tensor");
        return args.tensor(tensor++).ref();
    };
    const auto kernel = word(), group = word(), fields = word(), count = word();
    const auto sources = word(), destinations = word(), receivers = word();
    constexpr unsigned Cores = 144;
    if (kernel > INT32_MAX || group >= WSE_GROUP_COUNT || (fields != 2 && fields != 3) || !count || count > Cores ||
        !sources || !destinations || !receivers || receivers > count || sources > UINT32_MAX ||
        destinations > UINT32_MAX)
        throw std::invalid_argument("invalid Indexer exchange placement");
    Exchange result{};
    result.kernel = kernel;
    result.group = group;
    result.fields = fields;
    uint64_t packed = 0;
    unsigned index = 0;
    auto location = [&]() {
        if (index++ % 8 == 0) packed = word();
        const unsigned core = packed & 255u;
        packed >>= 8;
        if (core >= Cores) throw std::invalid_argument("invalid exchange Core");
        return core;
    };

    // Synchronization also includes ranks without a local read or write.
    std::array<int, Cores> ranks;
    ranks.fill(-1);
    for (unsigned i = 0; i < count; ++i) {
        const auto core = location();
        if (i && core <= result.cores.back()) throw std::invalid_argument("unordered exchange Core");
        ranks[core] = i;
        result.cores.push_back(core);
        const auto &frame = next();
        local_offset(core, frame, DataType::UINT8, 64);
        if (frame.nbytes() != 32768) throw std::invalid_argument("invalid exchange workspace");
        result.frames.push_back(frame);
    }
    // Already-bound columns keep their caller's dtype and consume no extra entry arguments.
    auto regions = [&](unsigned size, const std::vector<Tensor> &bound) {
        if (!bound.empty() && size != bound.size()) throw std::invalid_argument("wrong exchange root count");
        std::vector<Region> roots;
        for (unsigned i = 0; i < size; ++i) {
            const auto core = location();
            const auto &v = bound.empty() ? next() : bound[i];
            const auto offset = local_offset(core, v, bound.empty() ? DataType::UINT8 : v.dtype, 1);
            roots.push_back({unsigned(ranks[core]), offset, uint32_t(v.nbytes())});
        }
        return roots;
    };
    const auto reads = regions(sources, inputs);
    const auto writes = regions(destinations, outputs);

    // A row indexes explicit fields only. Both endpoints must cover its complete byte count.
    int previous = -1;
    for (unsigned i = 0; i < receivers; ++i) {
        const auto core = location();
        if (ranks[core] <= previous) throw std::invalid_argument("invalid exchange receiver order");
        previous = ranks[core];
        const auto &v = next();
        local_offset(core, v, DataType::UINT32, 4);
        if (v.ndims != 2 || v.shapes[1] != 1 + fields * 2)
            throw std::invalid_argument("invalid exchange segment width");
        auto *row = reinterpret_cast<const uint32_t *>(v.buffer.addr) + v.start_offset;
        for (unsigned j = 0; j < v.shapes[0]; ++j, row += v.shapes[1]) {
            const auto bytes = row[0];
            auto span = [&](const std::vector<Region> &roots, unsigned field) {
                const auto slot = row[1 + field * 2], offset = row[2 + field * 2];
                if (!bytes || slot >= roots.size() || roots[slot].rank >= count || offset > roots[slot].bytes ||
                    bytes > roots[slot].bytes - offset)
                    throw std::invalid_argument("exchange segment exceeds bound field");
                return Region{roots[slot].rank, roots[slot].offset + offset, bytes};
            };
            const auto src = span(reads, 0);
            Record rec{src.rank, src.offset, unsigned(previous), bytes, {UINT32_MAX, UINT32_MAX}};
            for (unsigned k = 1; k < fields; ++k) {
                const auto dst = span(writes, k);
                if (dst.rank != rec.dst_r) throw std::invalid_argument("wrong exchange receiver Core");
                rec.dst_offs[k - 1] = dst.offset;
            }
            result.records.push_back(rec);
        }
    }
    return result;
}

// ── Leaf Tasks ────────────────────────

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

inline TaskId launch_exchange(Exchange &exchange, const std::vector<TaskId> &ready) {
    const auto kernel = exchange.kernel, group = exchange.group, fields = exchange.fields;
    const auto &cores = exchange.cores;
    const auto &records = exchange.records;
    auto &frames = exchange.frames;
    const unsigned count = cores.size();
    const auto device = rt_wse_device_id();
    std::vector<wse::GroupEndpoint> members;
    std::vector<CoreTaskArgs> blocks(count);
    std::vector<uint8_t *> plan_ptrs(count);
    std::vector<uint32_t> notify_base_offs(count), ws_offs(count), caps(count), notify_caps(count, NotifyAreaBytes);
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {group};

    // Each member owns 160 counters followed by its header and ordered copy plan.
    for (unsigned i = 0; i < count; ++i) {
        const auto core = cores[i];
        for (unsigned pe = 0; pe < 4; ++pe)
            members.push_back({device, core, pe});
        auto &ws = frames[i];
        ws.manual_dep = true;
        const auto base = ws.buffer.addr + ws.start_offset;
        std::memset(reinterpret_cast<uint8_t *>(base), 0, NotifyAreaBytes + 64u);
        notify_base_offs[i] = local_offset(core, ws, DataType::UINT8, 64);
        ws_offs[i] = notify_base_offs[i] + NotifyAreaBytes + 64u;
        plan_ptrs[i] = reinterpret_cast<uint8_t *>(base + NotifyAreaBytes + 64u);
        caps[i] = static_cast<uint32_t>(ws.nbytes() - NotifyAreaBytes - 64u);
        blocks[i].add_inout(ws);
        blocks[i].add_scalar(group);
        blocks[i].add_scalar(uint64_t(NotifyAreaBytes) | (uint64_t(notify_base_offs[i]) << 32));
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&blocks[i]);
    }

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
        std::vector<std::array<uint32_t, 5>> edges;
        for (const auto &rec : records)
            for (unsigned k = 0; k < fields - 1; ++k)
                edges.push_back({rec.src_r, rec.src_off, rec.dst_r, rec.dst_offs[k], rec.bytes});
        write_pair_plans(cores, device, plan_ptrs, notify_base_offs, caps, edges, notify_caps);
    }

    rt_define_wse_domain_group(group, members);
    if (rt_is_fatal()) throw std::runtime_error("Indexer group declaration failed");
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(count);
    invocation.launch_spec.set_require_sync_start(count > 1);
    invocation.set_dependencies(ready.data(), ready.size());
    auto task = rt_submit_wse_task(kernel, invocation, launch);
    if (rt_is_fatal()) throw std::runtime_error("Indexer exchange submission failed");
    return task.task_id();
}
}  // namespace dsv41::indexer_exchange
#endif
