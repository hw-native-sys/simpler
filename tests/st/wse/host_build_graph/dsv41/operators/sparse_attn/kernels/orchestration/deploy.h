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
#include "../../../../common/orchestration/native_arguments.h"
#include "../../../../common/peer_binding.h"
#include "layout.h"

namespace dsv41::sparse_attn {
using LaneGroup = std::array<orchestration::Placement, 5>;
using sparse_attn_layout::GroupTable;
using sparse_attn_layout::StatsTable;

template <size_t N>
struct GroupHeader {
    wse::CollectiveGroup<N> group;
    uint32_t send_count;
    wse::AllToAllVReceive recv;
};

struct TransferEdge {
    uint32_t src_rank, src_off, dst_rank, dst_off, bytes;
};

template <size_t N>
inline void write_group_alltoallv(
    const std::array<orchestration::Placement, N> &places, const std::array<uint8_t *, N> &dests,
    const std::array<uint32_t, N> &notifies, const std::vector<TransferEdge> &edges, uint32_t capacity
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
        if (e.src_rank >= N || e.dst_rank >= N) throw std::invalid_argument("Attention transfer rank out of range");
        for (const auto &prev : dst_spans[e.dst_rank]) {
            if (overlaps(e.dst_off, e.bytes, prev.start, prev.bytes))
                throw std::invalid_argument("Attention transfer destinations overlap");
        }
        dst_spans[e.dst_rank].push_back({e.dst_off, e.bytes});
        if (overlaps(e.dst_off, e.bytes, notifies[e.dst_rank], 8u))
            throw std::invalid_argument("Attention transfer overlaps notify counter");
        if (e.src_rank != e.dst_rank) {
            if (overlaps(e.src_off, e.bytes, notifies[e.src_rank], 8u))
                throw std::invalid_argument("Attention transfer overlaps notify counter");
            incoming[e.dst_rank] += e.bytes;
        }
        sends[e.src_rank].push_back({e.dst_rank, e.src_off, e.dst_off, e.bytes, notifies[e.dst_rank]});
    }
    wse::CollectiveGroup<N> group{};
    for (size_t r = 0; r < N; ++r)
        group.members[r] = {places[r].device, places[r].core};
    for (size_t r = 0; r < N; ++r) {
        const uint64_t needed = sizeof(GroupHeader<N>) + sends[r].size() * sizeof(wse::AllToAllVSend);
        if (needed > capacity) throw std::invalid_argument("Attention alltoallv plan exceeds delivery capacity");
        if (!dests[r]) continue;
        group.local_rank = static_cast<uint32_t>(r);
        GroupHeader<N> hdr{group, static_cast<uint32_t>(sends[r].size()), {notifies[r], incoming[r]}};
        std::memcpy(dests[r], &hdr, sizeof(hdr));
        if (!sends[r].empty()) {
            std::memcpy(dests[r] + sizeof(hdr), sends[r].data(), sends[r].size() * sizeof(wse::AllToAllVSend));
        }
    }
}

template <class BufferFn>
inline void write_lane_table(const LaneGroup &places, const std::array<GroupTable<5> *, 5> &dests, BufferFn buffer_at) {
    wse::CollectiveGroup<5> group{};
    std::array<wse::CollectiveBuffer, 5> bufs{};
    for (size_t r = 0; r < 5; ++r) {
        group.members[r] = {places[r].device, places[r].core};
        bufs[r] = buffer_at(static_cast<uint32_t>(r), places[r].offset);
        const auto win = rt_wse_local_sram(places[r].core);
        if (!wse::detail::valid_buffers(bufs[r], win.bytes, false))
            throw std::invalid_argument("invalid Attention collective buffer");
    }
    for (size_t r = 0; r < 5; ++r) {
        if (!dests[r]) continue;
        group.local_rank = static_cast<uint32_t>(r);
        dests[r]->group = group;
        dests[r]->buffers = bufs;
    }
}

inline void prepare_group(const LaneGroup &lanes, const std::array<StatsTable *, 5> &tables, unsigned root) {
    using namespace sparse_attn_layout;
    if (root >= lanes.size()) throw std::invalid_argument("invalid attention output lane");
    LaneGroup ordered{};
    std::array<uint32_t, 5> rank{};
    for (unsigned i = 0; i < lanes.size(); ++i) {
        rank[i] = i == root ? 0 : (i < root ? i + 1 : i);
        ordered[rank[i]] = lanes[i];
    }
    for (auto *table : tables)
        if (table) table->gathered_rank = rank;
    auto build = [&](bool root_first, auto field_ptr, auto buffers) {
        std::array<GroupTable<5> *, 5> dests{};
        for (unsigned i = 0; i < tables.size(); ++i)
            if (tables[i]) dests[root_first ? rank[i] : i] = &(tables[i]->*field_ptr);
        write_lane_table(root_first ? ordered : lanes, dests, buffers);
    };
    build(false, &StatsTable::lanes, [](uint32_t r, uint32_t b) {
        const auto req = wse::allgather_requirements(5, r, 128);
        return wse::CollectiveBuffer{
            b + uint32_t(STAT_SRC), 128, b + uint32_t(ALL_STATS), 640, 0, 0, b + uint32_t(MAX_NOTIFY),
            req.counter_count
        };
    });
    build(false, &StatsTable::sync, [](uint32_t r, uint32_t b) {
        const auto req = wse::allgather_requirements(5, r, 4);
        return wse::CollectiveBuffer{
            b + uint32_t(COMM_ACK), 4, b + uint32_t(COMM_ACK) + 8, 20, 0, 0, b + uint32_t(SYNC_NOTIFY),
            req.counter_count
        };
    });
    build(true, &StatsTable::release, [](uint32_t r, uint32_t b) {
        const auto req = wse::broadcast_requirements(5, r, 4);
        return wse::CollectiveBuffer{
            r ? 0u : b + uint32_t(COMM_ACK),
            r ? 0u : 4u,
            b + uint32_t(COMM_ACK) + 4,
            4,
            0,
            0,
            req.counter_count ? b + uint32_t(RELEASE_NOTIFY) : 0u,
            req.counter_count
        };
    });
    auto gather = [&](auto dest_fn, uint32_t src, uint32_t dst, uint32_t bytes, uint32_t relay, uint32_t notify) {
        std::array<GroupTable<5> *, 5> dests{};
        for (unsigned i = 0; i < tables.size(); ++i)
            if (tables[i]) dests[rank[i]] = dest_fn(tables[i]);
        write_lane_table(ordered, dests, [=](uint32_t r, uint32_t b) {
            const auto req = wse::gather_requirements(5, r, bytes);
            return wse::CollectiveBuffer{
                b + src,
                bytes,
                r ? 0u : b + dst,
                r ? 0u : 5 * bytes,
                req.scratch_bytes ? b + relay : 0u,
                req.scratch_bytes,
                req.counter_count ? b + notify : 0u,
                req.counter_count
            };
        });
    };
    gather(
        [](StatsTable *t) {
            return &t->mass;
        },
        STAT_SRC, STAT_SCRATCH, 128, STAT_SCRATCH, MASS_NOTIFY
    );
    for (unsigned round = 0; round < 8; ++round) {
        const unsigned row = 16 * (round / 2) + 4 * (round % 2);
        gather(
            [round](StatsTable *t) {
                return &t->output[round];
            },
            PARTIAL_O + row * ROW_BYTES, GATHERED_O, ROUND_BYTES, RELAY_O, OUTPUT_NOTIFY
        );
    }
}

inline constexpr unsigned Kernel = 134;
inline constexpr unsigned Blocks = 80;

inline void
bind_paged_fields(orchestration::NativeArguments &bound, const ChipTaskArgs &args, unsigned shard, bool graph_query) {
    using namespace sparse_attn_layout;
    constexpr auto input = TensorArgType::INPUT;
    const auto roles = args.scalar<uint64_t>(1 + shard);
    const bool reuse = roles & REUSE, dynamic = roles & DYNAMIC_COUNTS;
    if (roles >> 42 || (dynamic && !reuse)) throw std::invalid_argument("invalid paged attention roles");
    for (unsigned local = 0; local < 20; ++local) {
        const unsigned block = 20 * shard + local;
        const unsigned work = block * (PAGED_FIELDS - graph_query);
        const unsigned window = work + (graph_query ? 1 : 2);
        const unsigned lane = local % 5, half = (local / 5) % 2, token = local / 10;
        const unsigned output = (roles >> (20 + 3 * (local / 5))) & 7;
        const bool active = (roles >> local) & 1;
        if (output >= 5 || (active && !lane)) throw std::invalid_argument("invalid attention lane");
        const bool primary = active && ((roles >> (32 + 4 * token + lane - 1)) & 1) == half;
        const auto end = lane == output ? WORKSPACE_BYTES : GATHERED_O;
        const bool variable = active && dynamic;
        const auto extra = end + SINK_BYTES + (variable ? 0 : MASK_BYTES);
        const auto size = args.tensor(work).ref().nbytes();
        const auto base = extra + (lane ? (primary ? PAIR_BYTES : 0) : 512);
        if (reuse && active) {
            const auto prefix = base + (variable ? 4 : 0);
            if (size <= prefix || size > prefix + 128 * 320 || (size - prefix) % 320)
                throw std::invalid_argument("invalid selected record extent");
        } else if (size < base || size > base + (lane ? 0 : 512) || (size - base) % 4) {
            throw std::invalid_argument("paged attention workspace differs from its role");
        }
        const auto unique = lane ? 0u : static_cast<uint32_t>((size - base) / 4);
        unsigned slot = block * (FIELDS - graph_query);
        bound.tensor_ref(slot++, args, work, TensorArgType::INOUT);
        if (!graph_query) bound.tensor_ref(slot++, args, work + 1, input);
        bound.tensor(slot++, args, work, end, DataType::FLOAT32, {32}, {1}, input);
        bound.tensor(slot++, args, work, unique ? base : 0, DataType::INT32, {unique ? unique : 1u}, {1}, input);
        bound.tensor_ref(slot++, args, window, input);
        bound.tensor_ref(slot++, args, args.tensor_count() - 1, input);
        bound.tensor(slot++, args, variable && !primary ? window : work, 0, DataType::INT32, {1}, {1}, input);
        bound.tensor(slot++, args, work, lane ? 0 : extra, DataType::INT32, {lane ? 1u : 128u}, {1}, input);
        bound.tensor(slot++, args, work, primary ? extra : 0, DataType::UINT8, {primary ? PAIR_BYTES : 1u}, {1}, input);
        const auto count = variable ? size - 4 : (reuse && lane ? 40 : 0);
        bound.tensor(slot++, args, work, count, DataType::UINT32, {1}, {1}, input);
        bound.tensor_ref(slot, args, window + 1, input);
    }
}

template <bool Publish>
inline void launch_attention(const ChipTaskArgs &args, const std::vector<Tensor> &query) {
    constexpr unsigned Fields = sparse_attn_layout::FIELDS;
    constexpr unsigned HeadCores = sparse_attn_layout::HEAD_CORES;
    constexpr unsigned HeadGroups = Blocks / HeadCores;
    constexpr unsigned HeadBase = sparse_attn_layout::HEAD_GROUP_BASE;
    constexpr unsigned FirstPair = 16;
    static_assert(HeadBase + HeadGroups <= WSE_GROUP_COUNT);
    const auto device = rt_wse_device_id();
    // K216 supplies Query directly, so the host omits its Tensor slot.
    const bool graph_query = !query.empty();
    const unsigned stride = Fields - graph_query;
    const bool paged = args.tensor_count() == Blocks * (sparse_attn_layout::PAGED_FIELDS - graph_query) + 1;
    const unsigned placement_start = paged ? 5 : 1;
    const unsigned rank_start = placement_start + core_words(Blocks);
    const bool routed = graph_query && args.scalar_count() == rank_start + core_words(Blocks);
    if ((graph_query && query.size() != Blocks) || (!paged && args.tensor_count() != Blocks * stride) ||
        (!routed && args.scalar_count() != placement_start && args.scalar_count() != rank_start))
        throw std::invalid_argument("invalid Attention arguments");
    const unsigned group = args.scalar<unsigned>(0);
    if (group >= WSE_GROUP_COUNT) throw std::invalid_argument("invalid Attention Group ID");

    orchestration::NativeArguments expanded(paged ? Blocks * stride : 0);
    if (paged) {
        for (unsigned shard = 0; shard < 4; ++shard)
            bind_paged_fields(expanded, args, shard, graph_query);
    }
    const ChipTaskArgs &fields = paged ? expanded.value : args;

    using namespace sparse_attn_layout;
    std::array<unsigned, Blocks> physical{};
    std::array<int, PhysicalCoreCount> core_to_rank;
    core_to_rank.fill(-1);
    std::array<bool, PhysicalCoreCount> bound_cores{};
    std::array<orchestration::Placement, Blocks> places{};
    std::array<uint8_t *, Blocks> plan_dests{};
    std::array<uint32_t, Blocks> plan_notifies{};
    std::array<uint64_t, Blocks> frame_bases{};
    std::array<unsigned, Blocks> block_flags{};
    std::vector<TransferEdge> internal_edges;

    struct RawExtSend {
        uint32_t src_core, src_off, dst_core, dst_rank, dst_off, bytes;
    };
    std::vector<RawExtSend> raw_ext;

    auto sram_off = [&](unsigned core, uint64_t addr, uint32_t bytes) {
        const auto win = rt_wse_local_sram(core);
        return orchestration::frame_offset(win.base, win.bytes, addr, bytes, bytes, 1);
    };
    auto any_sram_core = [&](const Tensor &src) {
        const auto address = src.buffer.addr + src.start_offset * get_element_size(src.dtype);
        for (unsigned candidate = 0; candidate < PhysicalCoreCount; ++candidate) {
            const auto win = rt_wse_local_sram(candidate);
            if (address >= win.base && address - win.base < win.bytes) return candidate;
        }
        throw std::invalid_argument("Attention sender outside local SRAM");
    };
    for (unsigned i = 0; i < Blocks; ++i) {
        const unsigned local = i % 20;
        const unsigned owner =
            region_owner(i / 20, 3 * (local / 10) + (local / HeadCores) % 2 + 6 * (local % HeadCores));
        const auto core = physical[i] = physical_core_id(args, placement_start, i, owner);
        if (core >= PhysicalCoreCount || bound_cores[core]) throw std::invalid_argument("duplicate Attention Core");
        bound_cores[core] = true;
        core_to_rank[core] = static_cast<int>(i);
        places[i] = {device, core, 0u};
        const auto &frame = fields.tensor(i * stride).ref();
        const uint64_t base = frame_bases[i] = frame.buffer.addr + frame.start_offset;
        if (frame.nbytes() < DELIVERY + DELIVERY_BYTES) throw std::invalid_argument("short Attention frame");
        std::memset(reinterpret_cast<uint8_t *>(base + DELIVERY), 0, 8);
        std::memset(reinterpret_cast<uint8_t *>(base + DELIVERY_EXT_INFO), 0, sizeof(ExtRecvTable));
        std::memset(reinterpret_cast<uint8_t *>(base + DELIVERY_EXT_NOTIFY), 0, MAX_EXT_RECVS * 8);
        plan_notifies[i] = sram_off(core, base + DELIVERY, 8);
        plan_dests[i] = reinterpret_cast<uint8_t *>(base + DELIVERY + 64);
    }

    auto schedule_move = [&](unsigned src_core, uint64_t src_addr, unsigned dst_rank, uint64_t dst_addr,
                             uint32_t bytes) {
        const unsigned dst_core = physical[dst_rank];
        if (src_core == dst_core) return;
        const auto src_off = sram_off(src_core, src_addr, bytes);
        const auto dst_off = sram_off(dst_core, dst_addr, bytes);
        const int src_rank = src_core < PhysicalCoreCount ? core_to_rank[src_core] : -1;
        if (src_rank >= 0) {
            internal_edges.push_back({static_cast<uint32_t>(src_rank), src_off, dst_rank, dst_off, bytes});
        } else {
            raw_ext.push_back({src_core, src_off, dst_core, dst_rank, dst_off, bytes});
        }
    };

    std::vector<CoreTaskArgs> blocks(PhysicalCoreCount);
    unsigned next_block = Blocks;
    std::vector<std::array<Tensor, Fields>> views(Blocks);
    std::vector<wse::GroupEndpoint> members;
    std::array<std::vector<wse::GroupEndpoint>, HeadGroups> heads;
    std::array<std::vector<wse::GroupEndpoint>, 8> pairs;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    if constexpr (Publish) launch.group_ids.push_back(group);
    for (unsigned head = 0; head < HeadGroups; ++head)
        launch.group_ids.push_back(HeadBase + head);
    std::array<bool, HeadGroups> head_ext_query{};
    for (unsigned index = 0; index < Blocks; ++index) {
        const unsigned shard = index / 20, local = index % 20, lane = local % HeadCores;
        const unsigned head = index / HeadCores;
        const auto core = physical[index];
        const unsigned token = index / 10;
        const uint64_t roles = paged ? args.scalar<uint64_t>(1 + shard) : 0;
        const bool active = roles & (1ull << local);
        if (active && (!lane || !(roles & (1ull << (local % 10 < 5 ? local + 5 : local - 5)))))
            throw std::invalid_argument("incomplete paged Attention pair");
        for (unsigned pe = 0; pe < 4; ++pe) {
            const wse::GroupEndpoint ep{device, core, pe};
            if constexpr (Publish) members.push_back(ep);
            heads[head].push_back(ep);
            if (active) pairs[token].push_back(ep);
        }
        views[index][0] = fields.tensor(index * stride).ref();
        views[index][0].manual_dep = true;
        for (unsigned field = graph_query ? 2u : 1u; field < Fields; ++field) {
            views[index][field] = fields.tensor(index * stride + field - graph_query).ref();
            views[index][field].manual_dep = true;
        }
        const auto base = frame_bases[index];
        const auto *meta = reinterpret_cast<const uint64_t *>(base);
        if (meta[0]) {
            if (graph_query) {
                block_flags[index] |= 1u;
            } else {
                const auto &q_view = views[index][1];
                const auto sender = any_sram_core(q_view);
                if (q_view.nbytes() != 32768) throw std::invalid_argument("invalid compact query");
                const auto q_addr = q_view.buffer.addr + 2 * q_view.start_offset;
                if (sender == core) {
                    block_flags[index] |= 1u;
                } else if (core_to_rank[sender] >= 0) {
                    for (unsigned part = 0; part < 4; ++part)
                        schedule_move(sender, q_addr + part * 8192, index, base + QUERY + part * 16384, 8192);
                } else if (!head_ext_query[head]) {
                    // Relay external compact query once into head lane 0's QUERY buffer, unpack locally, then fan out.
                    const unsigned relay = head * HeadCores;
                    const auto relay_core = physical[relay];
                    const auto relay_base = frame_bases[relay];
                    head_ext_query[head] = true;
                    block_flags[relay] |= 4u;
                    schedule_move(sender, q_addr, relay, relay_base + QUERY, 32768);
                    for (unsigned dst_lane = 0; dst_lane < HeadCores; ++dst_lane) {
                        const unsigned dst_idx = head * HeadCores + dst_lane;
                        if (dst_idx == relay) continue;
                        const auto dst_base = frame_bases[dst_idx];
                        for (unsigned part = 0; part < 4; ++part)
                            internal_edges.push_back(
                                {relay, sram_off(relay_core, relay_base + QUERY + part * 16384, 8192), dst_idx,
                                 sram_off(physical[dst_idx], dst_base + QUERY + part * 16384, 8192), 8192}
                            );
                    }
                }
            }
        }
        const auto &window = views[index][4];
        if ((meta[2] && (meta[6] & 64)) || (!meta[2] && meta[3])) {
            const auto &ids = views[index][meta[2] ? 3 : 7];
            const auto sender = any_sram_core(window);
            const auto rows = ids.nbytes() / 4;
            if (rows > 128 || window.nbytes() != 256 * 544) throw std::invalid_argument("invalid Attention window");
            const auto *indices = reinterpret_cast<const uint32_t *>(ids.buffer.addr + ids.start_offset * 4);
            for (unsigned row = 0; row < rows; ++row) {
                if (indices[row] >= 256) throw std::invalid_argument("invalid Attention window row");
                schedule_move(
                    sender, window.buffer.addr + window.start_offset + indices[row] * 544, index,
                    base + PARTIAL_O + row * 544, 544
                );
            }
        }
        if (lane + 1 == HeadCores) {
            LaneGroup lanes{};
            std::array<StatsTable *, HeadCores> tables{};
            const unsigned root = paged ? (roles >> (20 + 3 * (local / 5))) & 7 : 0;
            for (unsigned i = 0; i < HeadCores; ++i) {
                const unsigned member = head * HeadCores + i;
                const auto &frame = views[member][0];
                const auto address = frame.buffer.addr + frame.start_offset;
                const auto owner_core = physical[member];
                const auto win = rt_wse_local_sram(owner_core);
                const auto offset = orchestration::frame_offset(
                    win.base, win.bytes, address, frame.nbytes(),
                    i == root ? sparse_attn_layout::WORKSPACE_BYTES : sparse_attn_layout::GATHERED_O, 64
                );
                std::memset(
                    reinterpret_cast<void *>(address + sparse_attn_layout::COMM_ACK), 0,
                    sparse_attn_layout::STATS_TABLE - sparse_attn_layout::COMM_ACK
                );
                lanes[i] = {device, owner_core, offset};
                tables[i] = reinterpret_cast<StatsTable *>(address + sparse_attn_layout::STATS_TABLE);
            }
            prepare_group(lanes, tables, root);
        }
    }
    if (paged) {
        for (unsigned index = 0; index < Blocks; ++index) {
            const unsigned lane = (index % 20) % HeadCores;
            if (!lane) continue;
            const auto base = frame_bases[index];
            const auto *meta = reinterpret_cast<const uint64_t *>(base);
            const unsigned capacity = static_cast<unsigned>(meta[5]);
            const uint64_t role = meta[6];
            const bool primary = (role & 4u) != 0;
            if (!capacity || !primary) continue;
            const bool reuse = meta[2] == 1;
            const bool local_ids = (role & 128u) != 0;
            const auto core = physical[index];
            const auto *table =
                reinterpret_cast<const peer::Endpoint *>(views[index][8].buffer.addr + views[index][8].start_offset);
            if (!local_ids) {
                const unsigned first = static_cast<unsigned>((role >> 8) & 1023u);
                const uint64_t form = meta[7];
                const bool root_count = reuse && form == 1 && !first;
                const unsigned skip = root_count ? 1u : 0u;
                const uint64_t src_off = (reuse && form == 0) ? 0ull : 4ull * (first + 1 - skip);
                const uint32_t bytes = 4u * (capacity + skip);
                if (!table[0].sram_visible || !table[0].sram || table[0].published || src_off > table[0].extent ||
                    bytes > table[0].extent - src_off)
                    throw std::invalid_argument("invalid Attention selection source");
                const uint64_t dst_addr = base + PARTIAL_O + (reuse ? 0ull : 128ull * 320ull);
                schedule_move(table[0].core_id, table[0].sram + src_off, index, dst_addr, bytes);
            }
            const unsigned other_index = (index % 10 < 5) ? index + 5 : index - 5;
            const unsigned sec_core = physical[other_index];
            const auto sec_base = frame_bases[other_index];
            if (!table[1].sram_visible || !table[1].sram || table[1].published || table[1].core_id != sec_core ||
                table[1].extent != 320u * capacity)
                throw std::invalid_argument("invalid Attention pair target");
            uint64_t pri_cache = base + PARTIAL_O;
            if (reuse) {
                const unsigned root = static_cast<unsigned>((role >> 3) & 7u);
                const bool dynamic = meta[7] == 2;
                const uint64_t end = (lane == root ? WORKSPACE_BYTES : GATHERED_O);
                pri_cache = base + end + SINK_BYTES + (dynamic ? 0ull : MASK_BYTES) + PAIR_BYTES;
            }
            const auto pri_win = rt_wse_local_sram(core);
            const auto sec_win = rt_wse_local_sram(sec_core);
            const uint32_t pri_src_off = orchestration::frame_offset(
                pri_win.base, pri_win.bytes, pri_cache, 320u * capacity, 320u * capacity, 1
            );
            const uint32_t sec_dst_off = orchestration::frame_offset(
                sec_win.base, sec_win.bytes, table[1].sram, 320u * capacity, 320u * capacity, 1
            );
            const uint32_t sec_notify_off =
                orchestration::frame_offset(sec_win.base, sec_win.bytes, sec_base + COMM_NOTIFY, 16, 8, 4);
            wse::CollectiveGroup<2> pair_group{};
            pair_group.members[0] = {device, core};
            pair_group.members[1] = {device, sec_core};
            auto &pri_pair = reinterpret_cast<StatsTable *>(base + STATS_TABLE)->pair;
            pri_pair.group = pair_group;
            pri_pair.group.local_rank = 0;
            pri_pair.send = {1, pri_src_off, sec_dst_off, 0, sec_notify_off};
            pri_pair.notify_offset = sec_notify_off;
            auto &sec_pair = reinterpret_cast<StatsTable *>(sec_base + STATS_TABLE)->pair;
            sec_pair.group = pair_group;
            sec_pair.group.local_rank = 1;
            sec_pair.send = {};
            sec_pair.notify_offset = sec_notify_off;
        }
    }

    // Coalesce contiguous external sends and bind disjoint per-(src_core, dst_rank) counters.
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
            if (tbl.count >= MAX_EXT_RECVS) throw std::invalid_argument("too many external Attention senders");
            const uint32_t slot = tbl.count++;
            notify_off = sram_off(physical[e.dst_rank], frame_bases[e.dst_rank] + DELIVERY_EXT_NOTIFY + slot * 8u, 8u);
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
    for (unsigned index = 0; index < Blocks; ++index) {
        ext_tables[index].device = device;
        ext_tables[index].local_core = physical[index];
        std::memcpy(
            reinterpret_cast<uint8_t *>(frame_bases[index] + DELIVERY_EXT_INFO), &ext_tables[index],
            sizeof(ExtRecvTable)
        );
        const unsigned shard = index / 20, local = index % 20, lane = local % HeadCores;
        const unsigned head = index / HeadCores, token = index / 10;
        const unsigned reduction = HeadBase + head;
        const unsigned reduction_arg = reduction;
        const unsigned publication = Publish ? group : reduction;
        auto &block = blocks[index];
        block.add_inout(views[index][0]);
        if (graph_query) {
            // K216 orders replicas by lane, then local head, then reticle.
            const auto rank = routed ? physical_core_id(args, rank_start, index, 0) :
                                       lane * HeadGroups + (local / HeadCores) * ReticleCount + shard;
            block.add_input(query.at(rank));
        }
        for (unsigned field = graph_query ? 2u : 1u; field < Fields; ++field)
            block.add_input(views[index][field]);
        const uint64_t meta_arg =
            uint64_t(block_flags[index]) | (uint64_t(physical[index] & 0xffu) << 16) | (uint64_t(device) << 32);
        block.add_scalar(uint64_t(reduction_arg), uint64_t(publication | ((FirstPair + token) << 8)), meta_arg);
        for (unsigned i = 0; i < 12; ++i)
            block.add_scalar(0ull);
        launch.placement.emplace_back(physical[index]);
        launch.block_args.push_back(&block);
    }
    std::array<Tensor, PhysicalCoreCount> ext_src_views{};
    std::vector<Tensor> sender_stubs;
    if (graph_query) sender_stubs.reserve(by_sender.size());
    for (const auto &[src_core, sends] : by_sender) {
        if (sends.size() > MAX_EXT_SENDS_PER_CORE)
            throw std::invalid_argument("external Attention sender exceeds scalar descriptor capacity");
        if (next_block >= blocks.size()) throw std::invalid_argument("too many Attention blocks");
        auto &sender = blocks[next_block++];
        sender.add_inout(views[0][0]);
        const auto src_win = rt_wse_local_sram(src_core);
        auto &src_view = ext_src_views[src_core];
        src_view = views[0][8];
        src_view.buffer.addr = src_win.base + sends[0].src_off;
        src_view.buffer.size = sends[0].bytes;
        src_view.start_offset = 0;
        src_view.ndims = 1;
        src_view.shapes[0] = sends[0].bytes;
        src_view.strides[0] = 1;
        src_view.is_contiguous = true;
        src_view.manual_dep = true;
        for (unsigned field = 1; field < Fields; ++field) {
            if (field == 8) {
                sender.add_input(src_view);
            } else if (field == 1 && graph_query) {
                const uint32_t one = 1u;
                auto &stub = sender_stubs.emplace_back(
                    simpler::hbg::make_tensor_external(
                        reinterpret_cast<void *>(frame_bases[0]), &one, 1, DataType::UINT8, true
                    )
                );
                sender.add_input(stub);
            } else {
                sender.add_input(views[0][field]);
            }
        }
        const uint64_t sender_meta = uint64_t(2u | (static_cast<unsigned>(sends.size()) << 8)) |
                                     (uint64_t(src_core & 0xffu) << 16) | (uint64_t(device) << 32);
        sender.add_scalar(0ull, 0ull, sender_meta);
        for (size_t i = 0; i < MAX_EXT_SENDS_PER_CORE; ++i) {
            if (i < sends.size()) {
                const auto &s = sends[i];
                const uint64_t s0 = uint64_t(s.src_off) | (uint64_t(s.dst_off) << 32);
                // Keep all 32 offset bits: late backbone layers can start above 128 MiB.
                if (s.bytes >= (1u << 24) || s.dst_core >= 256)
                    throw std::invalid_argument("Sparse attention external send exceeds descriptor capacity");
                const uint64_t s1 = uint64_t(s.bytes) | (uint64_t(s.notify_off) << 24) | (uint64_t(s.dst_core) << 56);
                sender.add_scalar(s0, s1);
            } else {
                sender.add_scalar(0ull, 0ull);
            }
        }
        launch.placement.emplace_back(src_core);
        launch.block_args.push_back(&sender);
    }

    write_group_alltoallv<Blocks>(
        places, plan_dests, plan_notifies, internal_edges, static_cast<uint32_t>(DELIVERY_EXT_INFO - DELIVERY - 64)
    );

    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(launch.placement.size());
    invocation.launch_spec.set_require_sync_start(true);
    if constexpr (Publish) orchestration::define_group(group, members, true);
    for (unsigned head = 0; head < HeadGroups; ++head)
        orchestration::define_group(HeadBase + head, heads[head]);
    for (unsigned token = 0; token < pairs.size(); ++token) {
        if (pairs[token].empty()) continue;
        orchestration::define_group(FirstPair + token, pairs[token], true);
        launch.group_ids.push_back(FirstPair + token);
    }
    orchestration::submit(sparse_attn::Kernel, invocation, launch);
}

template <bool Publish = true>
inline void deploy(const ChipTaskArgs &args) {
    launch_attention<Publish>(args, {});
}

inline void deploy_with_query(const ChipTaskArgs &args, const std::vector<Tensor> &query) {
    launch_attention<true>(args, query);
}
}  // namespace dsv41::sparse_attn
