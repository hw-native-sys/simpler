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
#include "frontend_abi.hpp"
#include "../../../../common/core_map.h"
#include "../../../../common/orchestration/collective_plan.h"
#include "../../../../common/orchestration/composition.h"
#include "../../../../common/peer_binding.h"

namespace dsv41::q {
inline constexpr unsigned Fields = 3;
using dsv41_frontend::NotifyAreaBytes;
using dsv41_frontend::PostCommBytes;
static_assert(NotifyAreaBytes == PhysicalCoreCount * sizeof(uint64_t));
inline constexpr unsigned MaxExtSendsPerBlock = 8u;

struct alignas(64) PostPlanHeader {
    uint32_t hop_recv_count;
    uint32_t send_pair_count;
    uint32_t recv_pair_count;
    uint32_t self_copy_count;
    uint32_t payload_sram_off;
};
static_assert(sizeof(PostPlanHeader) == 64);

struct SelfCopy {
    uint32_t src_offset;
    uint32_t dst_offset;
    uint32_t bytes;
};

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

inline uint32_t encode_bytes(uint32_t bytes) {
    if (bytes == 64u) return 0u;
    if (bytes == 128u) return 1u;
    if (bytes == 256u) return 2u;
    if (bytes == 512u) return 3u;
    throw std::invalid_argument("unsupported Q external transfer size");
}

inline void deploy_with_qr(const ChipTaskArgs &args, const std::vector<Tensor> &qr) {
    constexpr unsigned MaxBlocks = 120;
    constexpr unsigned MaxCores = PhysicalCoreCount;
    if (!args.scalar_count() && !args.tensor_count()) return;
    const unsigned n = args.scalar<unsigned>(0), stage = args.scalar<unsigned>(1);
    const auto kernel = args.scalar<unsigned>(2);
    if (!qr.empty() && (stage != 1 || qr.size() != n)) throw std::invalid_argument("invalid QR projection");
    if (!n || n > MaxBlocks || args.tensor_count() != n * (qr.empty() ? Fields : 1) ||
        args.scalar_count() != 3 + (n + 7) / 8 || (stage != 1 && stage != 2))
        throw std::invalid_argument("invalid Q arguments");

    const auto device = rt_wse_device_id();
    std::vector<CoreTaskArgs> blocks(MaxCores);
    std::vector<std::array<Tensor, Fields>> views(n);
    std::vector<unsigned> cores(n);
    std::array<int, MaxCores> core_to_rank;
    core_to_rank.fill(-1);
    auto sram_off = [](unsigned core, uint64_t addr, uint32_t bytes) {
        const auto win = rt_wse_local_sram(core);
        return orchestration::frame_offset(win.base, win.bytes, addr, bytes, bytes, 1);
    };

    bool has_comm = false;
    for (unsigned i = 0; i < n; ++i) {
        cores[i] = physical_core_id(args, 3, i, 0);
        if (cores[i] >= MaxCores || core_to_rank[cores[i]] >= 0)
            throw std::invalid_argument("duplicate or invalid Q Core");
        core_to_rank[cores[i]] = static_cast<int>(i);
        if (qr.empty()) {
            for (unsigned f = 0; f < Fields; ++f) {
                views[i][f] = args.tensor(Fields * i + f).ref();
                views[i][f].manual_dep = true;
            }
        } else {
            views[i][0] = args.tensor(i).ref();
            views[i][0].manual_dep = true;
            const uint32_t codes[]{8, 1280}, scales[]{8, 40};
            views[i][1] = qr[i].slice(0, 0, 10240).reshape(codes, 2);
            views[i][2] = qr[i].slice(0, 10240, 10560).reshape(scales, 2);
        }
        if (stage == 2) {
            using namespace dsv41_frontend;
            const auto &ctl = views[i][2];
            if (ctl.nbytes() < sizeof(Post)) throw std::invalid_argument("missing Q Post control");
            const auto &p = *reinterpret_cast<const Post *>(ctl.buffer.addr + ctl.start_offset);
            if (p.missing[0] || p.missing[1] || p.weight != Absent) has_comm = true;
        }
    }

    WseLaunchSpec launch;
    launch.thread_num = 4;
    auto push_zero_scalars = [](CoreTaskArgs &block, unsigned count) {
        for (unsigned k = 0; k < count; ++k)
            block.add_scalar(0ull);
    };

    if (!has_comm) {
        for (unsigned i = 0; i < n; ++i) {
            auto &block = blocks[i];
            block.add_inout(views[i][0]);
            block.add_input(views[i][1]);
            block.add_input(views[i][2]);
            block.add_scalar(stage);
            push_zero_scalars(block, 12);
            launch.placement.emplace_back(cores[i]);
            launch.block_args.push_back(&block);
        }
        CoreTaskArgs invocation;
        invocation.launch_spec.set_block_num(n);
        orchestration::submit(kernel, invocation, launch);
        return;
    }

    // Receiver-only communication arena lives inside each receiver's payload tensor;
    // pure external senders use zero workspace and zero counters via 2-rank AllToAllV.
    std::vector<uint64_t> comm_addrs(n);
    std::vector<uint32_t> notify_bases(n);
    std::vector<std::array<int, MaxCores>> notify_slots(n);
    std::vector<uint32_t> next_notify(n, 0);
    for (unsigned i = 0; i < n; ++i) {
        notify_slots[i].fill(-1);
        auto &payload = views[i][0];
        if (payload.nbytes() < PostCommBytes) throw std::invalid_argument("short Q Post communication area");
        const uint64_t base = payload.buffer.addr + payload.start_offset + payload.nbytes() - PostCommBytes;
        std::memset(reinterpret_cast<uint8_t *>(base), 0, NotifyAreaBytes + sizeof(PostPlanHeader));
        comm_addrs[i] = base;
        notify_bases[i] = sram_off(cores[i], base, NotifyAreaBytes);
    }
    auto notify_for = [&](unsigned dst_rank, unsigned src_core) {
        int &slot = notify_slots[dst_rank][src_core];
        if (slot < 0) {
            const uint32_t idx = next_notify[dst_rank]++;
            if ((idx + 1u) * 8u > NotifyAreaBytes) throw std::invalid_argument("Q Post notify overflow");
            slot = static_cast<int>(idx);
        }
        return notify_bases[dst_rank] + static_cast<uint32_t>(slot) * 8u;
    };

    struct RelayItem {
        unsigned src_core;
        uint32_t src_off, bytes;
        unsigned relay_rank;
        uint32_t relay_dst_off;
    };
    struct RawEdge {
        unsigned src_rank, dst_rank;
        uint32_t src_off, dst_off, bytes;
    };
    struct ExtSend {
        unsigned dst_core;
        uint32_t src_off, dst_off, notify_off, bytes;
        uint64_t src_addr;
    };
    std::map<std::tuple<unsigned, uint32_t, uint32_t>, RelayItem> ext_items;
    std::vector<RawEdge> edges;
    std::vector<std::vector<PairRecv>> hop_recvs(n);
    std::map<std::pair<unsigned, unsigned>, uint32_t> hop_bytes;
    struct Span {
        uint32_t start, bytes;
    };
    auto overlaps = [](uint32_t a, uint32_t len, uint32_t b, uint32_t m) {
        return len && m && uint64_t(a) < uint64_t(b) + m && uint64_t(b) < uint64_t(a) + len;
    };
    std::vector<std::vector<Span>> dst_spans(n);

    for (unsigned i = 0; i < n; ++i) {
        using namespace dsv41_frontend;
        const auto &ctl = views[i][2];
        const auto &p = *reinterpret_cast<const Post *>(ctl.buffer.addr + ctl.start_offset);
        if (p.count != 1 || p.heads != 32) throw std::invalid_argument("invalid Q Post row");
        const auto *sources =
            reinterpret_cast<const peer::Endpoint *>(views[i][1].buffer.addr + views[i][1].start_offset);
        size_t cursor = 0;
        const uint64_t payload_base = views[i][0].buffer.addr + views[i][0].start_offset;
        const uint64_t payload_limit = views[i][0].nbytes() - PostCommBytes;
        auto move = [&](uint64_t off, uint32_t bytes) {
            if ((cursor + 1) * sizeof(*sources) > views[i][1].nbytes() || off + bytes > payload_limit)
                throw std::invalid_argument("Q Post transfer outside row");
            const auto &src = sources[cursor++];
            if (src.device_id != device || src.extent != bytes || src.core_id >= MaxCores)
                throw std::invalid_argument("invalid Q Post input");
            const uint32_t src_off = sram_off(src.core_id, src.sram, bytes);
            const uint32_t dst_off = sram_off(cores[i], payload_base + off, bytes);
            for (const auto &prev : dst_spans[i])
                if (overlaps(dst_off, bytes, prev.start, prev.bytes))
                    throw std::invalid_argument("Q Post transfer destinations overlap");
            dst_spans[i].push_back({dst_off, bytes});
            const int src_rank = core_to_rank[src.core_id];
            if (src_rank >= 0) {
                if (static_cast<unsigned>(src_rank) == i)
                    throw std::invalid_argument("Q Post source unexpectedly local");
                edges.push_back({static_cast<unsigned>(src_rank), i, src_off, dst_off, bytes});
            } else {
                const auto key = std::make_tuple(src.core_id, src_off, bytes);
                auto it = ext_items.find(key);
                if (it == ext_items.end()) {
                    ext_items.emplace(key, RelayItem{src.core_id, src_off, bytes, i, dst_off});
                } else {
                    edges.push_back({it->second.relay_rank, i, it->second.relay_dst_off, dst_off, bytes});
                }
            }
        };
        const uint32_t width = p.profile == 3 ? 256u : 128u;
        for (unsigned half = 0; half < 64; ++half)
            if ((p.missing[half / 32] >> (half % 32)) & 1u) move(p.rope + half * width, width);
        if (p.weight != Absent) move(p.weight, 64u);
        if (cursor * sizeof(*sources) != views[i][1].nbytes()) throw std::invalid_argument("unused Q Post input");
    }

    // Build 1-hop sends from external pure senders (at most 1 hop per unique slice).
    // When a single external sender holds > MaxExtSendsPerBlock unique slices, coalesce
    // contiguous same-width runs (up to 512 B) into receiver 0's comm-arena staging tail
    // so every external Core stays on one sender block within the 16-arg block limit.
    std::map<unsigned, std::vector<ExtSend>> ext_sends;
    for (const auto &[key, item] : ext_items) {
        const auto win = rt_wse_local_sram(item.src_core);
        const uint32_t notify_off = notify_for(item.relay_rank, item.src_core);
        ext_sends[item.src_core].push_back(
            {cores[item.relay_rank], item.src_off, item.relay_dst_off, notify_off, item.bytes, win.base + item.src_off}
        );
    }
    uint32_t stage_used = 0;
    const uint32_t relay0_base = sram_off(cores[0], comm_addrs[0], PostCommBytes);
    for (auto &[src_core, list] : ext_sends) {
        if (list.size() <= MaxExtSendsPerBlock) continue;
        std::sort(list.begin(), list.end(), [](const ExtSend &a, const ExtSend &b) {
            return a.src_off < b.src_off;
        });
        std::vector<ExtSend> packed;
        for (size_t i = 0; i < list.size();) {
            size_t j = i + 1;
            uint32_t run_bytes = list[i].bytes;
            while (j < list.size() && list[j].bytes == list[i].bytes &&
                   list[i].src_off + run_bytes == list[j].src_off && run_bytes + list[j].bytes <= 512u) {
                run_bytes += list[j].bytes;
                ++j;
            }
            // Shrink run down to the largest power-of-2 length supported by encode_bytes.
            uint32_t stage_bytes = list[i].bytes;
            size_t best_j = i + 1;
            uint32_t acc = list[i].bytes;
            for (size_t k = i + 1; k < j; ++k) {
                acc += list[k].bytes;
                if (acc == 128u || acc == 256u || acc == 512u) {
                    stage_bytes = acc;
                    best_j = k + 1;
                }
            }
            j = best_j;
            if (j == i + 1) {
                packed.push_back(list[i]);
            } else {
                if (stage_used + stage_bytes > PostCommBytes - NotifyAreaBytes - sizeof(PostPlanHeader))
                    throw std::invalid_argument("Q Post staging overflow");
                stage_used += stage_bytes;
                const uint32_t stage_off = relay0_base + PostCommBytes - stage_used;
                const uint32_t r0_notify = notify_for(0u, src_core);
                packed.push_back({cores[0], list[i].src_off, stage_off, r0_notify, stage_bytes, list[i].src_addr});
                for (size_t k = i; k < j; ++k) {
                    const uint32_t slice_off = stage_off + (list[k].src_off - list[i].src_off);
                    unsigned orig_dst_rank = 0;
                    for (unsigned r = 0; r < n; ++r)
                        if (cores[r] == list[k].dst_core) {
                            orig_dst_rank = r;
                            break;
                        }
                    edges.push_back({0u, orig_dst_rank, slice_off, list[k].dst_off, list[k].bytes});
                }
            }
            i = j;
        }
        list = std::move(packed);
    }
    for (const auto &[src_core, list] : ext_sends) {
        for (const auto &s : list) {
            unsigned dst_r = 0;
            for (unsigned r = 0; r < n; ++r)
                if (cores[r] == s.dst_core) {
                    dst_r = r;
                    break;
                }
            hop_bytes[{dst_r, src_core}] += s.bytes;
        }
    }
    for (const auto &[pair_key, bytes] : hop_bytes) {
        const auto [dst_r, src_core] = pair_key;
        const uint32_t notify_off = notify_for(dst_r, src_core);
        wse::CollectiveGroup<2> rpair{1u, {{{device, src_core}, {device, cores[dst_r]}}}};
        hop_recvs[dst_r].push_back({rpair, notify_off, bytes});
    }

    // Group and coalesce Stage-2 receiver-to-receiver edges into exact 2-rank pairs.
    std::sort(edges.begin(), edges.end(), [](const RawEdge &a, const RawEdge &b) {
        return std::tie(a.src_rank, a.dst_rank, a.dst_off, a.src_off) <
               std::tie(b.src_rank, b.dst_rank, b.dst_off, b.src_off);
    });
    struct CoalescedSend {
        uint32_t src_off, dst_off, bytes;
    };
    std::map<std::pair<unsigned, unsigned>, std::vector<CoalescedSend>> grouped;
    for (const auto &e : edges) {
        auto &vec = grouped[{e.src_rank, e.dst_rank}];
        if (!vec.empty() && vec.back().src_off + vec.back().bytes == e.src_off &&
            vec.back().dst_off + vec.back().bytes == e.dst_off) {
            vec.back().bytes += e.bytes;
        } else {
            vec.push_back({e.src_off, e.dst_off, e.bytes});
        }
    }
    std::vector<std::vector<PairSend>> send_pairs(n);
    std::vector<std::vector<wse::AllToAllVSend>> sends(n);
    std::vector<std::vector<PairRecv>> recv_pairs(n);
    std::vector<std::vector<SelfCopy>> self_copies(n);
    for (const auto &[key, items] : grouped) {
        const auto [src_r, dst_r] = key;
        if (src_r == dst_r) {
            for (const auto &it : items)
                self_copies[src_r].push_back({it.src_off, it.dst_off, it.bytes});
            continue;
        }
        const uint32_t notify_off = notify_for(dst_r, cores[src_r]);
        const uint32_t first = static_cast<uint32_t>(sends[src_r].size());
        uint64_t total = 0;
        for (const auto &it : items) {
            sends[src_r].push_back({1u, it.src_off, it.dst_off, it.bytes, notify_off});
            total += it.bytes;
        }
        if (total > UINT32_MAX) throw std::invalid_argument("Q Post pair bytes overflow");
        wse::CollectiveGroup<2> spair{0u, {{{device, cores[src_r]}, {device, cores[dst_r]}}}};
        wse::CollectiveGroup<2> rpair{1u, {{{device, cores[src_r]}, {device, cores[dst_r]}}}};
        send_pairs[src_r].push_back({spair, first, static_cast<uint32_t>(items.size())});
        recv_pairs[dst_r].push_back({rpair, notify_off, static_cast<uint32_t>(total)});
    }

    constexpr uint32_t PlanCap = PostCommBytes - NotifyAreaBytes - sizeof(PostPlanHeader);
    for (unsigned i = 0; i < n; ++i) {
        const uint64_t needed = hop_recvs[i].size() * sizeof(PairRecv) + send_pairs[i].size() * sizeof(PairSend) +
                                sends[i].size() * sizeof(wse::AllToAllVSend) + recv_pairs[i].size() * sizeof(PairRecv) +
                                self_copies[i].size() * sizeof(SelfCopy);
        const uint32_t cap = i == 0 ? PlanCap - stage_used : PlanCap;
        if (needed > cap) throw std::invalid_argument("Q Post plan exceeds receiver comm area");
        PostPlanHeader hdr{};
        hdr.hop_recv_count = static_cast<uint32_t>(hop_recvs[i].size());
        hdr.send_pair_count = static_cast<uint32_t>(send_pairs[i].size());
        hdr.recv_pair_count = static_cast<uint32_t>(recv_pairs[i].size());
        hdr.self_copy_count = static_cast<uint32_t>(self_copies[i].size());
        hdr.payload_sram_off =
            sram_off(cores[i], views[i][0].buffer.addr + views[i][0].start_offset, views[i][0].nbytes());
        uint8_t *base = reinterpret_cast<uint8_t *>(comm_addrs[i]) + NotifyAreaBytes;
        std::memcpy(base, &hdr, sizeof(hdr));
        uint8_t *cursor = base + sizeof(hdr);
        if (!hop_recvs[i].empty()) {
            std::memcpy(cursor, hop_recvs[i].data(), hop_recvs[i].size() * sizeof(PairRecv));
            cursor += hop_recvs[i].size() * sizeof(PairRecv);
        }
        if (!send_pairs[i].empty()) {
            std::memcpy(cursor, send_pairs[i].data(), send_pairs[i].size() * sizeof(PairSend));
            cursor += send_pairs[i].size() * sizeof(PairSend);
        }
        if (!sends[i].empty()) {
            std::memcpy(cursor, sends[i].data(), sends[i].size() * sizeof(wse::AllToAllVSend));
            cursor += sends[i].size() * sizeof(wse::AllToAllVSend);
        }
        if (!recv_pairs[i].empty()) {
            std::memcpy(cursor, recv_pairs[i].data(), recv_pairs[i].size() * sizeof(PairRecv));
            cursor += recv_pairs[i].size() * sizeof(PairRecv);
        }
        if (!self_copies[i].empty()) {
            std::memcpy(cursor, self_copies[i].data(), self_copies[i].size() * sizeof(SelfCopy));
        }
    }

    for (unsigned i = 0; i < n; ++i) {
        auto &block = blocks[i];
        block.add_inout(views[i][0]);
        block.add_input(views[i][1]);
        block.add_input(views[i][2]);
        block.add_scalar(3u);
        push_zero_scalars(block, 12);
        launch.placement.emplace_back(cores[i]);
        launch.block_args.push_back(&block);
    }

    unsigned next_block = n;
    std::array<Tensor, MaxCores> ext_src_views{};
    unsigned view_cursor = 0;
    for (const auto &[src_core, list] : ext_sends) {
        for (size_t offset = 0; offset < list.size(); offset += MaxExtSendsPerBlock) {
            if (next_block >= blocks.size() || view_cursor >= ext_src_views.size())
                throw std::invalid_argument("too many Q Post sender blocks");
            const size_t chunk = std::min<size_t>(MaxExtSendsPerBlock, list.size() - offset);
            auto &sender = blocks[next_block++];
            auto &src_view = ext_src_views[view_cursor++];
            src_view = views[0][1];
            src_view.buffer.addr = list[offset].src_addr;
            src_view.buffer.size = list[offset].bytes;
            src_view.start_offset = 0;
            src_view.ndims = 1;
            src_view.shapes[0] = list[offset].bytes;
            src_view.strides[0] = 1;
            src_view.is_contiguous = true;
            src_view.manual_dep = true;
            sender.add_inout(views[0][0]);
            sender.add_input(src_view);
            sender.add_input(views[0][2]);
            sender.add_scalar(
                4ull | (uint64_t(src_core & 0xffu) << 8) | (uint64_t(chunk & 0xffu) << 16) | (uint64_t(device) << 32)
            );
            for (unsigned p = 0; p < 4; ++p) {
                auto pack_lo = [&](size_t idx) -> uint64_t {
                    if (idx >= chunk) return 0ull;
                    const auto &s = list[offset + idx];
                    if ((s.src_off | s.dst_off | s.notify_off) >> 28)
                        throw std::invalid_argument("Q Post SRAM offset exceeds 28-bit encoding");
                    return uint64_t(s.src_off) | (uint64_t(s.dst_off) << 28) | (uint64_t(s.dst_core & 0xffu) << 56);
                };
                auto pack_hi = [&](size_t idx) -> uint64_t {
                    if (idx >= chunk) return 0ull;
                    const auto &s = list[offset + idx];
                    return uint64_t(s.notify_off) | (uint64_t(encode_bytes(s.bytes)) << 28);
                };
                sender.add_scalar(pack_lo(2 * p), pack_lo(2 * p + 1), pack_hi(2 * p) | (pack_hi(2 * p + 1) << 32));
            }
            launch.placement.emplace_back(src_core);
            launch.block_args.push_back(&sender);
        }
    }

    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(launch.placement.size());
    orchestration::submit(kernel, invocation, launch);
}
inline void deploy(const ChipTaskArgs &args) { deploy_with_qr(args, {}); }
}  // namespace dsv41::q
