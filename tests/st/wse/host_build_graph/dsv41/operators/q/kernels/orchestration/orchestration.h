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
#include "layout.h"
#include "../../../weights/kernels/orchestration/orchestration.h"
#include "../../../indexer_qw/kernels/orchestration/layout.h"
namespace dsv41::q {
using namespace dsv41_frontend;
using namespace indexer_qw;

// ── Business Types ────────────────────
using Tasks = std::vector<TaskId>;
struct Stage {
    std::vector<unsigned> cores;
    std::vector<std::array<Tensor, 5>> rows;
};
inline Tasks submit_stage(const Stage &stage, unsigned kernel, unsigned mode, const Tasks &ready);
inline Stage decode_stage(const ChipTaskArgs &root, unsigned &tensor, unsigned &scalar, unsigned n, const Stage *local);

// ── Business Orchestration ────────────
inline Tasks orchestrate(
    const weights::Groups &, const ChipTaskArgs &root, unsigned &tensor, unsigned &scalar, Tasks ready = {},
    const std::vector<Tensor> &packets = {}
) {
    if (scalar + 5 > root.scalar_count()) throw std::invalid_argument("missing Q stages");
    const auto mask = root.scalar<unsigned>(scalar++);
    const bool packet = root.scalar<unsigned>(scalar++);
    const auto kernel = root.scalar<unsigned>(scalar++);
    const auto npost = root.scalar<unsigned>(scalar++), nqb = root.scalar<unsigned>(scalar++);
    if (mask >= 32 || bool(npost) != bool(nqb)) throw std::invalid_argument("invalid Q stages");
    std::vector<Tensor> sources;
    if (mask & 1) {
        if (scalar >= root.scalar_count()) throw std::invalid_argument("missing QA shard count");
        const auto count = root.scalar<unsigned>(scalar++);
        if (count > 160 || tensor + count > root.tensor_count()) throw std::invalid_argument("short QA fixture");
        for (unsigned i = 0; i < count; ++i)
            sources.push_back(root.tensor(tensor++).ref());
    } else if (!packets.empty()) {
        if (packets.size() < 10) throw std::invalid_argument("missing QA packet");
        for (unsigned i = 0; i < (packet ? 10 : packets.size()); ++i) {
            if (packets[i].nbytes() != 132) throw std::invalid_argument("invalid QA packet");
            sources.push_back(packets[i].slice(0, 0, 128));
            sources.push_back(packets[i].slice(0, 128, 132));
        }
    }
    const auto post = decode_stage(root, tensor, scalar, npost, nullptr);
    const auto projection = decode_stage(root, tensor, scalar, nqb, packet ? &post : nullptr);
    std::vector<Tensor> replicas, halves, ropes;
    for (auto &row : projection.rows) {
        replicas.push_back(row[1]);
        replicas.push_back(row[2]);
        halves.push_back(row[0]);
    }
    for (auto &row : post.rows)
        ropes.push_back(row[1]);
    if (mask & 1) ready = {indexer_exchange::submit(root, tensor, scalar, ready, {}, sources)};
    if (mask & 2) ready = {indexer_exchange::submit(root, tensor, scalar, ready, sources, replicas)};
    if (nqb) ready = submit_stage(projection, kernel, 513, ready);
    if (mask & 4) ready = {indexer_exchange::submit(root, tensor, scalar, ready, halves, ropes)};
    if (npost) ready = submit_stage(post, kernel, 2, ready);
    if (mask & 8) ready = {indexer_exchange::submit(root, tensor, scalar, ready)};
    if (mask & 16) ready = {indexer_exchange::submit(root, tensor, scalar, ready)};
    return ready;
}

// ── Field Decoding ────────────────────
inline Stage
decode_stage(const ChipTaskArgs &root, unsigned &tensor, unsigned &scalar, unsigned n, const Stage *local) {
    if (n > 120 || scalar + (n + 7) / 8 > root.scalar_count()) throw std::invalid_argument("short Q stage");
    Stage stage;
    stage.rows.resize(n);
    for (unsigned i = 0; i < n; ++i) {
        const unsigned k = (root.scalar<uint64_t>(scalar + i / 8) >> (8 * (i % 8))) & 255;
        if (k >= 144 || std::find(stage.cores.begin(), stage.cores.end(), k) != stage.cores.end())
            throw std::invalid_argument("invalid Q core");
        stage.cores.push_back(k);
        const auto win = rt_wse_local_sram(k);
        for (unsigned j = 0; j < 5; ++j) {
            auto &v = stage.rows[i][j];
            if (!j && local) {
                auto it = std::find(local->cores.begin(), local->cores.end(), k);
                if (it != local->cores.end()) {
                    v = local->rows[it - local->cores.begin()][1];
                    continue;
                }
            }
            if (tensor >= root.tensor_count()) throw std::invalid_argument("short Q fields");
            v = root.tensor(tensor++).ref();
            v.manual_dep = true;
            if (v.dtype != DataType::UINT8 || !v.is_contiguous) throw std::invalid_argument("invalid Q stage operand");
            weights::field_offset(win.base, win.bytes, v.buffer.addr + v.start_offset, v.nbytes(), 1, 1);
        }
    }
    scalar += (n + 7) / 8;
    return stage;
}

// ── Leaf Tasks ────────────────────────
inline Tasks submit_stage(const Stage &stage, unsigned kernel, unsigned mode, const Tasks &ready) {
    const unsigned n = stage.rows.size();
    std::vector<CoreTaskArgs> blocks(n);
    WseLaunchSpec launch;
    launch.thread_num = 4;
    for (unsigned i = 0; i < n; ++i) {
        auto &b = blocks[i];
        b.add_inout(stage.rows[i][0]);
        for (unsigned j = 1; j < 5; ++j)
            b.add_input(stage.rows[i][j]);
        b.add_scalar(mode);
        for (unsigned j = 0; j < 12; ++j)
            b.add_scalar(0ull);
        launch.placement.emplace_back(stage.cores[i]);
        launch.block_args.push_back(&b);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(n);
    invocation.set_dependencies(ready.data(), ready.size());
    auto task = rt_submit_wse_task(kernel, invocation, launch);
    if (rt_is_fatal()) throw std::runtime_error("Q stage failed");
    return {task.task_id()};
}

inline constexpr unsigned MaxExtSendsPerBlock = 8;

// QB writes one half-head per token on each QR rank. Post is the next reader.
inline std::vector<TaskId> project(const IndexInputs &f, const std::vector<TaskId> &ready) {
    std::vector<CoreTaskArgs> blocks(64);
    std::vector<std::array<Tensor, 5>> views(64);
    WseLaunchSpec launch;
    launch.thread_num = 4;
    for (unsigned r = 0; r < 64; ++r) {
        const auto k = f.query_cores[r], o = f.query_owner[r], begin = qb_start(f, o);
        auto &v = views[r];
        if (f.qr[r].dtype != DataType::UINT8 || f.qr[r].nbytes() != 10560 || !f.qr[r].is_contiguous)
            throw std::invalid_argument("invalid K226 QR source");
        if (!f.managed) {
            const auto win = rt_wse_local_sram(k);
            weights::field_offset(win.base, win.bytes, f.qr[r].buffer.addr + f.qr[r].start_offset, 10560, 10560, 1);
        }
        // Local halves go directly to their RoPE slot. Remaining tokens occupy consecutive slots.
        v[0] = f.workspace[o].slice(0, begin, rope_start(f, o) + (f.token[o] < 8 ? 64 * f.half() : 0));
        auto &ctl = *reinterpret_cast<QbOffsets *>(v[0].buffer.addr + v[0].start_offset);
        ctl.channel = 64 * r;
        for (unsigned t = 0; t < 8; ++t)
            ctl.output[t] = half_offset(f, o, t) - begin;
        const uint32_t codes[]{8, 1280}, scales[]{8, 40};
        const unsigned panel = f.model_start();
        if (f.c1 && r % 2) {
            v[1] = f.qr[r];
            v[2] = f.models[o].slice(0, panel, panel + 84480);
            v[3] = f.sine[o];
            v[4] = f.cosine[o];
        } else {
            v[1] = f.qr[r].slice(0, 0, 10240).reshape(codes, 2);
            v[2] = f.qr[r].slice(0, 10240, 10560).reshape(scales, 2);
            v[3] = f.models[o].slice(0, panel, panel + 81920);
            v[4] = f.models[o].slice(0, panel + 81920, panel + 84480);
        }
        auto &block = blocks[r];
        for (auto &view : v)
            view.manual_dep = true;
        // Managed K226 replicas remain logical until both Window Query and QB have read them.
        if (f.managed) {
            v[1].manual_dep = false;
            if (!f.c1 || r % 2 == 0) v[2].manual_dep = false;
        }
        block.add_inout(v[0]);
        for (unsigned j = 1; j < 5; ++j)
            block.add_input(v[j]);
        block.add_scalar(f.c1 ? 257u : 1u);
        for (unsigned i = 0; i < 12; ++i)
            block.add_scalar(0ull);
        launch.placement.emplace_back(k);
        launch.block_args.push_back(&block);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(64);
    invocation.set_dependencies(ready.data(), ready.size());
    auto task = rt_submit_wse_task(f.kernel, invocation, launch);
    if (rt_is_fatal()) throw std::runtime_error("K130 submission failed");
    return {task.task_id()};
}

struct PostPlan {
    static constexpr unsigned MaxCores = 144;
    const IndexInputs &f;
    const unsigned n = f.count;
    const decltype(rt_wse_device_id()) device = rt_wse_device_id();
    std::vector<CoreTaskArgs> blocks;
    std::vector<std::array<Tensor, 5>> views;
    std::vector<unsigned> cores;
    std::array<int, MaxCores> core_to_rank;

    explicit PostPlan(const IndexInputs &inputs) :
        f(inputs),
        blocks(MaxCores),
        views(n),
        cores(n) {}
    void bind_receivers();
    void prepare_routes(WseLaunchSpec &launch);
    void bind_senders(WseLaunchSpec &launch, std::vector<std::array<Tensor, 5>> &ext_src_views);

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
    };
    std::map<std::tuple<unsigned, uint32_t, uint32_t>, RelayItem> ext_items;
    std::vector<RawEdge> edges;
    std::map<unsigned, std::vector<ExtSend>> ext_sends;

    std::vector<uint64_t> comm_addrs;
    std::vector<uint32_t> notify_bases, next_notify;
    std::vector<std::array<int, MaxCores>> notify_slots;
    std::vector<std::vector<PairRecv>> hop_recvs;
    uint32_t stage_used = 0;

    uint32_t notify_for(unsigned dst_rank, unsigned src_core);
    static uint32_t sram_off(unsigned core, uint64_t addr, uint32_t bytes);
    void collect_slices();
    void route_external();
    void write_pairs();
};

// K130 waits for W, QB and K216. Receiver blocks
// precede sender-only blocks. Scan may read the Q records and W rows after Post finishes.
inline std::vector<TaskId> post(const IndexInputs &f, const std::vector<TaskId> &ready) {
    PostPlan plan(f);
    plan.bind_receivers();
    WseLaunchSpec launch;
    launch.thread_num = 4;
    plan.prepare_routes(launch);

    // Sender argument views must outlive submission. Short context has 56 such blocks, long has none.
    std::vector<std::array<Tensor, 5>> ext_src_views(PostPlan::MaxCores);
    plan.bind_senders(launch, ext_src_views);
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(launch.placement.size());
    invocation.set_dependencies(ready.data(), ready.size());
    auto task = rt_submit_wse_task(f.kernel, invocation, launch);
    if (rt_is_fatal()) throw std::runtime_error("K130 submission failed");
    return {task.task_id()};
}

// A receiver on the reduction core reads W locally. Every other receiver writes one 64-byte row.
inline void PostPlan::bind_receivers() {
    core_to_rank.fill(-1);
    for (unsigned i = 0; i < n; ++i) {
        const unsigned o = f.receivers[i];
        cores[i] = f.physical(o);
        core_to_rank[cores[i]] = i;
        const auto start = rope_start(f, o);
        auto &v = views[i];
        const auto begin = f.rank[o] < 64 ? qb_start(f, o) + 64 : start;
        v[0] = f.workspace[o].slice(0, begin, start + f.rope_bytes() + PostCommBytes);
        v[1] = f.scan_q[o];

        v[3] = o != f.w_owner ? f.scan_w[o] : f.result;
        if (f.c1) {
            const unsigned comm = start + f.rope_bytes();
            if (f.transform == 1 && !f.independent) {
                const unsigned at = projection_bytes(f, o);
                v[2] = f.models[o].slice(0, at, at + 32768);
            } else if (f.transform) v[2] = f.ht[o];
            else v[2] = f.workspace[o].slice(0, comm, comm + NotifyAreaBytes);
            v[4] = f.workspace[o].slice(0, comm + NotifyAreaBytes, comm + PostCommBytes);
        } else {
            v[2] = f.angles[o].slice(0, 0, 256);
            v[4] = f.angles[o].slice(0, 256, 512);
        }
        for (auto &view : v)
            view.manual_dep = true;
    }
}

inline uint32_t PostPlan::sram_off(unsigned core, uint64_t addr, uint32_t bytes) {
    const auto win = rt_wse_local_sram(core);
    return weights::field_offset(win.base, win.bytes, addr, bytes, bytes, 1);
}

inline void PostPlan::prepare_routes(WseLaunchSpec &launch) {
    // Receiver-only communication arena lives inside each receiver's payload tensor;
    // pure external senders use zero workspace and zero counters via 2-rank AllToAllV.
    comm_addrs.resize(n);
    notify_bases.resize(n);
    notify_slots.resize(n);
    next_notify.resize(n, 0);
    for (unsigned i = 0; i < n; ++i) {
        notify_slots[i].fill(-1);
        auto &payload = views[i][0];
        if (payload.nbytes() < PostCommBytes) throw std::invalid_argument("short Q Post communication area");
        const uint64_t base = payload.buffer.addr + payload.start_offset + payload.nbytes() - PostCommBytes;
        std::memset(reinterpret_cast<uint8_t *>(base), 0, NotifyAreaBytes + sizeof(PostPlanHeader));
        comm_addrs[i] = base;
        notify_bases[i] = sram_off(cores[i], base, NotifyAreaBytes);
    }

    hop_recvs.resize(n);
    collect_slices();
    route_external();
    write_pairs();

    // Mode 3 waits for external deliveries, forwards pairs and synchronizes the block before quantization.
    auto push_zero_scalars = [](CoreTaskArgs &block, unsigned count) {
        for (unsigned k = 0; k < count; ++k)
            block.add_scalar(0ull);
    };
    for (unsigned i = 0; i < n; ++i) {
        auto &block = blocks[i];
        if (f.c1)
            views[i][0] =
                views[i][0].slice(0, 0, views[i][0].nbytes() - PostCommBytes + (f.transform ? NotifyAreaBytes : 0));
        block.add_inout(views[i][0]);
        block.add_output(views[i][1]);
        if (f.c1 && !f.transform) block.add_inout(views[i][2]);
        else block.add_input(views[i][2]);
        if (f.receivers[i] != f.w_owner) block.add_output(views[i][3]);
        else block.add_input(views[i][3]);
        block.add_input(views[i][4]);
        block.add_scalar(f.transform ? 771u : (f.c1 ? 259u : 3u));
        push_zero_scalars(block, 12);
        launch.placement.emplace_back(cores[i]);
        launch.block_args.push_back(&block);
    }
}

// Each source core shares one eight-byte counter per receiver across its ordered sends.
inline uint32_t PostPlan::notify_for(unsigned dst_rank, unsigned src_core) {
    int &slot = notify_slots[dst_rank][src_core];
    if (slot < 0) {
        const uint32_t idx = next_notify[dst_rank]++;
        if ((idx + 1u) * 8u > NotifyAreaBytes) throw std::invalid_argument("Q Post notify overflow");
        slot = static_cast<int>(idx);
    }
    return notify_bases[dst_rank] + static_cast<uint32_t>(slot) * 8u;
}

// A local half is already in place. The first receiver of an external slice relays it to later readers.
inline void PostPlan::collect_slices() {
    struct Span {
        uint32_t start, bytes;
    };
    auto overlaps = [](uint32_t a, uint32_t len, uint32_t b, uint32_t m) {
        return len && m && uint64_t(a) < uint64_t(b) + m && uint64_t(b) < uint64_t(a) + len;
    };
    std::vector<std::vector<Span>> dst_spans(n);

    for (unsigned i = 0; i < n; ++i) {
        const unsigned o = f.receivers[i], t = f.token[o];
        auto move = [&](unsigned src_core, const Tensor &source, const Tensor &dest) {
            const unsigned bytes = source.nbytes();
            if (bytes != dest.nbytes()) throw std::invalid_argument("invalid Post transfer");
            const auto src_off = sram_off(src_core, source.buffer.addr + source.start_offset, bytes);
            const auto dst_off = sram_off(cores[i], dest.buffer.addr + dest.start_offset, bytes);
            for (const auto &prev : dst_spans[i])
                if (overlaps(dst_off, bytes, prev.start, prev.bytes))
                    throw std::invalid_argument("Q Post transfer destinations overlap");
            dst_spans[i].push_back({dst_off, bytes});
            const int src_rank = core_to_rank[src_core];
            if (src_rank >= 0) {
                if (static_cast<unsigned>(src_rank) == i)
                    throw std::invalid_argument("Q Post source unexpectedly local");
                edges.push_back({static_cast<unsigned>(src_rank), i, src_off, dst_off, bytes});
            } else {
                const auto key = std::make_tuple(src_core, src_off, bytes);
                auto it = ext_items.find(key);
                if (it == ext_items.end()) {
                    ext_items.emplace(key, RelayItem{src_core, src_off, bytes, i, dst_off});
                } else {
                    edges.push_back({it->second.relay_rank, i, it->second.relay_dst_off, dst_off, bytes});
                }
            }
        };
        for (unsigned r = 0; r < 64; ++r) {
            const unsigned k = f.query_cores[r];
            if (k == cores[i]) continue;
            const unsigned src = f.query_owner[r], offset = half_offset(f, src, t);
            move(
                k, f.workspace[src].slice(0, offset, offset + f.half()),
                f.workspace[o].slice(0, rope_start(f, o) + f.half() * r, rope_start(f, o) + f.half() * (r + 1))
            );
        }
        if (o != f.w_owner) move(f.physical(f.w_owner), f.result.slice(0, 64 * t, 64 * (t + 1)), f.scan_w[o]);
    }
}

inline void PostPlan::route_external() {
    std::map<std::pair<unsigned, unsigned>, uint32_t> hop_bytes;
    // Build 1-hop sends from external pure senders (at most 1 hop per unique slice).
    // When a single external sender holds > MaxExtSendsPerBlock unique slices, coalesce
    // contiguous same-width runs (up to 512 B) into receiver 0's comm-arena staging tail
    // so every external Core stays on one sender block.
    for (const auto &[key, item] : ext_items) {
        const uint32_t notify_off = notify_for(item.relay_rank, item.src_core);
        ext_sends[item.src_core].push_back(
            {cores[item.relay_rank], item.src_off, item.relay_dst_off, notify_off, item.bytes}
        );
    }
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
                packed.push_back({cores[0], list[i].src_off, stage_off, r0_notify, stage_bytes});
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
}

inline void PostPlan::write_pairs() {
    // Group and coalesce Stage-2 receiver-to-receiver edges into exact 2-rank pairs.
    std::sort(edges.begin(), edges.end(), [](const RawEdge &a, const RawEdge &b) {
        // The separate W destination follows all half-heads in each pair.
        return std::make_tuple(a.src_rank, a.dst_rank, a.bytes == 64, a.dst_off, a.src_off) <
               std::make_tuple(b.src_rank, b.dst_rank, b.bytes == 64, b.dst_off, b.src_off);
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
}

inline uint32_t encode_bytes(uint32_t bytes) {
    if (bytes == 64u) return 0u;
    if (bytes == 128u) return 1u;
    if (bytes == 256u) return 2u;
    if (bytes == 512u) return 3u;
    throw std::invalid_argument("unsupported Q external transfer size");
}

// Mode 4 PE zero decodes eight sends from twelve scalars, two sends per three words.
inline void PostPlan::bind_senders(WseLaunchSpec &launch, std::vector<std::array<Tensor, 5>> &ext_src_views) {
    unsigned next_block = n;
    unsigned view_cursor = 0;
    for (const auto &[src_core, list] : ext_sends) {
        for (size_t offset = 0; offset < list.size(); offset += MaxExtSendsPerBlock) {
            if (next_block >= blocks.size() || view_cursor >= ext_src_views.size())
                throw std::invalid_argument("too many Q Post sender blocks");
            const size_t chunk = std::min<size_t>(MaxExtSendsPerBlock, list.size() - offset);
            auto &sender = blocks[next_block++];
            auto &v = ext_src_views[view_cursor++];
            const unsigned o = owner(src_core), begin = qb_start(f, o) + 64;
            if (chunk == 5 && o == f.w_owner && f.token[o] == 8) {
                v[0] = f.result;
                for (unsigned j = 1; j < 5; ++j)
                    v[j] = f.workspace[o].slice(0, begin + 512 * (j - 1), begin + 512 * j);
                for (auto &view : v) {
                    view.manual_dep = true;
                    sender.add_input(view);
                }
            } else {
                if (chunk != 8 || f.rank[o] >= 64 || f.token[o] < 8)
                    throw std::invalid_argument("invalid external QB source");
                for (unsigned j = 0; j < 5; ++j) {
                    v[j] = f.workspace[o].slice(
                        0, begin + f.half() * j, begin + (j == 4 ? 8 * f.half() : f.half() * (j + 1))
                    );
                    v[j].manual_dep = true;
                    sender.add_input(v[j]);
                }
            }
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
}
}  // namespace dsv41::q
