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
#include "../../../indexer_head_weights/kernels/orchestration/orchestration.h"
#include "../../../indexer_qw/kernels/orchestration/layout.h"
namespace dsv41::indexer_q {
constexpr unsigned kernel_id(bool fused) { return fused ? 249 : 130; }

using namespace dsv41_frontend;
using namespace indexer_qw;

// ── Business Types ────────────────────
struct Stage {
    std::vector<unsigned> cores;
    std::vector<std::array<Tensor, 5>> rows;
};
inline indexer_exchange::Launch prepare_stage(const Stage &stage, unsigned kernel, unsigned mode);

// The fixture and QR share one ordered column. A prefix can consume the last
// entries in that column, even when one Core holds every packet in the batch.
inline void
deliver(indexer_exchange::Exchange &fixture, indexer_exchange::Exchange &qr, unsigned roots, unsigned slots) {
    std::vector<bool> consumed;
    // A fixture with several targets on a Core uses a pair header, plan and at most one counter view.
    if (std::any_of(fixture.writes.begin(), fixture.writes.end(), [slots](const auto &writes) {
            return writes.size() + 3 > slots;
        })) {
        consumed.resize(fixture.roots.size());
        const auto first = fixture.roots.size() - roots;
        for (const auto &rank : qr.reads)
            for (const auto &read : rank)
                consumed[first + read.slot] = true;
    }
    indexer_exchange::prepare(fixture, slots, consumed).submit();
    indexer_exchange::prepare(qr, slots).submit();
}
inline Stage decode_stage(const ChipTaskArgs &root, unsigned &tensor, unsigned &scalar, unsigned n, const Stage *local);

// ── Business Orchestration ────────────
inline void orchestrate(
    const indexer_head_weights::Groups &, const ChipTaskArgs &root, unsigned &tensor, unsigned &scalar,
    const std::vector<Tensor> &packets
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
        if (!count || count > 160 || tensor + count > root.tensor_count())
            throw std::invalid_argument("short QA fixture");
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
    const unsigned slots = packet ? 12 : 21;
    if ((mask & 3) == 3) {
        auto fixture = indexer_exchange::decode(root, tensor, scalar, {}, sources);
        auto qr = indexer_exchange::decode(root, tensor, scalar, sources, replicas);
        deliver(fixture, qr, sources.size(), slots);
    } else if (mask & 1) indexer_exchange::submit(root, tensor, scalar, {}, sources, slots);
    else if (mask & 2) indexer_exchange::submit(root, tensor, scalar, sources, replicas, slots);
    // QB and the exchange enumerate each Core's outbound halves in the same offset order.
    if (nqb) prepare_stage(projection, kernel, 513).submit();
    if (mask & 4) indexer_exchange::submit(root, tensor, scalar, halves, ropes, slots);
    if (npost) prepare_stage(post, kernel, 2).submit();
    if (mask & 8) indexer_exchange::submit(root, tensor, scalar, {}, {}, slots);
    if (mask & 16) indexer_exchange::submit(root, tensor, scalar, {}, {}, slots);
}

// ── Field Decoding ────────────────────
inline Stage
decode_stage(const ChipTaskArgs &root, unsigned &tensor, unsigned &scalar, unsigned n, const Stage *local) {
    if (n > 120 || scalar + (n + 7) / 8 > root.scalar_count()) throw std::invalid_argument("short Q stage");
    Stage stage;
    stage.rows.resize(n);
    for (unsigned i = 0; i < n; ++i) {
        const unsigned k = (root.scalar<uint64_t>(scalar + i / 8) >> (8 * (i % 8))) & 255;
        if (k >= 120 || std::find(stage.cores.begin(), stage.cores.end(), k) != stage.cores.end())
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
            if (v.dtype != DataType::UINT8 || !v.is_contiguous) throw std::invalid_argument("invalid Q stage operand");
            indexer_head_weights::field_offset(win.base, win.bytes, v.buffer.addr + v.start_offset, v.nbytes(), 1, 1);
        }
    }
    scalar += (n + 7) / 8;
    return stage;
}

// ── Leaf Tasks ────────────────────────
// A standalone stage indexes byte offsets in its original roots. Only the ordered union is accessed.
using indexer_exchange::slices;
using indexer_exchange::Spans;

inline void
bind_stage(indexer_exchange::Operands &op, const std::array<Tensor, 5> &v, unsigned mode, CoreTaskArgs &block) {
    Spans writes, reads;
    const bool qb = mode == 513;
    const auto &control = v[qb ? 3 : 2];
    const uint64_t addr = control.buffer.addr + control.start_offset;
    if (control.nbytes() < 64 || addr % 4) throw std::invalid_argument("invalid Q control");
    const auto count = *reinterpret_cast<const uint32_t *>(addr);
    if (!count || count > control.nbytes() / 64) throw std::invalid_argument("invalid Q job count");
    if (qb) {
        const auto *jobs = reinterpret_cast<const Projection *>(addr);
        for (unsigned j = 0; j < count; ++j) {
            const auto &job = jobs[j];
            if (job.width != 128 && job.width != 1280) throw std::invalid_argument("invalid QB width");
            for (unsigned at : job.output)
                if (at != UINT32_MAX) writes.emplace_back(at, at + 128);
            reads.emplace_back(job.weight, job.weight + 64 * job.width);
            reads.emplace_back(job.scales, job.scales + 2 * job.width);
        }
    } else {
        const auto *jobs = reinterpret_cast<const Post *>(addr);
        for (unsigned j = 0; j < count; ++j) {
            const auto &job = jobs[j];
            if (!job.heads || job.heads > 32) throw std::invalid_argument("invalid Q heads");
            writes.emplace_back(job.record, job.record + 68 * job.heads);
            reads.emplace_back(job.rope, job.rope + 16384);
        }
    }
    auto out = slices(v[0], writes, true), in = slices(v[qb ? 4 : 1], reads, false);
    op.output(out.front());
    for (unsigned j = 1; j < 5; ++j)
        op.input(j == (qb ? 4 : 1) ? in.front() : v[j]);
    for (size_t j = 1; j < in.size(); ++j)
        op.input(in[j]);
    for (size_t j = 1; j < out.size() && op.fields.size() < QTensorSlots; ++j)
        op.output(out[j]);
    const auto fragments = op.partition(QTensorSlots, qb ? 3 : 2);
    op.bind(block);
    block.add_scalar(mode, writes.front().first, reads.front().first, fragments);
    for (unsigned j = 0; j < 9; ++j)
        block.add_scalar(0ull);
}

inline indexer_exchange::Launch prepare_stage(const Stage &stage, unsigned kernel, unsigned mode) {
    const unsigned n = stage.rows.size();
    indexer_exchange::Launch plan(kernel, n);
    auto &launch = plan.launch;
    for (unsigned i = 0; i < n; ++i) {
        bind_stage(plan.operands[i], stage.rows[i], mode, plan.blocks[i]);
        launch.placement.emplace_back(stage.cores[i]);
        launch.block_args.push_back(&plan.blocks[i]);
    }
    return plan;
}

inline constexpr unsigned MaxExtSendsPerBlock = 8;

// QB writes one half-head per token on each QR rank. Post is the next reader.
inline void project(const IndexInputs &f) {
    indexer_exchange::Launch plan(kernel_id(f.fused_index), 64);
    auto &launch = plan.launch;
    for (unsigned r = 0; r < 64; ++r) {
        const auto k = f.query_cores[r], o = f.query_owner[r], begin = qb_start(f, o);
        std::array<Tensor, 5> v;
        if (f.qr[r].dtype != DataType::UINT8 || f.qr[r].nbytes() != 10560 || !f.qr[r].is_contiguous)
            throw std::invalid_argument("invalid K226 QR source");
        if (!f.managed) {
            const auto win = rt_wse_local_sram(k);
            indexer_head_weights::field_offset(
                win.base, win.bytes, f.qr[r].buffer.addr + f.qr[r].start_offset, 10560, 10560, 1
            );
        }
        // Local halves go directly to their RoPE slot. Remaining tokens occupy consecutive slots.
        v[0] = f.workspace[o].slice(0, begin, begin + sizeof(QbOffsets));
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
        auto &block = plan.blocks[r];
        auto &op = plan.operands[r];
        for (const auto &field : v)
            op.input(field);
        op.output(f.workspace[o].slice(0, begin + 64, rope_start(f, o)));
        if (f.token[o] < 8) {
            const auto at = half_offset(f, o, f.token[o]);
            op.output(f.workspace[o].slice(0, at, at + f.half()));
        }
        const auto fragments = op.partition(QTensorSlots);
        op.bind(block);
        block.add_scalar(f.c1 ? 257u : 1u, fragments);
        for (unsigned i = 0; i < 11; ++i)
            block.add_scalar(0ull);
        launch.placement.emplace_back(k);
        launch.block_args.push_back(&block);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(launch.placement.size());
    rt_submit_wse_task(plan.kernel, invocation, launch);
    if (rt_is_fatal()) throw std::runtime_error("K130 submission failed");
}

struct PostPlan : indexer_exchange::Launch {
    static constexpr unsigned MaxCores = 120;
    const IndexInputs &f;
    const unsigned n = f.count;
    std::vector<Spans> counters;
    std::vector<unsigned> plan_bytes;
    std::vector<unsigned> cores;
    std::array<int, MaxCores> core_to_rank;

    explicit PostPlan(const IndexInputs &inputs) :
        indexer_exchange::Launch(kernel_id(inputs.fused_index), MaxCores),
        f(inputs),
        counters(n),
        plan_bytes(n),
        cores(n) {}
    void bind_receivers();
    void prepare_routes();
    void bind_senders();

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

// Receivers precede the sender-only Blocks in a single Post launch.
inline void post(const IndexInputs &f) {
    PostPlan plan(f);
    plan.bind_receivers();
    plan.prepare_routes();
    plan.bind_senders();
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(plan.launch.placement.size());
    rt_submit_wse_task(plan.kernel, invocation, plan.launch);
    if (rt_is_fatal()) throw std::runtime_error("K130 submission failed");
}

inline void PostPlan::bind_receivers() {
    core_to_rank.fill(-1);
    for (unsigned i = 0; i < n; ++i) {
        cores[i] = f.physical(f.receivers[i]);
        core_to_rank[cores[i]] = i;
    }
}

inline uint32_t PostPlan::sram_off(unsigned core, uint64_t addr, uint32_t bytes) {
    const auto win = rt_wse_local_sram(core);
    return indexer_head_weights::field_offset(win.base, win.bytes, addr, bytes, bytes, 1);
}

inline void PostPlan::prepare_routes() {
    // Receiver-only communication arena lives inside each receiver's payload tensor;
    // pure external senders use zero workspace and zero counters via 2-rank AllToAllV.
    comm_addrs.resize(n);
    notify_bases.resize(n);
    notify_slots.resize(n);
    next_notify.resize(n, 0);
    for (unsigned i = 0; i < n; ++i) {
        notify_slots[i].fill(-1);
        const unsigned o = f.receivers[i], comm = rope_start(f, o) + f.rope_bytes();
        const auto &payload = f.workspace[o];
        if (payload.nbytes() < comm + PostCommBytes) throw std::invalid_argument("short Q Post communication area");
        const uint64_t base = payload.buffer.addr + payload.start_offset + comm;
        std::memset(reinterpret_cast<uint8_t *>(base), 0, NotifyAreaBytes + sizeof(PostPlanHeader));
        comm_addrs[i] = base;
        notify_bases[i] = sram_off(cores[i], base, NotifyAreaBytes);
    }

    hop_recvs.resize(n);
    collect_slices();
    route_external();
    write_pairs();

    // Mode 3 waits for external deliveries, forwards pairs and synchronizes the block before quantization.
    for (unsigned i = 0; i < n; ++i) {
        auto &block = blocks[i];
        auto &op = operands[i];
        const unsigned o = f.receivers[i], start = rope_start(f, o), half = f.half();
        const unsigned comm = start + f.rope_bytes(), header = comm + NotifyAreaBytes;
        const auto &ws = f.workspace[o];
        const auto rank = f.rank[o];
        const auto local = start + rank * half;
        // Slot zero anchors the RoPE row. A colocated QB half has already been written.
        if (!rank) op.input(ws.slice(0, start, start + half));
        else op.output(ws.slice(0, start, local));
        op.output(f.scan_q[o]);
        if (!f.c1) op.input(f.angles[o].slice(0, 0, 256));
        else if (f.transform == 1 && !f.independent) {
            const unsigned at = projection_bytes(f, o);
            op.input(f.models[o].slice(0, at, at + 32768));
        } else if (f.transform) op.input(f.ht[o]);
        op.input(ws.slice(0, header, header + offsetof(PostPlanHeader, payload_sram_off) + sizeof(uint32_t)));
        if (!f.c1) op.input(f.angles[o].slice(0, 256, 512));
        const unsigned table = op.fields.size();
        op.input(ws.slice(0, header + sizeof(PostPlanHeader), header + plan_bytes[i]));
        const unsigned suffix = op.fields.size();

        if (rank < 64) {
            if (rank) op.input(ws.slice(0, local, local + half));
            if (rank < 63) op.output(ws.slice(0, local + half, start + 64 * half));
        }
        if (f.transform) op.input(ws.slice(0, start + 64 * half, comm));
        const unsigned past_rope = op.fields.size();
        if (rank < 64) op.input(ws.slice(0, qb_start(f, o) + 64, start));
        if (o != f.w_owner) op.output(f.scan_w[o]);
        else {
            std::array<bool, 8> sent{};
            for (unsigned j = 0; j < n; ++j)
                if (j != i) sent[f.token[f.receivers[j]]] = true;
            Spans rows;
            for (unsigned t = 0; t < 8; ++t)
                if (sent[t]) rows.emplace_back(64 * t, 64 * (t + 1));
            for (const auto &view : slices(f.result, rows, false))
                op.input(view);
        }
        for (const auto &view : slices(ws, counters[i], true))
            op.counter(view);
        if (!i && stage_used) op.output(ws.slice(0, comm + PostCommBytes - stage_used, comm + PostCommBytes));
        const auto fragments = op.partition(QTensorSlots, table);
        op.bind(block);
        const uint32_t rope = (f.rope_bytes() << 16) | (suffix << 8) | past_rope;
        block.add_scalar(f.transform ? 771u : (f.c1 ? 259u : 3u), fragments, rope);
        for (unsigned j = 0; j < 10; ++j)
            block.add_scalar(0ull);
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
        wse::CollectiveGroup<2> rpair{1u, {{{src_core}, {cores[dst_r]}}}};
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
        wse::CollectiveGroup<2> spair{0u, {{{cores[src_r]}, {cores[dst_r]}}}};
        wse::CollectiveGroup<2> rpair{1u, {{{cores[src_r]}, {cores[dst_r]}}}};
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
        const auto o = f.receivers[i];
        hdr.payload_sram_off = sram_off(cores[i], comm_addrs[i] - f.rope_bytes(), f.rope_bytes());
        plan_bytes[i] = sizeof(PostPlanHeader) + needed;
        auto counter = [&](const PairRecv &pair) {
            const auto at = rope_start(f, o) + f.rope_bytes() + (pair.notify_offset - notify_bases[i]);
            counters[i].emplace_back(at, at + 8);
        };
        for (const auto &pair : hop_recvs[i])
            counter(pair);
        for (const auto &pair : recv_pairs[i])
            counter(pair);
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
inline void PostPlan::bind_senders() {
    unsigned next_block = n;
    for (const auto &[src_core, list] : ext_sends) {
        for (size_t offset = 0; offset < list.size(); offset += MaxExtSendsPerBlock) {
            if (next_block >= blocks.size()) throw std::invalid_argument("too many Q Post sender blocks");
            const size_t chunk = std::min<size_t>(MaxExtSendsPerBlock, list.size() - offset);
            auto &op = operands[next_block];
            auto &sender = blocks[next_block++];
            const unsigned o = owner(src_core), begin = qb_start(f, o) + 64;
            if (chunk == 5 && o == f.w_owner && f.token[o] == 8) op.input(f.result);
            else if (chunk != 8 || f.rank[o] >= 64 || f.token[o] < 8)
                throw std::invalid_argument("invalid external QB source");
            op.input(f.workspace[o].slice(0, begin, begin + 8 * f.half()));
            op.partition(QTensorSlots);
            op.bind(sender);
            sender.add_scalar(4ull | (uint64_t(src_core & 0xffu) << 8) | (uint64_t(chunk & 0xffu) << 16));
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
}  // namespace dsv41::indexer_q
