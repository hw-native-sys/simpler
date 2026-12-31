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
#include "layout.h"
#include "../../../hc_qa/kernels/orchestration/orchestration.h"
#include "../../../window_qkv/kernels/orchestration/orchestration.h"
#include <array>
#include <initializer_list>
#include <cstring>
#include <stdexcept>
#include <vector>
#include <wse/collective_group.h>
#include <wse/collective_requirements.h>

namespace dsv41::mla_prolog {

// ── Business Types ────────────────────
using hc_qa::workspace_offset;
using window_cache::frame_offset;
using window_cache::interleaved_owner;
using window_cache::PhysicalCoreCount;
using window_cache::region_owner;

using Groups = std::function<void(uint32_t, const std::vector<wse::GroupMember> &, bool)>;

// The layer supplies the first tensor slot of each column in its own entry signature.
struct Columns {
    window_qkv::Columns w;
    unsigned hc, x, pre_mix, compact, hidden, qr;
};

enum Mode { C2, Swa, Draft, Custom };
using Deployment = window_cache::Deployment;
inline constexpr unsigned QueryBytes = 100352, HiddenBytes = 4096;
inline constexpr unsigned HiddenPayload = 2048, QrPayload = 10560, CompactPayload = 32768;
inline constexpr unsigned ProjectedQueryBytes = 8 * 512 * sizeof(uint16_t);
inline unsigned hc_bytes(unsigned o) { return o % 30 < 20 ? hc_qa::compact::WEIGHT_BYTES : 0; }
inline unsigned weight_bytes(unsigned o, const Deployment &d) { return hc_bytes(o) + window_qkv::weight_bytes(d, o); }
inline unsigned weight_bytes(unsigned o, Mode mode = C2) {
    unsigned local = o % 30;
    if (local < 20) {
        const bool query =
            mode == C2 ? std::find(std::begin(window_qkv::QueryColumns), std::end(window_qkv::QueryColumns), local) !=
                             std::end(window_qkv::QueryColumns) :
                         local < 16;
        return hc_bytes(o) + 256 + (query ? 675840 : 0);
    }
    return 67584 + (mode == C2 ? (local != 20 && local != 23) : local < 28) * 256;
}
inline unsigned workspace_bytes(unsigned o) { return window_qkv::workspace_bytes(o) + QueryBytes + HiddenBytes; }
struct MlaInputs {
    bool split = false, managed = false;
    std::array<Tensor, 120> q_workspace, hidden_workspace;
    hc_qa::Fields hc;
    window_qkv::Fields w;
    std::array<Tensor, 120> models, workspace;
    std::array<Tensor, 80> norm, qa, coeff, residual, compact, window;
    std::array<Tensor, 40> hidden;
    std::array<Tensor, 64> qr, rotation;
    std::array<unsigned, 64> pack_cores, query_cores;
};

inline void partition(MlaInputs &f);
inline void deliver_hidden(const Groups &graph, const MlaInputs &f);
inline void deliver_qr(const Groups &graph, const MlaInputs &f);
inline void gather_query(const Groups &graph, const MlaInputs &f);

inline void orchestrate_norm(const Groups &graph, MlaInputs &f);
inline void orchestrate_hidden(const Groups &graph, const MlaInputs &f);
inline void orchestrate_kv(const Groups &graph, MlaInputs &f);
inline void orchestrate_update(const Groups &graph, MlaInputs &f);
inline void orchestrate_projection(const Groups &graph, MlaInputs &f);
inline void orchestrate_qa(const Groups &graph, MlaInputs &f);
inline void orchestrate_qr(const Groups &graph, const MlaInputs &f);
inline void orchestrate_q(const Groups &graph, MlaInputs &f);

// ── Business Orchestration ────────────

inline Tensor receiver(unsigned core, uint32_t bytes) {
    const uint32_t shape[]{bytes};
    auto view = rt_wse_tensor(core, TensorCreateInfo(shape, 1, DataType::UINT8));
    if (rt_is_fatal()) throw std::runtime_error("MLA pool allocation failed");
    return view;
}

// Without an Indexer, only the query projection reads QR.
inline void orchestrate(const Groups &graph, MlaInputs &f) {
    if (f.managed)
        for (unsigned r = 0; r < f.qr.size(); ++r)
            f.qr[r] = receiver(f.query_cores[r], QrPayload);
    orchestrate_norm(graph, f);
    orchestrate_hidden(graph, f);
    orchestrate_projection(graph, f);
    orchestrate_qa(graph, f);
    orchestrate_kv(graph, f);
    orchestrate_update(graph, f);
    orchestrate_qr(graph, f);
    orchestrate_q(graph, f);
    gather_query(graph, f);
}

// Partition once before K201. The layer retains models and both workspaces through their last consumers.
inline void orchestrate_norm(const Groups &graph, MlaInputs &f) {
    partition(f);
    hc_qa::orchestrate_norm(graph, f.hc);
}

// K229 pairs normalized shards for KV projection and the subsequent window update.
inline void orchestrate_hidden(const Groups &graph, const MlaInputs &f) { deliver_hidden(graph, f); }
inline void orchestrate_kv(const Groups &graph, MlaInputs &f) { window_qkv::project_kv(graph, f.w, f.hidden); }
inline void orchestrate_update(const Groups &graph, MlaInputs &f) { window_qkv::compute(graph, f.w); }

// K1 produces QA in the HC frame. K14 writes 132 bytes per rank for K226 and query projection.
inline void orchestrate_projection(const Groups &graph, MlaInputs &f) { hc_qa::orchestrate_projection(graph, f.hc); }
inline void orchestrate_qa(const Groups &graph, MlaInputs &f) { window_qkv::normalize(graph, f.w, f.qa); }
inline void orchestrate_qr(const Groups &graph, const MlaInputs &f) { deliver_qr(graph, f); }
inline void orchestrate_q(const Groups &graph, MlaInputs &f) { window_qkv::project_query(graph, f.w, f.qr); }

// ── Field Decoding ────────────────────

inline void configure(MlaInputs &f, Mode mode, const std::array<unsigned, 120> &cores = Deployment{}.cores) {
    auto &d = f.w.deployment;
    d.cores = cores;
    f.split = f.w.separate = mode == Draft;
    f.w.compensated = mode == C2;
    f.hc.group = mode == Draft ? 1 : mode == Swa ? 2 : 3;
    f.hc.mask = mode == Draft ? 3 : 0;
    constexpr float epsilon = 1e-20f;
    std::memcpy(&f.hc.epsilon, &epsilon, sizeof(epsilon));
    for (unsigned r = 0; r < 80; ++r)
        f.hc.cores[r] = f.w.cores[r] = cores[interleaved_owner(r)];
    for (unsigned r = 0; r < 64; ++r)
        d.query[r] = region_owner(r % 4, mode == C2 ? window_qkv::QueryColumns[r / 4] : r / 4);
    for (unsigned r = 0; r < 40; ++r)
        d.kv[r] = region_owner(r % 4, mode == C2 ? window_qkv::KvColumns[r / 4] : 20 + r / 4);
}

inline unsigned receiver_owner(unsigned j) { return region_owner(j / 20, 3 * ((j % 20) / 2) + j % 2); }
inline unsigned receiver_index(unsigned block) { return 20 * (block / 20) + 4 * (block % 5) + (block % 20) / 5; }

inline unsigned compact_core(const MlaInputs &f, unsigned block) {
    return f.w.deployment.cores[receiver_owner(receiver_index(block))];
}

// Fixed-address deployments supply their receivers at Entry, including relays.
inline const auto &bind_compact(MlaInputs &front, const std::array<unsigned, 80> &cores) {
    if (front.managed) {
        for (unsigned b = 0; b < front.compact.size(); ++b) {
            const auto core = cores[b];
            if (core != compact_core(front, b)) throw std::invalid_argument("MLA and attention receiver cores differ");
            front.compact[b] = receiver(core, CompactPayload);
        }
    }
    return front.compact;
}

inline const auto &bind_qr(MlaInputs &front, const std::array<unsigned, 64> &cores) {
    if (front.managed) {
        if (front.query_cores != cores) throw std::invalid_argument("MLA and Indexer query cores differ");
        for (unsigned r = 0; r < front.qr.size(); ++r)
            front.qr[r] = receiver(front.query_cores[r], QrPayload);
    }
    return front.qr;
}

inline void bind_outputs(MlaInputs &f) {
    const auto &d = f.w.deployment;
    std::array<bool, 120> seen{};
    hc_qa::bind_outputs(f.hc, f.norm, f.qa, f.coeff);
    for (unsigned r = 0; r < 80; ++r) {
        f.residual[r] = f.hc.x[r];
        f.window[r] = f.w.window[receiver_index(r)];
    }
    for (unsigned r = 0; r < 64; ++r) {
        const auto o = d.query[r];
        if (o >= 120 || o / 30 != r % 4 || o % 30 >= 20 || seen[o])
            throw std::invalid_argument("invalid MLA Query owner");
        seen[o] = true;
        f.query_cores[r] = d.cores[o];
        const unsigned block = 16 * (r % 4) + r / 4;
        f.pack_cores[block] = f.query_cores[r];
        f.rotation[block] = f.w.rotation[d.rotation_index(r)];
    }
    for (unsigned r = 0; r < 40; ++r) {
        const auto o = d.kv[r];
        if (o >= 120 || o / 30 != r % 4 || o % 30 < 20 || seen[o]) throw std::invalid_argument("invalid MLA KV owner");
        seen[o] = true;
    }
}

inline void decode_fields(
    MlaInputs &f, const ChipTaskArgs &root, const Columns &columns, Mode mode = C2, bool rotation_bytes = false
) {
    if (mode != Custom) configure(f, mode);
    window_qkv::decode_fields(f.w, root, columns.w, rotation_bytes);
    const auto &d = f.w.deployment;
    auto field = [&](unsigned slot, unsigned core, DataType dtype, std::initializer_list<unsigned> shape) {
        const auto &v = root.tensor(slot).ref();
        if (v.dtype != dtype || !v.is_contiguous || v.ndims != shape.size() ||
            !std::equal(shape.begin(), shape.end(), v.shapes))
            throw std::invalid_argument("invalid MLA field layout at slot " + std::to_string(slot));
        const auto win = rt_wse_local_sram(core);
        frame_offset(
            win.base, win.bytes, v.buffer.addr + v.start_offset * get_element_size(dtype), v.nbytes(), v.nbytes(), 1
        );
        return v;
    };
    for (unsigned r = 0; r < 80; ++r) {
        const auto core = f.hc.cores[r];
        f.hc.frame[r] = field(columns.hc + r, core, DataType::UINT8, {hc_qa::compact::FRAME_BYTES});
        f.hc.x[r] = field(columns.x + r, core, DataType::BFLOAT16, {8, 4, 64});
        f.hc.pre_mix[r] = field(columns.pre_mix + r, core, DataType::FLOAT32, {8, 4});
        const auto j = receiver_index(r);
        const auto receiver = compact_core(f, r);
        f.compact[r] = field(columns.compact + j, receiver, DataType::UINT8, {CompactPayload});
        const auto &view = f.compact[r];
        if ((view.buffer.addr + view.start_offset) % 64) throw std::invalid_argument("unaligned compact query");
    }
    bind_outputs(f);
    for (unsigned r = 0; r < 40; ++r)
        f.hidden[r] = field(columns.hidden + d.kv_index(r), d.cores[d.kv[r]], DataType::UINT8, {2048});
    for (unsigned r = 0; r < 64; ++r)
        f.qr[r] = field(columns.qr + d.query_index(r), f.query_cores[r], DataType::UINT8, {10560});
}

template <class Row, class Residual>
inline void bind_graph(MlaInputs &f, const Row &row, const Residual *previous) {
    configure(f, C2);
    f.managed = row.managed;
    f.w.resident_norm = true;
    f.w.byte_slots = true;
    f.w.compensated = row.variant.compensated_query();
    auto &d = f.w.deployment;
    auto owner = [](unsigned core) {
        if (core >= 120) throw std::invalid_argument("invalid graph core");
        return 30 * (core / 30) + core % 30;
    };
    std::array<unsigned, 120> ends{};
    auto take = [&](unsigned o, unsigned bytes) {
        const auto &ws = f.workspace.at(o);
        const unsigned start = (ends[o] + 127u) & ~127u;
        if (start > ws.nbytes() || bytes > ws.nbytes() - start) throw std::invalid_argument("short MLA workspace");
        ends[o] = start + bytes;
        return ws.slice(0, start, ends[o]);
    };
    for (unsigned o = 0; o < 120; ++o) {
        auto c = d.cores[o];
        f.models[o] = row.model("mla", c);
        f.workspace[o] = row.workspace("mla", c);
        ends[o] = workspace_bytes(o);
        if (ends[o] > f.workspace[o].nbytes()) throw std::invalid_argument("short MLA workspace");
        if (!window_cache::receiver(o % 30)) f.w.mask[o / 3] = take(o, sizeof(uint32_t));
    }
    for (unsigned r = 0; r < 80; ++r) {
        const auto c = f.hc.cores[r];
        f.hc.frame[r] = take(owner(c), hc_qa::compact::FRAME_BYTES);
        if constexpr (Row::managed) f.w.packet[r] = take(owner(c), 132);
        else f.w.packet[r] = row("QANorm.packet", c);
        const auto j = receiver_index(r), receiver = d.cores[receiver_owner(j)];
        f.w.window[j] = row("Window", receiver);
        f.w.slots[j] = row("slots", receiver);
        if (!f.managed) f.compact[r] = row("compact", receiver);
    }
    for (unsigned r = 0; r < 64; ++r) {
        d.query[r] = owner(row.query[r]);
        if (!f.managed) f.qr[r] = row("MLA.qr", row.query[r]);
    }
    for (unsigned r = 0; r < 40; ++r) {
        d.kv[r] = owner(row.kv[r]);
        if (!f.managed) f.hidden[r] = row("MLA.hidden", row.kv[r]);
    }
    for (unsigned r = 0; r < 64; ++r) {
        // K17/K137 write BF16 bytes. K216 reads the physical source offsets from its gather table.
        f.w.query[d.query_index(r)] = take(d.query[r], ProjectedQueryBytes);
        f.w.rotation[d.rotation_index(r)] = row("rotation", row.query[r]);
    }
    for (unsigned r = 0; r < 40; ++r) {
        f.w.kv[d.kv_index(r)] = take(d.kv[r], window_qkv::L::CommOffset + window_qkv::L::KV_WORKSPACE_BYTES);
        if (r < 32) {
            f.w.shard[d.shard_index(r)] = take(d.kv[r], window_cache::layout::ShardBytes);
            f.w.rotation[24 * (r % 4) + 16 + d.shard_index(r) % 8] = row("rotation", row.kv[r]);
        }
    }
    bind_outputs(f);
    hc_qa::bind_activation(f.hc, row, previous, f.residual);
    if constexpr (Row::rotated_wo)
        for (unsigned b = 0; b < f.rotation.size(); ++b)
            f.rotation[b] = row("rotation", row.pack[b]);
}

inline void bind_engram(MlaInputs &f, hc_qa::Shards &input, hc_qa::Shards &output) {
    hc_qa::bind_engram(f.hc, f.residual, input, output);
}

inline void partition(MlaInputs &f) {
    if (f.managed) {
        const auto &d = f.w.deployment;
        for (unsigned r = 0; r < f.hidden.size(); ++r)
            f.hidden[r] = receiver(d.cores[d.kv[r]], HiddenPayload);
    }
    if (f.split) return;
    for (unsigned o = 0; o < 120; ++o) {
        const auto h = hc_bytes(o);
        if (h) {
            const auto it = std::find(f.hc.cores.begin(), f.hc.cores.end(), f.w.deployment.cores[o]);
            if (it == f.hc.cores.end()) throw std::invalid_argument("missing HC owner");
            f.hc.weights[it - f.hc.cores.begin()] = f.models[o].slice(0, 0, h);
        }
        f.w.models[o] = f.models[o].slice(0, h, weight_bytes(o, f.w.deployment));
        f.w.workspace[o] = f.workspace[o].slice(0, 0, window_qkv::workspace_bytes(o));
    }
}

// ── Leaf Tasks ────────────────────────

inline Tensor query_workspace(const MlaInputs &f, unsigned o) {
    if (f.split) return f.q_workspace[o];
    const auto start = window_qkv::workspace_bytes(o);
    return f.workspace[o].slice(0, start, start + QueryBytes);
}

namespace detail {
inline uint32_t sram_off(unsigned core, uint64_t addr, uint32_t bytes) {
    const auto win = rt_wse_local_sram(core);
    return frame_offset(win.base, win.bytes, addr, bytes, bytes, 1);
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

template <size_t N>
inline void write_hidden_plan(
    wse::CollectiveGroup<N> &cgroup, unsigned rank, uint8_t *dst, uint32_t capacity,
    const std::vector<wse::AllToAllVSend> &sends, uint32_t notify, uint32_t incoming
);
}  // namespace detail

inline void check_receiver(const Tensor &view, unsigned bytes, bool managed) {
    if (view.dtype != DataType::UINT8 || !view.is_contiguous || view.manual_dep || view.nbytes() != bytes ||
        (managed && (view.start_offset || view.buffer.size != bytes)))
        throw std::invalid_argument("invalid MLA receiver");
}

// K229 pairs 80 sources into 40 hidden shards. All 120 blocks participate in group 4.
inline void deliver_hidden(const Groups &graph, const MlaInputs &f) {
    constexpr size_t N = 120;
    constexpr unsigned Targets = 40, Sources = 80;
    constexpr unsigned group = 4;
    std::vector<wse::GroupMember> members;
    std::vector<CoreTaskArgs> blocks(N);
    std::vector<Tensor> frames(N);
    std::array<uint8_t *, N> plan_ptrs{};
    std::array<uint32_t, N> notifies{}, cap_bytes{}, incoming{};
    std::array<std::vector<wse::AllToAllVSend>, N> sends{};
    wse::CollectiveGroup<N> cgroup{};
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {group};
    std::array<unsigned, N> cores{};
    for (unsigned i = 0; i < N; ++i) {
        cores[i] = f.w.deployment.cores[i];
        cgroup.members[i] = {cores[i]};
    }
    // Reserve the last 4096 bytes for notification state and the per-source send plan.
    for (unsigned i = 0; i < N; ++i) {
        const auto core = cores[i];
        for (unsigned pe = 0; pe < 4; ++pe)
            members.push_back({core, pe});
        auto &ws = frames[i];

        const auto end = workspace_bytes(i);
        ws = f.split ? f.hidden_workspace[i] : f.workspace[i].slice(0, end - HiddenBytes, end);
        const auto base = ws.buffer.addr + ws.start_offset;
        notifies[i] = detail::sram_off(core, base, HiddenBytes);
        std::memset(reinterpret_cast<uint8_t *>(base), 0, 8);
        std::memset(reinterpret_cast<uint8_t *>(base + 56), 0, 8);
        plan_ptrs[i] = reinterpret_cast<uint8_t *>(base + 64);
        cap_bytes[i] = 2048 - 64;
        const auto &kv = f.w.deployment.kv;
        const auto target = std::find(kv.begin(), kv.end(), i);
        if (target != kv.end()) {
            if (!f.managed) ws = ws.slice(0, 0, 64 + sizeof(cgroup) + 12);
            blocks[i].add_inout(ws);
            const auto &out = f.hidden[target - kv.begin()];
            check_receiver(out, HiddenPayload, f.managed);
            blocks[i].add_output(out);
            if (f.managed) *reinterpret_cast<uint32_t *>(base + 56) = 1;
        } else {
            const auto source = std::find(f.hc.cores.begin(), f.hc.cores.end(), core);
            if (source == f.hc.cores.end()) throw std::invalid_argument("missing Hidden source");
            // Senders only read the delivery flag, group and one transfer descriptor.
            ws = ws.slice(0, 56, 64 + sizeof(cgroup) + 12 + sizeof(wse::AllToAllVSend));
            blocks[i].add_input(ws, f.norm[source - f.hc.cores.begin()]);
        }
        blocks[i].add_scalar(group, unsigned(target != kv.end()));
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&blocks[i]);
    }
    auto resolve = [&](const Tensor &v, unsigned bytes) {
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
    // Append two ordered 1024-byte transfers per destination. Only remote bytes advance its counter.
    for (unsigned i = 0; i < Sources; ++i)
        inputs.push_back(resolve(f.norm[i], 1024));
    for (unsigned r = 0; r < Targets; ++r) {
        const unsigned o = f.w.deployment.kv[r];
        const auto [dst, out] = f.managed ? std::make_pair(o, frames[o].buffer.addr + frames[o].start_offset + 2048) :
                                            resolve(f.hidden[r], 2048);
        if (dst != o) throw std::invalid_argument("wrong Hidden receiver");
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
    for (unsigned i = 0; i < N; ++i)
        detail::write_hidden_plan(cgroup, i, plan_ptrs[i], cap_bytes[i], sends[i], notifies[i], incoming[i]);

    // The KV projection consumes both halves after the synchronized K229 task.
    graph(group, members, true);
    CoreTaskArgs launch_args;
    launch_args.launch_spec.set_block_num(N);
    launch_args.launch_spec.set_require_sync_start(true);
    rt_submit_wse_task(229, launch_args, launch);
    if (rt_is_fatal()) throw std::runtime_error("failed to submit mla_prolog task");
}

namespace detail {
// The receive threshold counts remote bytes. The variable send list follows the fixed header.
template <size_t N>
inline void write_hidden_plan(
    wse::CollectiveGroup<N> &cgroup, unsigned rank, uint8_t *dst, uint32_t capacity,
    const std::vector<wse::AllToAllVSend> &sends, uint32_t notify, uint32_t incoming
) {
    const uint64_t needed = sizeof(wse::CollectiveGroup<N>) + 12 + sends.size() * sizeof(wse::AllToAllVSend);
    if (needed > capacity) throw std::invalid_argument("MLA hidden plan exceeds workspace");
    cgroup.local_rank = rank;
    const uint32_t send_count = static_cast<uint32_t>(sends.size());
    const wse::AllToAllVReceive recv{notify, incoming};
    std::memcpy(dst, &cgroup, sizeof(cgroup));
    std::memcpy(dst + sizeof(cgroup), &send_count, 4);
    std::memcpy(dst + sizeof(cgroup) + 4, &recv, 8);
    if (send_count) std::memcpy(dst + sizeof(cgroup) + 12, sends.data(), send_count * sizeof(wse::AllToAllVSend));
}

struct QrPlan {
    static constexpr unsigned Targets = 64, Sources = 80, N = 80;
    static constexpr uint32_t GatherPayload = 132u, BcastPayload = QrPayload;
    static constexpr uint32_t GatherNotifyOff = 0u, BcastNotifyOff = 64u, HeaderOff = 32704u, PermOff = 192u;
    static constexpr uint32_t GatherTblOff = 320u, BcastTblOff = 3584u, ScratchOff = 6208u;
    static constexpr uint32_t RootDstOff = 8384u, RootReorderedOff = 19008u, MinWs = 32768u;
    struct QrHeader {
        uint32_t is_query;
        uint32_t is_root;
        uint32_t reserved_delivery;
        uint32_t reserved[13];
    };
    static_assert(sizeof(QrHeader) == 64);
    static constexpr unsigned group = 3;
    std::array<unsigned, N> cores{};
    std::array<uint8_t *, N> ws_ptrs{};
    std::array<uint32_t, N> ws_offs{};
    std::array<uint32_t, N> src_offs{}, perm{};
    std::array<bool, N> has_src{}, is_query{};
    std::array<uint32_t, Targets> q_ranks{}, q_dst_offs{};

    void gather();
    void broadcast();
};
}  // namespace detail

// K226 QR: wse::gather(80, 132 B) -> root un-permute -> wse::broadcast(64, 10,560 B).
inline void deliver_qr(const Groups &graph, const MlaInputs &f) {
    using Plan = detail::QrPlan;
    constexpr auto N = Plan::N;
    const auto group = f.hc.group;
    std::vector<wse::GroupMember> members;
    std::vector<CoreTaskArgs> blocks(N);
    std::array<Tensor, N> headers;
    std::array<Tensor, N> frames;
    Plan plan;
    std::array<int, PhysicalCoreCount> core_to_rank;
    core_to_rank.fill(-1);
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {group};
    for (unsigned i = 0; i < N; ++i) {
        // QR gathers in reticle order, with the sixteen query cores first in each reticle.
        unsigned owner = 0;
        const auto &d = f.w.deployment;
        if (i % 20 < 16) owner = d.query[4 * (i % 20) + i / 20];
        else {
            unsigned n = i % 20 - 16;
            for (owner = 30 * (i / 20); owner < 30 * (i / 20) + 20; ++owner)
                if (std::find(d.query.begin(), d.query.end(), owner) == d.query.end() && n-- == 0) break;
        }
        const unsigned core = plan.cores[i] = d.cores[owner];
        if (core >= PhysicalCoreCount || core_to_rank[core] >= 0) throw std::invalid_argument("duplicate MLA QR Core");
        core_to_rank[core] = static_cast<int>(i);
        for (unsigned pe = 0; pe < 4; ++pe)
            members.push_back({core, pe});
        frames[i] = query_workspace(f, owner);
        if (frames[i].nbytes() < Plan::MinWs) throw std::invalid_argument("short MLA QR workspace");
        const auto addr = frames[i].buffer.addr + frames[i].start_offset;
        const auto win = rt_wse_local_sram(core);
        plan.ws_offs[i] = frame_offset(win.base, win.bytes, addr, frames[i].nbytes(), Plan::MinWs, 64);
        plan.ws_ptrs[i] = reinterpret_cast<uint8_t *>(addr);
        std::memset(plan.ws_ptrs[i], 0, Plan::PermOff + 80u);
        std::memset(plan.ws_ptrs[i] + Plan::HeaderOff, 0, sizeof(Plan::QrHeader));
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&blocks[i]);
    }
    // Each source supplies one K14 packet. Query receivers also participate in the gather.
    auto find_owner = [&](const Tensor &v, uint32_t bytes) -> std::pair<unsigned, uint32_t> {
        const auto addr = v.buffer.addr + v.start_offset * get_element_size(v.dtype);
        if (!v.is_contiguous || v.nbytes() < bytes) throw std::invalid_argument("invalid MLA QR tensor");
        for (unsigned i = 0; i < N; ++i) {
            const auto win = rt_wse_local_sram(plan.cores[i]);
            if (addr >= win.base && addr - win.base < win.bytes)
                return {i, frame_offset(win.base, win.bytes, addr, bytes, bytes, 1)};
        }
        throw std::invalid_argument("MLA QR tensor outside QA Cores");
    };
    for (unsigned j = 0; j < Plan::Sources; ++j) {
        const auto [r, off] = find_owner(f.w.packet[j], Plan::GatherPayload);
        if (plan.cores[r] != f.hc.cores[j]) throw std::invalid_argument("wrong QR source");
        if (plan.has_src[r]) throw std::invalid_argument("duplicate MLA QR source Core");
        plan.has_src[r] = true;
        plan.src_offs[r] = off;
        plan.perm[r] = j;
        blocks[r].add_input(f.w.packet[j]);
    }
    for (unsigned q = 0; q < Plan::Targets; ++q) {
        const auto owner = 20 * (q % 4) + q / 4;
        const auto [r, off] = f.managed ? std::make_pair(owner, plan.ws_offs[owner] + Plan::RootDstOff) :
                                          find_owner(f.qr[q], Plan::BcastPayload);
        if (r != owner) throw std::invalid_argument("wrong QR receiver");
        if (plan.is_query[r]) throw std::invalid_argument("duplicate MLA QR target Core");
        plan.is_query[r] = true;
        plan.q_ranks[q] = r;
        plan.q_dst_offs[q] = off;
    }

    for (unsigned i = 0; i < N; ++i) {
        const Tensor *out = i % 20 < 16 ? &f.qr[4 * (i % 20) + i / 20] : nullptr;
        auto &frame = frames[i];
        auto &block = blocks[i];
        const auto req = wse::gather_requirements(N, i, Plan::GatherPayload);
        if (out) {
            check_receiver(*out, Plan::BcastPayload, f.managed);
            frame = frame.slice(0, 0, Plan::MinWs);
            block.add_inout(frame);
            block.add_output(*out);
        } else {
            headers[i] = frame.slice(0, Plan::HeaderOff, Plan::HeaderOff + 4);
            constexpr auto end =
                Plan::GatherTblOff + sizeof(wse::CollectiveGroup<N>) + N * sizeof(wse::CollectiveBuffer);
            const auto start = req.counter_count ? Plan::GatherNotifyOff : Plan::GatherTblOff;
            frame = frame.slice(0, start, req.scratch_bytes ? Plan::ScratchOff + req.scratch_bytes : end);
            if (req.counter_count || req.scratch_bytes) block.add_inout(frame);
            else block.add_input(frame);
            block.add_input(headers[i]);
        }
        block.add_scalar(group, out ? 1u : req.counter_count ? 0u : 2u);
    }
    plan.gather();
    plan.broadcast();
    if (f.managed)
        for (auto i : plan.q_ranks)
            reinterpret_cast<Plan::QrHeader *>(plan.ws_ptrs[i] + Plan::HeaderOff)->reserved_delivery = 1;

    // K216 reuses the query workspace only after K226 and query projection.
    graph(group, members, true);
    CoreTaskArgs launch_args;
    launch_args.launch_spec.set_block_num(N);
    launch_args.launch_spec.set_require_sync_start(true);
    rt_submit_wse_task(226, launch_args, launch);
    if (rt_is_fatal()) throw std::runtime_error("failed to submit mla_prolog task");
}

// The first query core gathers all packets. Its permutation restores QA rank order.
inline void detail::QrPlan::gather() {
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
        g_group.members[r] = {cores[i]};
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
}

// Only the 64 query cores receive the reordered 10560 bytes.
inline void detail::QrPlan::broadcast() {
    wse::CollectiveGroup<Targets> b_group{};
    std::array<wse::CollectiveBuffer, Targets> b_bufs{};
    for (unsigned q = 0; q < Targets; ++q) {
        const unsigned i = q_ranks[q];
        b_group.members[q] = {cores[i]};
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
        QrHeader hdr{1u, q == 0 ? 1u : 0u, 0u, {}};
        std::memcpy(ws_ptrs[i] + HeaderOff, &hdr, sizeof(hdr));
    }
}

namespace detail {
struct QueryPlan {
    static constexpr unsigned Targets = 80, Sources = 64, N = 120;
    static constexpr uint32_t GatherPayload = ProjectedQueryBytes, A2APayload = 4096u, BcastPayload = CompactPayload;
    static constexpr uint32_t Buf0Off = 0u, Buf1Off = Buf0Off + 32768u, Buf2Off = Buf1Off + 32768u;
    static constexpr uint32_t BufScrOff = Buf1Off, MetaBase = Buf2Off + 32768u, MetaBytes = 1472u, MinWs = 100352u;
    static constexpr uint32_t GatherNotifyOff = MetaBase + 0u, A2ANotifyOff = MetaBase + 64u,
                              BcastNotifyOff = MetaBase + 128u;
    static constexpr uint32_t HeaderOff = MinWs - 64u;
    static constexpr uint32_t GatherTblOff = MetaBase + 320u, A2ATblOff = MetaBase + 512u;
    static constexpr uint32_t BcastRootTblOff = MetaBase + 896u, BcastRecvTblOff = MetaBase + 1152u;
    static constexpr uint32_t Absent = 0xffffffffu;
    struct QueryHeader {
        uint32_t in_gather;
        uint32_t is_rep;
        uint32_t bcast_root_g;
        uint32_t bcast_recv_g;
        uint32_t bcast_root_n;
        uint32_t bcast_recv_n;
        uint32_t reserved_delivery;
        uint32_t reserved[9];
    };
    static_assert(sizeof(QueryHeader) == 64);
    static constexpr unsigned group = 4;
    std::array<unsigned, N> cores{};
    std::array<uint8_t *, N> ws_ptrs{};
    std::array<uint32_t, N> ws_offs{};
    std::array<QueryHeader, N> headers{};
    std::array<unsigned, Sources> src_ranks{};
    std::array<uint32_t, Sources> src_offs{};
    std::array<const Tensor *, N> sources{};
    std::array<bool, N> relay{};
    std::array<unsigned, Targets> dst_ranks{};
    std::array<uint32_t, Targets> dst_offs{};
    std::array<std::vector<unsigned>, 16> bcast_targets;

    using Representatives = std::array<unsigned, 8>;
    void gather(unsigned domain, Representatives &rep_ranks);
    void exchange(const Representatives &rep_ranks);
    void broadcast(unsigned domain, const Representatives &rep_ranks);
};
}  // namespace detail

// K216 Query: 16x gather(4, 8,192 B) -> 2x alltoall(8, 4,096 B) -> 16x broadcast(5 or 6, 32,768 B).
inline void gather_query(const Groups &graph, const MlaInputs &f) {
    using Plan = detail::QueryPlan;
    constexpr auto N = Plan::N;
    constexpr auto group = Plan::group;
    std::vector<wse::GroupMember> members;
    Plan plan;
    std::vector<CoreTaskArgs> blocks(N);
    std::vector<std::array<Tensor, 3>> views(N);
    WseLaunchSpec launch;
    std::array<int, PhysicalCoreCount> core_to_rank;
    core_to_rank.fill(-1);
    launch.thread_num = 4;
    launch.group_ids = {group};
    for (unsigned i = 0; i < N; ++i) {
        const auto core = plan.cores[i] = f.w.deployment.cores[i];
        if (core >= PhysicalCoreCount || core_to_rank[core] >= 0)
            throw std::invalid_argument("duplicate MLA query Core");
        core_to_rank[core] = static_cast<int>(i);
        for (unsigned pe = 0; pe < 4; ++pe)
            members.push_back({core, pe});
        const auto frame = query_workspace(f, i);
        const auto addr = frame.buffer.addr + frame.start_offset;
        const auto win = rt_wse_local_sram(core);
        plan.ws_offs[i] = frame_offset(win.base, win.bytes, addr, frame.nbytes(), Plan::MinWs, 64);
        plan.ws_ptrs[i] = reinterpret_cast<uint8_t *>(addr);
        std::memset(plan.ws_ptrs[i] + Plan::MetaBase, 0, Plan::MetaBytes);
        plan.headers[i] = {0u, 0u, Plan::Absent, Plan::Absent, 0u, 0u, 0u, {}};
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&blocks[i]);
    }
    auto find_owner = [&](const Tensor &v, uint32_t bytes) -> std::pair<unsigned, uint32_t> {
        const auto addr = v.buffer.addr + v.start_offset * get_element_size(v.dtype);
        if (!v.is_contiguous || v.nbytes() < bytes) throw std::invalid_argument("invalid MLA query tensor");
        for (unsigned i = 0; i < N; ++i) {
            const auto win = rt_wse_local_sram(plan.cores[i]);
            if (addr >= win.base && addr - win.base < win.bytes)
                return {i, frame_offset(win.base, win.bytes, addr, bytes, bytes, 1)};
        }
        throw std::invalid_argument("MLA query tensor outside launch Cores");
    };
    for (unsigned s = 0; s < Plan::Sources; ++s) {
        const auto &src = f.w.query[f.w.deployment.query_index(s)];
        check_receiver(src, Plan::GatherPayload, false);
        const auto [r, off] = find_owner(src, Plan::GatherPayload);
        plan.sources[r] = &src;
        if (plan.cores[r] != f.query_cores[s]) throw std::invalid_argument("wrong Query source");
        plan.src_ranks[s] = r;
        plan.src_offs[s] = off;
    }

    for (unsigned i = 0; i < (f.managed ? N : Plan::Targets); ++i) {
        if (f.managed && i % 3 == 2) continue;
        const unsigned t = f.managed ? 4 * (2 * ((i % 30) / 3) + i % 3) + i / 30 : i;
        const unsigned block = 20 * (t % 4) + 5 * ((t / 4) % 4) + t / 16;
        const auto [r, off] = f.managed ? std::make_pair(i, plan.ws_offs[i] + Plan::Buf2Off) :
                                          find_owner(f.compact[block], Plan::BcastPayload);
        if (r != receiver_owner(receiver_index(block))) throw std::invalid_argument("wrong Query receiver");
        check_receiver(f.compact[block], Plan::BcastPayload, f.managed);
        plan.headers[r].reserved_delivery = f.managed;
        plan.dst_ranks[t] = r;
        plan.dst_offs[t] = off;
        const unsigned token = 2 * (t % 4) + (t / 8) % 2;
        const unsigned domain = (t / 4) % 2;
        plan.bcast_targets[domain * 8 + token].push_back(t);
    }

    for (unsigned domain = 0; domain < 2; ++domain) {
        Plan::Representatives reps{};
        plan.gather(domain, reps);
        plan.exchange(reps);
        plan.broadcast(domain, reps);
    }

    for (unsigned i = 0; i < N; ++i) {
        const auto &h = plan.headers[i];
        std::memcpy(plan.ws_ptrs[i] + Plan::HeaderOff, &h, sizeof(h));
        const auto ws = query_workspace(f, i);
        const auto *source = plan.sources[i];
        const bool receiver = i % 3 != 2;
        auto &v = views[i];
        auto &op = blocks[i];
        constexpr auto header = Plan::HeaderOff;
        // Sync-only cores test gather, representative and both broadcast roles.
        if (!source && !receiver) {
            v = {
                ws.slice(0, header, header + 8), ws.slice(0, header + 8, header + 12),
                ws.slice(0, header + 12, header + 16)
            };
            op.add_input(v[0], v[1], v[2]);
            op.add_scalar(group, 0u);
            continue;
        }
        const unsigned begin = h.is_rep      ? 0u :
                               plan.relay[i] ? Plan::BufScrOff :
                               receiver      ? (f.managed ? Plan::Buf2Off : Plan::BcastNotifyOff) :
                                               Plan::GatherTblOff;
        unsigned end = Plan::GatherTblOff + sizeof(wse::CollectiveGroup<4>) + 4 * sizeof(wse::CollectiveBuffer);
        if (source && receiver) end = header + 28;
        else if (receiver || h.is_rep) {
            const unsigned n = receiver ? h.bcast_recv_n : h.bcast_root_n;
            end = (receiver ? Plan::BcastRecvTblOff : Plan::BcastRootTblOff) +
                  (n == 5 ? sizeof(wse::CollectiveGroup<5>) : sizeof(wse::CollectiveGroup<6>)) +
                  n * sizeof(wse::CollectiveBuffer);
        }
        v[0] = ws.slice(0, begin, end);
        if (receiver || plan.relay[i]) op.add_inout(v[0]);
        else op.add_input(v[0]);
        if (receiver) {
            const auto j = 2 * ((i % 30) / 3) + i % 3;
            const auto b = 20 * (i / 30) + 5 * (j % 4) + j / 4;
            op.add_output(f.compact[b]);
        } else {
            v[1] = ws.slice(0, header, header + 24);
            op.add_input(v[1]);
        }
        if (source) op.add_input(*source);
        else {
            v[2] = ws.slice(0, header, header + 28);
            op.add_input(v[2]);
        }
        op.add_scalar(group, (begin << 2) | (unsigned(source != nullptr) << 1) | unsigned(receiver));
    }
    graph(group, members, true);
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(N);
    invocation.launch_spec.set_require_sync_start(true);
    rt_submit_wse_task(216, invocation, launch);
    if (rt_is_fatal()) throw std::runtime_error("failed to submit MLA Query gather");
}

// Four heads gather to each representative. The first member supplies the root buffer.
inline void detail::QueryPlan::gather(unsigned domain, Representatives &rep_ranks) {
    for (unsigned s = 0; s < 8; ++s) {
        const unsigned d = s / 2, h = s % 2;
        wse::CollectiveGroup<4> g_grp{};
        std::array<wse::CollectiveBuffer, 4> g_bufs{};
        std::array<unsigned, 4> members_r{};
        for (unsigned m = 0; m < 4; ++m) {
            const unsigned head = 4 * (4 * h + m) + d;
            const unsigned s_idx = 32 * domain + head;
            const unsigned r = members_r[m] = src_ranks[s_idx];
            g_grp.members[m] = {cores[r]};
            const auto req = wse::gather_requirements(4, m, GatherPayload);
            relay[r] = req.counter_count || req.scratch_bytes;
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
}

// The eight representatives exchange 4096 bytes per peer between separate buffers.
inline void detail::QueryPlan::exchange(const Representatives &rep_ranks) {
    wse::CollectiveGroup<8> a_grp{};
    std::array<wse::CollectiveBuffer, 8> a_bufs{};
    for (unsigned s = 0; s < 8; ++s) {
        const unsigned r = rep_ranks[s];
        a_grp.members[s] = {cores[r]};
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
}

// Five FA lanes consume each token. A root outside the lanes needs a sixth slot and a local destination.
inline void detail::QueryPlan::broadcast(unsigned domain, const Representatives &rep_ranks) {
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
                b_grp.members[k] = {cores[r]};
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

}  // namespace dsv41::mla_prolog

#include <vector>

namespace dsv41::mla_prolog {
inline void preflight_context(
    const std::array<Tensor, 80> &c, const std::array<Tensor, 40> &hidden, const std::array<Tensor, 120> &workspace,
    const std::array<unsigned, 120> &placement
) {
    std::array<bool, PhysicalCoreCount> seen{};
    for (unsigned r = 0; r < 120; ++r) {
        const auto core = placement[r];
        if (core >= seen.size() || seen[core]) throw std::invalid_argument("duplicate history Core");
        seen[core] = true;
        const auto local = rt_wse_local_sram(core);
        workspace_offset(
            local, r < 80 ? c[r] : hidden[r - 80], workspace[r], r < 80 ? 1024 : 2048, sizeof(HistoryScratch),
            alignof(HistoryScratch)
        );
    }
}

inline void deliver_context(
    const std::array<Tensor, 80> &c, const std::array<Tensor, 40> &hidden, const std::array<Tensor, 120> &workspace,
    const std::array<unsigned, 120> &placement
) {
    std::vector<CoreTaskArgs> blocks(120);
    preflight_context(c, hidden, workspace, placement);
    WseLaunchSpec launch;
    launch.thread_num = 4;
    wse::CollectiveGroup<120> group{};
    const auto offset = [&](unsigned r, const Tensor &view) {
        return static_cast<uint32_t>(view.buffer.addr + view.start_offset - rt_wse_local_sram(placement[r]).base);
    };
    for (unsigned r = 0; r < 120; ++r)
        group.members[r] = {placement[r]};
    for (unsigned r = 0; r < 120; ++r) {
        auto &state = *reinterpret_cast<HistoryScratch *>(workspace[r].buffer.addr + workspace[r].start_offset);
        group.local_rank = r;
        state.group = group;
        const auto dest = r < 80 ? r / 2 : r - 80;
        if (r < 80) {
            state.send = {
                80 + dest, offset(r, c[r]), offset(80 + dest, hidden[dest]) + (r % 2) * 1024, 1024,
                offset(80 + dest, workspace[80 + dest])
            };
            state.receive = {0, 0};
            blocks[r].add_input(c[r], workspace[r]);
        } else {
            state.receive = {offset(r, workspace[r]), 2048};
            blocks[r].add_output(hidden[dest]);
            blocks[r].add_inout(workspace[r]);
        }
        launch.placement.emplace_back(placement[r]);
        launch.block_args.push_back(&blocks[r]);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(blocks.size());
    invocation.launch_spec.set_require_sync_start(true);
    rt_submit_wse_task(231, invocation, launch);
    if (rt_is_fatal()) throw std::runtime_error("failed to submit history delivery");
}
}  // namespace dsv41::mla_prolog
