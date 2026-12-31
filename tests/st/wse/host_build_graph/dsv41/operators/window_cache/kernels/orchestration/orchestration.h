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
#include <functional>
#include <algorithm>
#include "orchestration_api.h"
#include "layout.h"
#include <array>
#include <cstring>
#include <vector>
#include <wse/collective_group.h>
#include <wse/collective_requirements.h>

namespace dsv41::window_cache {

// ── Business Types ────────────────────

inline constexpr unsigned ReticleCount = 4;
inline constexpr unsigned LogicalCoresPerRegion = 30;
inline constexpr unsigned PhysicalCoresPerRegion = 30;

constexpr unsigned region_owner(unsigned region, unsigned local) { return region * LogicalCoresPerRegion + local; }

constexpr unsigned interleaved_owner(unsigned rank) { return region_owner(rank % ReticleCount, rank / ReticleCount); }

constexpr unsigned physical_core_id(unsigned owner) {
    if (owner >= 120) throw std::invalid_argument("logical owner outside DSv4.1 range");
    return owner / LogicalCoresPerRegion * PhysicalCoresPerRegion + owner % LogicalCoresPerRegion;
}

inline constexpr unsigned PhysicalCoreBits = 8;
inline constexpr unsigned PhysicalCoreCount = 120;
inline constexpr unsigned CoresPerWord = sizeof(uint64_t);
constexpr unsigned core_words(unsigned count) { return (count + CoresPerWord - 1) / CoresPerWord; }

template <class Args>
inline unsigned physical_core_id(const Args &args, unsigned first_word, unsigned index, unsigned owner) {
    if (unsigned(args.scalar_count()) <= first_word + index / CoresPerWord) return physical_core_id(owner);
    const auto word = args.template scalar<uint64_t>(first_word + index / CoresPerWord);
    const auto core = static_cast<unsigned>((word >> (PhysicalCoreBits * (index % CoresPerWord))) & 0xffu);
    if (core >= PhysicalCoreCount) throw std::invalid_argument("physical Core outside DSv4.1 range");
    return core;
}
inline uint32_t frame_offset(
    uint64_t window, uint64_t capacity, uint64_t address, uint64_t size, uint32_t required, uint32_t alignment
) {
    if (size < required)
        throw std::invalid_argument(
            "Operator workspace too small: required " + std::to_string(required) + " bytes, available " +
            std::to_string(size) + " bytes"
        );
    if (!alignment || address < window || size > capacity || address - window > capacity - size ||
        address - window > UINT32_MAX - required || address % alignment || (address - window) % alignment)
        throw std::invalid_argument("Invalid collective frame extent or alignment");
    return static_cast<uint32_t>(address - window);
}

using Groups = std::function<void(uint32_t, const std::vector<wse::GroupMember> &, bool)>;

inline bool receiver(unsigned core) { return core % 3 != 2; }
struct Deployment {
    std::array<unsigned, 120> cores{};
    std::array<unsigned, 64> query{};
    std::array<unsigned, 40> kv{};

    Deployment() {
        for (unsigned o = 0; o < 120; ++o)
            cores[o] = physical_core_id(o);
        for (unsigned r = 0; r < 64; ++r)
            query[r] = interleaved_owner(r);
        for (unsigned r = 0; r < 40; ++r)
            kv[r] = interleaved_owner(r) + 20;
    }
    unsigned shard_index(unsigned rank) const {
        unsigned i = 8 * (rank % 4);
        for (unsigned r = rank % 4; r < 32; r += 4)
            i += kv[r] < kv[rank];
        return i;
    }
    unsigned query_index(unsigned rank) const {
        unsigned i = 16 * (rank % 4);
        for (unsigned r = rank % 4; r < 64; r += 4)
            i += query[r] < query[rank];
        return i;
    }
    unsigned kv_index(unsigned rank) const { return 4 * (kv[rank] % 30 - 20) + rank % 4; }
    unsigned rotation_index(unsigned rank) const { return query_index(rank) + 8 * (rank % 4); }
};
struct Fields {
    Deployment deployment;
    unsigned valid_rows = 8, replica_group = 4;
    float epsilon = 1e-20f;
    // All K221 blocks share T1's dtype. Resident masks are byte views of the MLA workspace.
    bool byte_slots = false;
    std::array<Tensor, 80> window, slots;
    std::array<Tensor, 40> mask;
    std::array<Tensor, 32> shard;
    std::array<Tensor, 120> workspace;
};
struct Span {
    unsigned begin = layout::Representative;
    unsigned end = layout::Representative + 4;
    bool writable = false;
    const Tensor *source = nullptr;
    bool padding = false;
    unsigned table_offset = 0;
};

// ── Leaf Tasks ────────────────────────

// Native FP32 inputs and byte-addressed records have the same eight physical rows.
inline Tensor input_row(const Tensor &field, unsigned row, uint32_t floats) {
    if ((field.dtype != DataType::UINT8 && field.dtype != DataType::FLOAT32) || !field.is_contiguous ||
        field.nbytes() != 8 * floats * sizeof(float))
        throw std::invalid_argument("invalid Window Cache input rows");
    const uint32_t width = floats * sizeof(float) / get_element_size(field.dtype);
    const uint32_t elements = 8 * width;
    return field.reshape(&elements, 1).slice(0, row * width, (row + 1) * width);
}

// K20 reads K18 sums and writes one 136-byte shard per writer for K221.
inline void compute(
    const Fields &fields, const std::array<Tensor, 32> &sums, const std::array<Tensor, 32> &rotations,
    const std::array<Tensor, 32> &gamma
) {
    if (!fields.valid_rows || fields.valid_rows > 8) throw std::invalid_argument("invalid Window rows");
    std::vector<CoreTaskArgs> computation(32);
    std::vector<std::array<Tensor, 4>> compute_views(32);
    WseLaunchSpec prepare;
    prepare.thread_num = 4;
    // One K20 submission lists 32 blocks by region, then WriterColumns. Scalar ranks interleave
    // regions, while WriterIndex selects the physically sorted shard column.
    for (unsigned index = 0; index < 32; ++index) {
        const unsigned rank = 4 * (index % 8) + index / 8;
        auto &v = compute_views[rank];
        v = {sums[rank], rotations[rank], gamma[rank], fields.shard[fields.deployment.shard_index(rank)]};

        auto &op = computation[rank];
        const unsigned row = rank / 4;
        if (row < fields.valid_rows) {
            v[0] = input_row(sums[rank], row, 512);
            if (rank % 4 == 3) {
                v[1] = input_row(rotations[rank], row, 64);
                op.add_input(v[0], v[1]);
            } else if (v[0].dtype == v[1].dtype) {
                const unsigned half = v[0].shapes[0] / 2;
                v[1] = v[0].slice(0, half, 2 * half);
                v[0] = v[0].slice(0, 0, half);
                op.add_input(v[0], v[1]);
            } else {
                // Fixed byte sums with native FP32 rotation have no second FP32 read on these ranks.
                op.add_input(v[0]);
                op.add_no_dep(v[1]);
            }
            op.add_input(v[2]);
            op.add_output(v[3]);
        } else {
            // Fixed prefix launches retain the four descriptors. K20 returns before any tensor access.
            op.add_no_dep(v[0], v[1], v[2], v[3]);
        }
        const float epsilon = fields.epsilon;
        uint32_t bits;
        std::memcpy(&bits, &epsilon, sizeof(bits));
        op.add_scalar(rank, bits, fields.valid_rows);
        const auto core = fields.deployment.cores[fields.deployment.kv[rank]];
        prepare.placement.emplace_back(core);
        prepare.block_args.push_back(&op);
    }
    CoreTaskArgs compute;
    compute.launch_spec.set_block_num(computation.size());
    rt_submit_wse_task(20, compute, prepare);
    if (rt_is_fatal()) throw std::runtime_error("failed to submit window_cache task");
}

inline void prepare_exchange(const Fields &args, std::array<Span, 120> &spans);

// K221 synchronizes all 120 owners in group 4. The 80 receivers update the
// eight requested slots in place. FA may read them only after K221 completes.
inline void replicate(const Groups &graph, const Fields &args) {
    std::array<Span, 120> spans{};
    prepare_exchange(args, spans);
    const auto group = args.replica_group;
    const auto valid_rows = args.valid_rows;
    std::vector<CoreTaskArgs> replicas(120);
    std::vector<std::array<Tensor, 4>> views(120);
    std::vector<wse::GroupMember> members;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {group};
    for (unsigned slot = 0; slot < 120; ++slot) {
        const unsigned reticle = slot / LogicalCoresPerRegion, local = slot % LogicalCoresPerRegion;
        const auto core = args.deployment.cores[slot];
        const unsigned receiver_idx = reticle * 20 + 2 * (local / 3) + (local % 3 == 1);
        for (unsigned pe = 0; pe < 4; ++pe)
            members.push_back({core, pe});
        auto &v = views[slot];
        auto &op = replicas[slot];
        const auto &ws = args.workspace[slot];
        const auto &span = spans[slot];
        const auto *source = span.source;
        if (receiver(local)) {
            v[0] = args.window[receiver_idx];
            const auto &slots = args.slots[receiver_idx];
            v[1] = slots.slice(0, 0, valid_rows * sizeof(uint32_t) / get_element_size(slots.dtype));
            // A receiver without a shard reads its broadcast table in the fourth slot.
            constexpr auto end = layout::BcastTblOff + sizeof(layout::Table<20>);
            v[2] = ws.slice(0, 0, source ? end : layout::BcastTblOff);
            v[3] = source ? *source : ws.slice(0, layout::BcastTblOff, end);
            op.add_inout(v[0]);
        } else {
            v[0] = ws.slice(0, layout::ReceiveFlag, layout::WorkspaceBytes);
            v[1] = args.mask[slot / 3];
            if (span.padding) {
                // A relay's scratch-to-header span already contains its zero source.
                if (span.begin <= layout::DummySrcOff) {
                    v[2] = ws.slice(0, span.begin, span.table_offset);
                    v[3] = ws.slice(0, span.table_offset, span.end);
                } else {
                    v[2] = ws.slice(0, span.begin, span.end);
                    v[3] = ws.slice(0, layout::DummySrcOff, layout::DummySrcOff + layout::ShardBytes);
                }
            } else {
                // Sync-only participants read the two halves of is_rep separately.
                const auto mid = layout::Representative + 2;
                v[2] = ws.slice(0, span.begin, source ? span.end : mid);
                v[3] = source ? *source : ws.slice(0, mid, span.end);
            }
            op.add_input(v[0]);
        }
        op.add_input(v[1]);
        if (receiver(local) || span.writable) op.add_inout(v[2]);
        else op.add_input(v[2]);
        op.add_input(v[3]);
        op.add_scalar(group, unsigned(receiver(local)), valid_rows);
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&op);
    }
    CoreTaskArgs replicate;
    replicate.launch_spec.set_block_num(replicas.size());
    replicate.launch_spec.set_require_sync_start(true);
    graph(group, members, true);
    rt_submit_wse_task(221, replicate, launch);
    if (rt_is_fatal()) throw std::runtime_error("failed to submit window_cache task");
}

inline void update(
    const Groups &graph, const Fields &fields, const std::array<Tensor, 32> &sums,
    const std::array<Tensor, 32> &rotations, const std::array<Tensor, 32> &gamma
) {
    compute(fields, sums, rotations, gamma);
    replicate(graph, fields);
}

template <size_t N>
inline void write_table(
    uint8_t *dst, const wse::CollectiveGroup<N> &base, uint32_t rank, const std::array<wse::CollectiveBuffer, N> &bufs
) {
    auto grp = base;
    grp.local_rank = rank;
    constexpr size_t BufOff = (sizeof(wse::CollectiveGroup<N>) + 3u) & ~3u;
    std::memcpy(dst, &grp, sizeof(grp));
    std::memcpy(dst + BufOff, bufs.data(), sizeof(bufs));
}

namespace detail {
namespace L = layout;

struct Exchange {
    std::array<unsigned, 120> cores{};
    std::array<uint8_t *, 120> ws_ptrs{};
    std::array<uint32_t, 120> ws_offs{};
    std::array<L::Header, 120> headers{};
    std::array<int, 120> core_to_slot;

    void bind_workspace(const Fields &args);
    void plan_gathers(const Fields &args, std::array<Span, 120> &spans, std::array<unsigned, 4> &rep_slots);
    void plan_allgather(const std::array<unsigned, 4> &rep_slots);
    void plan_broadcasts(const std::array<unsigned, 4> &rep_slots);
    void publish_headers(const Fields &args, const std::array<Span, 120> &spans);
};
}  // namespace detail

inline void prepare_exchange(const Fields &args, std::array<Span, 120> &spans) {
    detail::Exchange exchange;
    exchange.bind_workspace(args);
    std::array<unsigned, 4> rep_slots{};
    // Gather eight shards per region, exchange 1088 bytes per representative,
    // then broadcast the full 4352 bytes to each region's twenty receivers.
    exchange.plan_gathers(args, spans, rep_slots);
    exchange.plan_allgather(rep_slots);
    exchange.plan_broadcasts(rep_slots);
    exchange.publish_headers(args, spans);
}

namespace detail {
inline void Exchange::bind_workspace(const Fields &args) {
    core_to_slot.fill(-1);
    for (unsigned slot = 0; slot < 120; ++slot) {
        const auto core = cores[slot] = args.deployment.cores[slot];
        if (core >= 120 || core_to_slot[core] >= 0) throw std::invalid_argument("duplicate Window Cache Core");
        core_to_slot[core] = static_cast<int>(slot);
        const auto &ws_t = args.workspace[slot];
        if (ws_t.dtype != DataType::UINT8 || !ws_t.is_contiguous || ws_t.nbytes() < L::WorkspaceBytes)
            throw std::invalid_argument("missing cache staging area");
        const auto win = rt_wse_local_sram(core);
        const auto ws = ws_t.buffer.addr + ws_t.start_offset;
        ws_ptrs[slot] = reinterpret_cast<uint8_t *>(ws);
        ws_offs[slot] = frame_offset(win.base, win.bytes, ws, ws_t.nbytes(), L::WorkspaceBytes, 64);
        if (receiver(slot % LogicalCoresPerRegion)) {
            const auto index = (slot / LogicalCoresPerRegion) * 20 + 2 * ((slot % LogicalCoresPerRegion) / 3) +
                               ((slot % LogicalCoresPerRegion) % 3 == 1);
            const auto &window = args.window[index];
            const auto &slots = args.slots[index];
            if (window.dtype != DataType::UINT8 || !window.is_contiguous || window.nbytes() != 256 * 544 ||
                slots.dtype != (args.byte_slots ? DataType::UINT8 : DataType::UINT32) || slots.ndims != 1 ||
                !slots.is_contiguous || slots.strides[0] != 1 || slots.nbytes() != 32)
                throw std::invalid_argument("invalid Window Cache receiver buffers");
            const auto base = frame_offset(
                win.base, win.bytes, window.buffer.addr + window.start_offset, window.nbytes(), 256 * 544, 4
            );
            const auto table = frame_offset(
                win.base, win.bytes, slots.buffer.addr + get_element_size(slots.dtype) * slots.start_offset,
                slots.nbytes(), 32, 4
            );
            if (wse::detail::overlaps(ws_offs[slot], ws_t.nbytes(), base, window.nbytes()) ||
                wse::detail::overlaps(ws_offs[slot], ws_t.nbytes(), table, slots.nbytes()) ||
                wse::detail::overlaps(base, window.nbytes(), table, slots.nbytes()))
                throw std::invalid_argument("overlapping Window Cache receive buffers");
        }
        std::memset(ws_ptrs[slot] + L::DummySrcOff, 0, L::ShardBytes);
    }
}

inline void
Exchange::plan_gathers(const Fields &args, std::array<Span, 120> &spans, std::array<unsigned, 4> &rep_slots) {
    for (unsigned ret = 0; ret < 4; ++ret) {
        std::array<unsigned, 8> writer_slots{};
        std::array<uint32_t, 8> shard_offs{};
        for (unsigned local = 0; local < 8; ++local) {
            const auto src = args.deployment.cores[args.deployment.kv[4 * local + ret]];
            const int src_slot = src < 120 ? core_to_slot[src] : -1;
            if (src_slot < 0) throw std::invalid_argument("Window Cache sender outside 120 owners");
            const auto &shard = args.shard[args.deployment.shard_index(4 * local + ret)];
            if (shard.dtype != DataType::UINT8 || !shard.is_contiguous || shard.nbytes() != L::ShardBytes)
                throw std::invalid_argument("invalid cache shard");
            auto &span = spans[src_slot];
            if (span.source || span.padding) throw std::invalid_argument("duplicate Window Cache source");
            span.padding = local >= args.valid_rows;
            if (!span.padding) span.source = &shard;
            writer_slots[local] = static_cast<unsigned>(src_slot);
            const auto win = rt_wse_local_sram(src);
            shard_offs[local] = frame_offset(
                win.base, win.bytes, shard.buffer.addr + shard.start_offset, L::ShardBytes, L::ShardBytes, 1
            );
            if (wse::detail::overlaps(
                    shard_offs[local], L::ShardBytes, ws_offs[src_slot], args.workspace[src_slot].nbytes()
                ))
                throw std::invalid_argument("invalid Window Cache shard");
            if (span.padding) shard_offs[local] = ws_offs[src_slot] + L::DummySrcOff;
        }
        unsigned rep = 120;
        for (unsigned local = 0; local < 8; ++local) {
            const unsigned s = writer_slots[local];
            if (s / LogicalCoresPerRegion == ret && receiver(s % LogicalCoresPerRegion)) {
                rep = s;
                break;
            }
        }
        if (rep == 120) {
            for (unsigned local_s = 0; local_s < LogicalCoresPerRegion; ++local_s) {
                if (receiver(local_s)) {
                    rep = ret * LogicalCoresPerRegion + local_s;
                    break;
                }
            }
        }
        rep_slots[ret] = rep;
        headers[rep].is_rep = 1u;
        headers[rep].rep_ret = ret;

        std::vector<unsigned> order;
        std::vector<uint32_t> src_off_vec;
        auto find_writer = [&](unsigned s) -> int {
            for (unsigned local = 0; local < 8; ++local)
                if (writer_slots[local] == s) return static_cast<int>(local);
            return -1;
        };
        // The representative leads the gather even when it contributes a dummy shard.
        // gather_perm restores writer order before the representative AllGather.
        const int rep_writer = find_writer(rep);
        order.push_back(rep);
        src_off_vec.push_back(rep_writer >= 0 ? shard_offs[rep_writer] : ws_offs[rep] + L::DummySrcOff);
        for (unsigned local = 0; local < 8; ++local) {
            if (writer_slots[local] == rep) continue;
            order.push_back(writer_slots[local]);
            src_off_vec.push_back(shard_offs[local]);
        }
        if (order.size() != 8 && order.size() != 9) throw std::invalid_argument("unexpected cache gather size");
        for (unsigned local = 0; local < 8; ++local) {
            for (size_t pos = 0; pos < order.size(); ++pos) {
                if (order[pos] == writer_slots[local]) {
                    headers[rep].gather_perm[ret][local] = static_cast<uint8_t>(pos);
                    break;
                }
            }
        }
        auto install_gather = [&](auto tag) {
            constexpr size_t N = decltype(tag)::value;
            wse::CollectiveGroup<N> grp{};
            std::array<wse::CollectiveBuffer, N> bufs{};
            for (size_t i = 0; i < N; ++i) {
                const unsigned s = order[i];
                grp.members[i] = {cores[s]};
                const auto req =
                    wse::gather_requirements(static_cast<uint32_t>(N), static_cast<uint32_t>(i), L::ShardBytes);
                if (!receiver(s % 30)) {
                    auto &span = spans[s];
                    span.begin = L::GatherSize + 4 * ret;
                    if (req.counter_count) span.begin = L::NotifyOff + ret * L::GatherNotifyStride;
                    if (req.scratch_bytes) span.begin = L::GatherScratchOff;
                    span.writable = req.counter_count || req.scratch_bytes;
                    span.table_offset = L::GatherTblBaseOff + ret * L::GatherTblStride;
                    span.end = span.table_offset + sizeof(L::Table<N>);
                }
                bufs[i] = {
                    src_off_vec[i],
                    L::ShardBytes,
                    i ? 0u : ws_offs[s] + L::GatherDstOff,
                    i ? 0u : static_cast<uint32_t>(N) * L::ShardBytes,
                    req.scratch_bytes ? ws_offs[s] + L::GatherScratchOff : 0u,
                    req.scratch_bytes,
                    req.counter_count ? ws_offs[s] + L::NotifyOff + ret * L::GatherNotifyStride : 0u,
                    req.counter_count
                };
                if (!wse::detail::valid_buffers(bufs[i], rt_wse_local_sram(cores[s]).bytes, false))
                    throw std::invalid_argument("invalid Window Cache gather buffer");
            }
            for (size_t i = 0; i < N; ++i) {
                const unsigned s = order[i];
                headers[s].gather_mask |= 1u << ret;
                headers[s].gather_n[ret] = static_cast<uint32_t>(N);
                write_table(
                    ws_ptrs[s] + L::GatherTblBaseOff + ret * L::GatherTblStride, grp, static_cast<uint32_t>(i), bufs
                );
            }
        };
        if (order.size() == 8) install_gather(std::integral_constant<size_t, 8>{});
        else install_gather(std::integral_constant<size_t, 9>{});
    }
}

inline void Exchange::plan_allgather(const std::array<unsigned, 4> &rep_slots) {
    wse::CollectiveGroup<4> ag_grp{};
    std::array<wse::CollectiveBuffer, 4> ag_bufs{};
    for (size_t r = 0; r < 4; ++r) {
        const unsigned s = rep_slots[r];
        ag_grp.members[r] = {cores[s]};
        const auto req = wse::allgather_requirements(4, static_cast<uint32_t>(r), L::ReticleBytes);
        ag_bufs[r] = {
            ws_offs[s] + L::RetBufOff,
            L::ReticleBytes,
            ws_offs[s] + L::AgDstOff,
            L::FullBytes,
            0u,
            0u,
            req.counter_count ? ws_offs[s] + L::AgNotifyOff : 0u,
            req.counter_count
        };
        if (!wse::detail::valid_buffers(ag_bufs[r], rt_wse_local_sram(cores[s]).bytes, false))
            throw std::invalid_argument("invalid Window Cache allgather buffer");
    }
    for (size_t r = 0; r < 4; ++r)
        write_table(ws_ptrs[rep_slots[r]] + L::AgTblOff, ag_grp, static_cast<uint32_t>(r), ag_bufs);
}

inline void Exchange::plan_broadcasts(const std::array<unsigned, 4> &rep_slots) {
    for (unsigned ret = 0; ret < 4; ++ret) {
        std::array<unsigned, 20> b_order{};
        b_order[0] = rep_slots[ret];
        size_t next = 1;
        for (unsigned local_s = 0; local_s < LogicalCoresPerRegion; ++local_s) {
            const unsigned s = ret * LogicalCoresPerRegion + local_s;
            if (!receiver(local_s) || s == rep_slots[ret]) continue;
            b_order[next++] = s;
        }
        if (next != 20) throw std::invalid_argument("unexpected Window Cache broadcast size");
        wse::CollectiveGroup<20> b_grp{};
        std::array<wse::CollectiveBuffer, 20> b_bufs{};
        for (size_t i = 0; i < 20; ++i) {
            const unsigned s = b_order[i];
            b_grp.members[i] = {cores[s]};
            const auto req = wse::broadcast_requirements(20, static_cast<uint32_t>(i), L::FullBytes);
            b_bufs[i] = {
                i ? 0u : ws_offs[s] + L::BcastSrcOff,
                i ? 0u : L::FullBytes,
                ws_offs[s] + L::BcastDstOff,
                L::FullBytes,
                0u,
                0u,
                req.counter_count ? ws_offs[s] + L::BcastNotifyOff : 0u,
                req.counter_count
            };
            if (!wse::detail::valid_buffers(b_bufs[i], rt_wse_local_sram(cores[s]).bytes, false))
                throw std::invalid_argument("invalid Window Cache broadcast buffer");
        }
        for (size_t i = 0; i < 20; ++i)
            write_table(ws_ptrs[b_order[i]] + L::BcastTblOff, b_grp, static_cast<uint32_t>(i), b_bufs);
    }
}

inline void Exchange::publish_headers(const Fields &args, const std::array<Span, 120> &spans) {
    for (unsigned slot = 0; slot < 120; ++slot) {
        const unsigned local = slot % LogicalCoresPerRegion;
        headers[slot].is_recv = receiver(local) ? 1u : 0u;
        if (!receiver(local)) {
            const auto &mask = args.mask[slot / 3];
            if (headers[slot].is_rep || spans[slot].end > L::ReceiveFlag ||
                mask.dtype != (args.byte_slots ? DataType::UINT8 : DataType::UINT32) || mask.ndims != 1 ||
                !mask.is_contiguous || mask.nbytes() != 4)
                throw std::invalid_argument("invalid non-receiver fields");
            auto addr = mask.buffer.addr + get_element_size(mask.dtype) * mask.start_offset;
            const auto win = rt_wse_local_sram(cores[slot]);
            auto off = frame_offset(win.base, win.bytes, addr, 4, 4, 4);
            if (wse::detail::overlaps(off, 4, ws_offs[slot], L::WorkspaceBytes))
                throw std::invalid_argument("overlapping gather mask");
            std::memcpy(reinterpret_cast<void *>(addr), &headers[slot].gather_mask, 4);
            std::memcpy(ws_ptrs[slot] + L::ReceiveFlag, &headers[slot].is_recv, 4);
            headers[slot].gather_mask = 0;
        }
        std::memcpy(ws_ptrs[slot] + L::HeaderOff, &headers[slot], sizeof(L::Header));
    }
}
}  // namespace detail
}  // namespace dsv41::window_cache
