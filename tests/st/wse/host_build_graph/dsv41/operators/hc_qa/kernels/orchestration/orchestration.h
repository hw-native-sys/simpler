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
#include <array>
#include <cstring>
#include <stdexcept>
#include <vector>
#include <functional>
#include <algorithm>
#include "orchestration_api.h"

namespace dsv41::hc_qa {

// ── Business Types ────────────────────

inline constexpr unsigned ReticleCount = 4;
inline constexpr unsigned LogicalCoresPerRegion = 30;
inline constexpr unsigned PhysicalCoresPerRegion = 36;

constexpr unsigned region_owner(unsigned region, unsigned local) { return region * LogicalCoresPerRegion + local; }

constexpr unsigned interleaved_owner(unsigned rank) { return region_owner(rank % ReticleCount, rank / ReticleCount); }

constexpr unsigned physical_core_id(unsigned owner) {
    if (owner >= 120) throw std::invalid_argument("logical owner outside DSv4.1 range");
    return owner / LogicalCoresPerRegion * PhysicalCoresPerRegion + owner % LogicalCoresPerRegion;
}

inline constexpr unsigned PhysicalCoreBits = 8;
inline constexpr unsigned PhysicalCoreCount = 144;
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

template <class Window, class Tensor>
inline uint32_t workspace_offset(
    const Window &window, const Tensor &io, const Tensor &workspace, unsigned io_bytes, unsigned required,
    unsigned alignment
) {
    auto offset = [&](const Tensor &t, unsigned bytes) {
        const auto address = t.buffer.addr + t.start_offset;
        if (address < t.buffer.addr || !t.is_contiguous || t.dtype != decltype(t.dtype)::UINT8 ||
            t.address_space != decltype(t.address_space)::DEVICE)
            throw std::invalid_argument("Invalid operator SRAM tensor");
        return frame_offset(window.base, window.bytes, address, t.nbytes(), bytes, alignment);
    };
    if (io.nbytes() != io_bytes) throw std::invalid_argument("Invalid operator I/O size");
    const auto input = offset(io, io_bytes);
    const auto start = offset(workspace, required);
    if (start < uint64_t(input) + io_bytes && input < uint64_t(start) + workspace.nbytes())
        throw std::invalid_argument("Operator workspace overlaps I/O");
    return start;
}

struct Placement {
    uint32_t device, core, offset;
    auto key() const { return std::tie(device, core); }
};

using Groups = std::function<void(uint32_t, const std::vector<wse::GroupEndpoint> &, bool)>;

struct Fields {
    std::array<Tensor, 80> frame, weights, x, pre_mix;
    std::array<unsigned, 80> cores;
    unsigned group, epsilon, mask;
};

using Shards = std::array<Tensor, compact::RANKS>;

inline void bind_outputs(const Fields &f, Shards &norm, Shards &qa, Shards &coefficients) {
    for (unsigned r = 0; r < compact::RANKS; ++r) {
        const auto &frame = f.frame[r];
        norm[r] = frame.slice(0, compact::NORM, compact::NORM + 1024);
        qa[r] = frame.slice(0, compact::QA, compact::QA + 20480);
        coefficients[r] = frame.slice(0, compact::COEFFICIENTS, compact::COEFFICIENTS + 768);
    }
}

template <class Row, class Residual>
inline void bind_activation(Fields &f, const Row &row, const Residual *previous, Shards &residual) {
    // K201 imports x and pre_mix into the frame when the source is a resident Combine.
    f.mask = previous ? 3 : 0;
    for (unsigned r = 0; r < compact::RANKS; ++r) {
        f.x[r] = previous ? previous->x[r] : row("first.x", f.cores[r]);
        f.pre_mix[r] = previous ? previous->mix[r] : row("first.pre_mix", f.cores[r]);
        residual[r] = previous ? f.frame[r].slice(0, 0, 4096) : f.x[r];
    }
}

inline void bind_engram(Fields &f, Shards &residual, Shards &input, Shards &output) {
    // Engram writes x directly into the K201 frame. Only pre_mix may still need a transfer.
    input = f.x;
    f.mask &= ~1u;
    for (unsigned r = 0; r < compact::RANKS; ++r)
        output[r] = residual[r] = f.x[r] = f.frame[r].slice(0, 0, 4096);
}

namespace detail {
inline constexpr unsigned Owners = 80, Projection = 1, Norm = 201;
inline void submit_stage(const Groups &graph, const Fields &fields, bool normalizing);
}  // namespace detail

// ── Business Orchestration ────────────

// K229 consumes Norm while K1 reads the packed activations and statistics.
inline void orchestrate_norm(const Groups &graph, const Fields &fields) { detail::submit_stage(graph, fields, true); }

// K1 depends on K201. Keep the frame live for QA normalization and the layer's coefficient readers.
inline void orchestrate_projection(const Groups &graph, const Fields &fields) {
    detail::submit_stage(graph, fields, false);
}

// ── Leaf Tasks ────────────────────────

namespace detail {
using RankViews = std::vector<std::array<Tensor, 4>>;

struct Communication {
    std::array<Placement, compact::RANKS> places{};
    std::array<uint8_t *, compact::RANKS> frame_ptrs{};
    std::array<uint8_t *, compact::RANKS> stat_dests{};
    std::array<uint8_t *, compact::RANKS> stat_bcast_dests{};
    std::array<uint8_t *, compact::RANKS> packed_dests{};
    std::array<uint8_t *, compact::RANKS> input_dests{};
    std::array<uint32_t, compact::RANKS> input_notifies{};

    void bind(unsigned rank, uint32_t device, unsigned core, uint32_t frame_off, uint64_t base);
    void initialize_frames();
    void write_collectives();
    void write_inputs(unsigned mask, const RankViews &views);
};

inline void submit_stage(const Groups &graph, const Fields &fields, bool normalizing) {
    const auto device = rt_wse_device_id();
    const auto group = fields.group, mask = fields.mask;
    if (group >= WSE_GROUP_COUNT || mask & ~3u) throw std::invalid_argument("invalid HC QA Group or mask");
    std::array<bool, PhysicalCoreCount> seen{};
    std::vector<CoreTaskArgs> blocks(Owners);
    RankViews views(Owners);
    std::vector<wse::GroupEndpoint> members;
    Communication comm;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {group};

    // Validate each owner and bind its four PEs and argument views in the same pass.
    for (unsigned rank = 0; rank < Owners; ++rank) {
        const unsigned core = fields.cores[rank];
        if (core >= seen.size() || seen[core]) throw std::invalid_argument("invalid HC QA core");
        seen[core] = true;
        for (unsigned pe = 0; pe < 4; ++pe)
            members.push_back({device, core, pe});
        auto &v = views[rank];
        v[0] = fields.frame[rank];

        const auto win = rt_wse_local_sram(core);
        const auto &weight = fields.weights[rank];
        if (weight.nbytes() != compact::WEIGHT_BYTES || weight.ndims != 1 || v[0].ndims != 1)
            throw std::invalid_argument("invalid HC QA weight or frame shape");
        workspace_offset(win, v[0], weight, compact::FRAME_BYTES, compact::WEIGHT_BYTES, 64);
        const auto addr = v[0].buffer.addr + v[0].start_offset;
        const auto frame_off = frame_offset(win.base, win.bytes, addr, v[0].nbytes(), compact::FRAME_BYTES, 64);
        if (normalizing) comm.bind(rank, device, core, frame_off, win.base);

        // K201 reads Engram x separately. K1 starts after Norm, which has independent readers.
        auto &block = blocks[rank];
        const auto &x = fields.x[rank];
        const bool in_frame = normalizing && x.buffer.addr + x.start_offset * get_element_size(x.dtype) == addr;
        const uint32_t prefix = normalizing ? (in_frame ? 4096u : 0u) : compact::STATISTICS;
        if (prefix) {
            if (in_frame && (mask & 1u)) throw std::invalid_argument("resident transfer overlaps Engram output");
            v[0] = fields.frame[rank].slice(0, prefix, compact::FRAME_BYTES);
        }
        block.add_inout(v[0]);
        if (normalizing) {
            v[1] = fields.x[rank];
            v[2] = fields.pre_mix[rank];
            for (unsigned bit = 0; bit < 2; ++bit) {
                auto &t = v[1 + bit];
                const auto size = bit ? 128u : 4096u;
                if (t.nbytes() != size || !t.is_contiguous ||
                    t.dtype != (bit ? fields.pre_mix[0].dtype : fields.x[0].dtype) ||
                    t.address_space != decltype(t.address_space)::DEVICE ||
                    (t.dtype != DataType::UINT8 && t.dtype != (bit ? DataType::FLOAT32 : DataType::BFLOAT16)))
                    throw std::invalid_argument("invalid HC QA input");
                if (!(mask & (1u << bit))) {
                    const auto source = t.buffer.addr + t.start_offset * get_element_size(t.dtype);
                    frame_offset(win.base, win.bytes, source, size, size, bit ? 4 : 2);
                    const auto model = weight.buffer.addr + weight.start_offset;
                    if (source < model + compact::WEIGHT_BYTES && model < source + size)
                        throw std::invalid_argument("HC QA input aliases model");
                    if (source < addr + compact::FRAME_BYTES && addr < source + size && (bit || source != addr))
                        throw std::invalid_argument("invalid HC QA frame alias");
                }
            }
            v[3] = weight.slice(0, 0, compact::PROJECTION);
            block.add_input(v[1], v[2], v[3]);
            block.add_scalar(rank, device, group, fields.epsilon, mask);
        } else {
            // The K1 slice includes all four tenth panels and excludes the record padding.
            v[3] = weight.slice(0, compact::PROJECTION, compact::WEIGHT_END);
            block.add_input(v[3]);
            block.add_scalar(rank, device, group);
        }
        block.add_scalar(compact::PRIVATE_BYTES - prefix);
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&block);
    }
    // K1 reuses this Run's tables. Workspace contents from a previous Run have no meaning.
    if (normalizing) {
        comm.initialize_frames();
        comm.write_collectives();
        comm.write_inputs(mask, views);
    }

    // Both stages require all owners at start. Submission errors propagate to the enclosing composition.
    graph(group, members, true);
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(Owners);
    invocation.launch_spec.set_require_sync_start(true);
    rt_submit_wse_task(normalizing ? Norm : Projection, invocation, launch);
    if (rt_is_fatal()) throw std::runtime_error("failed to submit hc_qa task");
}

inline void Communication::bind(unsigned rank, uint32_t device, unsigned core, uint32_t frame_off, uint64_t base) {
    places[rank] = {device, core, frame_off};
    input_notifies[rank] = frame_off + compact::INPUT_NOTIFY_OFF;
    auto *frame = reinterpret_cast<uint8_t *>(base + frame_off);
    frame_ptrs[rank] = frame;
    stat_dests[rank] = frame + compact::STAT_TABLE_OFF;
    stat_bcast_dests[rank] = frame + compact::STAT_BCAST_TABLE_OFF;
    packed_dests[rank] = frame + compact::PACKED_TABLE_OFF;
    input_dests[rank] = frame + compact::INPUT_PLAN_OFF;
}

template <class BufferFn>
inline void write_hc_table(
    const std::array<Placement, compact::RANKS> &places, const std::array<uint8_t *, compact::RANKS> &dests,
    BufferFn buffer_at
) {
    wse::CollectiveGroup<compact::RANKS> group{};
    std::array<wse::CollectiveBuffer, compact::RANKS> bufs{};
    for (size_t r = 0; r < compact::RANKS; ++r) {
        group.members[r] = {places[r].device, places[r].core};
        bufs[r] = buffer_at(r, places[r]);
        if (!wse::detail::valid_buffers(bufs[r], uint64_t(places[r].offset) + compact::FRAME_BYTES, false))
            throw std::invalid_argument("invalid HC QA collective buffer");
    }
    constexpr size_t BufOff = (sizeof(wse::CollectiveGroup<compact::RANKS>) + 3u) & ~3u;
    for (size_t r = 0; r < compact::RANKS; ++r) {
        group.local_rank = static_cast<uint32_t>(r);
        std::memcpy(dests[r], &group, sizeof(group));
        std::memcpy(dests[r] + BufOff, bufs.data(), sizeof(bufs));
    }
}

inline void Communication::initialize_frames() {
    // K201 writes 64 codes and two scales per token. K1 loads complete K128 panels.
    static_assert(compact::CUBE_A + 8 * 128 <= compact::CUBE_AS && compact::CUBE_AS + 8 * 4 <= compact::ARENA_BYTES);
    for (auto *frame : frame_ptrs) {
        for (unsigned token = 0; token < 8; ++token) {
            std::memset(frame + compact::CUBE_A + 128 * token + 64, 0, 64);
            std::memset(frame + compact::CUBE_AS + 4 * token + 2, 127, 2);
        }
        std::memset(frame + compact::COMM_NOTIFY, 0, compact::COMM_NOTIFY_BYTES);
    }
}

// Rank zero gathers statistics and broadcasts the reduction. The packed QA exchange uses separate counters.
inline void Communication::write_collectives() {
    write_hc_table(places, stat_dests, [&](size_t r, const Placement &m) {
        const auto req = wse::gather_requirements(compact::RANKS, static_cast<uint32_t>(r), compact::STAT_PAYLOAD);
        const uint32_t temp = m.offset + compact::PRIVATE_BYTES;
        return wse::CollectiveBuffer{
            m.offset + static_cast<uint32_t>(compact::STATISTICS),
            compact::STAT_PAYLOAD,
            r ? 0u : temp + compact::COMM_DST,
            r ? 0u : compact::STAT_PAYLOAD * compact::RANKS,
            req.scratch_bytes ? temp + compact::COMM_SRC : 0u,
            req.scratch_bytes,
            req.counter_count ? m.offset + compact::STAT_NOTIFY_OFF : 0u,
            req.counter_count
        };
    });
    write_hc_table(places, stat_bcast_dests, [&](size_t r, const Placement &m) {
        const auto req = wse::broadcast_requirements(compact::RANKS, static_cast<uint32_t>(r), compact::STAT_PAYLOAD);
        const uint32_t temp = m.offset + compact::PRIVATE_BYTES;
        return wse::CollectiveBuffer{
            r ? 0u : temp + compact::COMM_SRC,
            r ? 0u : compact::STAT_PAYLOAD,
            m.offset + static_cast<uint32_t>(compact::STATISTICS),
            compact::STAT_PAYLOAD,
            0u,
            0u,
            req.counter_count ? m.offset + compact::STAT_BCAST_NOTIFY_OFF : 0u,
            req.counter_count
        };
    });
    write_hc_table(places, packed_dests, [&](size_t, const Placement &m) {
        return wse::CollectiveBuffer{
            m.offset + static_cast<uint32_t>(compact::PACKED),
            compact::QA_PAYLOAD,
            (m.offset + compact::PRIVATE_BYTES) + compact::COMM_DST,
            compact::QA_PAYLOAD,
            (m.offset + compact::PRIVATE_BYTES) + compact::COMM_SCRATCH,
            compact::QA_REQ.scratch_bytes,
            m.offset + compact::PACKED_NOTIFY_OFF,
            compact::QA_REQ.counter_count
        };
    });
}

inline void write_hc_inputs(
    const std::array<Placement, compact::RANKS> &places, const std::array<uint8_t *, compact::RANKS> &dests,
    const std::array<uint32_t, compact::RANKS> &notifies, const std::vector<std::array<uint32_t, 5>> &edges,
    uint32_t capacity
) {
    struct Span {
        uint32_t start, bytes;
    };
    auto overlaps = [](uint32_t a, uint32_t n, uint32_t b, uint32_t m) {
        return n && m && uint64_t(a) < uint64_t(b) + m && uint64_t(b) < uint64_t(a) + n;
    };
    std::array<std::vector<wse::AllToAllVSend>, compact::RANKS> sends{};
    std::array<uint32_t, compact::RANKS> incoming{};
    std::array<std::vector<Span>, compact::RANKS> dst_spans{};
    for (const auto &e : edges) {
        const auto [src_r, src_off, dst_r, dst_off, bytes] = e;
        if (!bytes) continue;
        for (const auto &prev : dst_spans[dst_r])
            if (overlaps(dst_off, bytes, prev.start, prev.bytes))
                throw std::invalid_argument("HC QA input destinations overlap");
        dst_spans[dst_r].push_back({dst_off, bytes});
        if (src_r != dst_r) incoming[dst_r] += bytes;
        sends[src_r].push_back({dst_r, src_off, dst_off, bytes, notifies[dst_r]});
    }
    wse::CollectiveGroup<compact::RANKS> group{};
    for (size_t r = 0; r < compact::RANKS; ++r)
        group.members[r] = {places[r].device, places[r].core};
    for (size_t r = 0; r < compact::RANKS; ++r) {
        const uint64_t needed =
            sizeof(wse::CollectiveGroup<compact::RANKS>) + 12 + sends[r].size() * sizeof(wse::AllToAllVSend);
        if (needed > capacity) throw std::invalid_argument("HC QA input plan exceeds capacity");
        group.local_rank = static_cast<uint32_t>(r);
        const uint32_t cnt = static_cast<uint32_t>(sends[r].size());
        const wse::AllToAllVReceive recv{notifies[r], incoming[r]};
        std::memcpy(dests[r], &group, sizeof(group));
        std::memcpy(dests[r] + sizeof(group), &cnt, 4);
        std::memcpy(dests[r] + sizeof(group) + 4, &recv, 8);
        if (cnt) std::memcpy(dests[r] + sizeof(group) + 12, sends[r].data(), cnt * sizeof(wse::AllToAllVSend));
    }
}

inline void Communication::write_inputs(unsigned mask, const RankViews &views) {
    // Only remote transfers contribute to arrival counts. Preserve destination order and x before pre_mix.
    std::vector<std::array<uint32_t, 5>> edges;
    std::array<uint32_t, compact::RANKS> remote_masks{};
    if (mask) {
        constexpr uint32_t field_offs[2] = {0u, 4096u};
        constexpr uint32_t field_sizes[2] = {4096u, 128u};
        for (unsigned dst = 0; dst < compact::RANKS; ++dst) {
            for (unsigned bit = 0; bit < 2; ++bit) {
                if (!(mask & (1u << bit))) continue;
                const auto &input = views[dst][1 + bit];
                const auto addr = input.buffer.addr + input.start_offset * get_element_size(input.dtype);
                unsigned src = 0;
                uint32_t src_off = 0;
                for (; src < Owners; ++src) {
                    const auto win = rt_wse_local_sram(places[src].core);
                    if (addr < win.base || addr - win.base >= win.bytes) continue;
                    src_off = frame_offset(win.base, win.bytes, addr, input.nbytes(), field_sizes[bit], 1);
                    break;
                }
                if (src >= compact::RANKS) throw std::invalid_argument("invalid HC resident source rank");
                if (src == dst) continue;
                edges.push_back({src, src_off, dst, places[dst].offset + field_offs[bit], field_sizes[bit]});
                remote_masks[dst] |= 1u << bit;
            }
        }
    }
    write_hc_inputs(places, input_dests, input_notifies, edges, compact::INPUT_PLAN_CAPACITY);
    for (unsigned rank = 0; rank < compact::RANKS; ++rank)
        std::memcpy(frame_ptrs[rank] + compact::INPUT_MASK_OFF, &remote_masks[rank], sizeof(uint32_t));
}

}  // namespace detail

}  // namespace dsv41::hc_qa

namespace dsv41::hc_head {
using HiddenShards = std::array<Tensor, HiddenRanks>;
using VocabShards = std::array<Tensor, VocabRanks>;

inline void deploy(
    const HiddenShards &x, const HiddenShards &pre, const HiddenShards &gamma, const HiddenShards &h,
    const HiddenShards &z, const VocabShards &replicas, const VocabShards &workspace,
    const std::array<unsigned, VocabRanks> &cores, unsigned valid_rows
) {
    Tables<HiddenRanks> square{};
    Tables<VocabRanks> replica{};
    HiddenShards stats{};
    VocabShards distribution{}, inputs{};
    std::vector<CoreTaskArgs> mix(HiddenRanks), distribute(VocabRanks);
    WseLaunchSpec hc, gather;
    hc.thread_num = gather.thread_num = 4;
    for (unsigned rank = 0; rank < VocabRanks; ++rank) {
        const auto core = cores[rank];
        const auto window = rt_wse_local_sram(core);
        const auto &frame = workspace[rank];
        const uint32_t start = frame.buffer.addr + frame.start_offset - window.base;
        const uint32_t scatter = start + sizeof(Statistics);
        const uint32_t source = rank < HiddenRanks ? z[rank].buffer.addr + z[rank].start_offset - window.base : 0;
        replica.group.members[rank] = {rt_wse_device_id(), core};
        replica.buffers[rank] = {
            source,
            Hidden[rank].bytes,
            static_cast<uint32_t>(scatter + offsetof(Distribution, packed)),
            sizeof(Distribution::packed),
            0,
            0,
            static_cast<uint32_t>(scatter + offsetof(Distribution, replica_counts)),
            Replica.counter_count
        };
        // All blocks have the same arity. Receive-only ranks have no Z shard,
        // so expose their read-only collective table separately from the scratch.
        constexpr unsigned table = sizeof(Statistics) + offsetof(Distribution, replica);
        constexpr unsigned end = table + sizeof(Distribution::replica);
        inputs[rank] = rank < HiddenRanks ? z[rank] : frame.slice(0, table, end);
        distribution[rank] = frame.slice(0, sizeof(Statistics), rank < HiddenRanks ? end : table);
        distribute[rank].add_input(inputs[rank]);
        distribute[rank].add_inout(distribution[rank]);
        distribute[rank].add_output(replicas[rank]);
        gather.placement.emplace_back(core);
        gather.block_args.push_back(&distribute[rank]);

        if (rank >= HiddenRanks) continue;
        square.group.members[rank] = replica.group.members[rank];
        square.buffers[rank] = {
            static_cast<uint32_t>(start + offsetof(Statistics, partial)),
            sizeof(Statistics::partial),
            static_cast<uint32_t>(start + offsetof(Statistics, contributions)),
            sizeof(Statistics::contributions),
            0,
            0,
            static_cast<uint32_t>(start + offsetof(Statistics, square_counts)),
            Stats.counter_count
        };
        stats[rank] = frame.slice(0, 0, sizeof(Statistics));
        mix[rank].add_input(x[rank], pre[rank], gamma[rank]);
        mix[rank].add_output(h[rank], z[rank]);
        mix[rank].add_inout(stats[rank]);
        mix[rank].add_scalar(valid_rows);
        hc.placement.emplace_back(core);
        hc.block_args.push_back(&mix[rank]);
    }
    for (unsigned rank = 0; rank < VocabRanks; ++rank) {
        const auto &frame = workspace[rank];
        const auto address = frame.buffer.addr + frame.start_offset;
        replica.group.local_rank = rank;
        reinterpret_cast<Distribution *>(address + sizeof(Statistics))->replica = replica;
        if (rank < HiddenRanks) {
            square.group.local_rank = rank;
            reinterpret_cast<Statistics *>(address)->square = square;
        }
    }
    CoreTaskArgs norm, publish;
    norm.launch_spec.set_block_num(HiddenRanks);
    rt_submit_wse_task(253, norm, hc);
    if (rt_is_fatal()) throw std::runtime_error("HC Head submission failed");
    publish.launch_spec.set_block_num(VocabRanks);
    rt_submit_wse_task(255, publish, gather);
    if (rt_is_fatal()) throw std::runtime_error("HC distribution submission failed");
}
}  // namespace dsv41::hc_head
