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
#include "orchestration_api.h"
#include <functional>
#include <tuple>
#include <wse/collective_group.h>
#include <array>
#include "../../../wo_projection/kernels/orchestration/orchestration.h"
#include <cstring>
#include <stdexcept>
#include <vector>
#include <wse/collective_requirements.h>

// ── Business Types ────────────────────

namespace dsv41::hc_ffn {
using Groups = std::function<void(uint32_t, const std::vector<wse::GroupEndpoint> &, bool)>;

#include "layout.h"
namespace stage {
inline constexpr unsigned Owners = 80;

using Shards = std::array<Tensor, Owners>;
struct Results {
    Shards post_z, xffn, ffn_coeff;
};
struct Inputs {
    Shards weights, workspace;
    std::array<std::array<Tensor, 3>, Owners> activations;
    std::array<uint64_t, Owners> placement;
    unsigned group;
    Results results;
};

inline void submit_hc(const Groups &graph, const Inputs &in);
}  // namespace stage

struct WoHcInputs {
    std::array<Tensor, 144> models, workspace;
    std::array<unsigned, 64> pack_cores;
    std::array<Tensor, 64> pack, local, rotation;
    std::array<Tensor, 16> reduce, fa;
    stage::Shards attention, post_z, xffn, ffn_coeff, residual, coeff;
    unsigned pack_group = 0, projection_group = 6, hc_group = 5;
    bool compensated_wo = false;
    Tensor extra_workspace;
    bool local_packets = true;
    bool rotated_wo = false, remapped_swa = false, remapped_c1 = false;
    unsigned rotation_offset = 0;
    std::array<unsigned, 120> placement = [] {
        std::array<unsigned, 120> result{};
        for (unsigned i = 0; i < result.size(); ++i)
            result[i] = 36 * (i / 30) + i % 30;
        return result;
    }();

    std::array<unsigned, 120> projection_sites = placement, hc_sites = placement;
    unsigned core(unsigned o) const {
        if (o < 120) return placement[o];
        return 36 * ((o - 120) / 6) + 30 + (o - 120) % 6;
    }
    unsigned column(unsigned c) const {
        if (c >= 144) throw std::invalid_argument("invalid WO physical core");
        auto it = std::find(placement.begin(), placement.end(), c);
        if (it != placement.end()) return it - placement.begin();
        if (c % 36 < 30) throw std::invalid_argument("missing WO physical core");
        return 120 + 6 * (c / 36) + c % 36 - 30;
    }
    unsigned reduction_owner(unsigned rank) const {
        const unsigned local = rank / 4;
        const unsigned col = !rotated_wo ? local : (local < 10 ? 20 + local : 10 + (local + rotation_offset) % 10);
        return column(projection_sites[30 * (rank % 4) + col]);
    }
    unsigned hc_owner(unsigned r) const { return column(hc_sites[30 * (r % 4) + r / 4]); }
    bool has_hc(unsigned o) const {
        for (unsigned r = 0; r < 80; ++r)
            if (hc_sites[30 * (r % 4) + r / 4] == core(o)) return true;
        return false;
    }
    std::array<int, 80> assignment() const {
        std::array<int, 80> assigned;
        assigned.fill(-1);
        std::array<bool, 64> taken{};
        std::vector<unsigned> vacant;
        for (unsigned region = 0; region < 4; ++region) {
            unsigned n = 0;
            for (unsigned r = region; r < 80; r += 4) {
                const unsigned c = core(reduction_owner(r));
                auto it = std::find(pack_cores.begin(), pack_cores.end(), c);
                if (it == pack_cores.end()) continue;
                const unsigned i = it - pack_cores.begin();
                assigned[r] = i;
                taken[i] = true;
                if (++n == 16) break;
            }
            for (unsigned r = region; n < 16 && r < 80; r += 4)
                if (assigned[r] < 0) {
                    vacant.push_back(r);
                    ++n;
                }
        }
        unsigned next = 0;
        for (unsigned rank = 0; rank < 64; ++rank) {
            const unsigned i = 16 * ((rank / 8) % 4) + 8 * (rank / 32) + rank % 8;
            if (!taken[i]) assigned[vacant.at(next++)] = i;
        }
        return assigned;
    }
};

struct WoHcStages {
    wo_input::stage::Inputs pack{};
    wo_projection::stage::Inputs projection{};
    stage::Inputs hc{};
};
inline void bind_stages(WoHcStages &stages, const WoHcInputs &f);

// ── Business Orchestration ────────────

inline void orchestrate_wo_hc(const Groups &graph, const WoHcStages &stages) {
    wo_input::stage::PackTask{stages.pack}.submit(graph);
    wo_projection::stage::ProjectionTask{stages.projection}.submit(graph);
    stage::submit_hc(graph, stages.hc);
}

inline void orchestrate_wo_hc(const Groups &graph, const WoHcInputs &f) {
    WoHcStages stages;
    bind_stages(stages, f);
    orchestrate_wo_hc(graph, stages);
}

// ── Field Decoding ────────────────────

// The caller selects the first of 464 output-chain roots. The graph pool is separate.
inline void decode_fields(WoHcInputs &f, const ChipTaskArgs &root, unsigned first) {
    if (unsigned(root.tensor_count()) < first + 464) throw std::invalid_argument("incomplete WO/HC fields");
    auto read = [&](auto &fields) {
        for (auto &t : fields)
            t = root.tensor(first++).ref();
    };
    read(f.pack);
    read(f.local);
    read(f.reduce);
    read(f.attention);
    read(f.post_z);
    read(f.xffn);
    read(f.ffn_coeff);
}

inline bool projects(const WoHcInputs &f, unsigned owner) {
    if (f.remapped_c1 || f.remapped_swa) {
        const auto assigned = f.assignment();
        for (unsigned r = 0; r < 80; ++r)
            if (f.reduction_owner(r) == owner) return assigned[r] >= 0;
        return false;
    }
    return std::find(f.pack_cores.begin(), f.pack_cores.end(), f.core(owner)) != f.pack_cores.end();
}

inline unsigned weight_bytes(const WoHcInputs &f, unsigned owner) {
    return (f.has_hc(owner) ? layout::Z : 0) + (projects(f, owner) ? wo_projection::layout::WEIGHT_BYTES : 0);
}

inline unsigned workspace_bytes(const WoHcInputs &f, unsigned owner) {
    return 65536 * ((f.has_hc(owner)) +
                    unsigned(std::find(f.pack_cores.begin(), f.pack_cores.end(), f.core(owner)) != f.pack_cores.end()));
}

template <class Row>
inline void bind_private_wo(WoHcInputs &f, const Row &row) {
    constexpr unsigned projection = wo_projection::layout::PartialBytes;
    constexpr unsigned scratch = wo_projection::layout::Workspace;
    constexpr unsigned attention_bytes = 8 * 64 * sizeof(uint16_t);
    const auto assigned = f.assignment();
    std::array<int, 144> ranks;
    ranks.fill(-1);
    for (unsigned r = 0; r < assigned.size(); ++r) {
        const auto core = f.core(f.reduction_owner(r));
        if (ranks.at(core) >= 0) throw std::invalid_argument("duplicate WO reduction Core");
        ranks[core] = r;
    }
    unsigned packed = 0, local = 0, reduce = 0;
    for (unsigned core = 0; core < ranks.size(); ++core) {
        const bool packs = std::find(f.pack_cores.begin(), f.pack_cores.end(), core) != f.pack_cores.end();
        if (!packs && ranks[core] < 0) continue;
        const auto owner = f.column(core);
        const auto ws = row.workspace("wo", core);
        auto offset = workspace_bytes(f, owner);
        auto take = [&](unsigned bytes) {
            if (offset + bytes > ws.nbytes()) throw std::invalid_argument("short WO/HC workspace");
            const unsigned start = offset;
            offset += bytes;
            return ws.slice(0, start, offset);
        };
        if (packs) f.pack.at(packed++) = take(wo_input::layout::IO_BYTES);
        if (ranks[core] < 0) continue;
        const unsigned r = ranks[core];
        if (assigned[r] >= 0) {
            const auto staging = f.pack_cores.at(assigned[r]) == core ? 0u : wo_projection::layout::ACTIVATION;
            f.local.at(local++) = take(projection + scratch + staging);
        } else {
            f.reduce.at(reduce++) = take(scratch);
        }
        f.attention[r] = take(attention_bytes);
    }
    if (packed != f.pack.size() || local != f.local.size() || reduce != f.reduce.size())
        throw std::invalid_argument("invalid WO partition");
}

template <class Row>
inline void bind_graph(WoHcInputs &f, const Row &row) {
    f.pack_cores = row.pack;
    f.rotated_wo = row.rotated_wo;
    f.rotation_offset = row.rotation_offset();
    f.compensated_wo = row.variant.compensated_wo;
    if constexpr (!Row::rotated_wo) {
        f.remapped_c1 = row.remapped;
        f.projection_sites = row.wo_projection;
        f.hc_sites = row.hc_ffn;
    }
    for (unsigned o = 0; o < 144; ++o) {
        const unsigned c = f.core(o);
        if (weight_bytes(f, o)) f.models[o] = row.model("wo", c);
        if (workspace_bytes(f, o)) f.workspace[o] = row.workspace("wo", c);
    }

    bind_private_wo(f, row);
    for (unsigned r = 0; r < 80; ++r) {
        const unsigned c = f.core(f.hc_owner(r));
        f.post_z[r] = row("HCFFN.post_z", c);
        f.xffn[r] = row("HCFFN.xffn", c);
        f.ffn_coeff[r] = row("HCFFN.ffn_coeff", c);
    }
}

inline void bind_stages(WoHcStages &stages, const WoHcInputs &f) {
    auto &[pack, projection, hc] = stages;
    static_assert(wo_input::layout::REQUIRED <= 65536 && layout::REQUIRED <= 65536);

    pack.cores = f.pack_cores;
    pack.fa.assign(f.fa.begin(), f.fa.end());
    pack.rotation = f.rotation;
    pack.group = f.pack_group;
    projection.compensated_wo = f.compensated_wo;
    pack.local_packets = true;
    projection.group = f.projection_group;
    projection.attention = f.attention;
    hc.group = f.hc_group;
    hc.results = {f.post_z, f.xffn, f.ffn_coeff};
    std::array<int, 144> block;
    block.fill(-1);
    for (unsigned i = 0; i < 64; ++i) {
        unsigned core = f.pack_cores[i];
        if (core >= 144 || block[core] >= 0) throw std::invalid_argument("invalid K26 owner");
        block[core] = i;
    }
    auto assigned = f.assignment();
    std::array<unsigned, 144> column{};
    unsigned local = 0, reduce = 0, packed = 0;
    for (unsigned core = 0; core < 144; ++core) {
        if (block[core] >= 0) {
            const unsigned i = block[core];
            pack.io[i] = f.pack.at(packed++);
            const auto &scratch = f.remapped_swa && core == 143 ? f.extra_workspace : f.workspace[f.column(core)];
            pack.workspace[i] = scratch.slice(0, 0, 65536);
        }
        for (unsigned r = 0; r < 80; ++r)
            if (f.core(f.reduction_owner(r)) == core) column[core] = assigned[r] >= 0 ? local++ : reduce++;
    }
    if (local != 64 || reduce != 16 || packed != 64) throw std::invalid_argument("invalid WO owner sets");
    auto resident = [](const Tensor &t, unsigned core) {
        const auto win = rt_wse_local_sram(core);
        const auto address = t.buffer.addr + t.start_offset * get_element_size(t.dtype);
        return address >= win.base && address - win.base < win.bytes;
    };
    for (unsigned i = 0; i < 64; ++i) {
        if (!resident(f.rotation[i], f.pack_cores[i])) pack.remote_mask |= uint64_t{1} << i;
    }
    pack.local_packets =
        f.local_packets && !pack.remote_mask && std::all_of(f.fa.begin(), f.fa.end(), [&](const Tensor &t) {
            return std::any_of(f.pack_cores.begin(), f.pack_cores.end(), [&](unsigned core) {
                return resident(t, core);
            });
        });
    unsigned selected = 0;
    for (unsigned r = 0; r < 80; ++r) {
        const unsigned o = f.reduction_owner(r), core = f.core(o), index = column[core];
        projection.cores[r] = core;
        projection.projection[r] = 64;
        if (assigned[r] >= 0) {
            unsigned i = assigned[r];
            projection.exchange |= unsigned(core != f.pack_cores[i]);
            projection.arenas[r] = f.local[index];
            projection.projection[r] = 32 * ((i % 16) / 8) + 8 * (i / 16) + i % 8;
            auto &fields = projection.fields[selected++];
            wo_projection::stage::bind_pack(fields, pack.io[i]);
            wo_projection::stage::bind_weights(fields, f.models[o].slice(0, 0, wo_projection::layout::WEIGHT_BYTES));
        } else projection.arenas[r] = f.reduce[index];
    }
    for (unsigned r = 0; r < 80; ++r) {
        const unsigned o = f.hc_owner(r), core = f.core(o);
        const unsigned w = weight_bytes(f, o) - layout::Z, ws = workspace_bytes(f, o) - 65536;
        hc.weights[r] = f.models[o].slice(0, w, w + layout::Z);
        hc.workspace[r] = f.workspace[o].slice(0, ws, ws + 65536);
        hc.activations[r] = {f.residual[r], f.attention[r], f.coeff[r]};
        const auto win = rt_wse_local_sram(core);
        const auto offset =
            dsv41::wo_input::workspace_offset(win, hc.weights[r], hc.workspace[r], layout::Z, layout::REQUIRED, 64);
        unsigned mask = 0;
        for (unsigned field = 0; field < 3; ++field) {
            const auto &t = hc.activations[r][field];
            const auto addr = t.buffer.addr + t.start_offset * get_element_size(t.dtype);
            if (addr < win.base || addr - win.base >= win.bytes) mask |= 1u << field;
        }
        hc.placement[r] = core | (mask << 8) | (uint64_t(offset) << 32);
    }
}

// ── Leaf Tasks ────────────────────────

namespace stage {

struct HcTask {
    HcTask(const Inputs &inputs, unsigned chip, unsigned group) :
        in(inputs),
        device(chip),
        id(group),
        blocks(144),
        views(Owners),
        ext_views(144) {}

    const Inputs &in;
    const unsigned device, id;
    struct ScalarSend {
        uint32_t src_off, dst_off, notify_off, dst_core, bytes;
    };
    static constexpr unsigned MaxSends = 3;

    std::vector<wse::GroupEndpoint> members;
    std::vector<CoreTaskArgs> blocks;
    unsigned next_block = Owners;
    std::vector<std::array<Tensor, 8>> views;
    std::vector<std::array<Tensor, 8>> ext_views;
    std::array<std::vector<Tensor>, 144> sender_sources;
    std::array<bool, 144> owner_seen{};
    std::array<int, 144> core_to_block;

    std::array<dsv41::wo_input::Placement, layout::RANKS> placement{};
    std::array<uint8_t *, layout::RANKS> frames{};
    std::array<std::vector<ScalarSend>, 144> outgoing;
    std::array<std::array<uint32_t, 3>, Owners> src_cores{};
    std::array<unsigned, Owners> masks{};
    WseLaunchSpec launch;

    bool any_remote = false;

    void bind_owners();
    void bind_blocks();
    void bind_senders();

private:
    static unsigned source_core(const Tensor &source);
    void pack_sends(CoreTaskArgs &block, unsigned core);
};

inline void submit_hc(const Groups &graph, const Inputs &in) {
    const auto device = rt_wse_device_id(), id = in.group;
    if (id >= WSE_GROUP_COUNT) throw std::invalid_argument("invalid HC FFN Group");
    HcTask task{in, device, id};
    task.core_to_block.fill(-1);
    auto &launch = task.launch;
    launch.thread_num = 4;
    launch.group_ids = {id};
    // Each owner reserves three independent byte counters for residual, attention and coefficients.
    task.bind_owners();
    dsv41::wo_input::prepare_tables<layout::RANKS>(
        task.placement, task.frames, layout::TABLE, layout::READY, layout::REQUIRED, layout::buffer
    );

    // Owners and external senders use eight tensors and nine scalars. Only owners join the group.
    task.bind_blocks();
    task.bind_senders();
    graph(id, task.members, true);
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(launch.placement.size());
    invocation.launch_spec.set_require_sync_start(true);
    rt_submit_wse_task(234, invocation, launch);
    if (rt_is_fatal()) throw std::runtime_error("tail submission failed");
}

inline void HcTask::bind_owners() {
    for (unsigned rank = 0; rank < Owners; ++rank) {
        const auto word = in.placement[rank];
        const unsigned core = static_cast<unsigned>(word & 255u);
        const unsigned mask = static_cast<unsigned>((word >> 8) & 0xFFFFFFu);
        const auto offset = static_cast<uint32_t>(word >> 32);
        if (core >= owner_seen.size() || owner_seen[core] || mask >= 8)
            throw std::invalid_argument("invalid HC FFN owner");
        if (offset % layout::ALIGNMENT || offset > UINT32_MAX - layout::REQUIRED)
            throw std::invalid_argument("invalid HC FFN workspace offset");
        owner_seen[core] = true;
        core_to_block[core] = static_cast<int>(rank);
        masks[rank] = mask;
        if (mask) any_remote = true;
        for (unsigned pe = 0; pe < 4; ++pe)
            members.push_back({device, core, pe});
        auto &v = views[rank];
        v[0] = in.weights[rank];
        v[1] = in.workspace[rank];
        for (unsigned field = 0; field < 3; ++field) {
            v[2 + field] = in.activations[rank][field];
            if (!v[2 + field].is_contiguous || v[2 + field].nbytes() != layout::ACTIVATION_BYTES[field] ||
                (v[2 + field].dtype != DataType::UINT8 &&
                 v[2 + field].dtype != (field == 2 ? DataType::FLOAT32 : DataType::BFLOAT16)))
                throw std::invalid_argument("HC activation");
        }
        const auto window = rt_wse_local_sram(core);
        if (dsv41::wo_input::workspace_offset(window, v[0], v[1], layout::Z, layout::REQUIRED, layout::ALIGNMENT) !=
            offset)
            throw std::invalid_argument("HC workspace placement");
        placement[rank] = {device, core, offset};
        frames[rank] = reinterpret_cast<uint8_t *>(window.base + offset);
        std::memset(frames[rank] + layout::EXCHANGE, 0, layout::EXCHANGE_BYTES);
        for (unsigned field = 0; field < 3; ++field) {
            if (!(mask & (1u << field))) continue;
            const auto &source = v[2 + field];
            const auto address = source.buffer.addr + source.start_offset * get_element_size(source.dtype);
            const unsigned sc = source_core(source);
            if (sc == core) throw std::invalid_argument("HC FFN remote activation unexpectedly local");
            const auto src_win = rt_wse_local_sram(sc);
            const uint32_t bytes = layout::ACTIVATION_BYTES[field];
            const uint32_t src_off =
                dsv41::wo_input::frame_offset(src_win.base, src_win.bytes, address, bytes, bytes, 1);
            const uint32_t dst_off = offset + layout::ACTIVATION_OFFSETS[field];
            const uint32_t notify_off = offset + layout::EXCHANGE + 8u * field;
            if (outgoing[sc].size() >= MaxSends)
                throw std::invalid_argument("HC FFN sender exceeds scalar send capacity");
            sender_sources[sc].push_back(source);
            outgoing[sc].push_back({src_off, dst_off, notify_off, core, bytes});
            src_cores[rank][field] = sc;
        }
    }
}

inline void HcTask::bind_blocks() {
    const auto &[post_z, xffn, ffn_coeff] = in.results;
    for (unsigned rank = 0; rank < Owners; ++rank) {
        const unsigned core = placement[rank].core;
        std::memcpy(frames[rank] + layout::EXCHANGE + 32, src_cores[rank].data(), sizeof(src_cores[rank]));
        const uint32_t notify_offs[3] = {
            placement[rank].offset + layout::EXCHANGE,
            placement[rank].offset + layout::EXCHANGE + 8u,
            placement[rank].offset + layout::EXCHANGE + 16u,
        };
        std::memcpy(frames[rank] + layout::EXCHANGE + 44, &core, sizeof(core));
        std::memcpy(frames[rank] + layout::EXCHANGE + 48, notify_offs, sizeof(notify_offs));
        auto &v = views[rank];
        auto &block = blocks[rank];
        v[5] = post_z[rank];
        v[6] = xffn[rank];
        v[7] = ffn_coeff[rank];
        const auto win = rt_wse_local_sram(core);
        for (unsigned field = 0; field < 3; ++field) {
            auto &output = v[5 + field];
            if (!output.is_contiguous || output.nbytes() != layout::ACTIVATION_BYTES[field] ||
                (output.dtype != DataType::UINT8 &&
                 output.dtype != (field == 2 ? DataType::FLOAT32 : DataType::BFLOAT16)))
                throw std::invalid_argument("invalid HC result");
            auto base = output.buffer.addr + output.start_offset * get_element_size(output.dtype);
            dsv41::wo_input::frame_offset(win.base, win.bytes, base, output.nbytes(), output.nbytes(), 64);
            for (unsigned j = 0; j < 5 + field; ++j) {
                auto other = v[j].buffer.addr + v[j].start_offset * get_element_size(v[j].dtype);
                if (base < other + v[j].nbytes() && other < base + output.nbytes())
                    throw std::invalid_argument("HC result overlaps live field");
            }
        }
        block.add_input(v[0]);
        block.add_inout(v[1]);
        block.add_input(v[2], v[3], v[4]);
        for (unsigned i = 5; i < 8; ++i)
            block.add_output(v[i]);
        const unsigned send_count = static_cast<unsigned>(outgoing[core].size());
        block.add_scalar(
            rank, id,
            uint64_t(masks[rank] | (any_remote ? 8u : 0u) | (send_count << 8)) | (uint64_t(core & 0xffu) << 16) |
                (uint64_t(device) << 32)
        );
        pack_sends(block, core);
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&block);
    }
}

inline void HcTask::bind_senders() {
    for (unsigned core = 0; core < 144; ++core) {
        if (owner_seen[core] || outgoing[core].empty()) continue;
        if (next_block >= blocks.size()) throw std::invalid_argument("too many HC FFN blocks");
        auto &sender = blocks[next_block++];
        for (const auto &view : views[0])
            if (view.dtype != DataType::UINT8) throw std::invalid_argument("HC sender requires byte records");
        wo_input::stage::split_sources(sender, ext_views[core], sender_sources[core]);
        const unsigned send_count = static_cast<unsigned>(outgoing[core].size());
        sender.add_scalar(
            Owners, id,
            uint64_t((any_remote ? 8u : 0u) | (send_count << 8)) | (uint64_t(core & 0xffu) << 16) |
                (uint64_t(device) << 32)
        );
        pack_sends(sender, core);
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&sender);
    }
}

inline unsigned HcTask::source_core(const Tensor &source) {
    const auto address = source.buffer.addr + source.start_offset * get_element_size(source.dtype);
    for (unsigned candidate = 0; candidate < 144; ++candidate) {
        const auto source_window = rt_wse_local_sram(candidate);
        if (address >= source_window.base && address - source_window.base < source_window.bytes) return candidate;
    }
    throw std::invalid_argument("HC FFN source is outside local SRAM");
}

inline void HcTask::pack_sends(CoreTaskArgs &block, unsigned core) {
    const auto &sends = outgoing[core];
    for (unsigned i = 0; i < MaxSends; ++i) {
        if (i < sends.size()) {
            const auto &s = sends[i];
            block.add_scalar(
                uint64_t(s.src_off) | (uint64_t(s.dst_off) << 32),
                uint64_t(s.notify_off) | (uint64_t(s.dst_core) << 32) | (uint64_t(s.bytes) << 40)
            );
        } else {
            block.add_scalar(0ull, 0ull);
        }
    }
}

}  // namespace stage
}  // namespace dsv41::hc_ffn
