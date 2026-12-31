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
#include "../../../gate/kernels/orchestration/orchestration.h"
#include "../../../hc_ffn/kernels/orchestration/orchestration.h"

// ── Business Types ────────────────────

namespace dsv41 {
// Each Combine publishes both fields in the same rank order.
struct Residual {
    std::array<Tensor, 80> x, mix;
};
}  // namespace dsv41

namespace dsv41::ffn {
enum class Projection { Local, Plain, Compensated };
constexpr Projection graph_projection(bool compensated) {
    return compensated ? Projection::Compensated : Projection::Plain;
}
constexpr unsigned kernel_id(Projection mode) {
    return mode == Projection::Local ? 244 : mode == Projection::Compensated ? 245 : 248;
}

using Groups = std::function<void(uint32_t, const std::vector<wse::GroupEndpoint> &, bool)>;

struct ExpertInputs : gate::stage::Fields {
    std::array<Tensor, 4> output;
    std::array<Tensor, 120> local, packed, preset_counts;
    unsigned capacity = 16;
    Projection projection = Projection::Local;
    Tensor extra_model, extra_workspace;
    std::map<unsigned, Tensor> model_extra, scratch_extra;
    const Tensor &model_at(unsigned c) const {
        const unsigned i = column(c);
        return i < 120 ? models[i] : (model_extra.count(c) ? model_extra.at(c) : extra_model);
    }
    const Tensor &workspace_at(unsigned c) const {
        const unsigned i = column(c);
        return i < 120 ? workspace[i] : (scratch_extra.count(c) ? scratch_extra.at(c) : extra_workspace);
    }
    bool resident = false;
    std::array<unsigned, 120> expert_sites = [] {
        std::array<unsigned, 120> cores{};
        for (unsigned b = 0; b < 120; ++b)
            cores[b] = expert_core(b);
        return cores;
    }();
    unsigned gate_rank(unsigned c) const {
        for (unsigned r = 0; r < 120; ++r)
            if (core(r) == c) return r;
        return 120;
    }
    unsigned expert_rank(unsigned c) const {
        return std::find(expert_sites.begin(), expert_sites.end(), c) - expert_sites.begin();
    }
    unsigned column(unsigned c) const {
        for (unsigned b = 0; b < 120; ++b)
            if (expert_core(b) == c) return b;
        return 120;
    }
    unsigned source(unsigned r, unsigned slot) const {
        unsigned first = 120, member = 120;
        for (unsigned lane = 0; lane < (slot == 3 ? 36u : 24u); ++lane) {
            const unsigned b = lane < 30 ? 30 * slot + lane : 30 * ((lane - 30) / 2) + 24 + (lane % 2);
            if (first == 120) first = b;
            if (core(b) == expert_sites[r]) return b;
            if (member == 120 && expert_rank(core(b)) < 120) member = b;
        }
        return member == 120 ? first : member;
    }
    ExpertWork work_for(unsigned r) const {
        ExpertWork layout(r, keep, capacity, standalone);
        if (standalone) return layout;
        const auto slot = gate::up_slot(r);
        if (slot && core(source(r, slot - 1)) != expert_sites[r]) {
            layout.activation = layout.bytes;
            layout.bytes += align64(capacity * 5280 + 8 + unsigned(keep) * capacity * 8);
        }
        return layout;
    }
};

struct TailInputs {
    hc_ffn::WoHcInputs wo;
    ExpertInputs experts;
};

struct Activation : Residual {
    std::array<Tensor, 80> post, coeff, remote, landing, ws;
    unsigned group;
};

inline unsigned weight_bytes(const ExpertInputs &f, unsigned b) {
    const auto core = b < 120 ? expert_core(b) : 143;
    const auto g = f.gate_rank(core), e = f.expert_rank(core);
    return (g < 120 ? gate::model_size(f.score(g)) : 0) +
           (e < 120 ? up_bytes_for(gate::up_slot(e)) + (e < 80 ? 235008 : 304128) : 0);
}
inline unsigned workspace_bytes(const ExpertInputs &f, unsigned b) {
    const auto core = b < 120 ? expert_core(b) : 143;
    const auto g = f.gate_rank(core), e = f.expert_rank(core);
    return (g < 120 ? f.workspace_size(g) : 0) + (e < 120 ? f.work_for(e).bytes : 0);
}

inline void remap_gate(ExpertInputs &f) {
    f.remapped = true;
    for (unsigned b = 0; b < 120; ++b)
        f.placement[b] = b ? expert_core(b) : 143;
    std::array<unsigned, 80> hc{};
    for (unsigned r = 0; r < 80; ++r)
        hc[r] = 36 * (r % 4) + r / 4;
    f.place_scores(hc);
}

inline void remap_swa(TailInputs &tail) {
    auto &[wo, f] = tail;
    wo.remapped_swa = true;
    std::rotate(wo.projection_sites.begin(), wo.projection_sites.begin() + 1, wo.projection_sites.begin() + 4);
    std::rotate(wo.hc_sites.begin(), wo.hc_sites.begin() + 1, wo.hc_sites.begin() + 8);
    wo.pack_cores[0] = 143;
    f.remapped = true;
    for (unsigned b = 0; b < 120; ++b) {
        const auto c = expert_core(b);
        f.placement[b] = c < 2 ? (c + 1) % 2 : c;
        f.expert_sites[b] = c < 3 ? (c + 1) % 3 : c;
    }
    std::array<unsigned, 80> hc{};
    for (unsigned r = 0; r < 80; ++r)
        hc[r] = wo.core(wo.hc_owner(r));
    f.place_scores(hc);
}

namespace stage {
inline void submit_experts(const Groups &graph, const ExpertInputs &f);
inline void submit_combine(const Groups &graph, const ExpertInputs &f, const Activation &a);
}  // namespace stage

// ── Business Orchestration ────────────

inline void orchestrate_experts(const Groups &graph, const ExpertInputs &f) {
    gate::stage::Fields route = f;
    // Gate and expert owners can differ. The two stages occupy disjoint slices on each physical core.
    for (unsigned b = 0; b < 120; ++b) {
        const unsigned c = f.core(b);
        const unsigned size = gate::model_size(f.score(b));
        if (size) route.models[b] = f.model_at(c).slice(0, 0, size);
        route.workspace[b] = f.workspace_at(c).slice(0, 0, f.workspace_size(b));
    }

    gate::stage::orchestrate(graph, route);
    stage::submit_experts(graph, f);
}

inline void orchestrate_tail(
    const Groups &graph, TailInputs &tail, const std::array<Tensor, 64> &rotation,
    const hc_ffn::stage::Shards &residual, const hc_ffn::stage::Shards &coeff, const std::array<Tensor, 16> &attention
) {
    auto &[wo, experts] = tail;
    wo.rotation = rotation;
    wo.residual = residual;
    wo.coeff = coeff;
    wo.fa = attention;
    hc_ffn::orchestrate_wo_hc(graph, wo);
    experts.xffn = wo.xffn;
    orchestrate_experts(graph, experts);
}

// With keep enabled, K136 is the final reader of Gate selection and packed expert rows.
inline void orchestrate_combine(const Groups &graph, const ExpertInputs &f, const Activation &a) {
    stage::submit_combine(graph, f, a);
}

// ── Field Decoding ────────────────────

template <class Row>
inline void bind_hc_results(hc_ffn::WoHcInputs &wo, const Row &row) {
    hc_ffn::bind_resources(wo, row);
    for (unsigned r = 0; r < wo.xffn.size(); ++r) {
        const auto o = wo.hc_owner(r);
        auto &ws = wo.workspace.at(o);
        const auto &[post, hidden, coeff] = hc_ffn::layout::ACTIVATION_BYTES;
        const unsigned bytes = hidden + post + coeff;
        if (ws.nbytes() < bytes + hc_ffn::workspace_bytes(wo, o))
            throw std::invalid_argument("short HC FFN result workspace");
        wo.xffn[r] = ws.slice(0, 0, hidden);
        wo.post_z[r] = ws.slice(0, hidden, hidden + post);
        wo.ffn_coeff[r] = ws.slice(0, hidden + post, bytes);
        ws = ws.slice(0, bytes, ws.nbytes());
    }
    hc_ffn::bind_private_wo(wo);
}

template <class Row>
inline void bind_graph(TailInputs &tail, const Row &row, Activation &output) {
    bind_hc_results(tail.wo, row);
    auto &f = tail.experts;
    f.c2_gate = row.variant.c2_gate;
    f.projection = graph_projection(row.variant.compensated_ffn);
    f.keep = true;
    if constexpr (!Row::rotated_wo) {
        tail.wo.projection_group = row.projection_group;
        tail.wo.hc_group = row.hc_group;
        if (row.remapped) {
            f.remapped = true;
            for (unsigned b = 0; b < 120; ++b) {
                const auto c = expert_core(b);
                const auto o = 30 * (c / 36) + c % 36;
                f.placement[b] = row.gate[o];
                f.expert_sites[b] = row.ffn[o];
            }
            std::array<unsigned, 80> hc{};
            for (unsigned r = 0; r < 80; ++r)
                hc[r] = row.hc_ffn[30 * (r % 4) + r / 4];
            f.place_scores(hc);
        }
    }
    f.score_group = tail.wo.hc_group;
    f.dispatch_group = 4;
    output.group = 3;
    output.post = tail.wo.post_z;
    output.coeff = tail.wo.ffn_coeff;
    for (unsigned r = 0; r < output.x.size(); ++r) {
        const unsigned core = 36 * (r % 4) + r / 4;
        output.remote[r] = row("Combine.remote", core);
        output.x[r] = row("Combine.x", core);
        output.mix[r] = row("Combine.pre_mix", core);
        const auto ws = row.workspace("combine", core);
        if (ws.nbytes() < 32768 + 1024) throw std::invalid_argument("short Combine workspace");
        output.ws[r] = ws.slice(0, 0, 32768);
        output.landing[r] = ws.slice(0, 32768, 32768 + 1024);
    }
    for (unsigned c = 0; c < 144; ++c) {
        const unsigned b = f.column(c), g = f.gate_rank(c), e = f.expert_rank(c);
        if (g == 120 && e == 120) continue;
        if (e < 120 || gate::model_size(f.score(g)))
            (b < 120 ? f.models[b] : f.model_extra[c]) = row.model("experts", c);
        (b < 120 ? f.workspace[b] : f.scratch_extra[c]) = row.workspace("experts", c);
    }
    for (unsigned b = 0; b < 120; ++b) {
        const auto g = f.core(b), e = f.expert_sites[b];
        if constexpr (Row::managed) {
            auto &ws = f.workspace[b];
            unsigned cursor = 0;
            auto reserve = [&](unsigned bytes) {
                const auto start = cursor;
                cursor += (bytes + 127) & ~127u;
                if (cursor > ws.nbytes()) throw std::invalid_argument("short expert arena");
                return ws.slice(0, start, start + bytes);
            };
            f.local[b] = reserve(b < 80 ? 6144 : 4096);
            if (b % 30 == 0) {
                f.output[b / 30] = reserve(163840);
                if (b < 90) {
                    f.pair[b / 30] = reserve(128);
                    f.selected[b / 30] = reserve(384);
                }
            }
            if (gate::up_slot(b)) {
                auto &dispatch = f.dispatch[gate::dispatch_index(b)];
                dispatch = reserve(84616);
                if (gate::up_slot(b) == 4)
                    gate::stage::initialize_shared(dispatch, g, row("Gate.requests[3]", f.core(90)), f.core(90));
            }
            if (b < 80) f.packed[b] = reserve(3072);
            const auto scratch = workspace_bytes(f, b);
            if (scratch > ws.nbytes() - cursor) throw std::invalid_argument("short Gate/FFN workspace");
            ws = ws.slice(0, cursor, cursor + scratch);
        } else {
            if (gate::up_slot(b)) {
                const bool shared = gate::up_slot(b) == 4;
                f.dispatch[gate::dispatch_index(b)] = row(shared ? "Gate.dispatch.shared" : "Gate.dispatch.routed", g);
            }
            if (b % 30 == 0) {
                const auto slot = b / 30;
                f.output[slot] = row(slot == 3 ? "FFN.output.shared" : "FFN.output.routed", e);
                if (slot < 3) {
                    f.pair[slot] = row("Gate.pair", g);
                    f.selected[slot] = row("Gate.selected", g);
                }
            }
            f.local[b] = row(b < 80 ? "FFN.local.routed" : "FFN.local.shared", e);
            if (b < 80) {
                const uint32_t shape[] = {3072};
                f.packed[b] = row("FFN.packed.routed", e).reshape(shape, 1);
            }
        }
        if (b >= 80) f.packed[b] = row("FFN.packed.shared", e);
        if (f.score(b) < 8) f.selection[f.score(b)] = row("Gate.selection", g);
    }
    f.requests = {row("Gate.requests[0]", f.core(0)),    row("Gate.external_q[0]", f.core(0)),
                  row("Gate.external_s[0]", f.core(0)),  row("Gate.requests[1]", f.core(30)),
                  row("Gate.external_q[1]", f.core(30)), row("Gate.external_s[1]", f.core(30)),
                  row("Gate.requests[2]", f.core(60))};
}

// Entry decoding only. Slot indices stop here and never enter the task graph.
inline unsigned decode_fields(ExpertInputs &f, const ChipTaskArgs &root, unsigned first) {
    auto take = [&](Tensor &dst) {
        if (first >= unsigned(root.tensor_count()) || root.tag(first) != TensorArgType::INPUT)
            throw std::invalid_argument("expert field direction");
        dst = root.tensor(first++).ref();
    };
    for (auto &v : f.requests)
        take(v);
    for (auto &v : f.selection)
        take(v);
    for (auto &v : f.pair)
        take(v);
    if (f.keep)
        for (auto &v : f.selected)
            take(v);
    for (unsigned r = 0; r < 108; ++r)
        take(f.dispatch[r]);
    for (unsigned r = 0; r < 4; ++r)
        take(f.output[r]);
    if (f.keep) {
        for (auto &v : f.local)
            take(v);
        for (auto &v : f.packed)
            take(v);
    }
    return first;
}
inline void decode_tail(TailInputs &tail, const ChipTaskArgs &root, unsigned output_chain, unsigned experts) {
    hc_ffn::decode_fields(tail.wo, root, output_chain);
    tail.experts.score_group = tail.wo.hc_group;
    decode_fields(tail.experts, root, experts);
}

// ── Leaf Tasks ────────────────────────

namespace stage {

// Experts

struct TransferEdge {
    uint32_t src_rank, src_off, dst_rank, dst_off, bytes;
};

inline constexpr unsigned Owners = 120;

// Up membership follows dispatch order. Down shards span 80 routed or 40 shared owners.
struct ExpertSlot {
    const unsigned slot;
    const unsigned root = 30 * slot;
    const unsigned first = slot == 3 ? 80 : 0;
    const unsigned columns = slot == 3 ? 40 : 80;
    const unsigned up_count = slot == 3 ? 36 : 24;
    const uint32_t pack_stride = slot == 3 ? SharedPackStride : RoutedPackStride;
    std::vector<unsigned> up_order;
    std::vector<unsigned> inter;
    std::vector<unsigned> non_inter;

    explicit ExpertSlot(unsigned index);
};

struct ExpertTables {
    const ExpertInputs &f;
    struct External {
        uint32_t src_core, src_off, dst_rank, dst_off, bytes;
    };
    std::vector<External> external;
    std::map<unsigned, Tensor> sources;
    void connect_external(
        std::vector<TransferEdge> &in_edges, std::vector<CoreTaskArgs> &blocks,
        std::vector<std::array<Tensor, 6>> &views, WseLaunchSpec &launch
    );
    const unsigned capacity = f.capacity;
    const uint32_t device = rt_wse_device_id();
    std::array<uint8_t *, Owners> ws_ptrs{};
    std::array<uint32_t, Owners> ws_offs{};
    std::array<CommHeader, Owners> comm_hdrs{};
    std::array<uint8_t *, Owners> in_dests{};
    std::array<uint32_t, Owners> in_notifies{}, in_caps{};
    const uint32_t pack_off = DynBaseOff;
    const uint32_t ag_dst_off = pack_off + PackCapStride * capacity;
    const uint32_t bc_dst_off = ag_dst_off + AgDstCapStride * capacity;
    const uint32_t g_scratch_off = DynBaseOff;
    const uint32_t g_dst_off = DynBaseOff;
    const uint32_t ag_dst_cap = AgDstCapStride * capacity;
    const uint32_t bc_dst_cap = BcDstCapStride * capacity;
    const uint32_t g_scratch_cap = GScratchCapStride * capacity;

    unsigned core_of(unsigned r) const { return f.standalone ? f.placement[r] : f.expert_sites[r]; }
    uint32_t sram_off(unsigned r, uint64_t addr, uint32_t bytes) const {
        const auto win = rt_wse_local_sram(core_of(r));
        return dsv41::wo_input::frame_offset(win.base, win.bytes, addr, bytes, bytes, 1);
    }

    void prepare_dispatch(
        unsigned r, unsigned workspace_start, const ExpertWork &layout, std::vector<TransferEdge> &in_edges
    );
    template <size_t N>
    void up_allgather(const ExpertSlot &roles);
    void intersection_broadcasts(const ExpertSlot &roles);
    template <size_t N>
    void down_gather(const ExpertSlot &roles);
};

template <size_t N>
inline void write_group_alltoallv(
    const std::array<dsv41::wo_input::Placement, N> &places, const std::array<uint8_t *, N> &dests,
    const std::array<uint32_t, N> &notifies, const std::vector<TransferEdge> &edges, const std::array<uint32_t, N> &caps
);

inline void submit_experts(const Groups &graph, const ExpertInputs &f) {
    using gate::stage::check;

    // Each owner runs one four-PE block. Preset entries supply placement and counts instead of Gate.
    const unsigned capacity = f.capacity;
    const auto keep = f.keep;

    ExpertTables tables{f};
    const auto device = tables.device;
    std::vector<CoreTaskArgs> blocks(144);
    std::vector<std::array<Tensor, 6>> views(144);
    std::vector<wse::GroupEndpoint> members;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {f.dispatch_group};
    std::array<dsv41::wo_input::Placement, Owners> places{};
    std::vector<TransferEdge> in_edges;

    // Dispatch metadata and block arguments share the same owner traversal.
    for (unsigned r = 0; r < Owners; ++r) {
        const auto c = tables.core_of(r);
        places[r] = {device, c, 0u};
        const auto slot = gate::up_slot(r);
        const unsigned g = f.gate_rank(c);
        const auto gw = f.standalone || f.resident || g == 120 ? 0 : f.workspace_size(g);
        const auto gm = f.standalone || f.resident || g == 120 ? 0 : gate::model_size(f.score(g));
        const auto layout = f.work_for(r);
        const auto &scratch = f.standalone || f.resident ? f.workspace[r] : f.workspace_at(c);
        const auto &model = f.standalone || f.resident ? f.models[r] : f.model_at(c);
        const auto model_end = gm + up_bytes_for(slot) + (r < 80 ? 235008 : 304128);
        check(scratch, c, gw + layout.bytes);
        check(model, c, model_end);
        if (f.standalone) {
            if (slot) check(f.dispatch[gate::dispatch_index(r)], c, capacity * 5280 + 8);
            if (extra_counts(r)) check(f.preset_counts[r], c, extra_counts(r) * 8);
        }

        tables.prepare_dispatch(r, gw, layout, in_edges);

        for (unsigned pe = 0; pe < 4; ++pe)
            members.push_back({device, c, pe});
        launch.placement.emplace_back(c);
        auto &task = blocks[r];
        auto &v = views[r];
        const bool root = r % 30 == 0;
        const bool extra = f.standalone && extra_counts(r);
        // Root ranks 0, 30, 60 and 90 own full outputs. Each optional tensor displaces a workspace
        // slice from the six arguments. The last slice includes all writable scratch.
        const unsigned local_rank = f.standalone ? r : g;
        const unsigned local_slot = local_rank < 120 ? gate::up_slot(local_rank) : 0;
        const unsigned cuts = 4 - (local_slot != 0) - root - 2 * keep - extra;
        auto workspace = scratch.slice(0, gw, gw + layout.bytes);
        v[0] = cuts ? workspace.slice(0, 0, 4096) : workspace;
        v[1] = model.slice(0, gm, model_end);
        // A split plan slice is read-only unless a remote dispatch increments its receive counter.
        if (cuts && (f.standalone || (!extra_counts(r) && !layout.activation))) task.add_input(v[0]);
        else task.add_inout(v[0]);
        task.add_input(v[1]);
        if (local_slot) {
            v[5] = f.dispatch[gate::dispatch_index(local_rank)];
            task.add_input(v[5]);
        }
        if (extra) task.add_input(f.preset_counts[r]);
        if (root) {
            check(f.output[r / 30], c, capacity * 10240);
            task.add_output(f.output[r / 30]);
        }
        if (keep) {
            check(f.local[r], c, r < 80 ? 6144 : 4096);
            check(f.packed[r], c, r < 80 ? 3072 : 2048);
            task.add_output(f.local[r], f.packed[r]);
        }
        for (unsigned k = 0; k < cuts; ++k) {
            unsigned start = 4096 + 4 * k;
            auto &part = v[2 + k];
            part = workspace.slice(0, start, k + 1 == cuts ? layout.bytes : start + 4);
            if (k + 1 == cuts) task.add_inout(part);
            else task.add_input(part);
        }
        task.add_scalar(
            capacity, unsigned(keep), c | (slot << 8), f.dispatch_group, r, unsigned(f.standalone), local_slot,
            layout.activation
        );
        for (unsigned i = 0; i < 6; ++i)
            task.add_scalar(0ull);
        launch.block_args.push_back(&task);
    }

    // PE 0 exchanges counts before any Up projection. Every member waits at the dispatch group barrier.
    tables.connect_external(in_edges, blocks, views, launch);
    write_group_alltoallv<Owners>(places, tables.in_dests, tables.in_notifies, in_edges, tables.in_caps);

    // Slots 0..2 are routed and slot 3 is shared. All three protocols have separate counters per slot.
    for (unsigned slot = 0; slot < 4; ++slot) {
        const ExpertSlot roles(slot);
        if (roles.up_count == 24) tables.up_allgather<24>(roles);
        else tables.up_allgather<36>(roles);
        tables.intersection_broadcasts(roles);
        if (roles.columns == 80) tables.down_gather<80>(roles);
        else tables.down_gather<40>(roles);
    }
    for (unsigned r = 0; r < Owners; ++r)
        std::memcpy(tables.ws_ptrs[r] + CommHeaderOff, &tables.comm_hdrs[r], sizeof(CommHeader));

    // Each slot barrier protects
    // the last unpack or root copy before scratch reuse. Caller-owned views stay live through execution.
    graph(f.dispatch_group, members, true);
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(launch.placement.size());
    invocation.launch_spec.set_require_sync_start(true);
    rt_submit_wse_task(kernel_id(f.projection), invocation, launch);
    if (rt_is_fatal()) throw std::runtime_error("tail submission failed");
}

// Shared Up spans ranks 90..119 plus lanes 24 and 25 from each routed group.
inline ExpertSlot::ExpertSlot(unsigned index) :
    slot(index) {
    auto is_down = [&](unsigned r) {
        return r >= first && r < first + columns;
    };
    for (unsigned i = 0; i < up_count; ++i) {
        const unsigned u = i < 30 ? root + i : 30 * ((i - 30) / 2) + 24 + i % 2;
        up_order.push_back(u);
        if (is_down(u)) inter.push_back(u);
    }
    if (inter.empty()) throw std::invalid_argument("empty FFN Up/Down intersection");
    auto in_up = [&](unsigned r) {
        return std::find(up_order.begin(), up_order.end(), r) != up_order.end();
    };
    for (unsigned d = first; d < first + columns; ++d)
        if (!in_up(d)) non_inter.push_back(d);
}

inline void ExpertTables::prepare_dispatch(
    unsigned r, unsigned workspace_start, const ExpertWork &layout, std::vector<TransferEdge> &in_edges
) {
    using gate::stage::address;
    // Offsets are SRAM bytes. The first counter covers remote count records, including origins when kept.
    const auto base =
        address(f.standalone || f.resident ? f.workspace[r] : f.workspace_at(core_of(r))) + workspace_start;
    ws_ptrs[r] = reinterpret_cast<uint8_t *>(base);
    ws_offs[r] = sram_off(r, base, layout.bytes);
    std::memset(ws_ptrs[r], 0, 8);
    std::memset(ws_ptrs[r] + ExtNotifyOff, 0, DispatchPlan - ExtNotifyOff);
    std::memset(ws_ptrs[r] + NotifyOff, 0, AgTblOff - NotifyOff);
    std::memset(ws_ptrs[r] + GPermOff, 0, 4 * 80);
    in_notifies[r] = ws_offs[r];
    in_dests[r] = ws_ptrs[r] + 64;
    in_caps[r] = ExtNotifyOff - 64;

    if (f.standalone) return;
    for (unsigned i = 0; i < 4; ++i) {
        const bool up = gate::up_slot(r) == i + 1;
        if (!up && !layout.count[i]) continue;
        const unsigned b = f.source(r, i), core = f.core(b);
        const auto &dispatch = f.dispatch[gate::dispatch_index(b)];
        gate::stage::check_row(dispatch, core, 84616);
        if (core == core_of(r)) continue;
        const uint32_t bytes = (up ? capacity * 5280 : 0) + (f.keep ? 136 : 8);
        const auto addr = address(dispatch) + (up ? 0 : capacity * 5280);
        const unsigned dst = ws_offs[r] + (up ? layout.activation : layout.count[i]);
        const unsigned src = f.expert_rank(core);
        if (src < Owners) in_edges.push_back({src, sram_off(src, addr, bytes), r, dst, bytes});
        else {
            const auto win = rt_wse_local_sram(core);
            const auto start = wo_input::frame_offset(win.base, win.bytes, addr, bytes, bytes, 1);
            external.push_back({core, start, r, dst, bytes});
            sources[core] = dispatch;
        }
    }
}

inline void ExpertTables::connect_external(
    std::vector<TransferEdge> &in_edges, std::vector<CoreTaskArgs> &blocks, std::vector<std::array<Tensor, 6>> &views,
    WseLaunchSpec &launch
) {
    if (external.empty()) return;
    std::sort(external.begin(), external.end(), [](const External &a, const External &b) {
        return std::tie(a.src_core, b.bytes, a.src_off, a.dst_rank) <
               std::tie(b.src_core, a.bytes, b.src_off, b.dst_rank);
    });
    struct ExtRelay {
        uint32_t src_off, bytes, relay_rank, relay_dst_off;
    };
    struct ExtGateSend {
        uint32_t src_off, dst_off, bytes, notify_off, dst_core;
    };
    std::map<uint32_t, std::vector<ExtRelay>> ext_relays;
    std::map<uint32_t, std::vector<ExtGateSend>> ext_sends;
    std::array<ExtDispatchTable, Owners> ext_tables{};
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> ext_pair_slot;
    for (const auto &e : external) {
        auto &relays = ext_relays[e.src_core];
        bool covered = false;
        for (const auto &rl : relays) {
            if (rl.src_off <= e.src_off && uint64_t(e.src_off) + e.bytes <= uint64_t(rl.src_off) + rl.bytes) {
                in_edges.push_back(
                    {rl.relay_rank, rl.relay_dst_off + (e.src_off - rl.src_off), e.dst_rank, e.dst_off, e.bytes}
                );
                covered = true;
                break;
            }
        }
        if (covered) continue;
        relays.push_back({e.src_off, e.bytes, e.dst_rank, e.dst_off});
        const auto key = std::make_pair(e.src_core, e.dst_rank);
        uint32_t notify_off = 0;
        if (auto it = ext_pair_slot.find(key); it != ext_pair_slot.end()) {
            notify_off = ext_tables[e.dst_rank].entries[it->second].notify_offset;
            ext_tables[e.dst_rank].entries[it->second].bytes += e.bytes;
        } else {
            auto &tbl = ext_tables[e.dst_rank];
            if (tbl.count >= MaxExtGateSenders) throw std::invalid_argument("too many external Gate senders");
            const uint32_t slot = tbl.count++;
            notify_off = ws_offs[e.dst_rank] + ExtNotifyOff + slot * 8u;
            tbl.entries[slot] = {e.src_core, e.bytes, notify_off};
            ext_pair_slot[key] = slot;
        }
        ext_sends[e.src_core].push_back({e.src_off, e.dst_off, e.bytes, notify_off, core_of(e.dst_rank)});
    }
    const uint32_t has_any_ext = ext_sends.empty() ? 0u : 1u;
    for (unsigned r = 0; r < Owners; ++r) {
        ext_tables[r].device = device;
        ext_tables[r].self_core = core_of(r);
        ext_tables[r].has_any_ext = has_any_ext;
        std::memcpy(ws_ptrs[r] + ExtRecvOff, &ext_tables[r], sizeof(ExtDispatchTable));
    }
    unsigned next = Owners;
    for (const auto &[core, sends] : ext_sends) {
        if (sends.size() > MaxExtGateSendsPerCore || next >= blocks.size())
            throw std::invalid_argument("external Gate sends");
        auto &task = blocks[next];
        auto &fields = views[next++];
        const auto &source = sources.at(core);
        // The first transfer covers a full activation. Six consecutive fragments authorize its source bytes.
        const auto first = sends.front();
        const auto window = rt_wse_local_sram(core);
        const auto start = window.base + first.src_off - gate::stage::address(source);
        if (sends.size() != 1 || start + first.bytes > source.nbytes() || first.bytes < 6)
            throw std::invalid_argument("unexpected external dispatch extent");
        for (unsigned j = 0; j < 6; ++j) {
            fields[j] = source.slice(0, start + first.bytes * j / 6, start + first.bytes * (j + 1) / 6);
            task.add_input(fields[j]);
        }
        task.add_scalar(0u, uint64_t(device) | (uint64_t(core) << 8) | (uint64_t(sends.size()) << 16));
        for (unsigned i = 0; i < MaxExtGateSendsPerCore; ++i) {
            if (i >= sends.size()) task.add_scalar(0ull, 0ull);
            else {
                const auto &send = sends[i];
                task.add_scalar(
                    uint64_t(send.src_off) | (uint64_t(send.dst_off) << 32),
                    uint64_t(send.bytes) | (uint64_t(send.notify_off) << 24) | (uint64_t(send.dst_core) << 56)
                );
            }
        }
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&task);
    }
}

template <size_t N>
inline void write_group_alltoallv(
    const std::array<dsv41::wo_input::Placement, N> &places, const std::array<uint8_t *, N> &dests,
    const std::array<uint32_t, N> &notifies, const std::vector<TransferEdge> &edges, const std::array<uint32_t, N> &caps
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
        if (e.src_rank >= N || e.dst_rank >= N) throw std::invalid_argument("FFN transfer rank out of range");
        for (const auto &prev : dst_spans[e.dst_rank]) {
            if (overlaps(e.dst_off, e.bytes, prev.start, prev.bytes))
                throw std::invalid_argument("FFN transfer destinations overlap");
        }
        dst_spans[e.dst_rank].push_back({e.dst_off, e.bytes});
        if (overlaps(e.dst_off, e.bytes, notifies[e.dst_rank], 8u))
            throw std::invalid_argument("FFN transfer overlaps notify counter");
        if (e.src_rank != e.dst_rank) {
            if (overlaps(e.src_off, e.bytes, notifies[e.src_rank], 8u))
                throw std::invalid_argument("FFN transfer overlaps notify counter");
            incoming[e.dst_rank] += e.bytes;
        }
        sends[e.src_rank].push_back({e.dst_rank, e.src_off, e.dst_off, e.bytes, notifies[e.dst_rank]});
    }
    wse::CollectiveGroup<N> group{};
    for (size_t r = 0; r < N; ++r)
        group.members[r] = {places[r].device, places[r].core};
    for (size_t r = 0; r < N; ++r) {
        if (!dests[r]) continue;
        const uint64_t needed = sizeof(GroupHeader<N>) + sends[r].size() * sizeof(wse::AllToAllVSend);
        if (needed > caps[r]) throw std::invalid_argument("FFN alltoallv plan exceeds slot capacity");
        group.local_rank = static_cast<uint32_t>(r);
        GroupHeader<N> hdr{group, static_cast<uint32_t>(sends[r].size()), {notifies[r], incoming[r]}};
        std::memcpy(dests[r], &hdr, sizeof(hdr));
        if (!sends[r].empty()) {
            std::memcpy(dests[r] + sizeof(hdr), sends[r].data(), sends[r].size() * sizeof(wse::AllToAllVSend));
        }
    }
}

template <size_t N>
inline void write_ffn_table(
    uint8_t *dst, const wse::CollectiveGroup<N> &base, uint32_t rank, const std::array<wse::CollectiveBuffer, N> &bufs
) {
    auto grp = base;
    grp.local_rank = rank;
    constexpr size_t BufOff = (sizeof(wse::CollectiveGroup<N>) + 3u) & ~3u;
    std::memcpy(dst, &grp, sizeof(grp));
    std::memcpy(dst + BufOff, bufs.data(), sizeof(bufs));
}

// Each Up owner contributes one packed shard per active row. The table reserves capacity rows in bytes.
template <size_t N>
inline void ExpertTables::up_allgather(const ExpertSlot &roles) {
    const auto slot = roles.slot;
    const auto pack_stride = roles.pack_stride;
    wse::CollectiveGroup<N> grp{};
    std::array<wse::CollectiveBuffer, N> bufs{};
    for (size_t i = 0; i < N; ++i) {
        const unsigned r = roles.up_order[i];
        grp.members[i] = {device, core_of(r)};
        const auto req =
            wse::allgather_requirements(static_cast<uint32_t>(N), static_cast<uint32_t>(i), capacity * pack_stride);
        bufs[i] = {
            ws_offs[r] + pack_off,
            capacity * pack_stride,
            ws_offs[r] + ag_dst_off,
            ag_dst_cap,
            0u,
            0u,
            req.counter_count ? ws_offs[r] + NotifyOff + slot * 192u : 0u,
            req.counter_count
        };
        if (!wse::detail::valid_buffers(bufs[i], rt_wse_local_sram(core_of(r)).bytes, false))
            throw std::invalid_argument("invalid FFN Up allgather buffer");
    }
    for (size_t i = 0; i < N; ++i) {
        const unsigned r = roles.up_order[i];
        comm_hdrs[r].ag_n[slot] = static_cast<uint32_t>(N);
        comm_hdrs[r].ag_stride[slot] = pack_stride;
        write_ffn_table(ws_ptrs[r] + AgTblOff, grp, static_cast<uint32_t>(i), bufs);
    }
}

// Each intersection owner reads the allgather result directly and feeds a round-robin subset
// of Down-only owners. A singleton has no broadcast peers.
inline void ExpertTables::intersection_broadcasts(const ExpertSlot &roles) {
    const auto slot = roles.slot;
    const auto &inter = roles.inter;
    const auto &non_inter = roles.non_inter;
    std::vector<std::vector<unsigned>> groups(inter.size());
    for (size_t i = 0; i < inter.size(); ++i)
        groups[i].push_back(inter[i]);
    for (size_t k = 0; k < non_inter.size(); ++k)
        groups[k % inter.size()].push_back(non_inter[k]);
    for (const auto &g : groups) {
        comm_hdrs[g[0]].bc_is_root[slot] = 1u;
        if (g.size() == 1) continue;
        auto install_bc = [&](auto tag) {
            constexpr size_t N = decltype(tag)::value;
            wse::CollectiveGroup<N> grp{};
            std::array<wse::CollectiveBuffer, N> bufs{};
            for (size_t i = 0; i < N; ++i) {
                const unsigned r = g[i];
                grp.members[i] = {device, core_of(r)};
                const auto req = wse::broadcast_requirements(
                    static_cast<uint32_t>(N), static_cast<uint32_t>(i), roles.up_count * capacity * roles.pack_stride
                );
                bufs[i] = {
                    i ? 0u : ws_offs[r] + ag_dst_off,
                    i ? 0u : ag_dst_cap,
                    ws_offs[r] + bc_dst_off,
                    bc_dst_cap,
                    0u,
                    0u,
                    req.counter_count ? ws_offs[r] + NotifyOff + slot * 192u + AgNotifyStride : 0u,
                    req.counter_count
                };
                if (!wse::detail::valid_buffers(bufs[i], rt_wse_local_sram(core_of(r)).bytes, false))
                    throw std::invalid_argument("invalid FFN Up->Down broadcast buffer");
            }
            for (size_t i = 0; i < N; ++i) {
                const unsigned r = g[i];
                comm_hdrs[r].bc_n[slot] = static_cast<uint32_t>(N);
                write_ffn_table(ws_ptrs[r] + BcTblBaseOff + slot * BcTblStride, grp, static_cast<uint32_t>(i), bufs);
            }
        };
        if (g.size() == 2) install_bc(std::integral_constant<size_t, 2>{});
        else if (g.size() == 3) install_bc(std::integral_constant<size_t, 3>{});
        else if (g.size() == 4) install_bc(std::integral_constant<size_t, 4>{});
        else throw std::invalid_argument("unexpected FFN Up->Down broadcast fanout");
    }
}

// The gather root receives rank-major shards and restores output columns using the permutation.
// With keep, pack_local still reads local rows after the gather and K136 later reads the packed copy.
template <size_t N>
inline void ExpertTables::down_gather(const ExpertSlot &roles) {
    using gate::stage::address;
    const auto slot = roles.slot;
    const auto root = roles.root;
    const auto first = roles.first;
    const auto columns = roles.columns;
    const auto keep = f.keep;
    const unsigned out_bytes = 2 * (5120 / columns);
    std::vector<unsigned> g_order;
    g_order.push_back(root);
    for (unsigned d = first; d < first + columns; ++d)
        if (d != root) g_order.push_back(d);
    std::vector<uint8_t> perm(columns);
    for (size_t pos = 0; pos < columns; ++pos) {
        const unsigned dst = g_order[pos];
        const unsigned shard = keep ? dst - first : (dst == root ? 0 : dst - first + (dst < root));
        perm[pos] = static_cast<uint8_t>(shard);
    }
    std::memcpy(ws_ptrs[root] + GPermOff + slot * 80u, perm.data(), columns);
    comm_hdrs[root].g_is_root[slot] = 1u;
    comm_hdrs[root].g_columns[slot] = columns;
    wse::CollectiveGroup<N> grp{};
    std::array<wse::CollectiveBuffer, N> bufs{};
    for (size_t i = 0; i < N; ++i) {
        const unsigned r = g_order[i];
        const ExpertWork part(r, keep, capacity, f.standalone);
        const auto req =
            wse::gather_requirements(static_cast<uint32_t>(N), static_cast<uint32_t>(i), capacity * out_bytes);
        if (req.scratch_bytes > g_scratch_cap) throw std::invalid_argument("FFN Down gather scratch exceeds budget");
        grp.members[i] = {device, core_of(r)};
        bufs[i] = {
            sram_off(
                r,
                keep ? address(f.local[r]) + slot % 3 * 2048 :
                       reinterpret_cast<uint64_t>(ws_ptrs[r]) + part.local[slot],
                capacity * out_bytes
            ),
            capacity * out_bytes,
            i ? 0u : ws_offs[r] + g_dst_off,
            i ? 0u : static_cast<uint32_t>(N) * capacity * out_bytes,
            req.scratch_bytes ? ws_offs[r] + g_scratch_off : 0u,
            req.scratch_bytes,
            req.counter_count ? ws_offs[r] + NotifyOff + slot * 192u + AgNotifyStride + BcNotifyStride : 0u,
            req.counter_count
        };
        if (!wse::detail::valid_buffers(bufs[i], rt_wse_local_sram(core_of(r)).bytes, false))
            throw std::invalid_argument("invalid FFN Down gather buffer");
    }
    for (size_t i = 0; i < N; ++i) {
        const unsigned r = g_order[i];
        comm_hdrs[r].g_n[slot] = static_cast<uint32_t>(N);
        comm_hdrs[r].g_out_bytes[slot] = out_bytes;
        write_ffn_table(ws_ptrs[r] + GTblBaseOff + slot * GTblStride, grp, static_cast<uint32_t>(i), bufs);
    }
}

// Combine

struct CombinePlan {
    static constexpr unsigned Blocks = 80;
    const uint32_t device = rt_wse_device_id();
    const unsigned group;
    std::vector<std::array<Tensor, 12>> reads;
    std::array<dsv41::wo_input::Placement, Blocks> receivers{};
    std::array<uint8_t *, Blocks> arena_ptrs{}, plan_dests{};
    std::array<uint32_t, Blocks> plan_notifies{}, plan_caps{};
    std::array<ExtRecvTable, Blocks> tables{};
    std::vector<TransferEdge> internal_edges;
    std::array<int, 144> ranks{};
    std::array<unsigned, Blocks> counts{};
    std::array<std::array<unsigned, 3>, Blocks> routed{};
    struct Send {
        Tensor source;
        unsigned dst_rank, offset;
    };
    std::map<unsigned, std::vector<Send>> external;

    explicit CombinePlan(unsigned id) :
        group(id),
        reads(144) {}

    void prepare_receivers(const Activation &a, std::vector<wse::GroupEndpoint> &members);
    void route_packed(const ExpertInputs &f, const Activation &a);
    void gather_selection(const ExpertInputs &f);
    void bind_receiver(unsigned r, const Activation &a, CoreTaskArgs &block);
    void encode_sender(unsigned index, unsigned core, const std::vector<Send> &sends, CoreTaskArgs &block);
    void write_exchange_tables() const;
    void write_selection_broadcast(unsigned root, uint64_t selection) const;

    static uint32_t off(unsigned core, const Tensor &t) {
        using gate::stage::address;
        const auto win = rt_wse_local_sram(core);
        return dsv41::wo_input::frame_offset(win.base, win.bytes, address(t), t.nbytes(), t.nbytes(), 1);
    }
};

inline void submit_combine(const Groups &graph, const ExpertInputs &f, const Activation &a) {
    using gate::stage::address;

    // Only the 80 receiver cores participate in the four-PE group. External senders signal by byte count.
    std::vector<CoreTaskArgs> tasks(144);
    CombinePlan plan(a.group);
    std::vector<wse::GroupEndpoint> members;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {a.group};
    plan.prepare_receivers(a, members);

    // Packed rows and Gate selection share the internal exchange. Rank 0 gathers the broadcast source.
    plan.route_packed(f, a);
    plan.gather_selection(f);
    const unsigned root = 0;
    const auto selection = address(a.ws[0]) + GatherOffset;

    // The plan owns every sliced input view until submission consumes the block arguments.
    for (unsigned r = 0; r < CombinePlan::Blocks; ++r) {
        plan.bind_receiver(r, a, tasks[r]);
        launch.placement.emplace_back(plan.receivers[r].core);
        launch.block_args.push_back(&tasks[r]);
    }

    // Sender order follows physical core ID. Each block also defines its receiver's byte threshold.
    unsigned next = CombinePlan::Blocks;
    for (const auto &[core, sends] : plan.external) {
        auto &block = tasks.at(next);
        plan.encode_sender(next++, core, sends, block);
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&block);
    }

    plan.write_exchange_tables();
    plan.write_selection_broadcast(root, selection);

    graph(a.group, members, true);
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(launch.placement.size());
    invocation.launch_spec.set_require_sync_start(true);
    rt_submit_wse_task(136, invocation, launch);
    if (rt_is_fatal()) throw std::runtime_error("tail submission failed");
}

inline void CombinePlan::prepare_receivers(const Activation &a, std::vector<wse::GroupEndpoint> &members) {
    using gate::stage::address;
    using gate::stage::check;
    ranks.fill(-1);
    for (unsigned r = 0; r < Blocks; ++r) {
        const auto c = 36 * (r % 4) + r / 4;
        check(a.ws[r], c, 32768);
        check(a.post[r], c, 4096);
        check(a.coeff[r], c, 768);
        check(a.remote[r], c, 3072);
        check(a.x[r], c, 4096);
        check(a.mix[r], c, 128);
        check(a.landing[r], c, 1024);
        ranks[c] = r;
        receivers[r] = {device, c, off(c, a.ws[r])};
        auto *base = arena_ptrs[r] = reinterpret_cast<uint8_t *>(address(a.ws[r]));
        std::memset(base + PlanOffset, 0, 8);
        std::memset(base + ExtNotifyOffset, 0, MaxExtRecvs * 8);
        std::memset(base + SelGatherHdrOff, 0, sizeof(SelGatherHeader));
        plan_dests[r] = base + PlanOffset + 64;
        plan_notifies[r] = receivers[r].offset + PlanOffset;
        plan_caps[r] = ExtInfoOffset - PlanOffset - 64;
        for (unsigned pe = 0; pe < 4; ++pe)
            members.push_back({device, c, pe});
    }
}

inline void CombinePlan::route_packed(const ExpertInputs &f, const Activation &a) {
    // Each receiver takes its three routed slots, then its half of the shared result.
    // A relay forwards both halves in token order before processing the next receiver.
    for (unsigned b = 0; b < Blocks; ++b) {
        const unsigned c = f.expert_sites[b];
        const int source_rank = ranks[c];
        for (unsigned slot = 0; slot < 3; ++slot) {
            const auto src = f.packed[b].slice(0, slot * 1024, (slot + 1) * 1024);
            const unsigned dst = 16384 + slot * 1024;
            if (source_rank >= 0) {
                const auto index = counts[source_rank]++;
                reads[source_rank][index] = src;
                if (unsigned(source_rank) == b) {
                    routed[b][slot] = 4 + index;
                    continue;
                }
                internal_edges.push_back({unsigned(source_rank), off(c, src), b, receivers[b].offset + dst, 1024});
            } else external[c].push_back({src, b, dst});
            routed[b][slot] = dst;
        }

        const unsigned shared = Blocks + b / 2;
        const auto &src = f.packed[shared];
        const unsigned core = f.expert_sites[shared];
        const int owner = ranks[core];
        if (owner >= 0) {
            if (b % 2 == 0) reads[owner][counts[owner]++] = src;
            for (unsigned t = 0; t < 8; ++t)
                internal_edges.push_back(
                    {unsigned(owner), off(core, src) + (2 * t + b % 2) * 128, b,
                     off(receivers[b].core, a.landing[b]) + t * 128, 128}
                );
        } else if (b % 2 == 0) {
            external[core].push_back({src, b, SharedStageOffset});
            const unsigned start = receivers[b].offset + SharedStageOffset;
            for (unsigned t = 0; t < 8; ++t)
                for (unsigned half = 0; half < 2; ++half) {
                    const unsigned dst = b + half;
                    internal_edges.push_back(
                        {b, start + (2 * t + half) * 128, dst, off(receivers[dst].core, a.landing[dst]) + t * 128, 128}
                    );
                }
        }
    }
}

inline void CombinePlan::gather_selection(const ExpertInputs &f) {
    if (f.remapped) {
        // Without a root replica, gather each token from its score owner in token order.
        for (unsigned token = 0; token < 8; ++token) {
            unsigned b = 0;
            while (b < 120 && f.score(b) != token)
                ++b;
            if (b == 120) throw std::invalid_argument("missing score owner");
            const auto c = f.core(b);
            const int r = ranks[c];
            const auto &v = f.selection[token];
            const unsigned dst = GatherOffset + token * 48;
            if (r < 0) external[c].push_back({v, 0, dst});
            else {
                reads[r][counts[r]++] = v;
                internal_edges.push_back({unsigned(r), off(c, v), 0, receivers[0].offset + dst, 48});
            }
        }
        return;
    }
    // Token zero comes from its score owner. The other seven records occupy one replica.
    reads[0][counts[0]++] = f.selection[0];
    reads[0][counts[0]++] = f.selected[0].slice(0, 48, 384);
    for (unsigned t = 0; t < 8; ++t) {
        const auto &v = t ? f.selected[0] : f.selection[0];
        internal_edges.push_back({0, off(0, v) + t * 48, 0, receivers[0].offset + GatherOffset + t * 48, 48});
    }
}

inline void CombinePlan::bind_receiver(unsigned r, const Activation &a, CoreTaskArgs &block) {
    auto &v = reads[r];
    unsigned n = counts[r];
    const auto post = 4 + n;
    v[n++] = a.post[r];
    v[n++] = a.coeff[r];
    const unsigned first_ep = 4 + n;
    for (unsigned t = 0; n < 8; ++n, ++t)
        v[n] = a.remote[r].slice(0, t * 384, n == 7 ? 3072 : (t + 1) * 384);
    block.add_inout(a.ws[r]);
    block.add_output(a.landing[r], a.x[r], a.mix[r]);
    for (unsigned i = 0; i < 8; ++i)
        block.add_input(v[i]);
    block.add_scalar(r, uint64_t(device) | (uint64_t(receivers[r].core) << 32), group);
    block.add_scalar(routed[r][0], routed[r][1], routed[r][2], post, post + 1, first_ep);
    for (unsigned pad = 0; pad < 7; ++pad)
        block.add_scalar(0ull);
}

inline void
CombinePlan::encode_sender(unsigned index, unsigned core, const std::vector<Send> &sends, CoreTaskArgs &block) {
    auto &v = reads.at(index);
    unsigned n = 0;
    std::array<uint64_t, 12> words{};
    const auto dst = sends.front().dst_rank;
    auto &table = tables[dst];
    if (table.count >= MaxExtRecvs || sends.size() > MaxExtSendsPerCore)
        throw std::invalid_argument("Combine transfer capacity");
    const uint64_t address = uint64_t(receivers[dst].offset) + ExtNotifyOffset + 8u * table.count;
    if (address >= (uint64_t{1} << 27)) throw std::invalid_argument("Combine notification offset exceeds 27 bits");
    const auto notify = static_cast<uint32_t>(address);
    auto &entry = table.entries[table.count++];
    entry = {core, 0, notify};
    // External routed slots 0, 1 and 2 each use four 256-byte input views and one 1024-byte DMA.
    // All three sends share a 3072-byte notification threshold. A shared sender issues one 2048-byte DMA.
    for (unsigned i = 0; i < sends.size(); ++i) {
        const auto &send = sends[i];
        const auto bytes = send.source.nbytes();
        if (send.dst_rank != dst || (bytes != 1024 && bytes != 2048 && bytes != 48))
            throw std::invalid_argument("Combine sender role");
        const unsigned src = off(core, send.source);
        unsigned cursor = 0;
        while (cursor < bytes) {
            const unsigned width = bytes == 48 ? 4 : bytes == 2048 && cursor < 1024 ? 128 : 256;
            auto &piece = v.at(n++);
            piece = send.source.slice(0, cursor, cursor + width);
            if (off(core, piece) != src + cursor || piece.nbytes() != width)
                throw std::invalid_argument("Combine sender piece");
            block.add_input(piece);
            cursor += width;
        }
        entry.bytes += bytes;
        words[2 * i] = src | (uint64_t(receivers[dst].offset + send.offset) << 32);
        words[2 * i + 1] = uint64_t(bytes) | (uint64_t(notify) << 24) | (uint64_t(receivers[dst].core) << 51);
    }
    if (n != 12) throw std::invalid_argument("Combine input coverage");
    block.add_scalar(Blocks, uint64_t(device) | (uint64_t(core) << 32), group, unsigned(sends.size()));
    for (auto w : words)
        block.add_scalar(w);
}

inline void CombinePlan::write_exchange_tables() const {
    for (unsigned r = 0; r < Blocks; ++r)
        std::memcpy(arena_ptrs[r] + ExtInfoOffset, &tables[r], sizeof(ExtRecvTable));
    write_group_alltoallv<Blocks>(receivers, plan_dests, plan_notifies, internal_edges, plan_caps);
}

inline void CombinePlan::write_selection_broadcast(unsigned root, uint64_t selection) const {
    // After external receives and the internal exchange, all 80 receivers consume rank 0's selection.
    // The receiver barrier excludes the external senders, whose sends are covered by byte counters.
    std::array<dsv41::wo_input::Placement, Blocks> bcast_places = receivers;
    std::array<uint8_t *, Blocks> bcast_ptrs{};
    for (unsigned rank = 0; rank < Blocks; ++rank)
        bcast_ptrs[rank] = arena_ptrs[rank] + BroadcastOffset;
    std::swap(bcast_places[0], bcast_places[root]);
    std::swap(bcast_ptrs[0], bcast_ptrs[root]);
    const auto leader = bcast_places[0].core;
    const auto leader_win = rt_wse_local_sram(leader);
    const auto start =
        dsv41::wo_input::frame_offset(leader_win.base, leader_win.bytes, selection, SelectionBytes, SelectionBytes, 1);
    wse::CollectiveGroup<Blocks> bcast_group{};
    std::array<wse::CollectiveBuffer, Blocks> bcast_bufs{};
    for (unsigned r = 0; r < Blocks; ++r) {
        bcast_group.members[r] = {bcast_places[r].device, bcast_places[r].core};
        const auto req = wse::broadcast_requirements(Blocks, r, SelectionBytes);
        std::memset(
            bcast_ptrs[r] + SelectionNotify - BroadcastOffset, 0, wse::collective_counter_bytes(req.counter_count)
        );
        bcast_bufs[r] = {
            r ? 0u : start,
            r ? 0u : SelectionBytes,
            bcast_places[r].offset + SelectionOffset,
            SelectionBytes,
            0u,
            0u,
            bcast_places[r].offset + SelectionNotify,
            req.counter_count
        };
        if (!wse::detail::valid_buffers(bcast_bufs[r], uint64_t(bcast_places[r].offset) + 32768u, false))
            throw std::invalid_argument("invalid Combine broadcast buffer");
    }
    constexpr size_t BufOff = (sizeof(wse::CollectiveGroup<Blocks>) + 3u) & ~3u;
    static_assert(BufOff + sizeof(bcast_bufs) <= GatherOffset - BroadcastOffset);
    for (unsigned r = 0; r < Blocks; ++r) {
        bcast_group.local_rank = r;
        std::memcpy(bcast_ptrs[r], &bcast_group, sizeof(bcast_group));
        std::memcpy(bcast_ptrs[r] + BufOff, bcast_bufs.data(), sizeof(bcast_bufs));
    }
}
}  // namespace stage
}  // namespace dsv41::ffn

// Draft

namespace dsv41::draft {
using Cores = std::array<unsigned, Ranks>;
using Shards = std::array<Tensor, Ranks>;
constexpr unsigned up_bytes(unsigned r) {
    return r < LocalUp ? 2 * 96 * (2560 + 160) : r < UpRanks ? 2 * 64 * (5120 + 160) : 64;
}
constexpr unsigned DownBytes = 64 * (1152 + 72 + 2304 + 72);
constexpr unsigned GateBytes = 64 * Experts * 2;
constexpr unsigned BiasBytes = Experts * sizeof(float);
constexpr unsigned SelectedBytes = Tokens * sizeof(Selection);

// Draft Entry supplies one distinct core per rank. Validate all views before installing either table.
inline void validate(
    const Cores &cores, const Shards &post_z, const Shards &xffn, const Shards &ffn_coeff, const Shards &gate_w,
    const Shards &bias, const Shards &external, const Shards &up_w, const Shards &down_w, const Shards &remote,
    const Shards &remote_ids, const Shards &selected, const Shards &dispatch, const Shards &packed,
    const Shards &hidden, const Shards &down, const Shards &x, const Shards &pre_mix, const Shards &gate_workspace,
    const Shards &ffn_workspace, unsigned local, unsigned requests
) {
    if (local >= Experts || requests > Tokens - Valid)
        throw std::invalid_argument("Draft MoE EP rank or request capacity");
    std::array<bool, 144> seen{};
    GateTables gate{};
    FfnTables ffn{};
    for (unsigned r = 0; r < Ranks; ++r) {
        const auto core = cores[r];
        if (core >= seen.size() || seen[core]) throw std::invalid_argument("invalid Draft MoE placement");
        seen[core] = true;
        gate.group.members[r] = {rt_wse_device_id(), core};
        const auto window = rt_wse_local_sram(core);
        std::array<std::pair<uint64_t, uint64_t>, 19> spans{};
        unsigned count = 0;
        auto check = [&](const Tensor &v, unsigned size, bool workspace = false, DataType type = DataType::UINT8) {
            const auto address = v.buffer.addr + v.start_offset * get_element_size(v.dtype);
            if ((v.dtype == DataType::UINT8 ? v.ndims != 1 : v.dtype != type) || !v.is_contiguous ||
                v.address_space != decltype(v.address_space)::DEVICE || address < v.buffer.addr ||
                (!workspace && v.nbytes() != size))
                throw std::invalid_argument("invalid Draft MoE tensor");
            const auto offset = dsv41::wo_input::frame_offset(window.base, window.bytes, address, v.nbytes(), size, 64);
            const auto end = offset + v.nbytes();
            for (unsigned i = 0; i < count; ++i)
                if (offset < spans[i].second && spans[i].first < end)
                    throw std::invalid_argument("overlapping Draft MoE tensors");
            spans[count++] = {offset, end};
            return offset;
        };
        check(post_z[r], 4 * XBytes, false, DataType::BFLOAT16);
        const auto input = check(xffn[r], XBytes, false, DataType::BFLOAT16);
        check(ffn_coeff[r], Tokens * 24 * sizeof(float), false, DataType::FLOAT32);
        check(gate_w[r], GateBytes);
        check(bias[r], BiasBytes);
        check(external[r], 5280);
        check(up_w[r], up_bytes(r));
        check(down_w[r], DownBytes);
        check(remote[r], TopK * XBytes);
        check(remote_ids[r], Tokens * TopK * sizeof(int32_t));
        const auto choices = check(selected[r], SelectedBytes);
        check(dispatch[r], sizeof(Dispatch));
        check(packed[r], r < UpRanks ? Tokens * 5280 : 64);
        check(hidden[r], 2 * HiddenBytes);
        check(down[r], 2 * XBytes);
        check(x[r], 4 * XBytes);
        check(pre_mix[r], Tokens * 4 * sizeof(float));
        const auto g = check(gate_workspace[r], sizeof(GateWorkspace), true);
        const auto f = check(ffn_workspace[r], sizeof(FfnWorkspace), true);
        // Gate and FFN use separate notification fields in the caller's per-rank workspaces.
        auto buffer = [&](uint32_t src, uint32_t size, uint32_t dst, uint32_t length, uint32_t notify, auto req) {
            wse::CollectiveBuffer b{
                src,
                size,
                dst,
                length,
                req.scratch_bytes ? static_cast<uint32_t>(g + offsetof(GateWorkspace, scratch)) : 0u,
                req.scratch_bytes,
                notify,
                req.counter_count
            };
            if (!wse::detail::valid_buffers(b, window.bytes, false))
                throw std::invalid_argument("Draft MoE collective layout");
            return b;
        };
        gate.sum[r] = buffer(
            g + offsetof(GateWorkspace, partial), LogitBytes, g + offsetof(GateWorkspace, logits), LogitBytes,
            g + offsetof(GateWorkspace, sum_notify), SumReq
        );
        gate.x[r] = buffer(
            input, XBytes, g + offsetof(GateWorkspace, x_shards), Ranks * XBytes, g + offsetof(GateWorkspace, x_notify),
            XReq
        );
        gate.selection[r] = buffer(
            g + offsetof(GateWorkspace, choice), sizeof(Selection), choices, SelectedBytes,
            g + offsetof(GateWorkspace, select_notify), SelectReq
        );
        ffn.hidden[r] = buffer(
            f + offsetof(FfnWorkspace, panel), sizeof(FfnWorkspace::panel), f + offsetof(FfnWorkspace, panels),
            sizeof(FfnWorkspace::panels), f + offsetof(FfnWorkspace, hidden_notify), HiddenReq
        );
    }
    // The binding initializes fresh workspace once. Replays retain cumulative notification counters.
    ffn.group = gate.group;
    for (unsigned r = 0; r < Ranks; ++r) {
        gate.group.local_rank = ffn.group.local_rank = r;
        const auto &g = gate_workspace[r], &f = ffn_workspace[r];
        reinterpret_cast<GateWorkspace *>(g.buffer.addr + g.start_offset)->table = gate;
        reinterpret_cast<FfnWorkspace *>(f.buffer.addr + f.start_offset)->table = ffn;
    }
}

// After validate installs both tables, Draft writes X and pre_mix into caller storage.
// The caller retains the rank buffers through the last task that uses them.
inline void submit(
    const Cores &cores, const Shards &post_z, const Shards &xffn, const Shards &ffn_coeff, const Shards &gate_w,
    const Shards &bias, const Shards &external, const Shards &up_w, const Shards &down_w, const Shards &remote,
    const Shards &remote_ids, const Shards &selected, const Shards &dispatch, const Shards &packed,
    const Shards &hidden, const Shards &down, const Shards &x, const Shards &pre_mix, const Shards &gate_workspace,
    const Shards &ffn_workspace, unsigned local, unsigned requests
) {
    // Tensor dependencies link the three Draft tasks. K244 consumes Gate's packed rows,
    // while selection and dispatch remain live through K136 alongside the local and remote Down results.
    for (int kernel : {238, 244, 136}) {
        std::vector<CoreTaskArgs> blocks(Ranks);
        WseLaunchSpec launch;
        launch.thread_num = 4;
        for (unsigned r = 0; r < Ranks; ++r) {
            auto &block = blocks[r];
            if (kernel == 238) {
                block.add_input(xffn[r], gate_w[r], bias[r], external[r]);
                block.add_output(selected[r], dispatch[r], packed[r]);
                block.add_inout(gate_workspace[r]);
                block.add_scalar(local, requests);
            } else if (kernel == 244) {
                block.add_input(dispatch[r], packed[r], up_w[r], down_w[r]);
                block.add_output(hidden[r], down[r]);
                block.add_inout(ffn_workspace[r]);
            } else {
                block.add_input(selected[r], dispatch[r], down[r], remote[r], remote_ids[r], post_z[r], ffn_coeff[r]);
                block.add_output(x[r], pre_mix[r]);
                block.add_scalar(local);
            }
            launch.placement.emplace_back(cores[r]);
            launch.block_args.push_back(&block);
        }
        CoreTaskArgs task;
        task.launch_spec.set_block_num(Ranks);
        rt_submit_wse_task(kernel, task, launch);
        if (rt_is_fatal()) throw std::runtime_error("Draft MoE submission failed");
    }
}
}  // namespace dsv41::draft
