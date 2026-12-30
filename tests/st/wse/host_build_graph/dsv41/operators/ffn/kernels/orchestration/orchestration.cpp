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
#include "orchestration.h"

// ── Entry Contracts ───────────────────

namespace {
using namespace dsv41::draft;
using dsv41::ffn::Activation;
using dsv41::ffn::ExpertInputs;

constexpr unsigned DraftTensors = Ranks * 12;
constexpr unsigned DraftScalars = Ranks / 8 + 2;
constexpr unsigned Owners = 120;
constexpr unsigned ExpertTensors = 450;
constexpr unsigned PublishedTensors = 1253;
constexpr unsigned PresetTensors = 440;
constexpr unsigned PresetScalars = Owners / 8 + 2;

auto entry_groups() {
    return [groups = std::map<uint32_t, std::vector<wse::GroupEndpoint>>{}](
               uint32_t id, std::vector<wse::GroupEndpoint> members, bool canonical
           ) mutable {
        auto key = [](const auto &e) {
            return std::tie(e.device_id, e.core_id, e.pe_id);
        };
        if (canonical)
            std::sort(members.begin(), members.end(), [&](const auto &a, const auto &b) {
                return key(a) < key(b);
            });
        auto &previous = groups[id];
        if (std::equal(
                previous.begin(), previous.end(), members.begin(), members.end(), [&](const auto &a, const auto &b) {
                    return key(a) == key(b);
                }
            ))
            return;
        rt_define_wse_domain_group(id, members);
        if (rt_is_fatal()) throw std::runtime_error("FFN group declaration failed");
        previous = std::move(members);
    };
}

struct DraftBindings {
    Cores cores{};
    Shards post_z, xffn, ffn_coeff, gate_w, bias, external, up_w, down_w, remote, remote_ids;
    Shards selected, dispatch, packed, hidden, down, x, pre_mix, gate_workspace, ffn_workspace;

    void decode_rank(const ChipTaskArgs &root, unsigned r);
};

unsigned decode_experts(const ChipTaskArgs &root, ExpertInputs &f);
void decode_combine(const ChipTaskArgs &root, unsigned first, Activation &a);
void decode_preset(const ChipTaskArgs &root, ExpertInputs &f);
}  // namespace

// ── Program Entries ───────────────────

// These registrations use application-owned storage throughout. No graph pool slots are injected.
// Host signatures specify access rights. ChipTaskArgs exposes every bound tensor as an INPUT reference.
extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &root) {
    return {.expected_arg_count = root.tensor_count() + root.scalar_count()};
}

extern "C" OrchestrationConfig draft_moe_config(const ChipTaskArgs &) {
    return {.expected_arg_count = DraftTensors + DraftScalars};
}

// Draft borrows the caller's rank-local outputs and workspaces for gate, experts and combine.
extern "C" void draft_moe_entry(const ChipTaskArgs &root) {
    if (root.tensor_count() != DraftTensors || root.scalar_count() != DraftScalars)
        throw std::invalid_argument("Draft MoE arguments");

    // Packed core IDs occupy one byte each, followed by the EP rank and request count in separate words.
    DraftBindings b;
    for (unsigned r = 0; r < Ranks; ++r)
        b.decode_rank(root, r);
    const auto local = root.scalar<unsigned>(DraftScalars - 2);
    const auto requests = root.scalar<unsigned>(DraftScalars - 1);

    // Before K238, check all rank windows, disjoint spans and capacities, then install both collective tables.
    validate(
        b.cores, b.post_z, b.xffn, b.ffn_coeff, b.gate_w, b.bias, b.external, b.up_w, b.down_w, b.remote, b.remote_ids,
        b.selected, b.dispatch, b.packed, b.hidden, b.down, b.x, b.pre_mix, b.gate_workspace, b.ffn_workspace, local,
        requests
    );

    submit(
        b.cores, b.post_z, b.xffn, b.ffn_coeff, b.gate_w, b.bias, b.external, b.up_w, b.down_w, b.remote, b.remote_ids,
        b.selected, b.dispatch, b.packed, b.hidden, b.down, b.x, b.pre_mix, b.gate_workspace, b.ffn_workspace, local,
        requests
    );
}

extern "C" OrchestrationConfig expert_fields_config(const ChipTaskArgs &root) {
    return {.expected_arg_count = root.tensor_count()};
}

// Both variants produce expert results. Only the published variant also writes x and pre_mix.
extern "C" void expert_fields_entry(const ChipTaskArgs &root) {
    const bool keep = root.tensor_count() == PublishedTensors;
    if ((!keep && root.tensor_count() != ExpertTensors) || root.scalar_count())
        throw std::invalid_argument("expert root count");

    ExpertInputs f{};
    f.keep = keep;
    f.score_group = 5;
    f.dispatch_group = 4;
    const unsigned first_activation = decode_experts(root, f);

    // The shared flow checks model and workspace slices before submitting the gate.
    dsv41::ffn::Groups graph = entry_groups();
    const auto experts = dsv41::ffn::orchestrate_experts(graph, f, {});
    if (keep) {
        // K136 binds its suffix after expert graph construction and depends on the returned task IDs.
        Activation a{};
        a.group = 3;
        decode_combine(root, first_activation, a);
        dsv41::ffn::orchestrate_combine(graph, f, a, experts);
    }
}

extern "C" OrchestrationConfig resident_experts_config(const ChipTaskArgs &) {
    return {.expected_arg_count = 352 + 16};
}

extern "C" void resident_experts_entry(const ChipTaskArgs &root) {
    if (root.tensor_count() != 352 || root.scalar_count() != 16)
        throw std::invalid_argument("resident expert signature");
    ExpertInputs f{};
    f.resident = true;
    f.dispatch_group = root.scalar<unsigned>(root.scalar_count() - 1);
    if (f.dispatch_group >= 8) throw std::invalid_argument("FFN requires one group in 0..7");
    std::array<bool, 144> used{};
    for (unsigned r = 0; r < 120; ++r) {
        const unsigned core = (root.scalar<uint64_t>(r / 8) >> (8 * (r % 8))) & 255;
        if (core >= 144 || used[core]) throw std::invalid_argument("invalid resident expert owner");
        used[core] = true;
        f.expert_sites[r] = core;
        f.models[r] = root.tensor(r).ref();
        f.workspace[r] = root.tensor(120 + r).ref();
    }
    for (unsigned r = 0; r < 108; ++r)
        f.dispatch[r] = root.tensor(240 + r).ref();
    for (unsigned r = 0; r < 4; ++r)
        f.output[r] = root.tensor(348 + r).ref();
    dsv41::ffn::stage::submit_experts(entry_groups(), f, {});
}

extern "C" OrchestrationConfig preset_experts_config(const ChipTaskArgs &) {
    return {.expected_arg_count = PresetTensors + PresetScalars};
}

// The caller supplies dispatch data and counts directly, so only K244 uses the placement and group.
extern "C" void preset_experts_entry(const ChipTaskArgs &root) {
    if (root.tensor_count() != PresetTensors || root.scalar_count() != PresetScalars)
        throw std::invalid_argument("preset expert fields");

    // Capacity counts rows. Each result row occupies 10240 bytes.
    ExpertInputs f{};
    f.standalone = true;
    f.capacity = root.scalar<unsigned>(PresetScalars - 2);
    if (!f.capacity || f.capacity % 8 || f.capacity > UINT32_MAX / 10240 - 8)
        throw std::invalid_argument("FFN capacity");

    // Resolve distinct physical owners before the leaf checks their SRAM spans and defines the selected group.
    f.dispatch_group = root.scalar<unsigned>(root.scalar_count() - 1);
    if (f.dispatch_group >= 8) throw std::invalid_argument("FFN requires one group in 0..7");
    decode_preset(root, f);

    dsv41::ffn::Groups graph = entry_groups();
    dsv41::ffn::stage::submit_experts(graph, f, {});
}

// ── Argument Decoding ─────────────────

namespace {
void DraftBindings::decode_rank(const ChipTaskArgs &root, unsigned r) {
    cores[r] = unsigned((root.scalar<uint64_t>(r / 8) >> (8 * (r % 8))) & 255);
    // Each column has one UINT8 view per rank. Both offsets and extents are bytes.
    auto field = [&](unsigned slot, uint32_t offset, uint32_t size, uint32_t total) {
        const auto &v = root.tensor(slot * Ranks + r).ref();
        if (v.ndims != 1 || v.dtype != DataType::UINT8 || v.nbytes() != total || !v.is_contiguous)
            throw std::invalid_argument("Draft MoE invalid root slice");
        return v.view(&size, &offset);
    };

    // Columns 0..3 hold preallocated outputs, followed by two writable workspaces.
    selected[r] = field(0, 0, SelectedBytes, SelectedBytes + sizeof(Dispatch));
    dispatch[r] = field(0, SelectedBytes, sizeof(Dispatch), SelectedBytes + sizeof(Dispatch));
    packed[r] = root.tensor(Ranks + r).ref();
    hidden[r] = field(2, 0, 2 * HiddenBytes, 2 * HiddenBytes + 2 * XBytes);
    down[r] = field(2, 2 * HiddenBytes, 2 * XBytes, 2 * HiddenBytes + 2 * XBytes);
    x[r] = field(3, 0, 4 * XBytes, 4 * XBytes + 128);
    pre_mix[r] = field(3, 4 * XBytes, 128, 4 * XBytes + 128);
    gate_workspace[r] = root.tensor(4 * Ranks + r).ref();
    ffn_workspace[r] = root.tensor(5 * Ranks + r).ref();

    // Columns 6..11 are read-only. The up projection size varies with the rank's role.
    post_z[r] = root.tensor(6 * Ranks + r).ref();
    xffn[r] = root.tensor(7 * Ranks + r).ref();
    ffn_coeff[r] = root.tensor(8 * Ranks + r).ref();
    constexpr unsigned up = GateBytes + BiasBytes;
    const unsigned down_offset = up + up_bytes(r);
    const unsigned weights = down_offset + DownBytes;
    gate_w[r] = field(9, 0, GateBytes, weights);
    bias[r] = field(9, GateBytes, BiasBytes, weights);
    up_w[r] = field(9, up, up_bytes(r), weights);
    down_w[r] = field(9, down_offset, DownBytes, weights);
    external[r] = field(10, 0, 5280, 5280);
    constexpr auto remote_bytes = TopK * XBytes, ids = Tokens * TopK * 4;
    remote[r] = field(11, 0, remote_bytes, remote_bytes + ids);
    remote_ids[r] = field(11, remote_bytes, ids, remote_bytes + ids);
}

unsigned decode_experts(const ChipTaskArgs &root, ExpertInputs &f) {
    // Read-only models and writable workspaces use owner order. The xffn inputs use shard order.
    for (unsigned r = 0; r < Owners; ++r) {
        f.models[r] = root.tensor(r).ref();
        f.workspace[r] = root.tensor(Owners + r).ref();
    }
    for (unsigned r = 0; r < f.xffn.size(); ++r)
        f.xffn[r] = root.tensor(2 * Owners + r).ref();

    // The shared decoder checks the input tags of the remaining field references before gate submission.
    return dsv41::ffn::decode_fields(f, root, 2 * Owners + f.xffn.size());
}

void decode_combine(const ChipTaskArgs &root, unsigned first, Activation &a) {
    // Three read-only columns precede x, pre_mix, the landing buffers and the writable workspace.
    for (auto *column : {&a.post, &a.coeff, &a.remote, &a.x, &a.mix, &a.landing, &a.ws})
        for (auto &v : *column)
            v = root.tensor(first++).ref();
}

void decode_preset(const ChipTaskArgs &root, ExpertInputs &f) {
    std::array<bool, 144> seen{};
    // The 108 dispatch inputs precede the sparse count column and four writable results.
    constexpr unsigned DispatchStart = 2 * Owners;
    unsigned pos = DispatchStart + f.dispatch.size();
    for (unsigned r = 0; r < Owners; ++r) {
        const auto c = unsigned((root.scalar<uint64_t>(r / 8) >> (8 * (r % 8))) & 255);
        if (c >= seen.size() || seen[c]) throw std::invalid_argument("FFN duplicate core");
        seen[c] = true;
        f.placement[r] = c;
        f.models[r] = root.tensor(r).ref();
        f.workspace[r] = root.tensor(Owners + r).ref();
        if (dsv41::ffn::extra_counts(r)) f.preset_counts[r] = root.tensor(pos++).ref();
    }
    for (unsigned i = 0; i < f.dispatch.size(); ++i)
        f.dispatch[i] = root.tensor(DispatchStart + i).ref();
    for (auto &v : f.output)
        v = root.tensor(pos++).ref();
}
}  // namespace
