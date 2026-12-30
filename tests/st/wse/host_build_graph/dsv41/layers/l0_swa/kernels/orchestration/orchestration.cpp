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
#include <algorithm>
#include <map>
#include <memory>
#include <tuple>

// ── Entry Contracts ───────────────────

namespace {
using namespace dsv41;
using namespace dsv41::l0_swa;

constexpr mla_prolog::Columns FrontColumns{{0, 280, 360, 480, 560, 624, 664, 1424}, 400, 1264, 1344, 200, 696, 736};

void decode_layer(const ChipTaskArgs &root, Fields &fields, bool active);
}  // namespace

// ── Program Entries ───────────────────

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &root) {
    has_engram(root);
    return {.expected_arg_count = root.tensor_count()};
}

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &root) {
    const bool active = has_engram(root);
    auto fields = std::make_unique<Fields>();
    decode_layer(root, *fields, active);
    // A domain can be reused only with the same ordered membership in this invocation.
    std::map<uint32_t, std::vector<wse::GroupEndpoint>> groups;
    const Groups graph = [&](uint32_t id, std::vector<wse::GroupEndpoint> members, bool canonical) {
        const auto key = [](const auto &ep) {
            return std::make_tuple(ep.device_id, ep.core_id, ep.pe_id);
        };
        if (canonical)
            std::sort(members.begin(), members.end(), [&](const auto &a, const auto &b) {
                return key(a) < key(b);
            });
        const auto old = groups.find(id);
        if (old != groups.end() && std::equal(
                                       members.begin(), members.end(), old->second.begin(), old->second.end(),
                                       [&](const auto &a, const auto &b) {
                                           return key(a) == key(b);
                                       }
                                   ))
            return;
        if (!rt_is_fatal()) rt_define_wse_domain_group(id, members);
        if (rt_is_fatal()) throw std::runtime_error("SWA group definition failed");
        groups[id] = std::move(members);
    };

    Tasks incoming;
    for (uint32_t i = 0; i < root.explicit_dep_count(); ++i)
        incoming.push_back(root.explicit_dep(i));
    std::sort(incoming.begin(), incoming.end());
    incoming.erase(std::unique(incoming.begin(), incoming.end()), incoming.end());
    orchestrate(graph, *fields, incoming, active);
}

// ── Argument Decoding ─────────────────

namespace {
void bind_segments(const ChipTaskArgs &root, Fields &fields, bool active) {
    auto &[front, fa, tail, lookup] = fields;
    // WO uses physical Core ordinals. Expert rank b takes its slices from the same owner.
    auto &[wo, experts] = tail;
    std::array<bool, Cores> used{};
    for (unsigned b = 0; b < Cores; ++b) {
        const auto core = ffn::expert_core(b);
        const unsigned o = 30 * (core / 36) + core % 36;
        if (o >= Cores || 36 * (o / 30) + o % 30 != core || used[o])
            throw std::invalid_argument("invalid SWA expert placement");
        used[o] = true;
        CoreSegments model(root.tensor(Models + o).ref(), core);
        CoreSegments ws(root.tensor(Workspace + o).ref(), core);
        model.take(front.models[o], mla_prolog::weight_bytes(o, mla_prolog::Swa));
        ws.take(front.workspace[o], mla_prolog::workspace_bytes(o));
        model.take(fa.models[o], sparse_attn::weight_bytes(o));
        ws.take(fa.workspace[o], sparse_attn::workspace_bytes(o));
        model.take(wo.models[o], hc_ffn::weight_bytes(wo, o));
        ws.take(wo.workspace[o], hc_ffn::workspace_bytes(wo, o));
        model.take(experts.models[b], ffn::weight_bytes(experts, b));
        ws.take(experts.workspace[b], ffn::workspace_bytes(experts, b));
        if (active && o % 30 < 20) {
            const unsigned r = 4 * (o % 30) + o / 30;
            model.take(lookup.models[r], engram::weight_bytes(o));
            ws.take(lookup.workspace[r], engram::workspace_bytes(o));
        }
        model.finish();
        ws.finish();
    }
}

void decode_layer(const ChipTaskArgs &root, Fields &fields, bool active) {
    auto &[front, fa, tail, lookup] = fields;
    const bool remapped = root.tensor_count() == Lookup + 1;
    mla_prolog::decode_fields(front, root, FrontColumns, mla_prolog::Swa, remapped);
    sparse_attn::decode_swa(fa, root, Attention, Lookup - Attention);
    fa.publication = 1;

    tail.wo.pack_cores = front.pack_cores;
    tail.wo.local_packets = false;
    tail.wo.projection_group = 5;
    tail.wo.hc_group = 6;
    tail.experts.dispatch_group = 4;
    ffn::decode_tail(tail, root, OutputChain, Experts);
    tail.experts.score_group = 3;
    if (remapped) {
        ffn::remap_swa(tail);
        CoreSegments extra(root.tensor(Lookup).ref(), 143);
        extra.take(tail.wo.extra_workspace, 65536);
        extra.finish();
    }
    bind_segments(root, fields, active);

    // An active lookup publishes the residual into the HC frame before K201 reads it.
    if (active) {
        engram::decode_fields(lookup, root, Lookup);
        lookup.group = 2;
        for (unsigned r = 0; r < 80; ++r) {
            lookup.x[r] = front.hc.x[r];
            lookup.y[r] = front.hc.frame[r].slice(0, 0, 4096);
            front.hc.x[r] = front.residual[r] = lookup.y[r];
        }
    }
}
}  // namespace
