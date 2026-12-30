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
#include <memory>

// ── Entry Contracts ───────────────────

namespace {
using namespace dsv41;
using namespace dsv41::c1_full;
void decode_layer(const ChipTaskArgs &root, Fields &fields, Signature spec);
}  // namespace

// ── Program Entries ───────────────────

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &root) {
    return {.expected_arg_count = signature(root).arguments()};
}

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &root) {
    const auto spec = signature(root);
    auto fields = std::make_unique<Fields>();
    decode_layer(root, *fields, spec);
    std::map<uint32_t, std::vector<wse::GroupEndpoint>> groups;
    const c1::Groups graph = [&](uint32_t id, const std::vector<wse::GroupEndpoint> &members, bool canonical) {
        c1::define_group(groups, id, members, canonical);
    };
    c1::Tasks ready;
    for (uint32_t i = 0; i < root.explicit_dep_count(); ++i)
        ready.push_back(root.explicit_dep(i));
    orchestrate(graph, *fields, ready);
}

// ── Argument Decoding ─────────────────

namespace {
using namespace dsv41::c1;

constexpr mla_prolog::Columns FrontColumns{{0, 280, 361, 481, 561, 625, 665, 1425}, 401, 1265, 1345, 200, 697, 737};

void decode_layer(const ChipTaskArgs &root, Fields &fields, Signature spec) {
    auto &[front, cache, index, scan, fa, tail] = fields;
    mla_prolog::decode_fields(front, root, FrontColumns);
    index.query_cores = front.query_cores;
    indexer_qw::decode_c1(index, root, Index, spec.split - Index, spec.start, false);
    indexer_qw::decode_transform(index, root, spec.tensors, spec.matrices, spec.transform, true);
    retrieval::decode_c1(scan, root, spec.scan, spec.tensors - spec.scan, spec.start, false);
    cache.pool = root.tensor(Pool).ref();
    cache.transform = spec.transform;
    if (spec.transform == 2) cache.ht = index.ht[0];
    if (c1_compressor::decode_fields(cache, root, spec.split, spec.start) != spec.attention)
        throw std::invalid_argument("invalid C1 cache range");
    sparse_attn::decode_c1(
        fa, root, spec.attention, spec.scan - spec.attention, spec.start, sparse_attn::Source::Scan, true
    );

    // The independent layer terminates at LocalExperts.
    tail.wo.pack_cores = front.pack_cores;
    tail.wo.projection_group = 6;
    tail.wo.hc_group = 5;
    tail.experts.dispatch_group = 4;
    ffn::decode_tail(tail, root, OutputChain, Experts);
    auto &[wo, experts] = tail;

    // The physical owner's read-only and writable columns have independent cursors.
    std::array<bool, 120> used{};
    for (unsigned b = 0; b < 120; ++b) {
        const auto core = ffn::expert_core(b);
        const unsigned o = 30 * (core / 36) + core % 36;
        if (o >= 120 || core % 36 >= 30 || used[o]) throw std::invalid_argument("invalid C1 expert placement");
        used[o] = true;
        CoreSegments model(root.tensor(Models + o).ref(), core);
        CoreSegments ws(root.tensor(Workspace + o).ref(), core);
        model.take(front.models[o], mla_prolog::weight_bytes(o));
        ws.take(front.workspace[o], mla_prolog::workspace_bytes(o));
        model.take(cache.models[o], c1_compressor::weight_bytes(o, cache.transform));
        ws.take(cache.workspace[o], c1_compressor::workspace_bytes(o, cache.transform));
        model.take(index.models[o], indexer_qw::weight_bytes(index, o));
        ws.take(index.workspace[o], indexer_qw::workspace_bytes(index, o));
        ws.take(scan.workspace[o], retrieval::c1::workspace_bytes(o, spec.start, false));
        model.take(fa.models[o], sparse_attn::weight_bytes(o));
        ws.take(fa.workspace[o], sparse_attn::workspace_bytes(o));
        model.take(wo.models[o], hc_ffn::weight_bytes(wo, o));
        ws.take(wo.workspace[o], hc_ffn::workspace_bytes(wo, o));
        model.take(experts.models[b], ffn::weight_bytes(b));
        ws.take(experts.workspace[b], ffn::workspace_bytes(b));
        model.finish();
        ws.finish();
    }
}
}  // namespace
