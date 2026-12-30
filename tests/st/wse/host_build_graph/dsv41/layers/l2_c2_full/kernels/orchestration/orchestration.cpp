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
#include <map>
#include <tuple>

// ── Entry Contracts ───────────────────

namespace {
using namespace dsv41;
using namespace dsv41::l2_c2_full;

// The column starts belong to this layer signature. The GM pool separates slots and gather masks.
constexpr mla_prolog::Columns FrontColumns{{0, 280, 361, 481, 561, 625, 665, 1425}, 401, 1265, 1345, 200, 697, 737};

void decode_layer(const ChipTaskArgs &root, Fields &fields, Signature spec);
}  // namespace

// ── Program Entries ───────────────────

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &root) {
    return {.expected_arg_count = static_cast<int>(signature(root).tensors())};
}

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &root) {
    // Validate application tensors before graph submission. Runtime pools are outside the signature.
    const auto spec = signature(root);
    auto fields = std::make_unique<Fields>();
    decode_layer(root, *fields, spec);

    // Each group is local to this entry. Preserve ordered endpoints unless the stage requests canonical order.
    std::map<uint32_t, std::vector<wse::GroupEndpoint>> groups;
    Groups graph = [&](uint32_t id, std::vector<wse::GroupEndpoint> members, bool canonical) {
        auto key = [](const auto &p) {
            return std::make_tuple(p.device_id, p.core_id, p.pe_id);
        };
        if (canonical)
            std::sort(members.begin(), members.end(), [&](const auto &a, const auto &b) {
                return key(a) < key(b);
            });
        auto it = groups.find(id);
        if (it != groups.end() && std::equal(
                                      members.begin(), members.end(), it->second.begin(), it->second.end(),
                                      [&](const auto &a, const auto &b) {
                                          return key(a) == key(b);
                                      }
                                  ))
            return;
        rt_define_wse_domain_group(id, members);
        if (rt_is_fatal()) throw std::runtime_error("C2 group declaration failed");
        groups[id] = std::move(members);
    };
    Tasks ready;
    for (uint32_t i = 0; i < root.explicit_dep_count(); ++i)
        ready.push_back(root.explicit_dep(i));
    std::sort(ready.begin(), ready.end());
    ready.erase(std::unique(ready.begin(), ready.end()), ready.end());
    if (spec.engram) ready = engram::orchestrate(graph, fields->lookup, ready);
    orchestrate_full(graph, *fields, ready);
}

// ── Argument Decoding ─────────────────

namespace {
void bind_segments(const ChipTaskArgs &root, Fields &fields, Signature spec) {
    auto &[front, cache, index, scan, fa, tail, lookup] = fields;
    // WO uses physical Core ordinals. Expert rank b takes its slices from the same owner.
    auto &[wo, experts] = tail;
    std::array<bool, Cores> used{};
    for (unsigned b = 0; b < Cores; ++b) {
        const auto core = ffn::expert_core(b);
        const unsigned o = 30 * (core / 36) + core % 36;
        if (o >= Cores || (36 * (o / 30) + o % 30) != core || used[o])
            throw std::invalid_argument("invalid C2 expert placement");
        used[o] = true;
        CoreSegments model(root.tensor(Models + o).ref(), core);
        CoreSegments ws(root.tensor(Workspace + o).ref(), core);
        model.take(front.models[o], mla_prolog::weight_bytes(o));
        ws.take(front.workspace[o], mla_prolog::workspace_bytes(o));
        model.take(cache.models[o], c2_compressor::weight_bytes(o, spec.large()));
        ws.take(cache.workspace[o], c2_compressor::workspace_bytes(o, spec.large()));
        model.take(index.models[o], indexer_qw::weight_bytes(index, o));
        ws.take(index.workspace[o], indexer_qw::workspace_bytes(index, o));
        // On a pinned stripe the cache server remains on Core 0. Scan and FA execute on Core 143.
        if (spec.remapped && o == 0) {
            ws.take(scan.server0, 24576);
        } else {
            ws.take(
                scan.workspace[o],
                spec.remapped ? retrieval::remap_workspace_bytes(o) : retrieval::workspace_bytes(o, spec.start)
            );
            model.take(fa.models[o], sparse_attn::weight_bytes(o));
            ws.take(fa.workspace[o], sparse_attn::workspace_bytes(o));
        }
        model.take(wo.models[o], hc_ffn::weight_bytes(wo, o));
        ws.take(wo.workspace[o], hc_ffn::workspace_bytes(wo, o));
        model.take(experts.models[b], ffn::weight_bytes(experts, b));
        ws.take(experts.workspace[b], ffn::workspace_bytes(experts, b));
        if (spec.engram && o % 30 < 20) {
            const unsigned r = 4 * (o % 30) + o / 30;
            model.take(lookup.models[r], engram::weight_bytes(o));
            ws.take(lookup.workspace[r], engram::workspace_bytes(o));
        }
        model.finish();
        ws.finish();
    }
    if (spec.remapped) {
        CoreSegments ws(root.tensor(spec.scan_end()).ref(), 143);
        CoreSegments model(root.tensor(spec.scan_end() + 1).ref(), 143);
        ws.take(scan.workspace[0], retrieval::remap_workspace_bytes(0));
        model.take(fa.models[0], sparse_attn::weight_bytes(0));
        ws.take(fa.workspace[0], sparse_attn::workspace_bytes(0));
        model.take(experts.extra_model, ffn::weight_bytes(experts, 120));
        ws.take(experts.extra_workspace, ffn::workspace_bytes(experts, 120));
        model.finish();
        ws.finish();
    }
}

void decode_layer(const ChipTaskArgs &root, Fields &fields, Signature spec) {
    auto &[front, cache, index, scan, fa, tail, lookup] = fields;
    mla_prolog::decode_fields(front, root, FrontColumns, mla_prolog::C2, spec.remapped, spec.remapped);
    cache.pool = root.tensor(Pool).ref();
    if (c2_compressor::decode_fields(cache, root, spec.cache(), spec.large(), spec.start) != spec.attention())
        throw std::invalid_argument("invalid C2 cache field count");
    index.query_cores = front.query_cores;
    indexer_qw::decode_fields(index, root, Index, spec.start != 1, spec.remapped, spec.start);

    // Scan owns the U8 page and selection columns up to the optional L14 lookup.
    scan.start = fa.start = spec.start;
    scan.remapped = spec.remapped;
    if (spec.remapped) {
        fa.remapped = true;
        fa.cores[0] = 143;
        ffn::remap_gate(tail.experts);
    }
    retrieval::decode_fields(scan, root, spec.scan(), spec.scan_count(), spec.start != 1);
    sparse_attn::decode_fields(
        fa, root,
        sparse_attn::FaRange{
            spec.attention(), spec.attention() + 192, spec.scan(), spec.lanes(), sparse_attn::Source::Scan
        }
    );

    // Both tail ranges use the layer deployment. MLA fixes K26 placement before segment sizing.
    tail.wo.pack_cores = front.pack_cores;
    tail.wo.projection_group = 6;
    tail.wo.hc_group = 5;
    tail.experts.dispatch_group = 4;
    ffn::decode_tail(tail, root, OutputChain, Experts);
    bind_segments(root, fields, spec);

    // L14 delivers the same lookup result to MLA and the tail residual.
    if (spec.engram) {
        engram::decode_fields(lookup, root, spec.scan_end());
        lookup.group = 3;
        for (unsigned r = 0; r < 80; ++r) {
            lookup.x[r] = front.hc.x[r];
            lookup.y[r] = front.hc.frame[r].slice(0, 0, 4096);
            front.hc.x[r] = front.residual[r] = lookup.y[r];
        }
    }
}
}  // namespace
