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
using namespace dsv41::c2_reuse;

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
    orchestrate_reuse(graph, *fields, root.tensor(Pool).ref(), ready);
}

// ── Argument Decoding ─────────────────

namespace {
void bind_segments(const ChipTaskArgs &root, Fields &fields) {
    std::array<unsigned, Cores> ranks{};
    ranks.fill(Cores);
    for (unsigned b = 0; b < Cores; ++b) {
        const auto core = ffn::expert_core(b);
        const unsigned owner = 30 * (core / 36) + core % 36;
        if (owner >= Cores || (36 * (owner / 30) + owner % 30) != core || ranks[owner] != Cores)
            throw std::invalid_argument("invalid C2 Reuse expert placement");
        ranks[owner] = b;
    }

    auto &[front, fa, tail] = fields;
    // WO uses physical Core ordinals. Expert rank b takes its slices from the same owner.
    auto &[wo, experts] = tail;
    for (unsigned o = 0; o < Cores; ++o) {
        const unsigned b = ranks[o];
        CoreSegments model(root.tensor(Models + o).ref(), (36 * (o / 30) + o % 30));
        model.take(front.models[o], mla_prolog::weight_bytes(o));
        model.take(fa.models[o], sparse_attn::weight_bytes(o));
        model.take(wo.models[o], hc_ffn::weight_bytes(wo, o));
        model.take(experts.models[b], ffn::weight_bytes(experts, b));
        model.finish();

        CoreSegments ws(root.tensor(Workspace + o).ref(), (36 * (o / 30) + o % 30));
        ws.take(front.workspace[o], mla_prolog::workspace_bytes(o));
        ws.take(fa.workspace[o], sparse_attn::workspace_bytes(o));
        ws.take(wo.workspace[o], hc_ffn::workspace_bytes(wo, o));
        ws.take(experts.workspace[b], ffn::workspace_bytes(experts, b));
        ws.finish();
    }
}

void decode_layer(const ChipTaskArgs &root, Fields &fields, Signature spec) {
    auto &[front, fa, tail] = fields;
    mla_prolog::decode_fields(front, root, FrontColumns);

    // Four borrowed UINT32 main tables precede the resident U8 pages and headers.
    if (spec.resident) {
        for (unsigned i = spec.pages() - 4; i < spec.pages(); ++i) {
            const auto &table = root.tensor(i).ref();
            if (table.dtype != DataType::UINT32 || table.ndims != 1 || table.strides[0] != 1 ||
                table.shapes[0] != (spec.lanes() == 1 ? 2 : 512))
                throw std::invalid_argument("invalid C2 Reuse main page table");
        }
    }
    const auto source = spec.cross    ? sparse_attn::Source::Roots :
                        spec.resident ? sparse_attn::Source::Resident :
                                        sparse_attn::Source::Cpu;
    sparse_attn::decode_fields(
        fa, root, sparse_attn::FaRange{Attention, spec.pages(), spec.tensors(), spec.lanes(), source}
    );

    // Both tail ranges use the layer deployment. MLA fixes K26 placement before segment sizing.
    tail.wo.pack_cores = front.pack_cores;
    tail.wo.projection_group = 6;
    tail.wo.hc_group = 5;
    tail.experts.dispatch_group = 4;
    ffn::decode_tail(tail, root, OutputChain, Experts);
    bind_segments(root, fields);
}
}  // namespace
