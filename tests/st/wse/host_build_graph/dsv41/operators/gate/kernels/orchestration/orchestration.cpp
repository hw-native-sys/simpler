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
#include <tuple>
#include "orchestration.h"

// ── Entry Contracts ───────────────────

namespace {
using dsv41::gate::stage::Fields;
constexpr unsigned GateTensors = 406;
constexpr unsigned LocalScalars = 15 + 1;
constexpr unsigned ResidentScalars = LocalScalars + 10;
void decode_gate(const ChipTaskArgs &root, Fields &f);
}  // namespace

// ── Program Entries ───────────────────

// Both registrations use caller-owned storage with no injected graph pool.
extern "C" OrchestrationConfig gate_fields_config(const ChipTaskArgs &root) {
    return {
        .expected_arg_count = GateTensors + (root.scalar_count() == ResidentScalars ? ResidentScalars : LocalScalars)
    };
}

extern "C" void gate_fields_entry(const ChipTaskArgs &root) {
    if (root.tensor_count() != GateTensors ||
        (root.scalar_count() != LocalScalars && root.scalar_count() != ResidentScalars))
        throw std::invalid_argument("Gate fields");

    Fields f{};
    f.standalone = true;
    decode_gate(root, f);

    // K238 checks all owner spans and installs the two distinct groups before its only submission.
    auto graph = [](uint32_t id, std::vector<wse::GroupEndpoint> members, bool canonical) {
        if (canonical)
            std::sort(members.begin(), members.end(), [](const auto &a, const auto &b) {
                return std::tie(a.device_id, a.core_id, a.pe_id) < std::tie(b.device_id, b.core_id, b.pe_id);
            });
        rt_define_wse_domain_group(id, std::move(members));
        if (rt_is_fatal()) throw std::runtime_error("Gate group declaration failed");
    };
    std::vector<TaskId> ready;
    for (uint32_t i = 0; i < root.explicit_dep_count(); ++i)
        ready.push_back(root.explicit_dep(i));
    dsv41::gate::stage::orchestrate(graph, f, ready);
}

// ── Argument Decoding ─────────────────

namespace {
void decode_gate(const ChipTaskArgs &root, Fields &f) {
    // Registration fixes access rights. Bound roots appear as INPUT references, including writable storage.
    auto field = [&](unsigned index, unsigned rows = 0, unsigned width = 0) {
        if (root.tag(index) != TensorArgType::INPUT) throw std::invalid_argument("Gate field direction");
        const auto &v = root.tensor(index).ref();
        if (rows ? (v.ndims != 2 || v.shapes[0] != rows || v.shapes[1] != width) : v.ndims != 1)
            throw std::invalid_argument("Gate field shape");
        return v;
    };

    const auto groups = root.scalar<uint64_t>(root.scalar_count() - 1);
    if (groups >= 64) throw std::invalid_argument("Gate group encoding");
    f.score_group = groups % 8;
    f.dispatch_group = groups / 8;

    auto core = [&](unsigned i) {
        return unsigned((root.scalar<uint64_t>(i / 8) >> (8 * (i % 8))) & 255u);
    };
    // Eight physical core IDs per scalar. Standalone score shards follow the first 80 owners.
    for (unsigned i = 0; i < 120; ++i) {
        f.placement[i] = core(i);
        f.workspace[i] = field(i);
    }
    std::array<unsigned, 80> sources{};
    if (root.scalar_count() == ResidentScalars) {
        for (unsigned i = 0; i < 80; ++i)
            sources[i] = core(120 + i);
        f.place_scores(sources);
    }
    for (unsigned b = 0; b < 120; ++b)
        if (f.score(b) < 80) f.models[b] = field(120 + f.score(b));
    for (unsigned i = 0; i < 80; ++i) {
        f.xffn[i] = field(200 + i);
    }

    // Row widths are bytes. Only the first two routed slots have remote code and scale columns.
    f.requests[0] = field(280, 2, 8);
    f.requests[1] = field(281, 1, 5120);
    f.requests[2] = field(282, 1, 160);
    f.requests[3] = field(283, 2, 8);
    f.requests[4] = field(284, 2, 5120);
    f.requests[5] = field(285, 2, 160);
    f.requests[6] = field(286, 1, 8);

    // Outputs occupy 287..369. Shared dispatch at 370..405 retains host counts and row maps.
    unsigned pos = 287;
    for (auto &v : f.selection)
        v = field(pos++);
    for (auto &v : f.pair)
        v = field(pos++);
    for (auto &v : f.dispatch)
        v = field(pos++);
}
}  // namespace
