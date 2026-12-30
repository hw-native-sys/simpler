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
using namespace dsv41::hc_qa;
void decode_fields(const ChipTaskArgs &args, dsv41::hc_qa::Fields &fields);
}  // namespace

namespace {
Tasks incoming(const ChipTaskArgs &root) {
    Tasks deps;
    for (unsigned i = 0; i < root.explicit_dep_count(); ++i)
        deps.push_back(root.explicit_dep(i));
    return deps;
}
bool before(const wse::GroupEndpoint &a, const wse::GroupEndpoint &b) {
    return std::tie(a.device_id, a.core_id, a.pe_id) < std::tie(b.device_id, b.core_id, b.pe_id);
}
}  // namespace

// ── Program Entries ───────────────────

// Both registrations bind application tensors only. Host signatures declare access rights.
extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &args) {
    return {.expected_arg_count = args.tensor_count() + args.scalar_count()};
}

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    using namespace dsv41;
    if (args.scalar_count() != 13 || args.tensor_count() != 320) throw std::invalid_argument("invalid HC QA arguments");
    std::map<unsigned, std::vector<wse::GroupEndpoint>> declared;
    auto groups = [&](unsigned id, std::vector<wse::GroupEndpoint> members, bool canonical) {
        if (canonical) std::sort(members.begin(), members.end(), before);
        auto &previous = declared[id];
        if (previous.size() == members.size() &&
            std::equal(previous.begin(), previous.end(), members.begin(), [](const auto &a, const auto &b) {
                return !before(a, b) && !before(b, a);
            }))
            return;
        rt_define_wse_domain_group(id, members);
        if (rt_is_fatal()) throw std::runtime_error("group declaration failed");
        previous = std::move(members);
    };
    hc_qa::Fields fields{};
    decode_fields(args, fields);
    const auto ready = hc_qa::orchestrate_norm(groups, fields, incoming(args));
    hc_qa::orchestrate_projection(groups, fields, ready);
}

// ── Argument Decoding ─────────────────

namespace {
void decode_fields(const ChipTaskArgs &args, dsv41::hc_qa::Fields &fields) {
    using namespace dsv41;
    // Group, FP32 epsilon bits and resident mask precede ten packed core words.
    fields.group = args.scalar<unsigned>(0);
    fields.epsilon = args.scalar<unsigned>(1);
    fields.mask = args.scalar<unsigned>(2);
    // Only frames are writable. The leaf checks local ranges and resolves borrowed inputs before submission.
    for (unsigned r = 0; r < 80; ++r) {
        fields.cores[r] = physical_core_id(args, 3, r, interleaved_owner(r));
        fields.frame[r] = args.tensor(r).ref();
        fields.weights[r] = args.tensor(80 + r).ref();
        fields.x[r] = args.tensor(160 + r).ref();
        fields.pre_mix[r] = args.tensor(240 + r).ref();
    }
}
}  // namespace
