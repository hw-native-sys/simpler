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
using namespace dsv41::engram;
void decode(const ChipTaskArgs &, Fields &);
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
void groups(unsigned id, std::vector<wse::GroupEndpoint> members, bool canonical) {
    if (canonical) std::sort(members.begin(), members.end(), before);
    rt_define_wse_domain_group(id, std::move(members));
    if (rt_is_fatal()) throw std::runtime_error("group declaration failed");
}
}  // namespace

// ── Program Entries ───────────────────
extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &args) {
    return {.expected_arg_count = args.tensor_count() + args.scalar_count()};
}

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    Fields f;
    decode(args, f);
    orchestrate(groups, f, incoming(args));
}

// ── Argument Decoding ─────────────────

namespace {
void decode(const ChipTaskArgs &args, Fields &f) {
    if (args.tensor_count() != 424 || args.scalar_count() != 12) throw std::invalid_argument("invalid Engram entry");
    f.group = args.scalar<unsigned>(0);
    f.observe = args.scalar<unsigned>(1);
    for (unsigned r = 0; r < 80; ++r) {
        f.cores[r] = (args.scalar<uint64_t>(2 + r / 8) >> (8 * (r % 8))) & 255;
        f.x[r] = args.tensor(r).ref();
        f.y[r] = args.tensor(80 + r).ref();
        f.models[r] = args.tensor(160 + r).ref();
        f.workspace[r] = args.tensor(240 + r).ref();
    }
    decode_fields(f, args, 320);
}
}  // namespace
