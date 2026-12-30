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
using namespace dsv41::window_qkv;
struct Projection {
    Fields fields;
    std::array<Tensor, 64> qr;
    std::array<Tensor, 40> hidden;
};
void decode(const ChipTaskArgs &, Projection &);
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
    auto f = std::make_unique<Projection>();
    decode(args, *f);
    const auto deps = incoming(args);
    project_query(groups, f->fields, f->qr, deps);
    project_kv(groups, f->fields, f->hidden, deps);
}

// ── Argument Decoding ─────────────────

namespace {
void decode(const ChipTaskArgs &args, Projection &p) {
    if (args.tensor_count() != 376 || args.scalar_count() != 15) throw std::invalid_argument("invalid QKV entry");
    auto &f = p.fields;
    f.separate = true;
    f.compensated = args.scalar<unsigned>(0);
    f.kv_group = args.scalar<unsigned>(1);
    auto &d = f.deployment;
    for (unsigned r = 0; r < 64; ++r) {
        d.cores[d.query[r]] = window_cache::physical_core_id(args, 2, r, d.query[r]);
        f.query[d.query_index(r)] = args.tensor(r).ref();
        p.qr[r] = args.tensor(104 + r).ref();
        f.query_weight[r] = args.tensor(168 + r).ref();
        f.rotation[d.rotation_index(r)] = args.tensor(232 + r).ref();
    }
    for (unsigned r = 0; r < 40; ++r) {
        d.cores[d.kv[r]] = window_cache::physical_core_id(args, 2, 64 + r, d.kv[r]);
        f.kv[d.kv_index(r)] = args.tensor(64 + r).ref();
        p.hidden[r] = args.tensor(296 + r).ref();
        f.kv_weight[r] = args.tensor(336 + r).ref();
    }
}
}  // namespace
