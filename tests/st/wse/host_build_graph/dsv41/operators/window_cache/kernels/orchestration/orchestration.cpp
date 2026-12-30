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
using namespace dsv41::window_cache;
struct Update {
    Fields fields;
    std::array<Tensor, 32> sums, rotations, gamma;
};
void decode(const ChipTaskArgs &, Update &);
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
    auto f = std::make_unique<Update>();
    decode(args, *f);
    const auto ready = compute(f->fields, f->sums, f->rotations, f->gamma, incoming(args));
    replicate(groups, f->fields, ready);
}

// ── Argument Decoding ─────────────────

namespace {
void decode(const ChipTaskArgs &args, Update &u) {
    if (args.tensor_count() != 448 || args.scalar_count() != 18) throw std::invalid_argument("invalid cache entry");
    auto &f = u.fields;
    f.replica_group = args.scalar<unsigned>(0);
    const auto bits = args.scalar<unsigned>(1);
    std::memcpy(&f.epsilon, &bits, sizeof(bits));
    f.valid_rows = args.scalar<unsigned>(2);
    for (unsigned i = 0; i < 120; ++i) {
        f.deployment.cores[i] = physical_core_id(args, 3, i, i);
        f.workspace[i] = args.tensor(112 + i).ref();
    }
    for (unsigned j = 0; j < 80; ++j) {
        f.window[j] = args.tensor(32 + j).ref();
        f.slots[j] = args.tensor(328 + j).ref();
    }
    for (unsigned i = 0; i < 40; ++i)
        f.mask[i] = args.tensor(408 + i).ref();
    for (unsigned r = 0; r < 32; ++r) {
        f.shard[f.deployment.shard_index(r)] = args.tensor(r).ref();
        u.sums[r] = args.tensor(232 + r).ref();
        u.rotations[r] = args.tensor(264 + r).ref();
        u.gamma[r] = args.tensor(296 + r).ref();
    }
}
}  // namespace
