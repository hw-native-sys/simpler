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
using namespace dsv41::mla_prolog;
constexpr Columns Standalone{{0, 160, 240, 360, 440, 504, 544, 840}, 280, 680, 760, 80, 576, 616};
void decode(const ChipTaskArgs &, MlaInputs &);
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
extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &args) {
    return {.expected_arg_count = args.tensor_count() + args.scalar_count()};
}

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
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
    auto fields = std::make_unique<MlaInputs>();
    decode(args, *fields);
    orchestrate(groups, *fields, incoming(args));
}

// ── Argument Decoding ─────────────────

namespace {
void decode(const ChipTaskArgs &args, MlaInputs &f) {
    if (args.tensor_count() != 1176 || args.scalar_count() != 20) throw std::invalid_argument("invalid MLA entry");
    configure(f, Swa);
    auto &d = f.w.deployment;
    f.w.compensated = args.scalar<unsigned>(0);
    f.hc.epsilon = args.scalar<unsigned>(1);
    auto bits = args.scalar<unsigned>(2);
    std::memcpy(&f.w.epsilon, &bits, sizeof(bits));
    for (unsigned r = 0; r < 80; ++r) {
        const auto core = window_cache::physical_core_id(args, 3, r, interleaved_owner(r));
        f.hc.cores[r] = f.w.cores[r] = core;
    }
    for (unsigned r = 0; r < 64; ++r)
        d.query[r] = region_owner(r % 4, f.hc.cores[r] % 36);
    for (unsigned r = 0; r < 40; ++r)
        d.kv[r] = region_owner(r % 4, window_cache::physical_core_id(args, 13, r, interleaved_owner(r) + 20) % 36);
    f.hc.group = args.scalar<unsigned>(18);
    f.w.kv_group = args.scalar<unsigned>(19);
    decode_fields(f, args, Standalone, Custom);
    for (unsigned o = 0; o < 120; ++o) {
        f.models[o] = args.tensor(936 + o).ref();
        f.workspace[o] = args.tensor(1056 + o).ref();
    }
}
}  // namespace
