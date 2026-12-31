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
using namespace dsv41::mla_prolog;
constexpr Columns Standalone{{0, 160, 240, 360, 440, 504, 544, 840}, 280, 680, 760, 80, 576, 616};
void decode(const ChipTaskArgs &, MlaInputs &);
}  // namespace

// ── Program Entries ───────────────────
extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &args) {
    return {.expected_arg_count = args.tensor_count() + args.scalar_count()};
}

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    auto fields = std::make_unique<MlaInputs>();
    decode(args, *fields);
    orchestrate(*fields);
}

// ── Argument Decoding ─────────────────

namespace {
void decode(const ChipTaskArgs &args, MlaInputs &f) {
    if (args.tensor_count() != 1176 || args.scalar_count() != 18) throw std::invalid_argument("invalid MLA entry");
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
        d.query[r] = region_owner(r % 4, f.hc.cores[r] % 30);
    for (unsigned r = 0; r < 40; ++r)
        d.kv[r] = region_owner(r % 4, window_cache::physical_core_id(args, 13, r, interleaved_owner(r) + 20) % 30);
    decode_fields(f, args, Standalone, Custom);
    for (unsigned o = 0; o < 120; ++o) {
        f.models[o] = args.tensor(936 + o).ref();
        f.workspace[o] = args.tensor(1056 + o).ref();
    }
}
}  // namespace
