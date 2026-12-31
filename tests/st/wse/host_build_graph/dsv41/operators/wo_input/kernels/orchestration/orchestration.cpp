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

// ── Entry Contracts ───────────────────

namespace {
using namespace dsv41;
using namespace dsv41::wo_input::stage;
// 64 mutable records, 64 scratch regions and 64 read-only rotations precede any FA roots.
Inputs decode(const ChipTaskArgs &args);
}  // namespace

// ── Program Entries ───────────────────

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &root) {
    return {.expected_arg_count = root.tensor_count() + root.scalar_count()};
}

extern "C" void field_entry(const ChipTaskArgs &root) { PackTask{decode(root)}.submit(); }

// ── Argument Decoding ─────────────────

namespace {
Inputs decode(const ChipTaskArgs &root) {
    if (unsigned(root.tensor_count()) < 192 || root.scalar_count() != 10)
        throw std::invalid_argument("invalid WO input root arguments");
    const unsigned attention = root.scalar<unsigned>(0);
    const uint64_t remote_mask = root.scalar<uint64_t>(1);
    if (unsigned(root.tensor_count()) != 192 + attention || (attention != 0 && attention != 1 && attention != 16))
        throw std::invalid_argument("invalid WO input attention or flag arguments");

    Inputs in{};
    in.remote_mask = remote_mask;
    for (unsigned i = 0; i < 64; ++i) {
        in.cores[i] = (root.scalar<uint64_t>(2 + i / 8) >> (8 * (i % 8))) & 255;
        in.io[i] = root.tensor(i).ref();
        in.workspace[i] = root.tensor(64 + i).ref();
        in.rotation[i] = root.tensor(128 + i).ref();
    }
    for (unsigned i = 0; i < attention; ++i)
        in.fa.push_back(root.tensor(192 + i).ref());
    return in;
}
}  // namespace
