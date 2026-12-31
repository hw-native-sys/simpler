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
using namespace dsv41::hc_ffn::stage;
// Weights, scratch, activation triples and three result arrays use the same 80-rank order.
constexpr unsigned Tensors = 8 * Owners;
Inputs decode(const ChipTaskArgs &args);
}  // namespace

// ── Program Entries ───────────────────

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &args) {
    return {.expected_arg_count = args.tensor_count() + args.scalar_count()};
}

extern "C" void field_entry(const ChipTaskArgs &args) { submit_hc(decode(args)); }

// ── Argument Decoding ─────────────────

namespace {
Inputs decode(const ChipTaskArgs &args) {
    if (args.tensor_count() != Tensors || args.scalar_count() != Owners)
        throw std::invalid_argument("invalid HC FFN arguments");
    Inputs in{};
    auto &[post_z, xffn, ffn_coeff] = in.results;
    for (unsigned rank = 0; rank < Owners; ++rank) {
        in.weights[rank] = args.tensor(rank).ref();
        in.workspace[rank] = args.tensor(Owners + rank).ref();
        for (unsigned field = 0; field < 3; ++field)
            in.activations[rank][field] = args.tensor(2 * Owners + 3 * rank + field).ref();
        in.placement[rank] = args.scalar<uint64_t>(rank);
        post_z[rank] = args.tensor(5 * Owners + rank).ref();
        xffn[rank] = args.tensor(6 * Owners + rank).ref();
        ffn_coeff[rank] = args.tensor(7 * Owners + rank).ref();
    }
    return in;
}
}  // namespace
