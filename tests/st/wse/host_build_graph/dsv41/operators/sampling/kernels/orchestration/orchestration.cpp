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

using namespace dsv41;
constexpr unsigned Tensors = 2 * sampling::Ranks + 1;
constexpr unsigned Scalars = sampling::Ranks / 8;

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) {
    return {.expected_arg_count = Tensors + Scalars};
}

// ── Program Entries ───────────────────

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &root) {
    if (root.tensor_count() != Tensors || root.scalar_count() != Scalars)
        throw std::invalid_argument("invalid Sampling arguments");

    // Only rank zero writes E240. All score and workspace shards precede that result.
    sampling::Shards scores{}, workspace{};
    sampling::Cores cores{};
    for (unsigned rank = 0; rank < sampling::Ranks; ++rank) {
        scores[rank] = root.tensor(rank).ref();
        workspace[rank] = root.tensor(sampling::Ranks + rank).ref();
        cores[rank] = static_cast<uint8_t>(root.scalar<uint64_t>(rank / 8) >> (8 * (rank % 8)));
    }
    const auto &result = root.tensor(Tensors - 1).ref();
    sampling::preflight(scores, result, workspace, cores);
    sampling::deploy(scores, result, workspace, cores);
}
