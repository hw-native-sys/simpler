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

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 170}; }

// ── Program Entries ───────────────────

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    using namespace dsv41::target_hidden;
    if (args.tensor_count() != 160 || args.scalar_count() != 10)
        throw std::invalid_argument("invalid target_hidden signature");

    // Independent extraction has no producer task. The backbone passes its Combine dependencies to deploy.
    Shards x, features;
    Cores cores{};
    for (unsigned r = 0; r < 80; ++r) {
        cores[r] = static_cast<uint8_t>(args.scalar<uint64_t>(r / 8) >> (8 * (r % 8)));
        x[r] = args.tensor(2 * r + 0).ref();
        features[r] = args.tensor(2 * r + 1).ref();
    }
    preflight(x, features, cores);
    deploy(x, features, cores);
}
