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

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 504}; }

// ── Program Entries ───────────────────

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    using namespace dsv41::embedding;
    if (args.tensor_count() != 480 || args.scalar_count() != 24)
        throw std::invalid_argument("invalid embedding signature");

    // Each owner receives its table, private state and two outputs. S15 limits the eight padded IDs.
    Shards table, workspace, x, mix;
    Cores cores{};
    for (unsigned r = 0; r < 120; ++r) {
        cores[r] = static_cast<uint8_t>(args.scalar<uint64_t>(r / 8) >> (8 * (r % 8)));
        table[r] = args.tensor(4 * r + 0).ref();
        workspace[r] = args.tensor(4 * r + 1).ref();
        x[r] = args.tensor(4 * r + 2).ref();
        mix[r] = args.tensor(4 * r + 3).ref();
    }
    const auto n = args.scalar<unsigned>(15);
    std::array<unsigned, 8> ids{};
    for (unsigned row = 0; row < 8; ++row)
        ids[row] = args.scalar<unsigned>(16 + row);
    preflight(table, workspace, x, mix, cores, n, ids);
    deploy(table, workspace, x, mix, cores, n, ids);
}
