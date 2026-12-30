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
#include "placement.h"

// ── Entry Contracts ───────────────────

constexpr unsigned AttentionFields = 2648;

// ── Program Entries ───────────────────

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) {
    return {.expected_arg_count = AttentionFields};
}

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &root) {
    using namespace dsv41;
    if (root.tensor_count() != AttentionFields || root.scalar_count() != 0)
        throw std::invalid_argument("invalid Draft attention signature");
    auto layer = std::make_unique<dspark_swa::Layer>();
    dspark_swa::Row row{root, 0, 1};
    std::array<Tensor, 120> weights;
    for (unsigned r = 0; r < 120; ++r) {
        unsigned core = Placement[30 * (r % 4) + r / 4];
        weights[r] = row.bytes(2528 + r, core, dspark_swa::model_bytes(r));
        if (r < 80) {
            layer->front.hc.x[r] = row.bytes(760 + r, core, 4096);
            layer->front.hc.pre_mix[r] = row.bytes(840 + r, core, 128);
            layer->c[r] = row.bytes(920 + r, core, 1024);
        }
    }
    dspark_swa::decode_fields(*layer, row, {0, 1080, 2176, 1000, 2320}, Placement, ValidRows, weights);
    dspark_swa::Groups groups;
    dspark_swa::orchestrate(std::ref(groups), *layer);
}
