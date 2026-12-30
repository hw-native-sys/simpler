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
#include "../../../qa_norm/kernels/orchestration/orchestration.h"
// ── Entry Contracts ───────────────────
extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &root) {
    return {.expected_arg_count = root.tensor_count() + root.scalar_count()};
}
// ── Program Entries ───────────────────
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &root) {
    unsigned tensor = 0, scalar = 0;
    if (!root.scalar_count()) throw std::invalid_argument("missing Q source");
    std::optional<TaskId> packet_source;
    std::vector<Tensor> packets;
    if (root.scalar<unsigned>(scalar++)) {
        dsv41::qa_norm::Fields f;
        dsv41::qa_norm::Inputs qa, gamma;
        dsv41::qa_norm::decode_fields(root, f, qa, gamma, tensor, scalar);
        packet_source = dsv41::qa_norm::normalize(f, qa, gamma);
        for (unsigned r = 0; r < f.count; ++r)
            packets.push_back(f.quantized(r));
    }
    dsv41::q::orchestrate({}, root, tensor, scalar, packets, packet_source);
    if (tensor != root.tensor_count() || scalar != root.scalar_count())
        throw std::invalid_argument("unexpected Q arguments");
}
