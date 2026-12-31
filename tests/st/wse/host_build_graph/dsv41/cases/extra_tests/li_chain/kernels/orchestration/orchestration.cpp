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
#include "../../../../../common/communication/indexer_exchange.h"
#include "../../../../../operators/indexer_k/kernels/orchestration/orchestration.h"
#include "../../../../../operators/indexer_q/kernels/orchestration/orchestration.h"
#include "../../../../../operators/qa_norm/kernels/orchestration/orchestration.h"
#include "../../../../../operators/indexer_head_weights/kernels/orchestration/orchestration.h"

// ── Program Entries ───────────────────
extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &root) {
    return {.expected_arg_count = root.tensor_count() + root.scalar_count()};
}

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &root) {
    using namespace dsv41;
    if (root.scalar_count() < 2 || root.scalar<uint64_t>(0) > 1 || root.scalar<uint64_t>(1) > 1)
        throw std::invalid_argument("invalid LI producer or delivery flag");
    unsigned tensor = 0, scalar = 2;

    // Only Q consumes the optional K14 packets. Projection weights use the independent norm operands.
    std::vector<Tensor> packets;
    if (root.scalar<uint64_t>(0)) {
        qa_norm::Fields fields;
        qa_norm::Inputs qa, gamma;
        qa_norm::decode_fields(root, fields, qa, gamma, tensor, scalar);
        if (fields.count != 80 || fields.publish) throw std::invalid_argument("LI requires 80 QR packets");
        qa_norm::normalize(fields, qa, gamma);
        packets.assign(fields.packet.begin(), fields.packet.end());
    }
    indexer_q::orchestrate(root, tensor, scalar, packets);
    indexer_head_weights::orchestrate(root, tensor, scalar);

    // A local latent view needs no delivery task.
    indexer_k::orchestrate(root, tensor, scalar, true, root.scalar<uint64_t>(1) != 0);
    if (tensor != unsigned(root.tensor_count()) || scalar != unsigned(root.scalar_count()))
        throw std::invalid_argument("unconsumed LI fields");
}
