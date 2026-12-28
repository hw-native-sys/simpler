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
#include "deploy.h"

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 411}; }
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    using namespace dsv41::projection;
    if (args.tensor_count() != 400 || args.scalar_count() != 11)
        throw std::invalid_argument("invalid projection signature");
    Shards features, weights, gamma, c, workspace;
    Cores cores{};
    for (unsigned r = 0; r < 80; ++r) {
        cores[r] = dsv41::physical_core_id(args, 0, r, dsv41::interleaved_owner(r));
        features[r] = args.tensor(5 * r + 0).ref();
        weights[r] = args.tensor(5 * r + 1).ref();
        gamma[r] = args.tensor(5 * r + 2).ref();
        c[r] = args.tensor(5 * r + 3).ref();
        workspace[r] = args.tensor(5 * r + 4).ref();
    }
    const auto n = args.scalar<unsigned>(10);
    preflight(features, weights, gamma, c, workspace, cores, n);
    deploy(features, weights, gamma, c, workspace, cores, n);
}
