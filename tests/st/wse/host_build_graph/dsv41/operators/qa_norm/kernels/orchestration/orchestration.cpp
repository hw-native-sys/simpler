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
using namespace dsv41::qa_norm;
constexpr unsigned Columns = 3;
}  // namespace

// ── Program Entries ───────────────────
extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &args) {
    return {.expected_arg_count = args.tensor_count() + args.scalar_count()};
}
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    const auto n = args.scalar_count() >= 2 ? args.scalar<unsigned>(1) * 10 : 0;
    if (!n || n > 80 || args.tensor_count() != n * Columns || args.scalar_count() != 2 + core_words(n))
        throw std::invalid_argument("invalid K14 entry");
    unsigned tensor = 0, scalar = 0;
    Groups graph;
    Tasks deps;
    for (unsigned i = 0; i < args.explicit_dep_count(); ++i)
        deps.push_back(args.explicit_dep(i));
    qa_norm::orchestrate(graph, args, tensor, scalar, deps);
}
