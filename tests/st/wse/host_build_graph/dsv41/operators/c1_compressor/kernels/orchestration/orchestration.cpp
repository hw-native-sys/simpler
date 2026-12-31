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
extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &root) {
    return {.expected_arg_count = root.tensor_count() + root.scalar_count()};
}

// ── Program Entries ───────────────────
extern "C" void dsv41_compressor_60(const ChipTaskArgs &root) {
    unsigned tensor = 0, scalar = 0;
    dsv41::c1_compressor::submit_direct(root, tensor, scalar);
    if (tensor != unsigned(root.tensor_count()) || scalar != unsigned(root.scalar_count()))
        throw std::invalid_argument("extra compressor fields");
}
