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
#include "attention0.h"
#include "inputs.h"

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 120}; }
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &root) {
    using namespace dsv41::dspark_swa;
    if (root.tensor_count() != 120 || root.scalar_count() != 0)
        throw std::invalid_argument("invalid Draft layer arguments");
    auto submit = preflight0(
        root, inputs_x(root), inputs_pre_mix(root), inputs_c(root), inputs_post_z(root), inputs_xffn(root),
        inputs_ffn_coeff(root)
    );
    dsv41::orchestration::Composition legacy;
    submit(legacy);
}
