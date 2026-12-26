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
#include "../../common/orchestration/composition.h"
#include "../../common/orchestration/native_arguments.h"
#include "../../operators/wo_input/kernels/orchestration/deploy.h"
#include "../../operators/wo_projection/kernels/orchestration/deploy.h"
#include "../../operators/hc_ffn/kernels/orchestration/deploy.h"
#include "bindings.h"

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &args) {
    return {.expected_arg_count = args.tensor_count() + args.scalar_count()};
}

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    dsv41::orchestration::Composition graph;
    const auto pack = native_bindings::pack(args);
    const auto wo = native_bindings::wo(args);
    const auto hc = native_bindings::hc(args);
    const auto packed = graph.call(pack->value, dsv41::wo_input::deploy);
    const auto projected = graph.call(wo->value, dsv41::wo_projection::deploy, packed);
    graph.call(hc->value, dsv41::hc_ffn::deploy, projected);
}
