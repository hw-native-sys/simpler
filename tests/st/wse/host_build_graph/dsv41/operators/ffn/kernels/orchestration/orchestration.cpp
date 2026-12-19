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
extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) {
    return {.expected_arg_count = dsv41::ffn::Tensors + dsv41::ffn::Scalars};
}
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    dsv41::orchestration::Composition graph;
    graph.call(args, dsv41::ffn::deploy);
}

extern "C" OrchestrationConfig aicpu_combine_config(const ChipTaskArgs &args) {
    return {.expected_arg_count = 3 * args.scalar<unsigned>(0) + 6 + dsv41::CoreListWords};
}
extern "C" void aicpu_combine_entry(const ChipTaskArgs &args) {
    dsv41::orchestration::Composition graph;
    graph.call(args, dsv41::ffn::deploy_combine);
}
