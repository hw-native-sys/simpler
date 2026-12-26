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
#include "../../../../common/orchestration/native_arguments.h"
#include "../../../../common/indexer_exchange.h"

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &args) {
    return {.expected_arg_count = args.tensor_count() + args.scalar_count()};
}

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    using namespace dsv41;
    constexpr auto scalars = c2_compressor::Scalars + 21;
    if (args.tensor_count() != 70 || args.scalar_count() != scalars + 1)
        throw std::invalid_argument("invalid standalone C2 binding");
    orchestration::Composition graph;
    orchestration::Tasks ready;
    orchestration::NativeArguments delivery(30), compute(40);
    if (args.scalar<unsigned>(scalars)) {
        for (unsigned i = 0; i < 30; ++i)
            delivery.tensor_ref(i, args, 40 + i, TensorArgType::INPUT);
        for (unsigned word : {120u, 4u, 2u, 0u})
            delivery.value.add_scalar(word);
        for (unsigned i = 4; i < 8; ++i)
            delivery.value.add_scalar(args.scalar<unsigned>(i));
        ready = indexer_exchange::deploy(graph, delivery.value);
    }
    for (unsigned i = 0; i < 40; ++i)
        compute.tensor_ref(i, args, i, i % 2 ? TensorArgType::INPUT : TensorArgType::INOUT);
    for (unsigned i = 0; i < scalars; ++i)
        compute.value.add_scalar(args.scalar<uint64_t>(i));
    c2_compressor::deploy(graph, compute.value, ready);
}
