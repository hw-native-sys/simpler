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

#pragma once
#include "../../../../common/orchestration/native_arguments.h"
#include "../../../../operators/c1_compressor/kernels/orchestration/deploy.h"
#include "../../../../operators/k/kernels/orchestration/deploy.h"
#include "deploy.h"

namespace dsv41::c1_layer {
inline orchestration::Tasks
publish(orchestration::Composition &graph, const ChipTaskArgs &root, const orchestration::Tasks &norm) {
    namespace b = paged_bindings;
    const auto compression = b::c1_compress(root);
    const auto main_pool = b::main_pool(root);
    const auto &pool = main_pool->value.tensor(0).ref();
    const uint64_t home = pool.buffer.addr + pool.start_offset;
    const auto compressed = graph.call(
        compression->value,
        [&](const ChipTaskArgs &args) {
            c1_compressor::deploy(args, home);
        },
        norm
    );
    const auto key = b::k_project(root);
    return k::deploy(graph, key->value, compressed, true);
}
}  // namespace dsv41::c1_layer
