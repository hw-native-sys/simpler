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

#include "../../../../operators/c2_compressor/kernels/orchestration/deploy.h"
#include "../../../../operators/k/kernels/orchestration/deploy.h"
#include "../../../../common/orchestration/native_arguments.h"
#include "bindings.h"

namespace dsv41::l2_c2_full {
struct CacheReady {
    orchestration::Tasks main, state, index;
};

inline CacheReady
deploy_cache(orchestration::Composition &graph, const ChipTaskArgs &root, const orchestration::Tasks &norm) {
    auto c2 = l2_bindings::c2_compress(root);
    const auto compressed = c2_compressor::deploy(graph, c2->value, norm);
    if (c2->value.scalar<unsigned>(0) != 0) return {compressed, compressed, compressed};
    auto key = l2_bindings::k_project(root);
    return {compressed, compressed, k::deploy(graph, key->value, compressed)};
}
}  // namespace dsv41::l2_c2_full
