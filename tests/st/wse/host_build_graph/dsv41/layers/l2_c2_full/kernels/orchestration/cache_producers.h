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
inline orchestration::Tasks
deploy_compress(orchestration::Composition &graph, const ChipTaskArgs &args, const orchestration::Tasks &norm) {
    return c2_compressor::deploy(graph, args, norm);
}

inline orchestration::Tasks deploy_key(
    orchestration::Composition &graph, const ChipTaskArgs &root, unsigned child, const orchestration::Tasks &compressed
) {
    if (child != 0) return compressed;
    auto key = l2_bindings::k_project(root);
    return k::deploy(graph, key->value, compressed);
}
}  // namespace dsv41::l2_c2_full
