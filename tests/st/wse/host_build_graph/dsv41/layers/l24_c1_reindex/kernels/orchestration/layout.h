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

#include "orchestration_api.h"
#include "../../../l20_c1_full/kernels/orchestration/layout.h"

namespace dsv41::c1_reindex {
struct Signature {
    unsigned start, split, attention, scan, tensors;
    unsigned transform = 0, matrices = 0;
    int arguments() const { return static_cast<int>(tensors + matrices + (transform != 0)); }
};

inline Signature signature(const ChipTaskArgs &root) {
    const unsigned start = c1::context(root, true);
    auto spec = start == 8 ? Signature{start, 1867, 1883, 2099, 2315} : Signature{start, 2075, 2091, 2379, 2699};
    spec.transform = c1::transform_mode(root);
    // Short requests have sixteen Post readers. Only Full also needs K on Core zero.
    if (spec.transform == 2) spec.matrices = start == 8 ? 16 : 120;
    if (root.tensor_count() != static_cast<int>(spec.tensors + spec.matrices))
        throw std::invalid_argument("invalid L24 field count");
    return spec;
}
}  // namespace dsv41::c1_reindex
