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

namespace dsv41::c1_reuse {
struct Signature {
    unsigned start, attention, tensors;
};

inline Signature signature(const ChipTaskArgs &root) {
    const unsigned start = c1::context(root);
    const auto spec = start == 8 ? Signature{start, 1771, 1995} : Signature{start, 1771, 2091};
    if (root.tensor_count() != static_cast<int>(spec.tensors)) throw std::invalid_argument("invalid L25 field count");
    return spec;
}
}  // namespace dsv41::c1_reuse
