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

#include "host_build_graph/tensor_fields.h"

namespace simpler::hbg {

struct alignas(64) Tensor : TensorFields {
    uint64_t numel() const {
        uint64_t count = 1;
        for (uint32_t i = 0; i < ndims; ++i)
            count *= shapes[i];
        return count;
    }

    uint64_t nbytes() const { return numel() * get_element_size(dtype); }
};

static_assert(std::is_standard_layout_v<Tensor> && std::is_trivially_copyable_v<Tensor>);
static_assert(sizeof(Tensor) == KERNEL_TENSOR_BYTES && alignof(Tensor) == 64);

}  // namespace simpler::hbg
