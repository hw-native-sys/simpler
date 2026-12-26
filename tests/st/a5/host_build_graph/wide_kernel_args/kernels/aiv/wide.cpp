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

#include <cstdint>
#include <pto/pto-inst.hpp>

#include "intrinsic.h"
#include "tensor.h"

namespace {
__aicore__ inline __gm__ uint64_t *row(__gm__ Tensor *tensor, uint32_t block) {
    return reinterpret_cast<__gm__ uint64_t *>(tensor->buffer.addr) + tensor->start_offset + block * tensor->strides[0];
}
}  // namespace

extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
    auto *out = reinterpret_cast<__gm__ Tensor *>(args[0]);
    // The output view carries the signature width without consuming a Scalar slot.
    const uint32_t tensors = out->shapes[1] - 32;
    const uint32_t scalars = tensors == 1 || tensors == 48 ? 17 : 5;
    const uint32_t block = get_block_idx(args);
    auto *dst = row(out, block);
    st_dev((static_cast<uint64_t>(get_block_num(args)) << 32) + block, dst, 0);
    for (uint32_t i = 1; i < tensors; ++i) {
        auto *src = row(reinterpret_cast<__gm__ Tensor *>(args[i]), block);
        const uint64_t value = ld_dev(src, 0);
        st_dev(value, dst + i, 0);
        if (i == 64) st_dev(value + static_cast<uint64_t>(args[tensors]), src, 0);
    }
    for (uint32_t j = 0; j < scalars; ++j)
        st_dev(static_cast<uint64_t>(args[tensors + j]), dst + tensors + j, 0);
}
