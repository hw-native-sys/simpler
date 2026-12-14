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
#include "topk_cooperative.hpp"

// Core-local selection utilities. Plain tensor pointers, element counts and
// caller-owned scratch; no Runtime context, Args, Job, Plan or core mapping.
namespace dsv41_qli_topk {
using namespace pto;
inline void block_maxima8(const __bf16 *scores, __bf16 *maxima, int n, int pe) {
    // One M32 row owns exactly one logical block of eight scores. Reduction
    // descriptors preserve physical width; TROWEXPAND narrows the one-column
    // result to its dedicated BF16 CELL before a contiguous GM store.
    using Values = VecTileM32<__bf16, 32, 8, DYNAMIC, 8>;
    using Reduced = VecTileM32<__bf16, 32, 8, DYNAMIC, 1>;
    using Column = VecTileM32<__bf16, 32, 2, DYNAMIC, 1>;
    const int full = n / 8;
    for (int p = pe * 32; p < full; p += 4 * 32) {
        const int rows = qli_topk_bf16::min_i(32, full - p);
        Values values(rows);
        Reduced maximum(rows);
        Column column(rows);
        global_tensor<__bf16, RowMajor<32, 8>> input(scores + p * 8);
        global_tensor<__bf16, RowMajor<32, 1>> output(maxima + p);
        TLOAD(values, input);
        TROWMAX(maximum, values);
        TROWEXPAND(column, maximum);
        TSTORE(output, column);
    }
    if (pe == 0 && n % 8) {
        // The visible partial block must survive candidate selection regardless
        // of score. No scalar numerical stores or padded input reads are used.
        VecTileM32<uint16_t, 32, 2, 1, 1> infinity;
        TEXPANDS(infinity, uint16_t(0x7f80));
        global_tensor<uint16_t, RowMajor<32, 1>> output(reinterpret_cast<uint16_t *>(maxima) + full);
        TSTORE(output, infinity);
    }
}
}  // namespace dsv41_qli_topk
