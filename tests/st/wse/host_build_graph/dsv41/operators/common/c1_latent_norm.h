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

#include <pto/pto-inst.hpp>

namespace dsv41::c1_latent {
inline constexpr unsigned Width = 512;

inline void normalize_row(const float *source, const float *weights, __bf16 *destination) {
    using namespace pto;
    using Values = VecTileM32<float, 32, 16>;
    using Rounded = VecTileM32<__bf16, 32, 16>;
    using ColumnSums = VecTileM32<float, 32, 16, 1, 16>;
    using Scalar = VecTileM32<float, 32, 16, 1, 1>;
    global_tensor<float, RowMajor<32, 16>> input(const_cast<float *>(source));
    global_tensor<float, RowMajor<32, 16>> weights_mem(const_cast<float *>(weights));
    global_tensor<__bf16, RowMajor<32, 16>> output(destination);

    Values raw, values, squares;
    Rounded rounded;
    TLOAD(raw, input);
    TCVT<LINX_RNE>(rounded, raw);
    TCVT(values, rounded);
    TMUL(squares, values, values);

    ColumnSums sums, broadcast, mean, root, inverse;
    Scalar sum;
    TCOLSUM(sums, squares);
    TROWSUM(sum, sums);
    TROWEXPAND(broadcast, sum);
    TMULS(mean, broadcast, 1.f / Width);
    TADDS(mean, mean, 1e-6f);
    TSQRT(root, mean);
    TRECIP(inverse, root);

    Values gamma, unit, weighted;
    TLOAD(gamma, weights_mem);
    TCOLEXPANDMUL(unit, values, inverse);
    TMUL(weighted, unit, gamma);
    TCVT<LINX_RNE>(rounded, weighted);
    TSTORE(output, rounded);
}
}  // namespace dsv41::c1_latent
