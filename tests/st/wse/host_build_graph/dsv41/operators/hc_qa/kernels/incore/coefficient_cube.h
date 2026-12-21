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
#include "../../../../common/indices.h"

namespace hc_qa_math {

using namespace pto;

template <unsigned K, unsigned InputStride>
inline void coefficient_tile(__bf16 *input, __bf16 *weights, float *statistics, unsigned pe) {
    using Product = CubeAccumulatorM32<float, 32, 16, 8, 16>;
    using Half = CubeAccumulatorM32<float, 32, 8, 8, 8>;
    using Panel = VecTileM32<float, 32, 8, 8, 8>;
    using Index = CubeTileM32<uint32_t, 32, 8, 8, 8>;

    CubeTileM32<__bf16, 8, K> x;
    global_tensor<__bf16, RowMajor<8, InputStride>> input_rows(input);
    TLOAD(x, input_rows);
    for (unsigned n = 0; n < 24; n += 8) {
        CubeTileN8<__bf16, K, 16> w;
        global_tensor<__bf16, RowMajor<K, 48>> weight_panel(weights + 2 * n);
        TLOAD(w, weight_panel);
        Product acc;
        TMATMUL(acc, x, w);

        // Each N16 panel contains eight high columns followed by their residuals.
        TileReader<Product> halves(acc);
        auto high_columns = halves.read<Half>(0);
        auto low_columns = halves.read<Half>(Half::LogicalTileBytes / 128);
        Panel high, low, local, stream0, stream1, stream2, stream3;
        TCVT(high, high_columns);
        TCVT(low, low_columns);
        TADD(local, high, low);
        // Each PE publishes its partial to a separate shared Tile.
        SharedTile<Panel> partial0, partial1, partial2, partial3;
        TMOV<8>(partial0, local);
        TMOV<4>(partial1, local);
        TMOV<2>(partial2, local);
        TMOV<1>(partial3, local);
        TMOV(stream0, partial0);
        TMOV(stream1, partial1);
        TMOV(stream2, partial2);
        TMOV(stream3, partial3);
        Panel zero, sum0, sum1, sum2, total;
        TEXPANDS(zero, 0.f);
        TADD(sum0, zero, stream0);
        TADD(sum1, sum0, stream1);
        TADD(sum2, sum1, stream2);
        TADD(total, sum2, stream3);

        // Publish the same two rows this PE reduces in the statistics collective.
        Index row, col, row_offset, element, bytes, row_owner;
        PredicateTile<Index> mask;
        dsv41::indices::row_indices(row);
        TCI(col, uint32_t{0});
        TMULS(row_offset, row, 32u);
        TADD(element, row_offset, col);
        TMULS(bytes, element, uint32_t(sizeof(float)));
        TSHRS(row_owner, row, 1);
        TCMPS<CmpMode::EQ>(mask, row_owner, pe);
        global_tensor<float, RowMajor<256, 1>> dest(statistics + n);
        MSCATTER_MASK(dest, total, bytes, mask);
    }
}
}  // namespace hc_qa_math
