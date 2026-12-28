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
#include "../../../../common/mx_quant.h"

namespace gate_math {
// Eight independent MX32 rows fit one M16 compute tile. A PE handles 40
// consecutive groups, so every iteration has eight complete rows.
constexpr unsigned QuantGroups = 8;
template <bool RoundUp = false>
[[gnu::always_inline]] inline void
quantize_tile(pto::VecTileM16<__bf16, QuantGroups, 32> &input, uint8_t *codes, uint8_t *scales) {
    pto::VecTileM16<__fp8_e4m3, QuantGroups, 32> packed;
    pto::global_tensor<__fp8_e4m3, pto::RowMajor<QuantGroups, 32>> dst(reinterpret_cast<__fp8_e4m3 *>(codes));
    if constexpr (RoundUp) {
        using Values = pto::VecTileM16<float, QuantGroups, 32>;
        using Scale = pto::VecTileM16<float, QuantGroups, 1>;
        Values values, magnitude, normalized;
        pto::VecTileM16<float, QuantGroups, 32, QuantGroups, 1> maximum;
        Scale peak, bounded, raw_scale, factor;
        pto::VecTileM16<__fp8_e8m0, QuantGroups, 1> encoded;
        pto::TCVT(values, input);
        pto::TABS(magnitude, values);
        pto::TROWMAX(maximum, magnitude);
        pto::TROWEXPAND(peak, maximum);
        pto::TMAXS(bounded, peak, 1e-4f);
        pto::TMULS(raw_scale, bounded, 1.f / 448.f);
        pto::TCVT<pto::LINX_RUP>(encoded, raw_scale);
        pto::TCVT(factor, encoded);
        pto::TROWEXPANDDIV(normalized, values, factor);
        pto::TCVT<pto::LINX_RNE>(packed, normalized);
        pto::global_tensor<__fp8_e8m0, pto::RowMajor<QuantGroups, 1>> dst_scale(reinterpret_cast<__fp8_e8m0 *>(scales));
        pto::TSTORE(dst_scale, encoded);
    } else {
        pto::VecTileM16<uint8_t, QuantGroups, 1> scale;
        pto::global_tensor<uint8_t, pto::RowMajor<QuantGroups, 1>> dst_scale(scales);
        dsv41::quantize_ocp32_groups<QuantGroups>(input, packed, scale);
        pto::TSTORE(dst_scale, scale);
    }
    pto::TSTORE(dst, packed);
}
template <bool RoundUp = false>
[[gnu::always_inline]] inline void quantize_mx32(const __bf16 *source, uint8_t *codes, uint8_t *scales) {
    pto::VecTileM16<__bf16, QuantGroups, 32> input;
    pto::global_tensor<__bf16, pto::RowMajor<QuantGroups, 32>> src(source);
    pto::TLOAD(input, src);
    quantize_tile<RoundUp>(input, codes, scales);
}
template <unsigned Columns>
void gate_partial(unsigned rank, unsigned pe, __bf16 *x_input, __bf16 *weight, float *scores) {
    if (rank >= 80) return;
    constexpr unsigned per_pe = Columns / 4;
    for (unsigned n = per_pe * pe; n < per_pe * (pe + 1); n += 16) {
        pto::CubeTileM32<__bf16, 8, 64> x;          // M=8 (batch), K=64 (hidden slice)
        pto::CubeTileN8<__bf16, 64, 16> w;          // K=64, N=16 (expert slice)
        pto::CubeAccumulatorM32<float, 8, 16> acc;  // FP32 accumulator
        pto::global_tensor<__bf16, pto::RowMajor<8, 64>> src(x_input);
        pto::global_tensor<__bf16, pto::RowMajor<64, Columns>> wt(weight + n);
        pto::global_tensor<float, pto::RowMajor<8, Columns>> logits(scores + n);
        pto::TLOAD(x, src);
        pto::TLOAD(w, wt);
        pto::TMATMUL(acc, x, w);
        pto::TSTORE(logits, acc);
    }
}

}  // namespace gate_math
