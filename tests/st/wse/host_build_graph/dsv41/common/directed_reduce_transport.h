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
#include <wse/dma.h>

namespace directed_reduce {
// Each issuing PE owns a disjoint compact [Rows,Cols] staging buffer.
template <unsigned Rows, unsigned Cols, unsigned Pitch>
inline void pull(const int64_t *args, float *staging, const float *source) {
    const auto event = wse::dma_submit(
        args, {reinterpret_cast<uint64_t>(staging), reinterpret_cast<uint64_t>(source), Rows, Cols * sizeof(float),
               Pitch * sizeof(float), Cols * sizeof(float)}
    );
    wse::dma_wait(args, event);
    wse::dma_release(args, event);
}

template <unsigned Rows, unsigned Cols, unsigned Pitch>
inline void publish(float *target, float *source) {
    pto::VecTileM32<float, 32, Cols, Rows, Cols> value;
    pto::global_tensor<float, pto::RowMajor<Rows, Pitch>> src(source), dst(target);
    pto::TLOAD(value, src);
    pto::TSTORE(dst, value);
}
}  // namespace directed_reduce
