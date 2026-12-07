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
/**
 * Scalar-read probe kernel for cross-Graph shared-heap D-cache coherence.
 *
 * Reads src0[0] and src1[0] through the AIV scalar data cache (ordinary GM
 * scalar loads) after invalidating the two input lines, then writes
 * src0[0] + 100.0f * src1[0] to the output tile via vector MTE3 store.
 */

#include <cstdint>
#include <pto/pto-inst.hpp>

#include "tensor.h"

#include "pipe_sync.h"

#ifndef __gm__
#define __gm__
#endif

#ifndef __aicore__
#define __aicore__ [aicore]
#endif

extern "C" __aicore__ __attribute__((always_inline)) void kernel_entry(__gm__ int64_t *args) {
    __gm__ Tensor *src0_tensor = reinterpret_cast<__gm__ Tensor *>(args[0]);
    __gm__ Tensor *src1_tensor = reinterpret_cast<__gm__ Tensor *>(args[1]);
    __gm__ Tensor *out_tensor = reinterpret_cast<__gm__ Tensor *>(args[2]);

    __gm__ float *src0 = reinterpret_cast<__gm__ float *>(src0_tensor->buffer.addr) + src0_tensor->start_offset;
    __gm__ float *src1 = reinterpret_cast<__gm__ float *>(src1_tensor->buffer.addr) + src1_tensor->start_offset;
    __gm__ float *out = reinterpret_cast<__gm__ float *>(out_tensor->buffer.addr) + out_tensor->start_offset;

#if defined(__CCE_AICORE__)
    dcci(src0, SINGLE_CACHE_LINE);
    dcci(src1, SINGLE_CACHE_LINE);
    dsb(DSB_DDR);
#endif
    const float v0 = *reinterpret_cast<volatile const __gm__ float *>(src0);
    const float v1 = *reinterpret_cast<volatile const __gm__ float *>(src1);
    const float combined = v0 + 100.0f * v1;

    constexpr int kTRows = 128;
    constexpr int kTCols = 128;
    using DynShapeDim5 = pto::Shape<1, 1, 1, kTRows, kTCols>;
    using DynStridDim5 = pto::Stride<1, 1, 1, kTCols, 1>;
    using GlobalData = pto::GlobalTensor<float, DynShapeDim5, DynStridDim5>;
    using TileData = pto::Tile<pto::TileType::Vec, float, kTRows, kTCols, pto::BLayout::RowMajor, -1, -1>;

    TileData dstTile(kTRows, kTCols);
    pto::TASSIGN(dstTile, 0x0);
    GlobalData dstGlobal(out);

    pto::TEXPANDS(dstTile, combined);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    pto::TSTORE(dstGlobal, dstTile);

    pipe_sync();
}
