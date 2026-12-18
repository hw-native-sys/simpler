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

#include "tensor.h"

#include "pipe_sync.h"
#include "intrinsic.h"

extern "C" __aicore__ __attribute__((always_inline)) void kernel_entry(__gm__ int64_t *args) {
    constexpr int kElements = 128;
    using Shape1D = pto::Shape<1, 1, 1, 1, kElements>;
    using Stride1D = pto::Stride<kElements, kElements, kElements, kElements, 1>;
    using GlobalData = pto::GlobalTensor<float, Shape1D, Stride1D>;
    using TileData = pto::Tile<pto::TileType::Vec, float, 1, kElements, pto::BLayout::RowMajor>;

    auto *input = reinterpret_cast<__gm__ Tensor *>(args[0]);
    auto *output = reinterpret_cast<__gm__ Tensor *>(args[1]);
    const int offset = get_block_idx(args) * kElements;
    GlobalData src(reinterpret_cast<__gm__ float *>(input->buffer.addr) + input->start_offset + offset);
    GlobalData dst(reinterpret_cast<__gm__ float *>(output->buffer.addr) + output->start_offset + offset);

    // An unsuccessful prefetch leaves this block's output at the host sentinel.
    auto *workspace = get_dma_workspace(args, DMA_WORKSPACE_SDMA);
    if (workspace == nullptr) return;
    pto::PrefetchAsyncContext ctx(workspace);
    const auto event = pto::TPREFETCH_ASYNC(src, ctx);
#if !defined(__CPU_SIM)
    // The simulator issues no DMA. On device, Wait alone also accepts an empty event.
    if (!event.valid()) return;
#endif
    if (!event.Wait(ctx.session)) return;

    TileData tile;
    pto::TASSIGN(tile, 0x0);
    pto::TLOAD(tile, src);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    pto::TSTORE(dst, tile);
    pipe_sync();
}
