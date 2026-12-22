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

#include <pto/pto-inst.hpp>
#include "comm/tprefetch_async.h"
#include "intrinsic.h"
#include "tensor.h"

namespace {
template <typename T>
inline __aicore__ __gm__ T *data(int64_t arg) {
    auto *t = reinterpret_cast<__gm__ Tensor *>(arg);
    return reinterpret_cast<__gm__ T *>(t->buffer.addr) + t->start_offset;
}
inline __aicore__ uint64_t ticks() {
#if defined(__CCE_AICORE__)
    return get_sys_cnt();
#else
    return 0;
#endif
}
}  // namespace

extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
    constexpr int width = 16384;
    using Shape = pto::Shape<1, 1, 1, 1, width>;
    using Stride = pto::Stride<width, width, width, width, 1>;
    using Global = pto::GlobalTensor<float, Shape, Stride>;
    const uint32_t block = get_block_idx(args);
    const int mode = args[3];
    const int posts = args[4];
    const int tiles = args[6];
    auto *src = data<float>(args[0]) + args[5] + block * width * tiles;
    auto *out = data<float>(args[1]) + block * width;
    auto *row = data<uint64_t>(args[2]) + block * 16;
    auto *workspace = get_dma_workspace(args, DMA_WORKSPACE_SDMA);
    if (!workspace) return;
    pto::PrefetchAsyncContext ctx(workspace);
    using Span = pto::Shape<1, 1, 1, 1, pto::DYNAMIC>;
    using Steps = pto::Stride<pto::DYNAMIC, pto::DYNAMIC, pto::DYNAMIC, pto::DYNAMIC, 1>;
    const int count = tiles * width;
    pto::GlobalTensor<float, Span, Steps> input(src, Span(1, 1, 1, 1, count), Steps(count, count, count, count, 1));
    if (mode == 0 && simpler::TPREFETCH_ASYNC(input, ctx).valid()) return;

    pto::Tile<pto::TileType::Vec, float, 1, width> tile, work;
    pto::TASSIGN(tile, 0x10000);
    pto::TASSIGN(work, 0x20000);
    Global output(out);
    simpler::PrefetchEvent event;
    const auto start = ticks();
    if (mode >= 2) {
        for (int i = 1; i < posts; ++i) {
            if (!simpler::TPREFETCH_ASYNC(input, ctx, mode == 2).valid()) return;
        }
        event = simpler::TPREFETCH_ASYNC(input, ctx);
        if (!event.valid()) return;
    }
    const auto submitted = ticks();
    // Independent vector work creates the same overlap window in both timing arms.
    pto::TEXPANDS(work, 0.0f);
    for (int i = 0; i < 8 * tiles; ++i) {
        pipe_barrier(PIPE_ALL);
        pto::TADDS(work, work, 1.0f);
    }
    pipe_barrier(PIPE_ALL);
    const auto computed = ticks();
    if (mode >= 2 && !event.Wait(ctx.session)) return;
    const auto ready = ticks();
    // One descriptor covers the full contiguous input of this block.
    uint64_t reads = 0;
    for (int k = 0; k < tiles; ++k) {
        Global part(src + k * width);
        const auto before = ticks();
        pto::TLOAD(tile, part);
        pipe_barrier(PIPE_ALL);
        reads += ticks() - before;
        pto::TADD(work, work, tile);
        pipe_barrier(PIPE_ALL);
    }
    const auto reduced = ticks();
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    pto::TSTORE(output, work);
    pipe_barrier(PIPE_ALL);
    row[0] = get_block_num(args);
    row[1] = a5_sdma_cmo_physical_aiv_id();
    row[2] = event.post_id;
    row[3] = submitted - start;
    row[4] = computed - submitted;
    row[5] = ready - computed;
    row[6] = reads;
    row[7] = reduced - start;
    row[8] = args[7];
#if defined(__CCE_AICORE__) && defined(__DAV_VEC__)
    // The hardware launch width is independent of the logical task's block count.
    row[9] = get_block_num() * get_subblockdim();
    dcci(row + 8, cache_line_t::SINGLE_CACHE_LINE, dcci_dst_t::CACHELINE_OUT);
    dcci(row, cache_line_t::SINGLE_CACHE_LINE, dcci_dst_t::CACHELINE_OUT);
    dsb(DSB_DDR);
#endif
}
