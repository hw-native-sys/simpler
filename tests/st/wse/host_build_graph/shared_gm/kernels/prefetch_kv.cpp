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
#include <wse/dma.h>
#include <wse/pipe_sync.h>
#include "tensor.h"

namespace {
constexpr uint32_t WORDS = 1024;
using Page = pto::GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, WORDS>, pto::Stride<WORDS, WORDS, WORDS, WORDS, 1>>;

int32_t *data(int64_t arg) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(arg);
    return reinterpret_cast<int32_t *>(tensor.buffer.addr) + tensor.start_offset;
}

void copy_page(int32_t *src, int32_t *dst) {
    pto::Tile<pto::TileType::Vec, int32_t, 1, WORDS> tile;
    pto::TASSIGN(tile, 0);
    Page source(src), destination(dst);
    pto::TLOAD(tile, source);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    pto::TSTORE(destination, tile);
    pipe_sync();
}
}  // namespace

extern "C" void kernel_entry(int64_t *args) {
    auto *source = data(args[0]);
    auto *home = data(args[1]);
    auto *staging = data(args[2]);
    auto event = wse::dma_submit(
        args,
        {reinterpret_cast<uint64_t>(staging), reinterpret_cast<uint64_t>(source), 1, WORDS * sizeof(int32_t), 0, 0}
    );
    copy_page(home, staging + WORDS);
    wse::dma_wait(args, event);
    copy_page(staging, staging + 2 * WORDS);
    wse::dma_release(args, event);
}
