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
#include "tensor.h"
#include "wse/dma.h"
#include "wse/group.h"
#include "wse/pipe_sync.h"

namespace {
float *data(int64_t arg) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(arg);
    return reinterpret_cast<float *>(tensor.buffer.addr) + tensor.start_offset;
}

template <int Stride>
void consume(float *src, float *out) {
    pto::global_tensor<const float, pto::RowMajor<2, 16, Stride>> input(src);
    pto::global_tensor<float, pto::RowMajor<2, 16>> output(out);
    pto::VecTileM16<float, 2, 16> tile;
    pto::TLOAD(tile, input);
    pto::TSTORE(output, tile);
    pipe_sync();
}
}  // namespace

extern "C" void kernel_entry(int64_t *args) {
    auto *local = data(args[0]);
    const auto group = wse::init_group(args, 0);
    const auto readers = wse::init_block_group(args);
    const bool second = get_pe_id() == 3;
    for (unsigned round = 0; round < 3; ++round) {
        group.sync();
        // Alternate which reader gets the last access before the producer can overwrite the landing slot.
        const bool last = second == (round % 2 == 0);
        if (last) readers.sync();
        auto *out = data(args[1]) + 32 * (2 * round + second);
        const auto counter = reinterpret_cast<uint64_t>(local + 48);
        wse::dma_wait_notify(args, wse::dma_subscribe(args, counter, (round + 1) * 128));
        consume<24>(local, out);
        if (!last) readers.sync();
        group.sync();
    }
}
