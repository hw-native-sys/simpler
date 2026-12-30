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
#include <stdexcept>
#include <pto/pto-inst.hpp>
#include <wse/dma.h>
#include "intrinsic.h"
#include "tensor.h"

namespace {
float *data(int64_t arg) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(arg);
    return reinterpret_cast<float *>(tensor.buffer.addr) + tensor.start_offset;
}

template <int Rows, int Stride>
void consume(float *src, float *out) {
    using Src = pto::global_tensor<const float, pto::RowMajor<Rows, 16, Stride>>;
    using Dst = pto::global_tensor<float, pto::RowMajor<Rows, 16>>;
    using Tile = pto::VecTileM16<float, Rows, 16>;
    Src source(src);
    Dst destination(out);
    Tile values;
    pto::TLOAD(values, source);
    pto::TSTORE(destination, values);
}
}  // namespace

extern "C" void kernel_entry(int64_t *args) {
    float *src = data(args[0]);
    float *dst = data(args[1]);
    float *out = data(args[2]);
    const auto counter = reinterpret_cast<uint64_t>(dst + 112);
    if (get_core_id() == 2) {
        const bool strided = get_pe_id() == 2;
        if (strided) {
            for (int row = 0; row < 3; ++row)
                for (int col = 0; col < 16; ++col)
                    src[64 * row + col] = float(100 * row + col + 1);
        } else {
            for (int col = 0; col < 16; ++col)
                src[160 + col] = float(1000 + col);
        }
        const wse::DmaTransfer transfer{
            reinterpret_cast<uint64_t>(dst + (strided ? 0 : 80)),
            reinterpret_cast<uint64_t>(src + (strided ? 0 : 160)),
            strided ? 3u : 1u,
            64,
            strided ? 256u : 64u,
            strided ? 96u : 64u,
            counter
        };
        auto event = wse::dma_submit(args, transfer);
        wse::dma_wait_source(args, event);
        return;
    }

    const auto sync = get_kernel_sync_region(args).at(0, sizeof(uint32_t), alignof(uint32_t));
    for (auto invalid : {reinterpret_cast<uint64_t>(src), counter + 1, sync}) {
        try {
            wse::dma_subscribe(args, invalid, 1);
            throw std::runtime_error("Invalid DMA subscription accepted");
        } catch (const std::out_of_range &) {}
    }
    try {
        wse::dma_subscribe(args, counter, uint64_t{UINT32_MAX} + 1);
        throw std::runtime_error("Oversized DMA byte threshold accepted");
    } catch (const std::out_of_range &) {}
    constexpr uint32_t total_bytes = 3 * 64 + 64;
    const auto ready = wse::dma_subscribe(args, counter, total_bytes);
    if (get_pe_id() == 2) {
        out[64] = 2 * dst[111];  // Independent work on a previously placed value.
        wse::dma_wait_notify(args, ready);
        consume<1, 16>(dst + 80, out + 48);
    } else {
        wse::dma_wait_notify(args, ready);
        if (!wse::dma_test(args, wse::dma_subscribe(args, counter, total_bytes)))
            throw std::runtime_error("Late DMA subscription missed a completed threshold");
        consume<3, 24>(dst, out);
    }
}
