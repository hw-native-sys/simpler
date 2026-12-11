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
#include <wse/group.h>
#include <wse/dma.h>
#include <wse/pipe_sync.h>

namespace allreduce {

template <unsigned Slots>
static void copy_row(float *dst, const float *src) {
    pto::Tile<pto::Location::Vec, float, 1, Slots> v;
    pto::global_tensor<const float, pto::RowMajor<1, Slots>> from(src);
    pto::global_tensor<float, pto::RowMajor<1, Slots>> to(dst);
    pto::TLOAD(v, from);
    pto::TSTORE(to, v);
}

// GM contains an ordered publication region [Owners, Lanes, Rows, Slots] and
// an identically indexed result region. Host phase boundaries cover all Devices.
template <unsigned Owners, unsigned Lanes, unsigned Rows, unsigned Slots>
static void sum_inplace(const int64_t *args, const wse::Group &lane, float *local, float *exchange,
                        float *stage, unsigned rank, unsigned pe, unsigned part) {
    static_assert(Rows <= Owners);
    constexpr unsigned OwnerStride = Lanes * Rows * Slots;
    constexpr unsigned RowBytes = Slots * sizeof(float);
    const unsigned lane_offset = pe * Rows * Slots;
    float *pub = exchange + rank * OwnerStride + lane_offset;
    float *owned = exchange + Owners * OwnerStride + rank * OwnerStride + lane_offset;
    if (part == 0) {
        for (unsigned row = 0; row < Rows; ++row)
            copy_row<Slots>(pub + row * Slots, local + row * Slots);
        pipe_sync();
        lane.sync();
        return;
    }
    if (part == 1) {
        if (rank < Rows) {
            auto request = wse::dma_submit(
                args, {reinterpret_cast<uint64_t>(stage),
                       reinterpret_cast<uint64_t>(exchange + lane_offset + Slots * rank),
                       Owners, RowBytes, OwnerStride * sizeof(float), RowBytes});
            wse::dma_wait(args, request);
            wse::dma_release(args, request);
            pto::Tile<pto::Location::Vec, float, 1, Slots> sum, value;
            pto::global_tensor<float, pto::RowMajor<1, Slots>> first(stage);
            pto::TLOAD(sum, first);
            for (unsigned r = 1; r < Owners; ++r) {
                pto::global_tensor<float, pto::RowMajor<1, Slots>> next(stage + r * Slots);
                pto::TLOAD(value, next);
                pto::TADD(sum, sum, value);
            }
            pto::global_tensor<float, pto::RowMajor<1, Slots>> to(local + Slots * rank), shared(owned + Slots * rank);
            pto::TSTORE(to, sum);
            pto::TSTORE(shared, sum);
        }
        pipe_sync();
        lane.sync();
        return;
    }
    for (unsigned chunk = 0; chunk < Rows; ++chunk) {
        if (chunk == rank) continue;
        const float *source = exchange + Owners * OwnerStride + chunk * OwnerStride + lane_offset + Slots * chunk;
        auto request = wse::dma_submit(
            args, {reinterpret_cast<uint64_t>(local + Slots * chunk), reinterpret_cast<uint64_t>(source),
                   1, RowBytes, 0, 0});
        wse::dma_wait(args, request);
        wse::dma_release(args, request);
    }
    pipe_sync();
    lane.sync();
}

}  // namespace allreduce
