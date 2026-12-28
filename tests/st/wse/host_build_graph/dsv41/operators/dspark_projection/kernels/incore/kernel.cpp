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
#include <wse/collective.h>
#include <pto/pto-inst.hpp>
#include "tensor.h"
#include "intrinsic.h"
#include "../../../../common/linx_core_context.h"
#include "../orchestration/layout.h"

namespace dsv41::projection {
template <class T>
static T *address(int64_t arg) {
    const auto &t = *reinterpret_cast<const Tensor *>(arg);
    return reinterpret_cast<T *>(t.buffer.addr + t.start_offset);
}

using BF = __bf16;

static void project(BF *src, BF *w, BF *raw, unsigned pe) {
    pto::CubeAccumulatorM32<float, 16, 8> acc;
    for (unsigned k = 0; k < Width; k += 64) {
        pto::SharedTile<pto::SharedMatrixRight<BF, 8, 64>> right;
        pto::global_tensor<BF, pto::RowMajor<8, Width>> f(src + k);
        pto::TLOAD<8>(right, f);
        pto::CubeTileM32<BF, 16, 64> left;
        pto::global_tensor<BF, pto::RowMajor<16, Width>> weights(w + 16 * pe * Width + k);
        pto::TLOAD(left, weights);
        pto::CubeAccumulatorM32<float, 16, 8> next;
        if (!k) pto::TMATMUL(next, left, right);
        else pto::TMATMUL_ACC(next, acc, left, right, pto::fixp::Options<pto::FixpAttr::keep_acc()>{});
        acc = next;
    }
    pto::CubeTileM32<BF, 16, 8> rounded;
    pto::TCVT(rounded, acc);
    pto::GlobalTensor<BF, pto::Shape<1, 1, 1, 16, 8>, pto::Stride<1, 1, 1, 1, 64>, pto::Layout::DN> output(
        raw + 16 * pe
    );
    pto::TSTORE(output, rounded);
}

static void sum_squares(BF *raw, float *out) {
    pto::VecTileM32<float, 32, 1> sum;
    pto::TEXPANDS(sum, 0.f);
    for (unsigned k = 0; k < 64; k += 32) {
        pto::global_tensor<BF, pto::RowMajor<32, 1>> input(raw + k);
        pto::VecTileM32<BF, 32, 1> values;
        pto::VecTileM32<float, 32, 1> x, squared;
        pto::TLOAD(values, input);
        pto::TCVT(x, values);
        pto::TMUL(squared, x, x);
        pto::TADD(sum, sum, squared);
    }
    pto::Tile<pto::Location::Vec, float, 32, 1, pto::BLayout::CubeM32, 1, 1> total;
    pto::global_tensor<float, pto::RowMajor<1, 1>> dst(out);
    pto::TCOLSUM(total, sum);
    pto::TSTORE(dst, total);
}

static void normalize(BF *raw, BF *gamma, float total, BF *out) {
    pto::VecTileM32<float, 32, 1> mean, rms;
    pto::TEXPANDS(mean, total / 5120.f + DSV41_LAYER_RMS_NORM_EPS);
    pto::TSQRT(rms, mean);
    for (unsigned k = 0; k < 64; k += 32) {
        pto::global_tensor<BF, pto::RowMajor<32, 1>> input(raw + k), weight(gamma + k), dst(out + k);
        pto::VecTileM32<BF, 32, 1> values, scale, result;
        pto::VecTileM32<float, 32, 1> x, g, unit, y;
        pto::TLOAD(values, input);
        pto::TLOAD(scale, weight);
        pto::TCVT(x, values);
        pto::TCVT(g, scale);
        pto::TDIV(unit, x, rms);
        pto::TMUL(y, unit, g);
        pto::TCVT(result, y);
        pto::TSTORE(dst, result);
    }
}

static void run(int64_t *args) {
    auto &frame = *address<Workspace>(args[4]);
    auto *src = address<BF>(args[0]);
    auto *gamma = address<BF>(args[2]);
    auto *out = address<BF>(args[3]);
    auto block = wse::init_block_group(args);
    const unsigned pe = get_pe_id();
    auto *raw = reinterpret_cast<BF *>(frame.raw);
    project(src, address<BF>(args[1]), raw, pe);
    block.sync();
    for (unsigned r = pe; r < frame.valid; r += 4)
        sum_squares(raw + r * 64, frame.partial + r);
    block.sync();
    if (!pe) wse::allreduce<float>(args, frame.group, frame.buffers, Payload, wse::ReduceOp::SUM);
    block.sync();
    // Rejected features were zeroed on input. Write every result row, including PAD.
    for (unsigned r = pe; r < 8; r += 4) {
        if (r < frame.valid) {
            normalize(raw + r * 64, gamma, frame.total[r], out + r * 64);
        } else {
            pto::VecTileM32<float, 32, 1> zero;
            pto::VecTileM32<BF, 32, 1> pad;
            pto::TEXPANDS(zero, 0.f);
            pto::TCVT(pad, zero);
            for (unsigned k = 0; k < 64; k += 32) {
                pto::global_tensor<BF, pto::RowMajor<32, 1>> dst(out + r * 64 + k);
                pto::TSTORE(dst, pad);
            }
        }
    }
}
}  // namespace dsv41::projection
extern "C" void kernel_entry(int64_t *args) {
    operator_linx::invoke(args, [&] {
        dsv41::projection::run(args);
    });
}
