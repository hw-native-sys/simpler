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
#include "../../../../kernels/incore/kernel.h"
#include "tensor.h"
#include "intrinsic.h"
#include "kernel.h"
#include "../../../gate/kernels/orchestration/layout.h"

namespace dsv41::draft {
using combine::BF;
using combine::Vec;

// Each PE writes a complete token. Remote returns are unweighted and indexed by expert ID.
void combine_token(
    unsigned token, int local, const Selection &s, const Dispatch &map, BF *down, BF *remote, const int32_t *ids,
    BF *post_z, const float *coeff, BF *output, float *pre_mix
) {
    using namespace pto;
    VecTileM32<float, 1, 4> mix;
    global_tensor<float, RowMajor<1, 4>> destination(pre_mix);
    auto clear = [&] {
        VecTileM16<BF, 4, 64> zero;
        global_tensor<BF, RowMajor<4, 64>> x(output);
        TEXPANDS(zero, static_cast<BF>(0.f));
        TEXPANDS(mix, 0.f);
        TSTORE(x, zero);
        TSTORE(destination, mix);
    };
    if (token >= Valid) return clear();
    BF *rows[TopK]{};
    for (unsigned k = 0; k < TopK; ++k) {
        if (s.ids[k] == local) {
            rows[k] = down + map.rows[token] * 64;
        } else {
            for (unsigned i = 0; i < TopK; ++i)
                if (s.ids[k] == ids[i]) rows[k] = remote + i * 64;
            // Host readback rejects the full batch when Gate and EP membership differ.
            if (!rows[k]) return clear();
        }
    }
    global_tensor<const float, RowMajor<1, 4>> source(coeff);
    TLOAD(mix, source);
    TSTORE(destination, mix);
    for (unsigned col : {0u, 32u}) {
        Vec sum, shared;
        pto::TEXPANDS(sum, 0.f);
        for (unsigned k = 0; k < TopK; ++k) {
            Vec value;
            combine::load_bf16(value, rows[k] + col);
            pto::TMULS(value, value, s.weights[k]);
            pto::TADD(sum, sum, value);
        }
        combine::load_bf16(shared, down + (Tokens + token) * 64 + col);
        combine::finish_half(sum, shared, post_z + col, coeff, output + col);
    }
}
}  // namespace dsv41::draft

extern "C" void kernel_entry(int64_t *args) {
    using namespace dsv41::draft;
    auto data = [&](unsigned n) {
        const auto &view = *reinterpret_cast<const Tensor *>(args[n]);
        return reinterpret_cast<uint8_t *>(view.buffer.addr + view.start_offset * get_element_size(view.dtype));
    };
    const unsigned pe = get_pe_id();
    operator_linx::invoke(args, [&] {
        for (unsigned t = pe; t < Tokens; t += 4)
            combine_token(
                t, args[9], reinterpret_cast<const Selection *>(data(0))[t],
                *reinterpret_cast<const Dispatch *>(data(1)), reinterpret_cast<BF *>(data(2)),
                reinterpret_cast<BF *>(data(3)) + t * TopK * 64, reinterpret_cast<const int32_t *>(data(4)) + t * TopK,
                reinterpret_cast<BF *>(data(5)) + t * 256, reinterpret_cast<const float *>(data(6)) + t * 24,
                reinterpret_cast<BF *>(data(7)) + t * 256, reinterpret_cast<float *>(data(8)) + t * 4
            );
        pipe_sync();
    });
}
