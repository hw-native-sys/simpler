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

namespace dsv41_qli_topk {
using namespace pto;
// A physical core owns one sequence shard and ALL 32 heads.
// K[128 tokens,128 D] @ Q[32 heads,128 D]^T -> [128 tokens,32 heads].
// Each PE keeps its own [32 tokens,32 heads] result in Local CUBE_M32.
using HeadVector = VecTileM32<__bf16, 32, 2, 32, 1>;

struct QueryTile {
    SharedTile<SharedMatrixRight<__fp4_e2m1x2, 32, 128>> payload;
    SharedTile<SharedMatrixRight<__fp8_e8m0, 32, 32, 32, 4>> scales;
    HeadVector weights;

    void load(uint8_t *records, const __bf16 *head_weights) {
        // FP4 GM row stride counts logical nibbles: a Q record is 68 bytes.
        global_tensor<__fp4_e2m1x2, RowMajor<32, 136>> gq(reinterpret_cast<__fp4_e2m1x2 *>(records));
        global_tensor<__fp8_e8m0, RowMajor<32, 68>> gqs(reinterpret_cast<__fp8_e8m0 *>(records + 64));
        global_tensor<const __bf16, RowMajor<32, 1>> gw(head_weights);
        SharedTile<SharedMatrixRight<__bf16, 32, 1>> shared_weights;
        TLOAD<1>(payload, gq);
        TLOAD<1>(scales, gqs);
        TLOAD<1>(shared_weights, gw);
        TMOV(weights, shared_weights);
    }
};

// The caller pads each K block to 128 tokens and reuses Q for the whole stripe.
inline void
compute_scores(__bf16 *scores, QueryTile &q, uint8_t *k_payload, uint8_t *k_scale, unsigned pe, unsigned rows) {
    using Head = CubeAccumulatorM32<float, 32, 1>;
    SharedTile<SharedMatrixLeft<__fp4_e2m1x2, 128, 128>> key_payload;
    SharedTile<SharedMatrixLeft<__fp8_e8m0, 128, 32, 128, 4>> key_scales;
    global_tensor<__fp4_e2m1x2, RowMajor<128, 128>> gk(reinterpret_cast<__fp4_e2m1x2 *>(k_payload));
    global_tensor<__fp8_e8m0, RowMajor<128, 4>> gks(reinterpret_cast<__fp8_e8m0 *>(k_scale));
    TLOAD<1>(key_payload, gk);
    TLOAD<1>(key_scales, gks);
    CubeAccumulatorM32<float, 32, 32> product;
    TMATMUL_MX<3>(product, key_payload, key_scales, q.payload, q.scales, fixp::keep_acc().relu());
    TileReader heads(product);
    HeadVector weighted_scores;
    TEXPANDS(weighted_scores, (__bf16)0.0f);
    // Broadcast the selected head across 32 tokens, preserving BF16 FMA order.
    for (int head = 0; head < 32; ++head) {
        auto cell = heads.template read<Head>(head);
        HeadVector positive, weight;
        VecTileM32<int32_t, 32, 1> controls;
        TCVT(positive, cell);
        TEXPANDS(controls, head);
        TSHUF(weight, q.weights, controls, 3ull | (4ull << 8));
        TFMA(weighted_scores, positive, weight, weighted_scores);
    }
    if (rows <= pe * 32) return;
    const unsigned valid = rows - pe * 32;
    global_tensor<__bf16, RowMajor<32, 1>> score_output(scores + pe * 32);
    if (valid >= 32) {
        TSTORE(score_output, weighted_scores);
    } else {
        VecTileM32<__bf16, 32, 2, DYNAMIC, 1> tail(valid);
        TMOV(tail, weighted_scores);
        TSTORE(score_output, tail);
    }
}
}  // namespace dsv41_qli_topk
