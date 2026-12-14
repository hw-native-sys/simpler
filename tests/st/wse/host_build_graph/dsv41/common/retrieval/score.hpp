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
// Direct kernel interface: pointers name shard-local buffers. token_count may
// be non-multiple of 128; the caller provides zero-padded input capacity rounded
// up to 128 and matching score capacity. No QK intermediate is stored in SRAM.
// BlockGroup only supplies a four-PE sync(); no WSE types are required.
template <class BlockGroup>
inline void compute_scores(
    __bf16 *scores, uint8_t *q_records, uint8_t *k_payload, uint8_t *k_scale, const __bf16 *weights, int token_count,
    int pe, const BlockGroup &block
) {
    using K = SharedMatrixLeft<__fp4_e2m1x2, 128, 128>;
    using Q = SharedMatrixRight<__fp4_e2m1x2, 32, 128>;
    using KS = SharedMatrixLeft<__fp8_e8m0, 128, 32, 128, 4>;
    using QS = SharedMatrixRight<__fp8_e8m0, 32, 32, 32, 4>;
    using Product = CubeAccumulatorM32<float, 32, 32>;
    using Head = CubeAccumulatorM32<float, 32, 1>;
    // One valid head column; BF16 M32 still allocates a full two-column CELL.
    using V = VecTileM32<__bf16, 32, 2, 32, 1>;
    for (int offset = 0; offset < token_count; offset += 128) {
        // Split inputs start at this shard's arbitrary begin and own capacity rows,
        // rounded to 128 by deployment. Caller-provided padding is part of the input tile;
        // a full Shared load never reaches the next shard or beyond this allocation.
        const int local = offset;
        SharedTile<K> key_payload;
        SharedTile<Q> query_payload;
        SharedTile<KS> key_scales;
        SharedTile<QS> query_scales;
        global_tensor<__fp4_e2m1x2, RowMajor<128, 128>> gk(reinterpret_cast<__fp4_e2m1x2 *>(k_payload + local * 64));
        // FP4 GM row stride counts logical nibbles: a Q record is 68 bytes.
        global_tensor<__fp4_e2m1x2, RowMajor<32, 136>> gq(reinterpret_cast<__fp4_e2m1x2 *>(q_records));
        global_tensor<__fp8_e8m0, RowMajor<128, 4>> gks(reinterpret_cast<__fp8_e8m0 *>(k_scale + local * 4));
        global_tensor<__fp8_e8m0, RowMajor<32, 68>> gqs(reinterpret_cast<__fp8_e8m0 *>(q_records + 64));
        // Load quantized operands/scales, then compute all head scores in CUBE.
        TLOAD<1>(key_payload, gk);
        TLOAD<1>(query_payload, gq);
        TLOAD<1>(key_scales, gks);
        TLOAD<1>(query_scales, gqs);
        Product product;
        TMATMUL_MX<3>(product, key_payload, key_scales, query_payload, query_scales, fixp::keep_acc().relu());
        TileReader heads(product);
        V weighted_scores;
        TEXPANDS(weighted_scores, (__bf16)0.0f);
        // Preserve the original head 0..31 BF16 FMA chain. Convert each FP32
        // head to BF16 before TFMA and round the single accumulator each time.
        for (int head = 0; head < 32; ++head) {
            auto cell = heads.template read<Head>(head);
            V positive, weight;
            TCVT(positive, cell);
            TEXPANDS(weight, weights[head]);
            TFMA(weighted_scores, positive, weight, weighted_scores);
        }
        global_tensor<__bf16, RowMajor<32, 1>> score_output(scores + offset + pe * 32);
        TSTORE(score_output, weighted_scores);
    }
    // Each PE/iteration writes disjoint scores. Join once before TopK preparation,
    // whose read partition can consume scores produced by another PE.
    block.sync();
}
}  // namespace dsv41_qli_topk
