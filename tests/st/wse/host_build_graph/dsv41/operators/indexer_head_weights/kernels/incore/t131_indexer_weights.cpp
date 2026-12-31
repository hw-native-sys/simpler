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
#include <array>
#include "tensor.h"
#include "intrinsic.h"
#include <wse/collective.h>
#include <wse/pipe_sync.h>
#include "../../../../kernels/incore/kernel.h"

namespace dsv41_li_frontend {
using namespace pto;

// Match the MAC's natural M64 output partition: 16 consecutive rows per PE.
// Logical tokens stay in input rows [0,Rows); padding/idle PEs are intentional.
// A future MAC profile changes this geometry, not the logical token ordering.
constexpr int kWeightsRowsPerPe = 16;

template <int Rows>
inline void weights_postprocess(const float *sum, __bf16 *out, float alpha, int pe) {
    static_assert(Rows > 0 && Rows <= 64);
    const int first = pe * kWeightsRowsPerPe;
    if (first >= Rows) return;
    const int count = Rows - first < kWeightsRowsPerPe ? Rows - first : kWeightsRowsPerPe;
    using F = VecTileM16<float, 16, 32, DYNAMIC, 32>;
    using B = VecTileM16<__bf16, 16, 32, DYNAMIC, 32>;
    F input(count), scaled(count);
    B result(count);
    global_tensor<float, RowMajor<16, 32>> from(const_cast<float *>(sum) + first * 32);
    global_tensor<__bf16, RowMajor<16, 32>> to(out + first * 32);
    TLOAD(input, from);
    TMULS(scaled, input, alpha);
    TCVT(result, scaled);
    TSTORE(to, result);
}

// BF16 X[Rows,KSlice] (bounded shared Matrix input) @ W.T[KSlice,32].
// Each PE stores its valid accumulator rows directly into the SUM input.
template <int KSlice = 64, int Rows = 8>
__attribute__((noinline)) void weights_project_partial(__bf16 *x, __bf16 *w_transposed, float *partial) {
    static_assert(KSlice > 0 && KSlice % 64 == 0);
    static_assert(Rows > 0 && Rows <= 64);
    using A = SharedMatrixLeft<__bf16, 64, 64, Rows, 64>;
    using B = SharedMatrixRight<__bf16, 32, 64>;
    using C = CubeAccumulatorM16<float, kWeightsRowsPerPe, 32>;
    C accumulator, result;
#pragma clang loop unroll(full)
    for (int k = 0; k < KSlice; k += 64) {
        SharedTile<A> at;
        SharedTile<B> bt;
        global_tensor<__bf16, RowMajor<Rows, KSlice>> ga(x + k);
        global_tensor<__bf16, RowMajor<32, KSlice>> gb(w_transposed + k);
        TLOAD<1>(at, ga);
        TLOAD<1>(bt, gb);
        if constexpr (KSlice == 64) TMATMUL(result, at, bt, fixp::keep_acc());
        else if (k == 0) TMATMUL(accumulator, at, bt, fixp::keep_acc().raw_acc());
        else if (k + 64 == KSlice) TMATMUL_ACC(result, accumulator, at, bt, fixp::keep_acc().acc_hint());
        else TMATMUL_ACC(accumulator, accumulator, at, bt, fixp::keep_acc().raw_acc().acc_hint());
    }
    const int first = get_thread_idx() * kWeightsRowsPerPe;
    if (first >= Rows) return;
    const int count = Rows - first < kWeightsRowsPerPe ? Rows - first : kWeightsRowsPerPe;
    using F = VecTileM16<float, 16, 32, DYNAMIC, 32>;
    F source(count), bounded(count);
    source.data() = result.data();
    // Publish the runtime valid-row descriptor, rather than just narrowing a
    // C++ alias. FP32 -> FP32 materialization does not add numerical rounding.
    TCVT(bounded, source);
    global_tensor<float, RowMajor<16, 32>> sum_input(partial + first * 32);
    TSTORE(sum_input, bounded);
}
}  // namespace dsv41_li_frontend

#include "../orchestration/layout.h"
#define DSV41_INDEXER_EXCHANGE_INCORE
#include "../../../../common/communication/indexer_exchange.h"

namespace {
inline uint8_t *address(const Tensor &t) {
    return reinterpret_cast<uint8_t *>(t.buffer.addr) + t.start_offset * get_element_size(t.dtype);
}
}  // namespace

extern "C" void weights80_entry4threads(int64_t *args) {
    const bool owner = args[8] & 1;
    const bool projection = args[8] & 2;
    const unsigned pe = get_pe_id();
    auto group = wse::init_group(args, args[9]);
    auto block = wse::init_block_group(args);
    const auto &input = *reinterpret_cast<const Tensor *>(args[1]);
    operator_linx::invoke(args, [&] {
        using namespace dsv41::indexer_head_weights;
        pipe_sync();
        group.sync();
        if (projection) {
            const auto &panel = *reinterpret_cast<const Tensor *>(args[2]);
            const auto &partial = *reinterpret_cast<const Tensor *>(args[3]);
            dsv41_li_frontend::weights_project_partial<64, 8>(
                reinterpret_cast<__bf16 *>(address(input)), reinterpret_cast<__bf16 *>(address(panel)),
                reinterpret_cast<float *>(address(partial))
            );
            pipe_sync();
            block.sync();
        }
        if (pe == 0) {
            const auto fragments = uint32_t(uint64_t(args[8]) >> 32);
            if (fragments >> 16 != sizeof(Table<Ranks>)) __builtin_trap();
            const auto *table_base = dsv41::indexer_exchange::joined_input(args, 0, fragments);
            const auto &table = *reinterpret_cast<const Table<Ranks> *>(table_base);
            wse::reduce<float>(args, table.group, table.buffers, Payload, wse::ReduceOp::SUM);
        }
        pipe_sync();
        block.sync();
        if (owner) {
            const auto &sum = *reinterpret_cast<const Tensor *>(args[projection ? 4 : 2]);
            const auto &output = *reinterpret_cast<const Tensor *>(args[projection ? 5 : 3]);
            dsv41_li_frontend::weights_postprocess<8>(
                reinterpret_cast<const float *>(address(sum)), reinterpret_cast<__bf16 *>(address(output)), 1.f / 64, pe
            );
            pipe_sync();
        }
    });
}
extern "C" void kernel_entry(int64_t *args) { weights80_entry4threads(args); }
