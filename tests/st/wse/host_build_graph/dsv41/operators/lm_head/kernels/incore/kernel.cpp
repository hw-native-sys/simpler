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
#include "intrinsic.h"
#include "../orchestration/vocabulary.h"
#include "../../../../common/exchange/broadcast.h"
#include "../../../../common/linx_core_context.h"
using BF = __bf16;
using Input = exchange::BroadcastPanels<BF, 8, 5120, 64>;
using Right = pto::SharedTile<pto::SharedMatrixRight<BF, 8, 64>>;
using Sum = pto::CubeAccumulatorM32<float, 16, 8>;
struct Sums {
    Sum u[9];
    Sum m[8];
};
template <bool First, bool BankU>
__attribute__((always_inline)) static inline void update_group(BF *weight, Right &input, Sum &previous) {
    pto::CubeTileM32<BF, 16, 64> panel;
    pto::global_tensor<BF, pto::RowMajor<16, 5120>> weights(weight);
    pto::TLOAD(panel, weights);
    Sum result;
    if constexpr (First) pto::TMATMUL(result, panel, input);
    else pto::TMATMUL_ACC(result, previous, panel, input, pto::fixp::Options<pto::FixpAttr::keep_acc()>{});
    previous = result;
}
template <bool First>
__attribute__((always_inline)) static inline void
project_panel(const Input &input, unsigned k, BF *weight, unsigned pe, unsigned width, Sums &sums) {
    Right right;
    input.load(right, k);
    for (unsigned group = 0; group < 9; ++group) {
        update_group<First, true>(weight + (group * 64 + pe * 16) * 5120, right, sums.u[group]);
    }
    for (unsigned group = 9; group < 17; ++group) {
        const unsigned n = group * 64 + pe * 16;
        update_group<First, false>(weight + (n < width ? n : 1024) * 5120, right, sums.m[group - 9]);
    }
}
template <unsigned Group>
__attribute__((always_inline)) static inline void store_sum(BF *dst, unsigned width, Sums &sums) {
    pto::GlobalTensor<BF, pto::Shape<1, 1, 1, 16, 8>, pto::Stride<1, 1, 1, 1, pto::DYNAMIC>, pto::Layout::DN> output(
        dst, {}, {static_cast<int>(width)}
    );
    pto::CubeTileM32<BF, 16, 8> rounded;
    if constexpr (Group < 9) pto::TCVT(rounded, sums.u[Group]);
    else pto::TCVT(rounded, sums.m[Group - 9]);
    pto::TSTORE(output, rounded);
}
template <unsigned Group = 0>
__attribute__((always_inline)) static inline void publish(BF *dst, unsigned pe, unsigned width, Sums &sums) {
    const unsigned n = Group * 64 + pe * 16;
    if (n < width) store_sum<Group>(dst + n, width, sums);
    if constexpr (Group < 16) publish<Group + 1>(dst, pe, width, sums);
}
template <class T>
static T *pointer(int64_t value) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(value);
    // Deployment binds every field as a UINT8 view, so its element offset is in bytes.
    return reinterpret_cast<T *>(tensor.buffer.addr + tensor.start_offset);
}
extern "C" void vocab_project(int64_t *args) {
    const unsigned pe = get_pe_id();
#ifdef DSV41_LOCAL_HEAD
    const unsigned rank = args[3];
    auto *local = pointer<uint8_t>(args[0]);
    const uint64_t base = reinterpret_cast<uint64_t>(local);
    peer::Group group{local, 8 * 5120 * 2, 0, 1, &base};
#else
    const unsigned rank = args[4], device = args[5];
    auto group =
        peer::mixed_group(pointer<uint8_t>(args[0]), 8 * 5120 * 2, 0, 1, pointer<peer::Endpoint>(args[3]), device);
#endif
    Input input(group, pointer<BF>(args[0]));
    auto *weights = pointer<BF>(args[2]);
    const unsigned width = dsv41::vocab::boundary(rank + 1) - dsv41::vocab::boundary(rank);
    Sums sums;
    project_panel<true>(input, 0, weights, pe, width, sums);
    for (unsigned k = 64; k < 5120; k += 64)
        project_panel<false>(input, k, weights + k, pe, width, sums);
    publish(pointer<BF>(args[1]), pe, width, sums);
}
extern "C" void kernel_entry(int64_t *args) {
    operator_linx::invoke(args, [&] {
        vocab_project(args);
    });
}
