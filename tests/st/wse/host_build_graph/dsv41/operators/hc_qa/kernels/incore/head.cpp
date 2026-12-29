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
#include <wse/pipe_sync.h>
#include "tensor.h"
#include "intrinsic.h"
#include "../../../../common/linx_core_context.h"
#include "../orchestration/head_layout.h"
#include "mix_ops.h"

namespace dsv41::hc_head {
template <class T>
static T *address(int64_t arg) {
    const auto &t = *reinterpret_cast<const Tensor *>(arg);
    return reinterpret_cast<T *>(t.buffer.addr + t.start_offset);
}

static void normalize(int64_t *args) {
    const unsigned pe = get_pe_id(), valid_rows = args[6];
    auto *input = address<__bf16>(args[0]);
    auto *pre = address<float>(args[1]);
    auto *gamma = address<__bf16>(args[2]);
    auto *h = address<__bf16>(args[3]);
    auto *z = address<__bf16>(args[4]);
    auto &work = *address<Statistics>(args[5]);
    auto *scratch = work.scratch[pe];
    for (unsigned t = 2 * pe; t < 2 * pe + 2; ++t) {
        if (t >= valid_rows) {
            hc_qa_math::Vector<__bf16, Width> zero;
            hc_qa_math::Memory<__bf16, Width> out_h(h + t * Width), out_z(z + t * Width);
            pto::TEXPANDS(zero, __bf16{0});
            pto::TSTORE(out_h, zero);
            pto::TSTORE(out_z, zero);
            work.partial[t] = 0;
            continue;
        }
        float unused = 0, sum = 0;
        for (unsigned col = 0; col < Width; col += 32)
            hc_qa_math::mix_chunk<32, false>(
                input + 4 * t * Width + col, Width, pre + t * 4, h + t * Width + col, scratch, unused, sum
            );
        work.partial[t] = sum;
    }
    pipe_sync();
    auto block = wse::init_block_group(args);
    block.sync();
    if (pe == 0) wse::allgather(args, work.square.group, work.square.buffers, sizeof(work.partial));
    block.sync();
    for (unsigned t = 2 * pe; t < 2 * pe + 2 && t < valid_rows; ++t) {
        // Keep the HC QA reduction's ascending hidden-rank order.
        float sum = 0;
        for (const auto &row : work.contributions)
            sum += row[t];
        const float inv = 1.0f / hc_qa_math::sqrt_value(sum * (1.0f / 5120) + DSV41_LAYER_RMS_NORM_EPS, scratch);
        for (unsigned col = 0; col < Width; col += 32) {
            hc_qa_math::Vector<__bf16, 32> norm;
            hc_qa_math::normalize32(h + t * Width + col, gamma + col, inv, z + t * Width + col, norm);
        }
    }
    pipe_sync();
    block.sync();
}
}  // namespace dsv41::hc_head

extern "C" void kernel_entry(int64_t *args) {
    operator_linx::invoke(args, [&] {
        dsv41::hc_head::normalize(args);
    });
}
