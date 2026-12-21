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
#include "../../../../common/linx_core_context.h"
#include "../../../../common/allreduce/inplace.h"
#include "../../../../common/exchange/indexed_rows.h"
#include "weights_path.hpp"
#include "../orchestration/layout.h"

namespace {
inline uint8_t *address(const Tensor &t) {
    return reinterpret_cast<uint8_t *>(t.buffer.addr) + t.start_offset * get_element_size(t.dtype);
}
}  // namespace

extern "C" void weights80_entry4threads(int64_t *args) {
    const auto &arena = *reinterpret_cast<const Tensor *>(args[0]);
    uint8_t *base = address(arena);
    const auto &h = *reinterpret_cast<const dsv41::weights::Control *>(base);
    const unsigned pe = get_pe_id();
    if (args[2] || h.rank >= 80 || h.owner >= 80 || h.extent != arena.nbytes()) __builtin_trap();
    auto group = wse::init_group(args, args[3]);
    if (h.projection) {
        const auto &norm = *reinterpret_cast<const Tensor *>(args[1]);
        operator_linx::invoke(args, [&] {
            dsv41_li_frontend::weights_project_partial<64, 8>(
                reinterpret_cast<__bf16 *>(address(norm)), reinterpret_cast<__bf16 *>(base + h.wt),
                reinterpret_cast<float *>(base + h.partial)
            );
        });
    }
    pipe_sync();
    group.sync();
    if (pe == 0 && h.row < 8) {
        // Each row is reduced once. The directory stays in logical K64 rank order.
        const auto *table = reinterpret_cast<const peer::Endpoint *>(base + h.reduction);
        auto *row = base + h.partial + (h.projection ? h.row * 128 : 0);
        const auto lane = peer::mixed_group(row, 128, h.rank, 80, table, h.device);
        allreduce::sum_inplace<1, 32, 32, 80>(
            lane, {reinterpret_cast<float *>(row)}, allreduce::Phase::Reduce, h.rank, h.owner
        );
    }
    pipe_sync();
    group.sync();
    if (h.rank == h.owner) {
        const auto *table = reinterpret_cast<const peer::Endpoint *>(base + h.gather);
        for (unsigned row = 1 + pe; row < 8; row += 4)
            exchange::read_indexed_row(table[row - 1], 0, 128, 1, base + h.partial + row * 128);
    }
    pipe_sync();
    group.sync();
    if (h.rank == h.owner) {
        dsv41_li_frontend::weights_postprocess<8>(
            reinterpret_cast<const float *>(base + h.partial), reinterpret_cast<__bf16 *>(base + h.result), 1.f / 64, pe
        );
    }
    pipe_sync();
}
extern "C" void kernel_entry(int64_t *args) { weights80_entry4threads(args); }
