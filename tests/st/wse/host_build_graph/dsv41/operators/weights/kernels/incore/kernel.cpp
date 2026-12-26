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
#include "../../../../common/collective_group.h"
#include <wse/pipe_sync.h>
#include "../../../../common/linx_core_context.h"
#include "weights_path.hpp"
#include "../orchestration/layout.h"

namespace {
inline uint8_t *address(const Tensor &t) {
    return reinterpret_cast<uint8_t *>(t.buffer.addr) + t.start_offset * get_element_size(t.dtype);
}

struct WeightsReduce {
    std::array<uint32_t, dsv41::weights::Ranks> indices;
    std::array<wse::CollectiveBuffer, dsv41::weights::Ranks> buffers;
};
}  // namespace

extern "C" void weights80_entry4threads(int64_t *args) {
    const auto &arena = *reinterpret_cast<const Tensor *>(args[0]);
    uint8_t *base = address(arena);
    const auto &h = *reinterpret_cast<const dsv41::weights::Control *>(base);
    const unsigned pe = get_pe_id();
    if (args[2] || h.rank >= 80 || h.owner >= 80 || h.extent != arena.nbytes()) __builtin_trap();
    auto group = wse::init_group(args, args[3]);
    auto block = wse::init_block_group(args);
    const auto &input = *reinterpret_cast<const Tensor *>(args[1]);
    operator_linx::invoke(args, [&] {
        using namespace dsv41::weights;
        pipe_sync();
        group.sync();
        if (h.projection) {
            dsv41_li_frontend::weights_project_partial<64, 8>(
                reinterpret_cast<__bf16 *>(address(input)), reinterpret_cast<__bf16 *>(base + h.wt),
                reinterpret_cast<float *>(base + h.partial)
            );
            pipe_sync();
            block.sync();
        }
        if (pe == 0) {
            const auto &table = *reinterpret_cast<const WeightsReduce *>(base + h.lanes);
            wse::reduce<float>(
                args, dsv41::collective_group(group, table.indices), table.buffers, 1024u, wse::ReduceOp::SUM
            );
        }
        pipe_sync();
        block.sync();
        if (h.rank == h.owner) {
            dsv41_li_frontend::weights_postprocess<8>(
                reinterpret_cast<const float *>(base + h.comm), reinterpret_cast<__bf16 *>(base + h.result), 1.f / 64,
                pe
            );
            pipe_sync();
        }
    });
}
extern "C" void kernel_entry(int64_t *args) { weights80_entry4threads(args); }
