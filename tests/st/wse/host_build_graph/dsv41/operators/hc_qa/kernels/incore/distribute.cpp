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
#include <wse/collective.h>
#include <wse/pipe_sync.h>
#include "tensor.h"
#include "intrinsic.h"
#include "../../../../common/linx_core_context.h"
#include "../orchestration/head_layout.h"

extern "C" void kernel_entry(int64_t *args) {
    using namespace dsv41::hc_head;
    const auto &state = *reinterpret_cast<const Tensor *>(args[1]);
    auto &work = *reinterpret_cast<Distribution *>(state.buffer.addr + state.start_offset);
    // Only the 80 sending ranks have a Z input. On receive-only ranks
    // the first argument names the read-only table outside the state view.
    const auto &source = *reinterpret_cast<const Tensor *>(args[0]);
    const auto &table = state.nbytes() == offsetof(Distribution, replica) ?
                            *reinterpret_cast<const Tables<VocabRanks> *>(source.buffer.addr + source.start_offset) :
                            work.replica;
    const auto &replica = *reinterpret_cast<const Tensor *>(args[2]);
    auto *out = reinterpret_cast<__bf16 *>(replica.buffer.addr + replica.start_offset);
    operator_linx::invoke(args, [&] {
        const unsigned pe = get_pe_id();
        auto block = wse::init_block_group(args);
        if (pe == 0) wse::allgatherv(args, table.group, table.buffers, Hidden);
        block.sync();
        // Each PE transposes one quarter from [rank,row,64] to [row,rank,64].
        const auto row = (pe / 2) * 4;
        for (unsigned rank = pe % 2; rank < HiddenRanks; rank += 2) {
            pto::VecTileM16<__bf16, 4, Width> tile;
            pto::global_tensor<__bf16, pto::RowMajor<4, Width>> from(
                reinterpret_cast<__bf16 *>(work.packed[rank][row])
            );
            pto::global_tensor<__bf16, pto::RowMajor<4, HiddenRanks * Width>> to(
                out + (row * HiddenRanks + rank) * Width
            );
            pto::TLOAD(tile, from);
            pto::TSTORE(to, tile);
        }
        pipe_sync();
        block.sync();
    });
}
