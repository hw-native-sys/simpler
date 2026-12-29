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

namespace dsv41::embedding {
template <class T>
static T *address(int64_t arg) {
    const auto &t = *reinterpret_cast<const Tensor *>(arg);
    return reinterpret_cast<T *>(t.buffer.addr + t.start_offset);
}

static void lookup(const int64_t *args, Workspace &f) {
    const unsigned rank = f.group.rank();
    unsigned count = 0, local = 0;
    for (unsigned row = 0; row < f.valid; ++row) {
        const auto id = f.ids[row];
        if (id < vocab::boundary(rank) || id >= vocab::boundary(rank + 1)) continue;
        ++local;
        const auto start = f.source + (id - vocab::boundary(rank)) * 10240;
        for (unsigned dst = 0; dst < 80; ++dst) {
            const auto base = f.destinations[dst];
            f.sends[count++] = {
                dst, start + dst * 128, base + unsigned(offsetof(Workspace, rows)) + row * 128, 128,
                base + unsigned(offsetof(Workspace, counter))
            };
        }
    }
    wse::AllToAllVReceive receive{};
    if (rank < 80) receive = {f.destinations[rank] + unsigned(offsetof(Workspace, counter)), (f.valid - local) * 128};
    wse::alltoallv(args, f.group, f.sends, count, receive);
}
}  // namespace dsv41::embedding

extern "C" void kernel_entry(int64_t *args) {
    using namespace dsv41::embedding;
    operator_linx::invoke(args, [&] {
        auto &f = *address<Workspace>(args[1]);
        auto *x = address<__bf16>(args[2]);
        auto *mix = address<float>(args[3]);
        auto block = wse::init_block_group(args);
        if (!get_pe_id()) lookup(args, f);
        block.sync();
        for (unsigned row = get_pe_id(); row < 8; row += 4) {
            const bool active = f.group.rank() < 80 && row < f.valid;
            for (unsigned stream = 0; stream < 4; ++stream)
                mix[row * 4 + stream] = active && !stream ? 1.f : 0.f;
            for (unsigned col = 0; col < 64; col += 32) {
                pto::VecTileM32<__bf16, 32, 1> tile;
                if (active) {
                    pto::global_tensor<__bf16, pto::RowMajor<32, 1>> src(reinterpret_cast<__bf16 *>(f.rows[row]) + col);
                    pto::TLOAD(tile, src);
                } else {
                    pto::VecTileM32<float, 32, 1> zero;
                    pto::TEXPANDS(zero, 0.f);
                    pto::TCVT(tile, zero);
                }
                for (unsigned stream = 0; stream < 4; ++stream) {
                    pto::global_tensor<__bf16, pto::RowMajor<32, 1>> dst(x + (row * 4 + stream) * 64 + col);
                    pto::TSTORE(dst, tile);
                }
            }
        }
    });
}
