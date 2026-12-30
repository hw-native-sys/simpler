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
#include <algorithm>
#include <array>
#include "kernel.h"
#include <wse/collective.h>
#include <wse/pipe_sync.h>
#include "../orchestration/layout.h"
#include "tensor.h"
#include "intrinsic.h"

namespace {
template <class T>
T *address(int64_t value) {
    auto *tensor = reinterpret_cast<Tensor *>(value);
    return reinterpret_cast<T *>(tensor->buffer.addr) + tensor->start_offset;
}
}  // namespace

template <bool Full, bool Cache>
void pipeline(int64_t *args) {
    constexpr int Offset = Cache ? 12 : 4;
    operator_linx::invoke(args, [&] {
        const auto *params = args + Offset;
        const unsigned pe = get_pe_id(), rank = params[0], owner = Full ? 0 : params[4], rows = params[2],
                       mode = params[3];
        auto block = wse::init_block_group(args);
        auto group = wse::init_group(args, params[1]);
        auto *base = address<uint8_t>(args[0]);
        const auto &layout = *reinterpret_cast<const dsv41::indexer_k::Layout *>(base);
        auto *weights = address<uint8_t>(args[2]);
        auto *records = address<uint8_t>(args[3]);
        auto *partial = reinterpret_cast<float *>(base + layout.partial);
        const auto &coll = *reinterpret_cast<const dsv41::indexer_k::CollectiveTables *>(base + layout.lanes);
        auto *comm = !Cache && rank != owner ? address<uint8_t>(args[3]) : base + layout.comm;
        pipe_sync();
        group.sync();
        dsv41_li_frontend::wk_partial<64>(
            partial, Full ? reinterpret_cast<__bf16 *>(address<uint8_t>(args[1])) : address<__bf16>(args[1]),
            reinterpret_cast<__bf16 *>(weights), 0, 128, 64, 128
        );
        pipe_sync();
        block.sync();
        if (pe == 0) {
            wse::gather(args, coll.gather.group, coll.gather.buffers, rows * 512u);
        }
        pipe_sync();
        block.sync();
        if (rank == owner) {
            // Gather places the owner first. Restore logical rank order before FP32 addition.
            for (unsigned row = 0; row < rows; ++row) {
                using Mem = pto::global_tensor<float, pto::RowMajor<32, 1>>;
                using Chunk = pto::VecTileM32<float, 32, 1, 32, 1>;
                auto *dst_row = partial + 128 * row + 32 * pe;
                auto *src_rows = reinterpret_cast<float *>(comm) + 128 * row + 32 * pe;
                const unsigned stride = rows * 128;
                Chunk total;
                Mem first(src_rows + (owner ? stride : 0));
                pto::TLOAD(total, first);
                for (unsigned r = 1; r < 8; ++r) {
                    const unsigned slot = r == owner ? 0 : r + (r < owner);
                    Mem next(src_rows + slot * stride);
                    Chunk part;
                    pto::TLOAD(part, next);
                    pto::TADD(total, total, part);
                }
                Mem result(dst_row);
                pto::TSTORE(result, total);
            }
            pipe_sync();
            block.sync();
            auto *rope = reinterpret_cast<__bf16 *>(base + layout.rope);
            dsv41_li_frontend::KPostArgs post{
                partial,
                reinterpret_cast<__bf16 *>(weights + 16384),
                reinterpret_cast<float *>(Full ? reinterpret_cast<uint8_t *>(params[4]) : base + layout.sine),
                reinterpret_cast<float *>(Full ? reinterpret_cast<uint8_t *>(params[5]) : base + layout.cosine),
                mode != 2 ? (Full && params[6] ? reinterpret_cast<__bf16 *>(params[6]) :
                                                 reinterpret_cast<__bf16 *>(weights + 16640)) :
                            nullptr,
                rope,
                layout.output ? reinterpret_cast<__bf16 *>(base + layout.output) : rope,
                0,
                int(rows)
            };
            if (mode == 2) dsv41_li_frontend::k_postprocess_roped(post, pe, block, records);
            else dsv41_li_frontend::k_postprocess(post, pe, block, records);
            pipe_sync();
            block.sync();
        }
        if constexpr (Cache) {
            if (pe == 0) {
                wse::broadcast(args, coll.bcast.group, coll.bcast.buffers, rows * 68u);
            }
            pipe_sync();
            block.sync();
            // A local rendezvous marks the delayed replica in the synchronization trace.
            if (rank == 7 && params[Full ? 7 : 5]) {
                for (int64_t i = 0; i < params[Full ? 7 : 5]; ++i)
                    pipe_sync();
                block.sync();
            }
            dsv41::indexer_k::write_records(records, args + 4, rows, pe);
            pipe_sync();
        }
    });
}
extern "C" void kernel_entry(int64_t *args) {
    const auto &layout = *reinterpret_cast<const dsv41::indexer_k::Layout *>(address<uint8_t>(args[0]));
    if (!layout.standalone) pipeline<true, true>(args);
    else if (layout.standalone == 2) pipeline<false, true>(args);
    else pipeline<false, false>(args);
}
