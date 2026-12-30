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
#include "k_path.hpp"
#include "write_records.h"
#include <wse/collective.h>
#include <wse/pipe_sync.h>
#include "../../../../common/linx_core_context.h"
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

extern "C" void k_pipeline_entry4threads(int64_t *args) {
    operator_linx::invoke(args, [&] {
        const unsigned pe = get_pe_id(), rank = args[2], owner = args[3], rows = args[4], mode = args[5];
        auto block = wse::init_block_group(args);
        auto group = wse::init_group(args, args[7]);
        auto *base = address<uint8_t>(args[0]);
        const auto &layout = *reinterpret_cast<const dsv41::k::Layout *>(base);
        auto *partial = reinterpret_cast<float *>(base + layout.partial);
        const auto &coll = *reinterpret_cast<const dsv41::k::CollectiveTables *>(base + layout.lanes);
        auto *comm = base + layout.comm;
        pipe_sync();
        group.sync();
        dsv41_li_frontend::wk_partial<64>(
            partial, address<__bf16>(args[1]), reinterpret_cast<__bf16 *>(base + layout.wk), 0, 128, 64, 128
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
                reinterpret_cast<__bf16 *>(base + layout.gamma),
                reinterpret_cast<float *>(base + layout.sine),
                reinterpret_cast<float *>(base + layout.cosine),
                layout.ht ? reinterpret_cast<__bf16 *>(base + layout.ht) : nullptr,
                rope,
                layout.output ? reinterpret_cast<__bf16 *>(base + layout.output) : rope,
                0,
                int(rows)
            };
            if (mode == 2) dsv41_li_frontend::k_postprocess_roped(post, pe, block, base + layout.records);
            else dsv41_li_frontend::k_postprocess(post, pe, block, base + layout.records);
            pipe_sync();
            block.sync();
        }
        if (args[8]) {
            if (pe == 0) {
                wse::broadcast(args, coll.bcast.group, coll.bcast.buffers, rows * 68u);
            }
            pipe_sync();
            block.sync();
            // A local rendezvous marks the delayed replica in the synchronization trace.
            if (rank == 7 && args[12]) {
                for (int64_t i = 0; i < args[12]; ++i)
                    pipe_sync();
                block.sync();
            }
            auto *codes = reinterpret_cast<uint8_t *>(args[9]);
            auto *scales = reinterpret_cast<uint8_t *>(args[10]);
            auto *combined = reinterpret_cast<uint8_t *>(args[11]);
            if (!codes || !scales || !combined) __builtin_trap();
            dsv41::k::write_records(
                base + layout.records, codes, scales, combined, layout.first_row, layout.split, layout.combined, rows,
                pe
            );
            pipe_sync();
        }
    });
}
extern "C" void kernel_entry(int64_t *args) { k_pipeline_entry4threads(args); }
