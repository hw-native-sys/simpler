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
#include "k_path.hpp"
#include "write_records.h"
#include "../../../../common/linx_core_context.h"
#include "../../../../common/allreduce/inplace.h"
#include "../../../../common/exchange/indexed_rows.h"
#include "../orchestration/layout.h"
#include "tensor.h"
#include "intrinsic.h"

namespace {
template <class T>
T *address(int64_t value) {
    auto *tensor = reinterpret_cast<Tensor *>(value);
    return reinterpret_cast<T *>(tensor->buffer.addr) + tensor->start_offset;
}

template <unsigned Rows>
void reduce_rows(
    float *partial, const peer::Endpoint *table, const wse::Group &barrier, unsigned rank, unsigned owner,
    unsigned device, unsigned pe
) {
    // Each live row has a different receiving Core. The remaining Cores contribute all rows.
    const bool active = (rank + 8 - owner) % 8 < Rows;
    peer::Group lane{reinterpret_cast<uint8_t *>(partial), Rows * 512, rank, 8};
    uint64_t bases[8];
    if (active) {
        if (!table) __builtin_trap();
        for (unsigned i = 0; i < 8; ++i) {
            if (table[i].device_id != device) __builtin_trap();
            bases[i] = reinterpret_cast<uint64_t>(exchange::range(table[i], 0, Rows * 512));
        }
        lane.local_bases = bases;
    }
    auto *piece = partial + pe * 32;
    pipe_sync();
    barrier.sync();
    if (active) allreduce::sum_inplace<Rows, 32, 128, 8>(lane, {piece}, allreduce::Phase::Reduce, owner, owner);
    pipe_sync();
    barrier.sync();
    if (rank == owner) allreduce::sum_inplace<Rows, 32, 128, 8>(lane, {piece}, allreduce::Phase::Gather, owner, owner);
    pipe_sync();
    barrier.sync();
}

void write_records(
    const dsv41::k::Layout &layout, uint8_t *base, int64_t *args, unsigned pe, unsigned rows, bool owner
) {
    auto *records =
        owner ? base + layout.records :
                exchange::range(*reinterpret_cast<const peer::Endpoint *>(base + layout.record_peer), 0, 68 * rows);
    auto *codes = reinterpret_cast<uint8_t *>(args[9]);
    auto *scales = reinterpret_cast<uint8_t *>(args[10]);
    auto *combined = reinterpret_cast<uint8_t *>(args[11]);
    if (!codes || !scales || !combined) __builtin_trap();
    dsv41::k::write_records(
        records, codes, scales, combined, layout.first_row, layout.split, layout.combined, rows, unsigned(args[6]),
        unsigned(get_core_id(args)), pe
    );
}
}  // namespace

extern "C" void k_pipeline_entry4threads(int64_t *args) {
    operator_linx::invoke(args, [&] {
        const unsigned pe = get_pe_id(), rank = args[2], owner = args[3], rows = args[4], mode = args[5];
        const unsigned device = args[6];
        auto block = wse::init_block_group(args);
        auto barrier = wse::init_group(args, args[7]);
        auto *base = address<uint8_t>(args[0]);
        const auto &layout = *reinterpret_cast<const dsv41::k::Layout *>(base);
        auto *partial = reinterpret_cast<float *>(base + layout.partial);
        auto *table = layout.sum_table ? reinterpret_cast<const peer::Endpoint *>(base + layout.sum_table) : nullptr;
        dsv41_li_frontend::wk_partial<64>(
            partial, address<__bf16>(args[1]), reinterpret_cast<__bf16 *>(base + layout.wk), 0, 128, 64, 128
        );
        switch (rows) {
#define ROW(N)                                                            \
    case N:                                                               \
        reduce_rows<N>(partial, table, barrier, rank, owner, device, pe); \
        break;
            ROW(1)
            ROW(2)
            ROW(3)
            ROW(4)
            ROW(5)
            ROW(6)
            ROW(7)
            ROW(8)
#undef ROW
        default:
            __builtin_trap();
        }
        if (rank == owner) {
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
            pipe_sync();
            barrier.sync();
            // A local rendezvous marks the delayed replica in the synchronization trace.
            if (rank == 7 && args[12]) {
                for (int64_t i = 0; i < args[12]; ++i)
                    pipe_sync();
                block.sync();
            }
            write_records(layout, base, args, pe, rows, rank == owner);
            pipe_sync();
            barrier.sync();
        }
    });
}
extern "C" void kernel_entry(int64_t *args) { k_pipeline_entry4threads(args); }
