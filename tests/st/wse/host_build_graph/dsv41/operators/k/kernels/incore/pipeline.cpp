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
#include "../../../../common/linx_core_context.h"
#include "../../../../common/allreduce/inplace.h"
#include "../../../../common/peer.h"
#include "tensor.h"
#include "intrinsic.h"
using namespace dsv41_li_frontend;
template <class T>
static T *address(int64_t value) {
    auto *t = reinterpret_cast<Tensor *>(value);
    return reinterpret_cast<T *>(t->buffer.addr) + t->start_offset;
}
template <unsigned Rows>
static void reduce_rows(const peer::Group &lane, float *p, unsigned owner) {
    allreduce::sum_inplace<Rows, 32, 128, 8>(lane, {p}, allreduce::Phase::Complete, 0, owner);
}
extern "C" void k_pipeline_entry4threads(int64_t *args) {
    operator_linx::invoke(args, [&] {
        const unsigned pe = get_pe_id(), rows = args[14], owner = args[15], rank = args[16];
        const auto block = wse::init_block_group(args);
        auto barrier = wse::init_group(args, pe);
        const auto *endpoints = address<peer::Endpoint>(args[12]);
        auto lane = peer::mixed_group(
            reinterpret_cast<uint8_t *>(address<float>(args[2])), 128 * 128 * 4, rank, 8, endpoints, unsigned(args[17]),
            &barrier
        );
        uint64_t bases[8];
        for (unsigned member = 0; member < 8; ++member)
            bases[member] = endpoints[member].sram;
        lane.local_bases = bases;
        lane.observations = address<peer::RouteObservation>(args[13]) + pe * 8;
        block.sync();
        wk_partial<64>(address<float>(args[2]), address<__bf16>(args[0]), address<__bf16>(args[1]), 0, 128, 64, 128);
        block.sync();
        float *p = address<float>(args[2]) + pe * 32;
        switch (rows) {
#define ROW(N)                          \
    case N:                             \
        reduce_rows<N>(lane, p, owner); \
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
        if (rank != owner) return;
        block.sync();
        KPostArgs post{
            address<float>(args[2]),
            address<__bf16>(args[3]),
            address<float>(args[4]),
            address<float>(args[5]),
            address<__bf16>(args[6]),
            address<__bf16>(args[7]),
            address<__bf16>(args[8]),
            address<__bf16>(args[9]),
            address<float>(args[10]),
            0,
            int(rows)
        };
        if (args[18] == 2) k_postprocess_roped(post, pe, block, address<uint8_t>(args[11]));
        else k_postprocess(post, pe, block, address<uint8_t>(args[11]));
        if (args[19]) block.sync();
    });
}
extern "C" void kernel_entry(int64_t *args) { k_pipeline_entry4threads(args); }
