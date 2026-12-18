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
#include "../../../k/kernels/incore/k_path.hpp"
#include "../../../../common/linx_core_context.h"
#include "../orchestration/layout.h"
#include "tensor.h"
#include "intrinsic.h"
using namespace dsv41_li_frontend;
template <class T>
static T *address(int64_t value) {
    auto *t = reinterpret_cast<Tensor *>(value);
    return reinterpret_cast<T *>(t->buffer.addr) + t->start_offset;
}
namespace {
using namespace layout::k;
void sum_rows(int64_t *args, float *partial, unsigned rows, unsigned owner) {
    using namespace pto;
    const auto group = wse::init_group(args, 0);
    const auto rank = group.rank();
    if (group.size() != Members || owner >= Members || rows == 0 || rows > Members || rank != args[12])
        throw std::invalid_argument("invalid K reduction geometry");
    const auto src = group.address(partial);
    const DmaAddr reduced{src.offset + Payload};
    constexpr DmaOp sum{DmaAccess::Write, DmaDelivery::Unicast, DmaAtomicOp::None, DmaReduceOp::Sum, DmaType::F32};
    constexpr auto traffic = DmaTrafficClass::Deterministic;
    if constexpr (SplitRows) {
        dma_collective_async(src, Row, DmaCollective::ReduceScatter, group, sum, traffic, TAG_REDUCE_SCATTER);
    } else {
        dma_collective_async(src, rows * Row, DmaCollective::Reduce, group, sum, traffic, TAG_REDUCE);
    }
    group.sync();

    // Preserve the original FP32 order even when the postprocessing owner is not rank zero.
    DmaLayout route(Members);
    const auto count = SplitRows ? rows : 1u;
    const auto bytes = SplitRows ? Row : rows * Row;
    if (rank < count) route[owner] = {0, rank * bytes, bytes};
    dma_collective_async(reduced, route, DmaCollective::AllToAllV, group, {DmaAccess::Write}, traffic, TAG_OWNER);
    group.sync();
}
}  // namespace

extern "C" void k_pipeline_entry4threads(int64_t *args) {
    operator_linx::invoke(args, [&] {
        const unsigned pe = get_pe_id(), rows = args[10], owner = args[11], rank = args[12];
        const auto block = wse::init_block_group(args);
        block.sync();
        wk_partial<64>(address<float>(args[2]), address<__bf16>(args[0]), address<__bf16>(args[1]), 0, 128, 64, 128);
        block.sync();
        if (pe == 0) sum_rows(args, address<float>(args[2]), rows, owner);
        block.sync();
        if (rank != owner) return;
        KPostArgs post{
            address<float>(args[2]),
            address<__bf16>(args[3]),
            address<float>(args[4]),
            address<float>(args[5]),
            address<__bf16>(args[6]),
            address<__bf16>(args[7]),
            address<__bf16>(args[8]),
            0,
            int(rows)
        };
        if (args[13] == 2) k_postprocess_roped(post, pe, block, address<uint8_t>(args[9]));
        else k_postprocess(post, pe, block, address<uint8_t>(args[9]));
        if (args[14]) block.sync();
    });
}
extern "C" void kernel_entry(int64_t *args) { k_pipeline_entry4threads(args); }
