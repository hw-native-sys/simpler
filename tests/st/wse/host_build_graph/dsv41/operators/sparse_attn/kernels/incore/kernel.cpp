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
#include "../../../../common/sparse_attn/kernel.cpp"
#include "../../../../common/linx_core_context.h"
#include "../orchestration/layout.h"
#include "tensor.h"

template <class T>
static T *sparse_tensor(int64_t value) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(value);
    return reinterpret_cast<T *>(tensor.buffer.addr + tensor.start_offset * get_element_size(tensor.dtype));
}

static void execute_sparse_attn_native(int64_t *args) {
    using namespace sparse_attn_layout;
    auto *workspace = sparse_tensor<uint8_t>(args[0]);
    const auto *meta = reinterpret_cast<const uint64_t *>(workspace + META);
    auto *query = meta[0] ? reinterpret_cast<BF *>(workspace + QUERY) : sparse_tensor<BF>(args[1]);
    auto *query_src = meta[0] ? sparse_tensor<BF>(args[1]) : nullptr;
    auto block = wse::init_block_group(args);
    auto barrier = wse::init_group(args, args[FIELDS + 1]);
    const unsigned rank = args[FIELDS];
    uint64_t bases[5];
    for (unsigned i = 0; i < 5; ++i)
        bases[i] = args[FIELDS + 2 + i];
    peer::Group lane{workspace, rank ? GATHERED_O : WORKSPACE_BYTES, rank, 5, bases, &barrier};
    sparse_attn_op::ThreadGroups groups[] = {{block, lane}, {block, lane}, {block, lane}, {block, lane}};
    auto *window = sparse_tensor<uint8_t>(args[4]);
    // In a selection-free launch the page-count word holds the remapped window offset.
    if (!meta[2] && meta[3]) {
        exchange::gather_rows(
            get_pe_id(args), 1, 1, exchange::UniformColumns{256 * 544},
            [&](unsigned, uint64_t) {
                return window;
            },
            workspace + meta[3]
        );
        pipe_sync();
        block.sync();
        window = workspace + meta[3];
    }
    execute(
        query, query_src, sparse_tensor<float>(args[2]), sparse_tensor<int32_t>(args[3]), meta[5], meta[6],
        reinterpret_cast<float *>(workspace + LOCAL_STAT), reinterpret_cast<float *>(workspace + ALL_STATS),
        reinterpret_cast<float *>(workspace + PARTIAL_O),
        rank ? nullptr : reinterpret_cast<float *>(workspace + GATHERED_O),
        rank ? nullptr : reinterpret_cast<BF *>(workspace + OUTPUT), reinterpret_cast<BF *>(workspace + KV_BLOCK),
        window, sparse_tensor<uint8_t>(args[5]), sparse_tensor<uint32_t>(args[6]), sparse_tensor<int32_t>(args[7]),
        meta[1], meta[2], meta[7] ? sparse_tensor<uint8_t>(args[8]) : nullptr, sparse_tensor<uint32_t>(args[9]),
        sparse_tensor<uint32_t>(args[10]), meta[3], meta[4], groups
    );
}

extern "C" void execute_sparse_attn(int64_t *args) {
    operator_linx::invoke(args, [&] {
        execute_sparse_attn_native(args);
    });
}
extern "C" void kernel_entry(int64_t *args) { execute_sparse_attn(args); }
