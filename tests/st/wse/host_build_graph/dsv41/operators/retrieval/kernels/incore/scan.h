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
#pragma once
#include "../../../../common/index_scan_tile.h"
#include "../../../../common/linx_core_context.h"
#include "../../../../common/selection_fa.h"
#include "../orchestration/layout.h"
#include "tensor.h"
#include "intrinsic.h"

namespace retrieval {
inline void scan(
    const wse::BlockGroup &block, const wse::Group &barrier, unsigned stripe, uint8_t *arena, uint8_t *query,
    const __bf16 *weight, uint32_t *split_pages, const peer::Group &key_group, const peer::Group &scale_group,
    const uint32_t *cand_pool
) {
    using namespace retrieval_layout;
    const auto *meta = reinterpret_cast<const uint64_t *>(arena);
    const unsigned start = meta[0], ratio = meta[1], pages = meta[2], padded = meta[3], local_k = meta[4],
                   local_b = meta[5], token = meta[6], capacity = meta[9];
    const unsigned pe = get_pe_id();
    const bool publish_fa = meta[11];
    peer::Group lane{arena + summary_offset(padded, capacity),
                     uint64_t(2 + 2 * (local_k + local_b)) * 4,
                     stripe,
                     15,
                     meta + 16,
                     &barrier};
    index_scan_tile::run(
        (start + token + 1) / ratio, pages, local_k, local_b, stripe, pe, split_pages, arena + work_offset(padded),
        query, weight, reinterpret_cast<__bf16 *>(arena + SCORES),
        reinterpret_cast<int32_t *>(arena + summary_offset(padded, capacity)),
        reinterpret_cast<index_scan_tile::Scratch *>(arena + select_work_offset(padded)),
        reinterpret_cast<int32_t *>(arena + ids_offset(padded)),
        reinterpret_cast<__bf16 *>(arena + compact_scores_offset(padded, capacity)),
        reinterpret_cast<uint32_t *>(arena + PREFIX),
        reinterpret_cast<int32_t *>(arena + received_offset(padded, capacity, local_k, local_b)),
        reinterpret_cast<int32_t *>(arena + selected_offset(padded, capacity, local_k, local_b)),
        reinterpret_cast<int32_t *>(arena + block_output_offset(padded, capacity, local_k, local_b)), key_group,
        scale_group, lane, block, !publish_fa, cand_pool
    );
    if (!publish_fa) return;
    const uint64_t root_address =
        meta[16] + selected_offset(padded, capacity, local_k, local_b) - summary_offset(padded, capacity);
    const uint64_t output = stripe ? received_offset(padded, capacity, local_k, local_b) :
                                     workspace_bytes(padded, capacity, local_k, local_b);
    dsv41::publish_selection_fa(lane, block, pe, root_address, stripe < 10 ? arena + output : nullptr);
}
}  // namespace retrieval
