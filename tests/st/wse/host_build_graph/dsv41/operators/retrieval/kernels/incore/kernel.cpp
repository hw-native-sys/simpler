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
#include "../../../../common/index_scan_tile.h"
#include "../../../../common/linx_core_context.h"
#include "../../../../common/selection_fa.h"
#include "../orchestration/layout.h"
#include "tensor.h"
#include "intrinsic.h"
template <class T>
static T *scan_tensor(int64_t value) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(value);
    return reinterpret_cast<T *>(tensor.buffer.addr + tensor.start_offset * get_element_size(tensor.dtype));
}
extern "C" void retrieval_scan_and_select(int64_t *args) {
    using namespace retrieval_layout;
    auto *arena = scan_tensor<uint8_t>(args[0]);
    const auto *meta = reinterpret_cast<const uint64_t *>(arena);
    const unsigned start = meta[0], ratio = meta[1], pages = meta[2], padded = meta[3], local_k = meta[4],
                   local_b = meta[5], token = meta[6], stripe = meta[7], capacity = meta[9];
    const unsigned pe = get_pe_id(), device = meta[10];
    const bool publish_fa = meta[11];
    auto block = wse::init_block_group(args);
    auto barrier = wse::init_group(args, args[9] + pe);
    const auto *keys = scan_tensor<peer::Endpoint>(args[5]);
    const auto *scales = scan_tensor<peer::Endpoint>(args[6]);
    auto key_group =
        peer::mixed_group(reinterpret_cast<uint8_t *>(keys[0].sram), keys[0].extent, token, 8, keys, device);
    auto scale_group =
        peer::mixed_group(reinterpret_cast<uint8_t *>(scales[0].sram), scales[0].extent, token, 8, scales, device);
    const auto *cand_pool = meta[12] ? scan_tensor<uint32_t>(args[4]) : nullptr;
    if (!cand_pool) {
        auto *routes = reinterpret_cast<peer::RouteObservation *>(arena + meta[13]);
        key_group.observations = routes + 8 * pe;
        scale_group.observations = routes + 8 * (4 + pe);
    }
    peer::Group lane{arena + summary_offset(padded, capacity),
                     uint64_t(2 + 2 * (local_k + local_b)) * 4,
                     stripe,
                     15,
                     meta + 16,
                     &barrier};
    index_scan_tile::run(
        (start + token + 1) / ratio, pages, local_k, local_b, stripe, pe, scan_tensor<uint32_t>(args[3]),
        arena + work_offset(padded), scan_tensor<uint8_t>(args[1]) + token * meta[8], scan_tensor<__bf16>(args[2]),
        reinterpret_cast<__bf16 *>(arena + SCORES),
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
extern "C" void kernel_entry(int64_t *args) {
    operator_linx::invoke(args, [&] {
        retrieval_scan_and_select(args);
    });
}
