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
#include "wse/tstore_with_notify.h"
#include "wse/dma.h"

namespace wse {
// Pack the valid tile rectangle into a contiguous output at a byte offset.
// The graph binds the counter. A completed TSTORE has no DMA source ticket.
template <typename Tile>
inline void tstore_with_notify(const int64_t *args, const Tensor &output, Tile &tile, uint64_t dst_offset = 0) {
    using Element = pto::linx_cpu::dtype_t<Tile>;
    const uint64_t rows = pto::linx_cpu::validRows(tile);
    const uint64_t cols = pto::linx_cpu::validCols(tile);
    const auto bytes = detail::tstore_bytes<Element>(rows, cols);
    detail::write_output(args, output, bytes, dst_offset, [&](uint64_t dst, uint64_t counter) {
        const auto *local = reinterpret_cast<const LocalContext *>(args[SPMD_LOCAL_CONTEXT_INDEX]);
        const auto *global = reinterpret_cast<const GlobalContext *>(args[SPMD_GLOBAL_CONTEXT_INDEX]);
        const auto &access = *reinterpret_cast<const SramAccess *>(global->sram_base + global->sram_access_offset);
        SramView view{};
        if (dst % alignof(Element) || !resolve_sram(global->sram_base, access, dst, bytes, view) ||
            view.owner == static_cast<uint32_t>(local->core_id))
            throw std::invalid_argument("WSE TSTORE notification requires an aligned remote SRAM output");
        pto::global_tensor<Element, pto::RowMajor<pto::DYNAMIC, pto::DYNAMIC>> target(
            reinterpret_cast<Element *>(dst), rows, cols, cols
        );
        detail::tstore_and_publish(target, tile, bytes, [&](uint32_t written) {
            if (!counter) return;
            detail::trace_output(args, output, dst_offset, written, 0);
            local->store_complete(local->notify_context, view.owner, counter, written);
        });
    });
}
}  // namespace wse
