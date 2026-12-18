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

#include <pto/pto-inst.hpp>

#include "comm/sdma_cmo_prefetch.h"

namespace simpler {

// Wait covers only this AIV's CMO queue. Wait for ISA dependencies separately.
struct PrefetchEvent {
    __gm__ uint8_t *workspace = nullptr;
    uint64_t post_id = 0;

    __aicore__ bool valid() const { return post_id != 0; }
    __aicore__ bool Wait(const pto::comm::AsyncSession &) const {
        return a5_sdma_cmo_prefetch_wait(workspace, post_id);
    }
};

// Independent prefetch only. Use the A5 Program Worker's DMA_WORKSPACE_SDMA address
// and capture the result with auto. The optional flag controls marker recording.
template <typename GlobalData>
inline __aicore__ PrefetchEvent
TPREFETCH_ASYNC(GlobalData &src, const pto::PrefetchAsyncContext &ctx, bool record_completion = true) {
    const auto elements = src.GetShape(pto::GlobalTensorDim::DIM_4);
    if (elements <= 0 || src.GetStride(pto::GlobalTensorDim::DIM_4) != 1) return {};
    for (int dim = 0; dim < 4; ++dim) {
        if (src.GetShape(dim) != 1 || src.GetStride(dim) != elements) return {};
    }
    const uint64_t bytes = static_cast<uint64_t>(elements) * sizeof(typename GlobalData::RawDType);
    auto *ws = sdma_cmo::workspace_for(ctx.workspace);
    return {ws, a5_sdma_cmo_prefetch_submit(ws, src.data(), bytes, record_completion)};
}

}  // namespace simpler
