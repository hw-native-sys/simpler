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

#include <cstdint>

#include "common/sdma_warmup_layout.h"

namespace simpler {

// Both vector-only entries include <pto/pto-inst.hpp> before this header.
struct WarmIsaChannel {
    AICORE bool operator()(__gm__ uint8_t *workspace, uint32_t channel) const {
        // Sync ID 0 is local to this AIV. Each call drains the doorbell flag pair.
        return pto::comm::sdma::detail::WarmupSdmaControlPathForAiv(workspace, channel, 0U);
    }
};

// Each AIV visits a disjoint set of channels, with one cache line per result.
template <typename WarmChannel = WarmIsaChannel>
static inline AICORE void
warm_sdma_channels(__gm__ uint8_t *workspace, __gm__ uint8_t *status, uint32_t count, WarmChannel warm_channel = {}) {
    const uint32_t stride = static_cast<uint32_t>(get_block_num());
    for (uint32_t channel = static_cast<uint32_t>(get_block_idx()); channel < count; channel += stride) {
        const bool warmed = warm_channel(workspace, channel);
        auto *slot = reinterpret_cast<__gm__ uint32_t *>(status + channel * kSdmaWarmupStatusStrideBytes);
        *slot = warmed ? kSdmaWarmupStatusOk : kSdmaWarmupStatusFailed;
        pipe_barrier(PIPE_ALL);
        dcci(reinterpret_cast<__gm__ void *>(slot), cache_line_t::SINGLE_CACHE_LINE);
    }
    dsb(DSB_DDR);
}

}  // namespace simpler
