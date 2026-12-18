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

#include <cstdint>
#include <pto/pto-inst.hpp>

#include "aicore/sdma_warmup.h"
#include "comm/sdma_cmo_prefetch.h"

namespace {
struct WarmCmoChannel {
    AICORE bool operator()(__gm__ uint8_t *workspace, uint32_t channel) const {
        return a5_sdma_cmo_warmup_channel(workspace, channel);
    }
};
}  // namespace

// CANN resolves this vector-only entry by its stub name and tiling key 0.
extern "C" __global__ AICORE void
sdma_warmup_kernel_0_mix_aiv(__gm__ uint8_t *workspace, __gm__ uint8_t *status, uint64_t channel_count) {
    constexpr uint32_t isa_count = pto::comm::sdma::kSdmaMaxChannelGroups;
    simpler::warm_sdma_channels(workspace, status, isa_count);
    if (channel_count > isa_count) {
        // The Host and STARS publish the CMO header and queue table before this launch.
        dcci(workspace, cache_line_t::ENTIRE_DATA_CACHE);
        dsb(DSB_DDR);
        auto *cmo = sdma_cmo::workspace_for(workspace);
        const uint32_t cmo_count = static_cast<uint32_t>(channel_count) - isa_count;
        simpler::warm_sdma_channels(
            cmo, status + isa_count * kSdmaWarmupStatusStrideBytes, cmo_count, WarmCmoChannel{}
        );
    }
}
