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

// CANN resolves this vector-only entry by its stub name and tiling key 0.
extern "C" __global__ AICORE void sdma_warmup_kernel_0_mix_aiv(
    __gm__ uint8_t *workspace, __gm__ uint8_t *status, uint64_t channel_count, __gm__ uint8_t *
) {
    simpler::warm_sdma_channels(workspace, status, static_cast<uint32_t>(channel_count));
}
