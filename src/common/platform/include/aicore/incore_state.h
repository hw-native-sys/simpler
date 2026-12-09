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

#include "aicore/aicore.h"

// The mixed image shares an executor. Each initializer is linked from its own ISA object.
#if defined(__CCE_AICORE__)
__aicore__ void init_aiv_incore_state();
__aicore__ void init_aic_incore_state();

// A core-specific executor already knows its ISA. Keep this definition local to each ISA object.
static inline __aicore__ void init_native_incore_state() {
    set_atomic_none();
#if __NPU_ARCH__ == 3510
    constexpr uint64_t single_copy = (1ULL << 21) | 1ULL;
    constexpr uint64_t pmu_enable = 1ULL;
    constexpr uint64_t fp_saturation = 1ULL << 48;
    constexpr uint64_t default_ctrl = (1ULL << 60) | (1ULL << 3);
    set_ctrl((get_ctrl() & (fp_saturation | pmu_enable)) | default_ctrl);
    set_st_atomic_cfg(0b00100100);
#endif
#ifdef __DAV_VEC__
#if __NPU_ARCH__ == 2201
    set_mask_norm();
#endif
    set_vector_mask(~uint64_t{0}, ~uint64_t{0});
#if __NPU_ARCH__ == 3510
    set_loop_size_ubtoout(single_copy);
    set_loop_size_outtoub(single_copy);
#endif
#else
    set_padding(uint64_t{0});
#if __NPU_ARCH__ == 2201
    set_l1_3d_size(uint64_t{0});
#elif __NPU_ARCH__ == 3510
    set_loop_size_outtol1(single_copy);
#endif
#endif
}
#endif

__aicore__ inline void init_incore_state([[maybe_unused]] bool is_vector_core) {
#if defined(__CCE_AICORE__)
    if (is_vector_core) {
        init_aiv_incore_state();
    } else {
        init_aic_incore_state();
    }
#endif
}
