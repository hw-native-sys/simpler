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

#include "aicore/incore_state.h"

#if !defined(__NPU_ARCH__) || (__NPU_ARCH__ != 2201 && __NPU_ARCH__ != 3510)
#error "Unsupported NPU architecture for incore state initialization"
#endif

namespace {

#if __NPU_ARCH__ == 3510
constexpr uint64_t kSingleCopy = (1ULL << 21) | 1ULL;
#endif

__aicore__ inline void init_common_incore_state() {
    set_atomic_none();
#if __NPU_ARCH__ == 3510
    constexpr uint64_t pmu_enable = 1ULL;
    constexpr uint64_t fp_saturation = 1ULL << 48;
    constexpr uint64_t default_ctrl = (1ULL << 60) | (1ULL << 3);
    set_ctrl((get_ctrl() & (fp_saturation | pmu_enable)) | default_ctrl);
    set_st_atomic_cfg(0b00100100);
#endif
}

}  // namespace

#ifdef __DAV_VEC__
// The runtime registers global functions in a mixed image as launch entries.
__aicore__ __attribute__((weak)) void init_aiv_incore_state() {
    init_common_incore_state();
#if __NPU_ARCH__ == 2201
    set_mask_norm();
#endif
    set_vector_mask(~uint64_t{0}, ~uint64_t{0});
#if __NPU_ARCH__ == 3510
    set_loop_size_ubtoout(kSingleCopy);
    set_loop_size_outtoub(kSingleCopy);
#endif
}
#else
__aicore__ __attribute__((weak)) void init_aic_incore_state() {
    init_common_incore_state();
    set_padding(uint64_t{0});
#if __NPU_ARCH__ == 2201
    set_l1_3d_size(uint64_t{0});
#elif __NPU_ARCH__ == 3510
    set_loop_size_outtol1(kSingleCopy);
#endif
}
#endif
