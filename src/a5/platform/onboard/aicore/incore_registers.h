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

// Local linkage keeps the register writes specific to this ISA object.
static inline __aicore__ void init_incore_registers() {
    constexpr uint64_t single_copy = (1ULL << 21) | 1ULL;
    constexpr uint64_t pmu_enable = 1ULL;
    constexpr uint64_t fp_saturation = 1ULL << 48;
    constexpr uint64_t default_ctrl = (1ULL << 60) | (1ULL << 3);
    // This write also clears CTRL[8:6] (atomic mode). Only the PMU and
    // saturation settings are inherited from the previous kernel.
    set_ctrl((get_ctrl() & (fp_saturation | pmu_enable)) | default_ctrl);
    set_st_atomic_cfg(0b00100100);
#ifdef __DAV_VEC__
    set_vector_mask(~uint64_t{0}, ~uint64_t{0});
    set_loop_size_ubtoout(single_copy);
    set_loop_size_outtoub(single_copy);
#else
    set_padding(uint64_t{0});
    set_loop_size_outtol1(single_copy);
#endif
}
