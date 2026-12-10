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
    set_atomic_none();
#ifdef __DAV_VEC__
    set_mask_norm();
    set_vector_mask(~uint64_t{0}, ~uint64_t{0});
#else
    set_padding(uint64_t{0});
    set_l1_3d_size(uint64_t{0});
#endif
}
