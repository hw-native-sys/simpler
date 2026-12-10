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

#if defined(__CCE_AICORE__)
#include "incore_registers.h"

// The mixed image shares an executor. Each initializer is linked from its own ISA object.
__aicore__ void init_aiv_incore_state();
__aicore__ void init_aic_incore_state();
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
