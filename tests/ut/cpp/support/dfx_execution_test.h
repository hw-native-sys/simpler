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

#include <gtest/gtest.h>

#include "aicpu/dfx_execution_aicpu.h"

namespace simpler::ut {

inline DfxExecutionEndQueue dfx_test_queue{};

inline DfxExecutionEndRecord finish_test_dfx_execution() {
    if (dfx::device_execution::sequence() == 0) return {};
    finish_dfx_execution_aicpu(0);
    const uint64_t tail = dfx_test_queue.tail;
    dfx_test_queue.head = tail;
    return dfx_test_queue.records[(tail - 1) % DFX_EXECUTION_END_CAPACITY];
}

inline void bind_test_dfx_execution(uint64_t key, DfxExecutionFeature feature) {
    (void)finish_test_dfx_execution();
    if (key != 0) {
        ASSERT_EQ(
            dfx::device_execution::begin(reinterpret_cast<uint64_t>(&dfx_test_queue), key, dfx_feature_bit(feature)), 0
        );
    }
}

}  // namespace simpler::ut
