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

#include <gtest/gtest.h>

#include "comm/sdma_cmo_prefetch.h"

TEST(SdmaCmoCube, RejectsPrefetchAndWaitInSimulation) {
    uint8_t workspace = 0;
    uint8_t src = 0;
    EXPECT_EQ(a5_sdma_cmo_prefetch_submit(&workspace, &src, sizeof(src)), 0U);
    EXPECT_EQ(a5_sdma_cmo_prefetch_submit(&workspace, &src, sizeof(src), true), 0U);
    EXPECT_FALSE(a5_sdma_cmo_prefetch_wait(&workspace, 1));
}
