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

#include "supervisor.h"

namespace {
using namespace simpler::percounter;

void *bound_context = nullptr;

class HbgDmaWorkspace : public ::testing::Test {
protected:
    void SetUp() override {
        simpler_sim_install_invocation_context_hooks(
            [](void *ctx) {
                bound_context = ctx;
                return 0;
            },
            [] {
                return bound_context;
            }
        );
        lane.global.async_image_address = reinterpret_cast<uint64_t>(&control);
        ASSERT_TRUE(percounter_bind_sim_context(&lane));
    }

    void TearDown() override {
        for (int kind = 0; kind < DMA_WORKSPACE_KIND_COUNT; ++kind)
            set_dma_workspace_addr(kind, 0);
        percounter_bind_sim_context(nullptr);
        simpler_sim_install_invocation_context_hooks(nullptr, nullptr);
    }

    PercounterInvocationContext lane{};
    PercounterControl control{};
};

TEST_F(HbgDmaWorkspace, ReadsPublishedSlotsWithoutDeferredCompletion) {
    uint8_t sdma = 0;
    uint8_t urma = 0;
    uint8_t cmo = 0;
    set_dma_workspace_addr(DMA_WORKSPACE_SDMA, reinterpret_cast<uint64_t>(&sdma));
    publish_dma_workspaces(control);
    EXPECT_EQ(get_dma_workspace(nullptr, DMA_WORKSPACE_SDMA), &sdma);
    EXPECT_EQ(get_dma_workspace(nullptr, DMA_WORKSPACE_URMA), nullptr);

    EXPECT_EQ(get_dma_workspace(nullptr, DMA_WORKSPACE_SDMA_CMO), nullptr);
    set_dma_workspace_addr(DMA_WORKSPACE_SDMA_CMO, reinterpret_cast<uint64_t>(&cmo));
    publish_dma_workspaces(control);
    EXPECT_EQ(get_dma_workspace(nullptr, DMA_WORKSPACE_SDMA), &sdma);
    EXPECT_EQ(get_dma_workspace(nullptr, DMA_WORKSPACE_SDMA_CMO), &cmo);
    set_dma_workspace_addr(DMA_WORKSPACE_SDMA, 0);
    set_dma_workspace_addr(DMA_WORKSPACE_URMA, reinterpret_cast<uint64_t>(&urma));
    publish_dma_workspaces(control);
    EXPECT_EQ(get_dma_workspace(nullptr, DMA_WORKSPACE_SDMA), nullptr);
    EXPECT_EQ(get_dma_workspace(nullptr, DMA_WORKSPACE_URMA), &urma);
    EXPECT_EQ(get_dma_workspace(nullptr, DMA_WORKSPACE_SDMA_CMO), &cmo);
    EXPECT_EQ(lane.async_touched, 0U);
}

TEST_F(HbgDmaWorkspace, EmptySlotsAndInvalidKindsReturnNull) {
    publish_dma_workspaces(control);
    EXPECT_EQ(get_dma_workspace(nullptr, DMA_WORKSPACE_SDMA), nullptr);
    EXPECT_EQ(get_dma_workspace(nullptr, DMA_WORKSPACE_URMA), nullptr);
    EXPECT_EQ(get_dma_workspace(nullptr, -1), nullptr);
    EXPECT_EQ(get_dma_workspace(nullptr, DMA_WORKSPACE_KIND_COUNT), nullptr);
}
}  // namespace
