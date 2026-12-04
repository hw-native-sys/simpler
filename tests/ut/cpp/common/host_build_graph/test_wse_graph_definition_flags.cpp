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

#include "native_graph_plan.h"
#include "common/host_build_graph/hbg_graph_image_test_support.h"

TEST(WseGraphDefinitionFlags, AcceptsRecordedTerminalPublicationFrontier) {
    auto image = make_test_definition(0x1234, 0x1000);
    auto *definition = reinterpret_cast<Graph *>(image.data());
    auto *tasks = reinterpret_cast<SubTaskDefinition *>(image.data() + definition->off_sub_tasks);
    tasks[1].ed_flags = ED_FLAG_CANDIDATE | ED_FLAG_TRACKED | ED_FLAG_GRAPH_FRONTIER;
    NativeGraphPlan plan;
    std::string error;
    EXPECT_TRUE(native_graph_plan_definition(image.data(), image.size(), 0x1234, &plan, &error)) << error;
}

TEST(WseGraphDefinitionFlags, RejectsFrontierWithoutCandidate) {
    auto image = make_test_definition(0x1234, 0x1000);
    auto *definition = reinterpret_cast<Graph *>(image.data());
    auto *tasks = reinterpret_cast<SubTaskDefinition *>(image.data() + definition->off_sub_tasks);
    tasks[1].ed_flags = ED_FLAG_GRAPH_FRONTIER;
    NativeGraphPlan plan;
    std::string error;
    EXPECT_FALSE(native_graph_plan_definition(image.data(), image.size(), 0x1234, &plan, &error));
}
