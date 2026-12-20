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

TEST(WseGraphImageFlags, AcceptsRecordedTerminalPublicationFrontier) {
    auto image = make_test_graph_image(0x1234, 0x1000);
    auto *recorded_graph = reinterpret_cast<Graph *>(image.data());
    auto *tasks = reinterpret_cast<GraphSubTask *>(image.data() + recorded_graph->off_sub_tasks);
    tasks[1].ed_flags = ED_FLAG_CANDIDATE | ED_FLAG_TRACKED | ED_FLAG_GRAPH_FRONTIER;
    NativeGraphPlan plan;
    std::string error;
    EXPECT_TRUE(native_graph_plan_template(image.data(), image.size(), 0x1234, &plan, &error)) << error;
}

TEST(WseGraphImageFlags, RejectsFrontierWithoutCandidate) {
    auto image = make_test_graph_image(0x1234, 0x1000);
    auto *recorded_graph = reinterpret_cast<Graph *>(image.data());
    auto *tasks = reinterpret_cast<GraphSubTask *>(image.data() + recorded_graph->off_sub_tasks);
    tasks[1].ed_flags = ED_FLAG_GRAPH_FRONTIER;
    NativeGraphPlan plan;
    std::string error;
    EXPECT_FALSE(native_graph_plan_template(image.data(), image.size(), 0x1234, &plan, &error));
}

TEST(WseGraphImageFlags, SharedTemplateSurvivesRecorderReuseAndRetry) {
    const auto expected = make_test_graph_image(0x1234, 0x1000);
    auto recording = expected;
    NativeGraphHostPlan plan;
    std::string error;
    ASSERT_TRUE(
        native_graph_plan_template(recording.data(), recording.size(), 0x1234, &plan.templates.emplace_back(), &error)
    ) << error;
    std::fill(recording.begin(), recording.end(), std::byte{0});
    ASSERT_FALSE(native_graph_plan_nodes({0, 1}, &plan, &error));
    ASSERT_TRUE(native_graph_plan_nodes({0, 0}, &plan, &error)) << error;
    NativeGraphReadonlyImage image;
    ASSERT_TRUE(native_graph_plan_readonly_image(plan, &image, &error)) << error;
    const auto *base = image.bytes.get();
    const auto *header = reinterpret_cast<const SchedulerNativeGraphHeader *>(base + image.header_offset);
    ASSERT_EQ(header->template_count, 1u);
    ASSERT_EQ(header->instance_count, 2u);
    const auto *instances = reinterpret_cast<const SchedulerGraphInstance *>(base + header->instances_offset);
    EXPECT_EQ(instances[0].template_index, 0u);
    EXPECT_EQ(instances[1].template_index, 0u);
    const auto *entry = reinterpret_cast<const SchedulerGraphTemplate *>(base + header->templates_offset);
    ASSERT_EQ(entry->graph_image_bytes, expected.size());
    ASSERT_LE(entry->graph_image_offset, image.size);
    ASSERT_LE(entry->graph_image_bytes, image.size - entry->graph_image_offset);
    EXPECT_EQ(std::memcmp(base + entry->graph_image_offset, expected.data(), expected.size()), 0);
}
