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

#include <cstdint>
#include "../../../common/host_build_graph/graph_submit_test_support.h"

namespace {
using namespace graph_submit_test;

// A2/A3 orchestration exposes rt_submit_graph without GraphSubmitOptions.
static_assert(can_call_submit_graph_v<GraphFunction, const GraphTaskArgs &>);
static_assert(can_call_submit_graph_v<uint64_t, GraphFunction, const GraphTaskArgs &>);
static_assert(can_call_submit_graph_v<GraphFunction, const GraphTaskArgs &, const ContractConfig &>);
static_assert(can_call_submit_graph_v<uint64_t, GraphFunction, const GraphTaskArgs &, const ContractConfig &>);
static_assert(
    can_call_submit_graph_v<GraphFunctionWithConfig<ContractConfig>, const GraphTaskArgs &, const ContractConfig &>
);
static_assert(can_call_submit_graph_v<
              uint64_t, GraphFunctionWithConfig<ContractConfig>, const GraphTaskArgs &, const ContractConfig &>);
// Any trailing options argument past (id, fn, args, config) has no matching overload on A2/A3.
static_assert(
    !can_call_submit_graph_v<uint64_t, GraphFunction, const GraphTaskArgs &, const ContractConfig &, uint64_t>
);
static_assert(
    !can_call_submit_graph_v<
        uint64_t, GraphFunctionWithConfig<ContractConfig>, const GraphTaskArgs &, const ContractConfig &, uint64_t>
);

TEST(HbgA2A3GraphSubmitContract, SubmitsWithoutCalendarOptionsAndLeavesHintUnset) {
    FakeContractRuntime fake{};
    fake.retain_config_id = false;
    fake.ops = &kContractOps;
    framework_bind_orch_context(reinterpret_cast<OrchContext *>(&fake));
    simpler::hbg::config_registry().clear();

    const GraphTaskArgs args{};
    const ContractConfig cfg{5};
    {
        ScopeGuard scope;
        EXPECT_FALSE(rt_submit_graph(&plain_graph_body, args).has_error);
        EXPECT_FALSE(fake.last_hint.has_value());
        EXPECT_FALSE(rt_submit_graph(42ULL, &plain_graph_body, args).has_error);
        EXPECT_FALSE(fake.last_hint.has_value());
        EXPECT_FALSE(rt_submit_graph(&plain_graph_body, args, cfg).has_error);
        EXPECT_FALSE(fake.last_hint.has_value());
        EXPECT_FALSE(rt_submit_graph(42ULL, &configured_graph_body, args, cfg).has_error);
        EXPECT_FALSE(fake.last_hint.has_value());
        EXPECT_EQ(simpler::hbg::config_registry().size(), 4u);
    }
    framework_finish_orch();
    EXPECT_TRUE(simpler::hbg::config_registry().empty());
    framework_bind_orch_context(nullptr);
}

}  // namespace
