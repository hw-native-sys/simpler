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
#include <limits>
#include "../../../common/host_build_graph/graph_submit_test_support.h"

namespace {
using namespace graph_submit_test;

static_assert(!std::is_default_constructible_v<simpler::hbg::GraphSubmitOptions>);
static_assert(!std::is_convertible_v<uint64_t, simpler::hbg::GraphSubmitOptions>);
static_assert(std::is_constructible_v<simpler::hbg::GraphSubmitOptions, uint64_t>);

// Omitting GraphSubmitOptions on any overload is rejected at compile time.
static_assert(!can_call_submit_graph_v<GraphFunction, const GraphTaskArgs &>);
static_assert(!can_call_submit_graph_v<uint64_t, GraphFunction, const GraphTaskArgs &>);
static_assert(!can_call_submit_graph_v<GraphFunction, const GraphTaskArgs &, const ContractConfig &>);
static_assert(!can_call_submit_graph_v<uint64_t, GraphFunction, const GraphTaskArgs &, const ContractConfig &>);
static_assert(
    !can_call_submit_graph_v<GraphFunctionWithConfig<ContractConfig>, const GraphTaskArgs &, const ContractConfig &>
);
static_assert(!can_call_submit_graph_v<
              uint64_t, GraphFunctionWithConfig<ContractConfig>, const GraphTaskArgs &, const ContractConfig &>);

// Passing a raw uint64_t instead of GraphSubmitOptions is also rejected.
static_assert(!can_call_submit_graph_v<GraphFunction, const GraphTaskArgs &, uint64_t>);
static_assert(!can_call_submit_graph_v<GraphFunction, const GraphTaskArgs &, const ContractConfig &, uint64_t>);

// All six overloads accept an explicit GraphSubmitOptions.
static_assert(can_call_submit_graph_v<GraphFunction, const GraphTaskArgs &, const simpler::hbg::GraphSubmitOptions &>);
static_assert(
    can_call_submit_graph_v<uint64_t, GraphFunction, const GraphTaskArgs &, const simpler::hbg::GraphSubmitOptions &>
);
static_assert(can_call_submit_graph_v<
              GraphFunction, const GraphTaskArgs &, const ContractConfig &, const simpler::hbg::GraphSubmitOptions &>);
static_assert(can_call_submit_graph_v<
              uint64_t, GraphFunction, const GraphTaskArgs &, const ContractConfig &,
              const simpler::hbg::GraphSubmitOptions &>);
static_assert(can_call_submit_graph_v<
              GraphFunctionWithConfig<ContractConfig>, const GraphTaskArgs &, const ContractConfig &,
              const simpler::hbg::GraphSubmitOptions &>);
static_assert(can_call_submit_graph_v<
              uint64_t, GraphFunctionWithConfig<ContractConfig>, const GraphTaskArgs &, const ContractConfig &,
              const simpler::hbg::GraphSubmitOptions &>);

TEST(HbgGraphSubmitContract, MandatoryOptionsPreserveZeroMaxUint64AndCollisionFreeConfigIds) {
    FakeContractRuntime fake{};
    fake.ops = &kContractOps;
    framework_bind_orch_context(reinterpret_cast<OrchContext *>(&fake));
    simpler::hbg::config_registry().clear();
    simpler::hbg::callable_config_registry().clear();

    const GraphTaskArgs args{};
    const simpler::hbg::GraphSubmitOptions zero{uint64_t{0}};
    const simpler::hbg::GraphSubmitOptions max_u64{std::numeric_limits<uint64_t>::max()};
    const uint64_t explicit_id = 0xABCD1234ULL;
    const ContractConfig cfg_a{1, true};
    const ContractConfig cfg_b{2, true};
    ASSERT_EQ(cfg_a.hash(), cfg_b.hash());
    ASSERT_FALSE(cfg_a == cfg_b);

    using simpler::hbg::GraphIdSource;
    const auto expect_hint = [&](uint64_t graph_id, uint64_t bucket, uint64_t config_id, GraphIdSource source) {
        ASSERT_TRUE(fake.last_hint.has_value());
        EXPECT_EQ(fake.last_hint->graph_id, graph_id);
        EXPECT_EQ(fake.last_hint->calendar_hash, bucket);
        EXPECT_EQ(fake.last_hint->config_id, config_id);
        EXPECT_EQ(fake.last_hint->id_source, source);
    };

    uint64_t id_a, id_b;
    {
        ScopeGuard scope;
        EXPECT_FALSE(rt_submit_graph(&plain_graph_body, args, zero).has_error);
        expect_hint(rt_graph_function_id(&plain_graph_body), 0, 1, GraphIdSource::Function);

        EXPECT_FALSE(rt_submit_graph(explicit_id, &plain_graph_body, args, max_u64).has_error);
        expect_hint(explicit_id, std::numeric_limits<uint64_t>::max(), 2, GraphIdSource::Explicit);

        EXPECT_FALSE(rt_submit_graph(&plain_graph_body, args, cfg_a, zero).has_error);
        id_a = fake.last_hint->config_id;
        expect_hint(rt_graph_function_id(&plain_graph_body), 0, id_a, GraphIdSource::Function);

        // Colliding Config::hash() values receive distinct stable config_ids via operator==.
        EXPECT_FALSE(rt_submit_graph(&plain_graph_body, args, cfg_b, zero).has_error);
        id_b = fake.last_hint->config_id;
        EXPECT_NE(id_a, id_b);
        expect_hint(rt_graph_function_id(&plain_graph_body), 0, id_b, GraphIdSource::Function);

        EXPECT_FALSE(rt_submit_graph(explicit_id, &plain_graph_body, args, cfg_a, max_u64).has_error);
        const uint64_t explicit_cfg_a = fake.last_hint->config_id;
        expect_hint(explicit_id, std::numeric_limits<uint64_t>::max(), explicit_cfg_a, GraphIdSource::Explicit);

        EXPECT_FALSE(rt_submit_graph(&configured_graph_body, args, cfg_a, max_u64).has_error);
        expect_hint(
            rt_graph_function_id(&configured_graph_body), std::numeric_limits<uint64_t>::max(),
            fake.last_hint->config_id, GraphIdSource::Function
        );

        EXPECT_FALSE(rt_submit_graph(explicit_id, &configured_graph_body, args, cfg_a, zero).has_error);
        expect_hint(explicit_id, 0, explicit_cfg_a, GraphIdSource::Explicit);
    }

    // Bind teardown clears bind-local keys while preserving callable_config_registry identities across binds.
    framework_finish_orch();
    EXPECT_TRUE(simpler::hbg::config_registry().empty());
    EXPECT_FALSE(simpler::hbg::callable_config_registry().empty());

    {
        ScopeGuard scope;
        EXPECT_FALSE(rt_submit_graph(&plain_graph_body, args, cfg_a, max_u64).has_error);
        const uint64_t second_bind_id_a = fake.last_hint->config_id;
        EXPECT_FALSE(rt_submit_graph(&plain_graph_body, args, cfg_b, max_u64).has_error);
        const uint64_t second_bind_id_b = fake.last_hint->config_id;
        EXPECT_EQ(second_bind_id_a, id_a);
        EXPECT_EQ(second_bind_id_b, id_b);
    }

    framework_finish_orch();
    simpler::hbg::callable_config_registry().clear();
    framework_bind_orch_context(nullptr);
}

}  // namespace
