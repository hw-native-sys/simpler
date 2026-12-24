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

#include <optional>
#include <type_traits>
#include <utility>

#include "orchestration_api.h"

namespace graph_submit_test {

struct ContractConfig : simpler::hbg::ConfigBase {
    int value{0};
    bool collide{false};

    explicit ContractConfig(int v, bool c = false) :
        value(v),
        collide(c) {}

    uint64_t hash() const { return collide ? 7ULL : simpler::hbg::config_hash(value); }
    bool operator==(const ContractConfig &other) const { return value == other.value && collide == other.collide; }
};

inline void plain_graph_body(const GraphTaskArgs &) {}
inline void configured_graph_body(const GraphTaskArgs &, const ContractConfig &) {}

template <typename, typename... Args>
struct CanCallSubmitGraph : std::false_type {};

template <typename... Args>
struct CanCallSubmitGraph<std::void_t<decltype(rt_submit_graph(std::declval<Args>()...))>, Args...> : std::true_type {};

template <typename... Args>
inline constexpr bool can_call_submit_graph_v = CanCallSubmitGraph<void, Args...>::value;

struct FakeContractRuntime {
    const OrchOps *ops{nullptr};
    bool retain_config_id{true};
    bool fatal{false};
    int32_t fatal_code{0};
    uint64_t last_graph_key{0};
    std::optional<simpler::hbg::GraphCalendarHint> last_hint;
};

static_assert(offsetof(FakeContractRuntime, ops) == 0);

inline FakeContractRuntime *as_contract_runtime(OrchContext *ctx) {
    return reinterpret_cast<FakeContractRuntime *>(ctx);
}

inline void fake_contract_report_fatal(OrchContext *ctx, int32_t code, const char *, const char *, ...) {
    auto *rt = as_contract_runtime(ctx);
    rt->fatal = true;
    rt->fatal_code = code;
}

inline const OrchOps kContractOps = [] {
    OrchOps ops{};
    ops.scope_begin = [](OrchContext *, ScopeMode) {};
    ops.scope_end = [](OrchContext *) {};
    ops.is_fatal = [](OrchContext *ctx) {
        return as_contract_runtime(ctx)->fatal;
    };
    ops.report_fatal = fake_contract_report_fatal;
    ops.retain_graph_config_id = [](OrchContext *ctx) {
        return as_contract_runtime(ctx)->retain_config_id;
    };
    ops.graph_begin = [](OrchContext *ctx, uint64_t graph_key, const GraphTaskArgs &,
                         const std::optional<simpler::hbg::GraphCalendarHint> &hint,
                         simpler::hbg::ResourcePredecessors) {
        auto *rt = as_contract_runtime(ctx);
        rt->last_graph_key = graph_key;
        rt->last_hint = hint;
        GraphScopeResult out;
        out.task_id = TaskId::make_global(1);
        return out;
    };
    ops.graph_end = [](OrchContext *) {
        return true;
    };
    return ops;
}();

}  // namespace graph_submit_test
