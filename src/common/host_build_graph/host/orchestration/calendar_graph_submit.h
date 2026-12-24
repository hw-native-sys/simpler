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

#include <cstdint>

#include "host_build_graph/host/orchestration/orchestration_base.h"

namespace simpler::hbg {

struct GraphSubmitOptions {
    uint64_t calendar_hash;
    ResourcePredecessors resources{};

    GraphSubmitOptions() = delete;
    explicit constexpr GraphSubmitOptions(uint64_t hash) noexcept :
        calendar_hash(hash) {}
    constexpr GraphSubmitOptions(uint64_t hash, const TaskId *ids, uint32_t count) noexcept :
        calendar_hash(hash),
        resources{ids, count} {}
};

}  // namespace simpler::hbg

template <typename Function, typename ConfigT>
static inline GraphSubmitResult rt_submit_calendar_graph(
    uint64_t graph_id, simpler::hbg::GraphIdSource source, Function function, const GraphTaskArgs &args,
    const ConfigT &config, const simpler::hbg::GraphSubmitOptions &options
) {
    return rt_submit_configured_graph(
        graph_id, function, args, config, simpler::hbg::GraphCalendarHint{graph_id, options.calendar_hash, 0, source},
        options.resources
    );
}

template <typename ConfigT>
static inline GraphSubmitResult rt_submit_graph(
    uint64_t graph_id, GraphFunction function, const GraphTaskArgs &args, const ConfigT &config,
    const simpler::hbg::GraphSubmitOptions &options
) {
    return rt_submit_calendar_graph(graph_id, simpler::hbg::GraphIdSource::Explicit, function, args, config, options);
}

static inline GraphSubmitResult rt_submit_graph(
    uint64_t graph_id, GraphFunction function, const GraphTaskArgs &args,
    const simpler::hbg::GraphSubmitOptions &options
) {
    return rt_submit_graph(graph_id, function, args, simpler::hbg::DefaultConfig{}, options);
}

static inline GraphSubmitResult
rt_submit_graph(GraphFunction function, const GraphTaskArgs &args, const simpler::hbg::GraphSubmitOptions &options) {
    return rt_submit_calendar_graph(
        rt_graph_function_id(function), simpler::hbg::GraphIdSource::Function, function, args,
        simpler::hbg::DefaultConfig{}, options
    );
}

template <typename ConfigT>
static inline GraphSubmitResult rt_submit_graph(
    GraphFunction function, const GraphTaskArgs &args, const ConfigT &config,
    const simpler::hbg::GraphSubmitOptions &options
) {
    return rt_submit_calendar_graph(
        rt_graph_function_id(function), simpler::hbg::GraphIdSource::Function, function, args, config, options
    );
}

template <typename ConfigT>
static inline GraphSubmitResult rt_submit_graph(
    uint64_t graph_id, GraphFunctionWithConfig<ConfigT> function, const GraphTaskArgs &args, const ConfigT &config,
    const simpler::hbg::GraphSubmitOptions &options
) {
    return rt_submit_calendar_graph(graph_id, simpler::hbg::GraphIdSource::Explicit, function, args, config, options);
}

template <typename ConfigT>
static inline GraphSubmitResult rt_submit_graph(
    GraphFunctionWithConfig<ConfigT> function, const GraphTaskArgs &args, const ConfigT &config,
    const simpler::hbg::GraphSubmitOptions &options
) {
    return rt_submit_calendar_graph(
        rt_graph_function_id(function), simpler::hbg::GraphIdSource::Function, function, args, config, options
    );
}
