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
#include <optional>

#include "host_build_graph/host/orchestration/orchestration_base.h"

template <typename ConfigT>
static inline GraphSubmitResult
rt_submit_graph(uint64_t graph_id, GraphFunction function, const GraphTaskArgs &args, const ConfigT &config) {
    return rt_submit_configured_graph(graph_id, function, args, config, std::nullopt);
}

static inline GraphSubmitResult rt_submit_graph(uint64_t graph_id, GraphFunction function, const GraphTaskArgs &args) {
    return rt_submit_graph(graph_id, function, args, simpler::hbg::DefaultConfig{});
}

static inline GraphSubmitResult rt_submit_graph(GraphFunction function, const GraphTaskArgs &args) {
    return rt_submit_configured_graph(
        rt_graph_function_id(function), function, args, simpler::hbg::DefaultConfig{}, std::nullopt
    );
}

template <typename ConfigT>
static inline GraphSubmitResult
rt_submit_graph(GraphFunction function, const GraphTaskArgs &args, const ConfigT &config) {
    return rt_submit_configured_graph(rt_graph_function_id(function), function, args, config, std::nullopt);
}

template <typename ConfigT>
static inline GraphSubmitResult rt_submit_graph(
    uint64_t graph_id, GraphFunctionWithConfig<ConfigT> function, const GraphTaskArgs &args, const ConfigT &config
) {
    return rt_submit_configured_graph(graph_id, function, args, config, std::nullopt);
}

template <typename ConfigT>
static inline GraphSubmitResult
rt_submit_graph(GraphFunctionWithConfig<ConfigT> function, const GraphTaskArgs &args, const ConfigT &config) {
    return rt_submit_configured_graph(rt_graph_function_id(function), function, args, config, std::nullopt);
}

#include "arg_with_deps.h"  // NOLINT(build/include_subdir)
