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

#include "common/host_api.h"
#include "host_build_graph/runtime.h"

inline void publish_full_arena_scheduler_mode(Runtime &runtime, const HostApi &api) {
    constexpr uint32_t graph_mode = 3;
    constexpr uint32_t task_mode = 4;
    const uint32_t mode = runtime.has_recorded_graphs() ? graph_mode : task_mode;
    runtime.publish_scheduler_bootstrap(mode, 0);
    api.record_scheduler_runtime_mode(mode);
}

inline const char *const *full_arena_extra_aicpu_symbols(size_t *count) {
    static const char *const symbols[] = {"simpler_aicpu_query_topology"};
    if (count != nullptr) *count = sizeof(symbols) / sizeof(symbols[0]);
    return symbols;
}
