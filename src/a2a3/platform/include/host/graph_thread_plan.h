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

#include "common/platform_config.h"

// A Graph run has at least one dispatcher, one completion reader and one materializer.
inline int graph_active_thread_count(int requested, int usable) {
    const int count = requested == 0 ? 5 : requested;
    return count >= 3 && count <= PLATFORM_MAX_AICPU_THREADS && count <= usable ? count : -1;
}

template <typename RuntimeType>
auto run_has_graphs(const RuntimeType &runtime, int) -> decltype(runtime.get_graph_section_bytes(), bool{}) {
    return runtime.get_graph_section_bytes() != 0;
}

template <typename RuntimeType>
bool run_has_graphs(const RuntimeType &, long) {
    return false;
}
