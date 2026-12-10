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

// This platform has a single full-arena scheduler and publishes no mode.
inline void publish_full_arena_scheduler_mode(Runtime &, const HostApi &) {}

inline const char *const *full_arena_extra_aicpu_symbols(size_t *count) {
    if (count != nullptr) *count = 0;
    return nullptr;
}
