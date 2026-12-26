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

enum class WseKernelMode : uint32_t { MULTI_THREAD = 0, SINGLE_THREAD = 1 };

namespace wse {
constexpr bool valid_kernel_mode(WseKernelMode mode) {
    return mode == WseKernelMode::MULTI_THREAD || mode == WseKernelMode::SINGLE_THREAD;
}

constexpr const char *kernel_mode_error(WseKernelMode mode, bool sync_start, bool has_groups) {
    if (!valid_kernel_mode(mode)) return "invalid WSE kernel mode";
    if (mode == WseKernelMode::SINGLE_THREAD) {
        if (sync_start) return "WSE SINGLE_THREAD launches do not support sync_start";
        if (has_groups) return "WSE SINGLE_THREAD launches do not support Groups";
    }
    return nullptr;
}

// One address per function ID followed by one mode per ID, owned by the same callable.
constexpr uint64_t callable_entry_words(uint64_t count) { return 2 * count; }

template <typename Word>
constexpr Word *kernel_modes(Word *entries, uint64_t count) {
    return entries + count;
}
}  // namespace wse

inline const char *wse_kernel_mode_name(WseKernelMode mode) {
    switch (mode) {
    case WseKernelMode::MULTI_THREAD:
        return "MULTI_THREAD";
    case WseKernelMode::SINGLE_THREAD:
        return "SINGLE_THREAD";
    }
    return "unknown";
}
