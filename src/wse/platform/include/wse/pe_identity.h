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

#include "common/hardware_spec.h"
#include <cstdint>
#include <dlfcn.h>
#include <stdexcept>

namespace wse {
// Disjoint non-pointer ranges identify physical workers and Core executors.
inline constexpr uintptr_t CORE_CONTEXT_BASE = MAX_CORE_COUNT * PE_PER_CORE + 1;
static inline void *core_invocation_context(uint32_t core) noexcept {
    return reinterpret_cast<void *>(CORE_CONTEXT_BASE + core);
}
static inline uintptr_t invocation_id() noexcept {
    using ReadContext = void *(*)();
    static const auto get = reinterpret_cast<ReadContext>(dlsym(RTLD_DEFAULT, "sim_context_get_invocation_context"));
    return get ? reinterpret_cast<uintptr_t>(get()) : 0;
}
static inline int32_t current_worker_id() noexcept {
    const auto encoded = invocation_id();
    return encoded > 0 && encoded < CORE_CONTEXT_BASE ? static_cast<int32_t>(encoded - 1) : -1;
}
// Standalone host engines have no invocation. A bound caller owns only its physical PE's slots.
static inline void check_dma_pe(uint32_t core, uint32_t pe) {
    const auto bound = invocation_id();
    if (pe >= PE_PER_CORE || (bound && bound != core * PE_PER_CORE + pe + 1))
        throw std::invalid_argument("WSE DMA port requires the executing PE");
}
}  // namespace wse

static inline int32_t get_core_id() noexcept {
    const auto encoded = wse::invocation_id();
    if (encoded >= wse::CORE_CONTEXT_BASE && encoded < wse::CORE_CONTEXT_BASE + wse::MAX_CORE_COUNT)
        return static_cast<int32_t>(encoded - wse::CORE_CONTEXT_BASE);
    return encoded > 0 && encoded < wse::CORE_CONTEXT_BASE ? static_cast<int32_t>((encoded - 1) / wse::PE_PER_CORE) :
                                                             -1;
}
static inline int32_t get_pe_id() noexcept {
    const auto worker = wse::current_worker_id();
    return worker < 0 ? -1 : worker % static_cast<int32_t>(wse::PE_PER_CORE);
}
