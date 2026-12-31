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
#include <atomic>
#include <cstdint>
#include <dlfcn.h>
#include <stdexcept>
#include <string>

namespace wse {
struct RunAborted {};

// The executor lends its Core's immutable region map to this worker.
struct Invocation {
    int32_t core, pe;
    const SramRegion *regions;
    uint32_t count;
    int32_t remote_read = -1;
    uint64_t first = UINT64_MAX, end = 0;
    const std::atomic<bool> *run_failed{};
};

// Also called by the compiler's load callbacks. Looking up the current
// invocation must not trigger another callback.
__attribute__((no_sanitize("address", "thread", "undefined"))) static inline Invocation *invocation() noexcept {
    using ReadContext = void *(*)();
    static const auto get = reinterpret_cast<ReadContext>(dlsym(RTLD_DEFAULT, "sim_context_get_invocation_context"));
    return get ? static_cast<Invocation *>(get()) : nullptr;
}
// The compiler callbacks cannot throw through noexcept code. Refuse
// publication from this invocation even if the kernel has not returned.
static inline void check_sram_reads() {
    if (const auto *ctx = invocation(); ctx && ctx->remote_read >= 0)
        throw std::runtime_error(
            "WSE remote SRAM read from window " + std::to_string(ctx->remote_read) + " on Core " +
            std::to_string(ctx->core) + " requires a producer push"
        );
}

static inline int32_t current_worker_id() noexcept {
    const auto *ctx = invocation();
    return ctx && ctx->pe >= 0 ? ctx->core * static_cast<int32_t>(PE_PER_CORE) + ctx->pe : -1;
}
// Standalone host engines have no invocation. A bound caller owns only its physical PE's slots.
static inline void check_dma_pe(uint32_t core, uint32_t pe) {
    const auto *ctx = invocation();
    if (pe >= PE_PER_CORE || (ctx && (ctx->core != static_cast<int32_t>(core) || ctx->pe != static_cast<int32_t>(pe))))
        throw std::invalid_argument("WSE DMA port requires the executing PE");
}
}  // namespace wse

static inline int32_t get_core_id() noexcept {
    const auto *ctx = wse::invocation();
    return ctx ? ctx->core : -1;
}
static inline int32_t get_pe_id() noexcept {
    const auto *ctx = wse::invocation();
    return ctx ? ctx->pe : -1;
}
