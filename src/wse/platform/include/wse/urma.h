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

#include "intrinsic.h"
#include "wse/urma_types.h"
#include <stdexcept>

namespace wse {
namespace detail {
struct UrmaBinding {
    const UrmaPort &port;
    uint32_t worker;
};

inline UrmaBinding urma_binding(const int64_t *args) {
    const auto worker = current_worker_id();
    const auto *global = args ? reinterpret_cast<const GlobalContext *>(args[SPMD_GLOBAL_CONTEXT_INDEX]) : nullptr;
    if (worker < 0 || !global || !global->urma) throw std::logic_error("WSE URMA requires an active PE and port");
    return {*global->urma, static_cast<uint32_t>(worker)};
}
}  // namespace detail

// Write is issued by the source Core; Read by the destination Core.
// All addresses are owning-Device L2 PA (local simulated byte addresses).
inline UrmaEvent urma_submit(const int64_t *args, const UrmaTransfer &transfer) {
    const auto [port, worker] = detail::urma_binding(args);
    return port.submit(port.engine, worker, transfer);
}

inline UrmaEvent urma_write(
    const int64_t *args, uint64_t src_addr, uint32_t dst_rank, uint64_t dst_addr, uint64_t bytes,
    uint64_t notify_addr = 0, uint32_t notify_value = 0
) {
    return urma_submit(
        args, {src_addr, dst_addr, dst_rank, bytes ? 1u : 0u, bytes, bytes, bytes, notify_addr, notify_value,
               UrmaOperation::Write}
    );
}

inline UrmaEvent urma_read(
    const int64_t *args, uint32_t src_rank, uint64_t src_addr, uint64_t dst_addr, uint64_t bytes,
    uint64_t notify_addr = 0, uint32_t notify_value = 0
) {
    return urma_submit(
        args, {src_addr, dst_addr, src_rank, bytes ? 1u : 0u, bytes, bytes, bytes, notify_addr, notify_value,
               UrmaOperation::Read}
    );
}

inline bool urma_test(const int64_t *args, UrmaEvent event) {
    const auto [port, worker] = detail::urma_binding(args);
    return port.test(port.engine, worker, event);
}

// Successful completion includes destination memory commit and optional notification.
// Events may complete out of order. Wait for each transfer before consuming a batch.
// The submitting PE retains its ticket until release.
inline void urma_wait(const int64_t *args, UrmaEvent event, uint32_t timeout_ms = 30000) {
    const auto [port, worker] = detail::urma_binding(args);
    port.wait(port.engine, worker, event, timeout_ms);
}

inline void urma_release(const int64_t *args, UrmaEvent event) {
    const auto [port, worker] = detail::urma_binding(args);
    port.release(port.engine, worker, event);
}

// The receiver waits for the exact epoch at a local application SRAM L2 logical address.
inline void urma_wait_notify(const int64_t *args, uint64_t address, uint32_t value, uint32_t timeout_ms = 30000) {
    const auto [port, worker] = detail::urma_binding(args);
    port.wait_notify(port.engine, worker, address, value, timeout_ms);
}
}  // namespace wse
