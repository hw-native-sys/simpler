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
#include <chrono>
#include <cstddef>
#include <type_traits>

namespace wse {
class GroupRun;

// A rank publishes its window before Group readiness. No process pointers cross the boundary.
class UrmaTransport {
public:
    static size_t storage_bytes(uint32_t count);
    UrmaTransport(GroupRun &group, uint64_t offset, uint64_t bytes);
    uint32_t rank() const { return self_; }
    uint32_t size() const { return count_; }
    uint32_t device(uint32_t rank) const;
    bool has_window(uint32_t rank) const;
    MemoryWindow peer_window(uint32_t rank, MemoryWindow batcher) const;
    using Clock = std::chrono::steady_clock;
    // Ticket and DMA progress wake only the issuer. Group state transitions wake all ranks.
    uint32_t snapshot() const;
    void wake() noexcept;
    void
    wait(uint32_t observed, Clock::time_point deadline = Clock::time_point::max(), bool ignore_cancel = false) const;
    void cancel() noexcept;
    bool failed() const noexcept;
    enum class Phase : uint32_t { Active = 1, Retired = 2, Quiesced = 4 };
    void advance(Phase phase) noexcept;
    bool all_retired() const noexcept;
    bool all_quiesced() const noexcept;
    void check_peers() const;

private:
    struct Endpoint;
    void wake_peer(uint32_t peer) noexcept;
    void wake_all() noexcept;
    GroupRun &group_;
    const uint32_t self_, count_;
    Endpoint *peers_;
};
}  // namespace wse
