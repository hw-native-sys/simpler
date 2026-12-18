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

#include <atomic>
#include <memory>
#include <mutex>
#include <vector>

#include "platform_comm/urma_run_binding.h"

// A context lives as long as its runner. The communicator takes the same lock before destruction.
struct UrmaCommContext {
    std::mutex mutex;
    std::atomic<void *> handle{nullptr};

    template <typename Acquire>
    int acquire(Acquire acquire_domains) {
        if (!handle.load(std::memory_order_acquire)) return 0;
        std::lock_guard lock(mutex);
        void *comm = handle.load(std::memory_order_relaxed);
        return comm ? acquire_domains(comm) : 0;
    }
};

struct UrmaDomainLease {
    UrmaRunBinding binding{};
    std::shared_ptr<void> owner;
    std::shared_ptr<void> queue_claim;
    uint64_t report_address{0};
};

struct UrmaRunLease {
    std::vector<UrmaDomainLease> domains;
    std::shared_ptr<void> host_report;
    UrmaDrainState verification{UrmaDrainState::UNPROVEN};

    // The first domain holds the aggregate verdict. All queue claims stay exclusive until verification.
    uint64_t report_address() const noexcept { return domains.empty() ? 0 : domains.front().report_address; }

    bool needs_drain() const noexcept { return !domains.empty() && verification != UrmaDrainState::READY; }
    bool verification_failed() const noexcept { return verification == UrmaDrainState::FAILED; }

    // The device can no longer use these rows. Output copy-back still owns the domain backing.
    void retire_queues() noexcept {
        for (auto &domain : domains)
            domain.queue_claim.reset();
        verification = UrmaDrainState::READY;
    }
};
