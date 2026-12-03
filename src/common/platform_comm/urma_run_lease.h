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
#include <chrono>
#include <cstddef>
#include <memory>
#include <mutex>
#include <vector>
#include "platform_comm/urma_run_binding.h"
#include "platform_comm/urma_launch_permission.h"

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

struct UrmaWait {
    using Clock = std::chrono::steady_clock;
    Clock::time_point deadline{};
    static UrmaWait poll() { return {}; }
    static UrmaWait for_ms(int milliseconds) { return {Clock::now() + std::chrono::milliseconds(milliseconds)}; }
    bool blocking() const { return deadline != Clock::time_point{}; }
    int remaining_ms() const {
        const auto remaining = std::chrono::ceil<std::chrono::milliseconds>(deadline - Clock::now()).count();
        return remaining <= 0 ? 0 : static_cast<int>(remaining);
    }
};

// LAUNCH_BLOCKED is a Host scan result. The AIV only reports UrmaQueueState.
enum class UrmaScanState { PENDING, READY, FAILED, LAUNCH_BLOCKED };

inline UrmaScanState observed_urma_queue_state(UrmaScanState state) {
    return state == UrmaScanState::LAUNCH_BLOCKED ? UrmaScanState::PENDING : state;
}

// An exclusive, stopped Run keeps the validated targets until all three queue writes succeed.
struct UrmaQueueReceipt {
    uint64_t cq_tail = 0;
    uint64_t cq_doorbell = 0;
    uint64_t sq_tail = 0;
    uint32_t target_cqe = 0;
    uint32_t target_bb = 0;
    bool cq_published = false;
    bool doorbell_published = false;
    uint64_t stopped_owner = 0;
};

// After chip stop, an exclusive Run can skip rows it has already proved empty.
struct UrmaQueueDrainProgress {
    uint32_t next_row = 0;
    UrmaQueueReceipt receipt{};
};

struct UrmaDomainLease {
    UrmaRunBinding binding{};
    std::shared_ptr<void> owner;
    std::shared_ptr<void> queue_claim;
    UrmaScanState (*drain_stopped_queues)(void *, UrmaQueueDrainProgress &, UrmaWait, const UrmaLaunchPermission &){};
    UrmaQueueDrainProgress progress{};
};

class UrmaStoppedQueueScan {
public:
    const std::shared_ptr<UrmaScanThread> thread = std::make_shared<UrmaScanThread>();
    virtual ~UrmaStoppedQueueScan() = default;
    // Collect one scan, including a scan already started by Poll.
    virtual UrmaScanState
    check_once(const std::vector<UrmaDomainLease> &domains, UrmaWait mode, const UrmaLaunchPermission &permission) = 0;
    virtual void retire() = 0;
};

// Release the Run's operands and domain owners only after every matched workspace drains.
struct UrmaRunLease {
    std::vector<UrmaDomainLease> domains;
    std::shared_ptr<UrmaStoppedQueueScan> stopped_scan{};
    UrmaLaunchPermission launch_permission;
    std::size_t next_domain = 0;

    UrmaScanState check_stopped_queues_once(UrmaWait mode) noexcept try {
        if (stopped_scan) return stopped_scan->check_once(domains, mode, launch_permission);
        for (; next_domain < domains.size(); ++next_domain) {
            auto &domain = domains[next_domain];
            if (!domain.queue_claim) continue;
            const auto state =
                domain.drain_stopped_queues(domain.owner.get(), domain.progress, mode, launch_permission);
            if (state != UrmaScanState::READY) return state;
        }
        next_domain = 0;
        return UrmaScanState::READY;
    } catch (...) {
        // Failure to start or service a Host check leaves the original Run live.
        return UrmaScanState::PENDING;
    }

    UrmaScanState check_stopped_queues(UrmaWait mode) noexcept try {
        for (;;) {
            const auto state = check_stopped_queues_once(mode);
            if (state != UrmaScanState::PENDING || !mode.blocking() || mode.remaining_ms() == 0)
                return observed_urma_queue_state(state);
            // Only the scan worker inspects device memory. Each blocking check
            // waits for that scan or the deadline before requesting another.
            if (stopped_scan) {
                auto &scan = *stopped_scan->thread;
                std::unique_lock lock(scan.mutex);
                if (scan.stopping) {
                    lock.unlock();
                    return check_stopped_queues_once(mode);
                }
            }
        }
    } catch (...) {
        return UrmaScanState::PENDING;
    }

    // The chip stopped posting and its queues drained. Late Host copy-back still owns the backing.
    void retire_queues() {
        if (stopped_scan) stopped_scan->retire();
        for (auto &domain : domains)
            domain.queue_claim.reset();
    }
};
