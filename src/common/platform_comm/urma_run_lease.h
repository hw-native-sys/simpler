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

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <system_error>
#include <thread>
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
    bool (*expired_fn)(void *) = nullptr;
    void *expired_ctx = nullptr;
    static UrmaWait poll() { return {}; }
    static UrmaWait for_ms(int milliseconds) { return {Clock::now() + std::chrono::milliseconds(milliseconds)}; }
    bool blocking() const { return deadline != Clock::time_point{} || expired_fn != nullptr; }
    bool expired() const {
        if (expired_fn != nullptr && expired_fn(expired_ctx)) return true;
        return deadline != Clock::time_point{} && Clock::now() >= deadline;
    }
    int remaining_ms() const {
        if (expired_fn != nullptr) {
            if (expired_fn(expired_ctx)) return 0;
            if (deadline == Clock::time_point{}) return 1000;
        }
        const auto remaining = std::chrono::ceil<std::chrono::milliseconds>(deadline - Clock::now()).count();
        if (remaining <= 0) return 0;
        return static_cast<int>(std::min<int64_t>(remaining, std::numeric_limits<int>::max()));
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

// Diagnostic summary of the first incomplete queue row seen during a stopped-chip scan.
struct UrmaPendingRowSnapshot {
    bool valid{false};
    uint32_t domain_index{0};
    uint32_t row{UINT32_MAX};  // A scan can fail before it reaches a row.
    uint32_t sq_head{0};
    uint32_t sq_tail{0};
    uint32_t submitted_cqe{0};
    uint32_t cq_tail{0};
    uint32_t sq_depth{0};
    uint32_t cq_depth{0};
    uint64_t owner{0};
    const char *reason{"pending"};
};

// After chip stop, an exclusive Run can skip rows it has already proved empty.
struct UrmaQueueDrainProgress {
    uint32_t next_row = 0;
    UrmaQueueReceipt receipt{};
    UrmaPendingRowSnapshot pending_snapshot{};
    int error{0};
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
    virtual std::optional<UrmaPendingRowSnapshot> last_pending_snapshot() const { return std::nullopt; }
    virtual int last_error() const noexcept { return 0; }
    virtual void retire() = 0;
};

// Release the Run's operands and domain owners only after every matched workspace drains.
struct UrmaRunLease {
    std::vector<UrmaDomainLease> domains;
    std::shared_ptr<UrmaStoppedQueueScan> stopped_scan{};
    UrmaLaunchPermission launch_permission;
    std::size_t next_domain = 0;
    UrmaScanState stopped_result = UrmaScanState::PENDING;
    bool stopped_failure_seen = false;

    bool needs_drain() const noexcept { return !domains.empty() && stopped_result != UrmaScanState::READY; }
    int last_lease_error_ = 0;
    uint32_t consecutive_alloc_failures_ = 0;

    UrmaScanState handle_alloc_failure() noexcept {
        ++consecutive_alloc_failures_;
        last_lease_error_ = ENOMEM;
        return consecutive_alloc_failures_ < 3 ? UrmaScanState::PENDING : UrmaScanState::FAILED;
    }

    std::optional<UrmaPendingRowSnapshot> last_pending_snapshot() const noexcept {
        if (last_lease_error_ != 0) return std::nullopt;
        if (stopped_scan) return stopped_scan->last_pending_snapshot();
        if (next_domain >= domains.size()) return std::nullopt;
        auto snapshot = domains[next_domain].progress.pending_snapshot;
        if (!snapshot.valid) return std::nullopt;
        snapshot.domain_index = static_cast<uint32_t>(next_domain);
        return snapshot;
    }

    int last_scan_error() const noexcept {
        if (last_lease_error_ != 0) return last_lease_error_;
        if (stopped_scan) return stopped_scan->last_error();
        return next_domain < domains.size() ? domains[next_domain].progress.error : 0;
    }

    UrmaScanState check_stopped_queues_once(UrmaWait mode) noexcept try {
        if (consecutive_alloc_failures_ >= 3) return UrmaScanState::FAILED;
        last_lease_error_ = 0;
        if (stopped_scan) {
            const auto state = stopped_scan->check_once(domains, mode, launch_permission);
            consecutive_alloc_failures_ = 0;
            return state;
        }
        for (; next_domain < domains.size(); ++next_domain) {
            auto &domain = domains[next_domain];
            if (!domain.queue_claim) continue;
            const auto state =
                domain.drain_stopped_queues(domain.owner.get(), domain.progress, mode, launch_permission);
            if (state != UrmaScanState::READY) {
                consecutive_alloc_failures_ = 0;
                return state;
            }
        }
        next_domain = 0;
        consecutive_alloc_failures_ = 0;
        return UrmaScanState::READY;
    } catch (const std::bad_alloc &) {
        return handle_alloc_failure();
    } catch (const std::system_error &err) {
        last_lease_error_ = err.code().value() != 0 ? err.code().value() : EAGAIN;
        return UrmaScanState::FAILED;
    } catch (...) {
        if (last_lease_error_ == 0) last_lease_error_ = EIO;
        return UrmaScanState::FAILED;
    }

    UrmaScanState check_stopped_queues(UrmaWait mode) noexcept try {
        for (;;) {
            const auto state = check_stopped_queues_once(mode);
            if (state != UrmaScanState::PENDING || !mode.blocking() || mode.expired())
                return observed_urma_queue_state(state);
            // Only the scan worker inspects device memory. Each blocking check
            // waits for that scan or the deadline before requesting another.
            if (stopped_scan) {
                auto &scan = *stopped_scan->thread;
                std::unique_lock lock(scan.mutex);
                if (scan.stopping) {
                    lock.unlock();
                    return observed_urma_queue_state(check_stopped_queues_once(mode));
                }
            }
        }
    } catch (const std::bad_alloc &) {
        return handle_alloc_failure();
    } catch (const std::system_error &err) {
        last_lease_error_ = err.code().value() != 0 ? err.code().value() : EAGAIN;
        return UrmaScanState::FAILED;
    } catch (...) {
        if (last_lease_error_ == 0) last_lease_error_ = EIO;
        return UrmaScanState::FAILED;
    }

    // The chip stopped posting and its queues drained. Late Host copy-back still owns the backing.
    void retire_queues() {
        if (stopped_scan) stopped_scan->retire();
        for (auto &domain : domains)
            domain.queue_claim.reset();
    }
};
