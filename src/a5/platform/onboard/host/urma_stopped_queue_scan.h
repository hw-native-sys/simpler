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
/**
 * A5 HBG URMA queue recovery after chip stop. bind_hbg_urma_comm associates
 * the communicator with its runner. acquire_hbg_urma_run retains the domains
 * referenced by a run and captures the ACL context for its queue scan worker.
 */

#pragma once

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "acl/acl.h"
#include "common/unified_log.h"
#include "platform_comm/comm.h"
#include "platform_comm/urma_run_lease.h"
#include "urma_queue_control.h"
#include "urma_queue_drain.h"

namespace detail {

struct UrmaDeviceMemory {
    simpler::urma::UrmaQueueControl *control;
    UrmaWait mode;
    const UrmaLaunchPermission &permission;
    mutable int sdk_error = 0;

    bool ok(aclError rc) const {
        if (rc == ACL_SUCCESS) return true;
        sdk_error = static_cast<int>(rc);
        return false;
    }

    template <typename T>
    bool read(uint64_t address, T &value) const {
        return address != 0 && ok(aclrtMemcpy(
                                   &value, sizeof(value), reinterpret_cast<const void *>(address), sizeof(value),
                                   ACL_MEMCPY_DEVICE_TO_HOST
                               ));
    }

    bool read_owners(uint64_t address, UrmaRowOwner *owners, uint32_t count) const {
        const size_t bytes = count * sizeof(*owners);
        return ok(
            aclrtMemcpy(owners, bytes, reinterpret_cast<const void *>(address), bytes, ACL_MEMCPY_DEVICE_TO_HOST)
        );
    }

    template <typename T>
    bool write(uint64_t address, T value) const {
        return ok(aclrtMemcpy(
            reinterpret_cast<void *>(address), sizeof(value), &value, sizeof(value), ACL_MEMCPY_HOST_TO_DEVICE
        ));
    }

    UrmaScanState inspect_prefix(
        uint64_t address, uint32_t depth, uint32_t completed, uint32_t target, uint32_t sq_depth, uint32_t completed_bb,
        uint32_t target_bb
    ) const {
        if constexpr (hbg_urma)
            if (control) {
                const auto state = control->run(
                    {simpler::urma::QueueAction::CheckPrefix, address, depth, completed, target, 0, sq_depth,
                     completed_bb, target_bb},
                    mode, permission
                );
                sdk_error = control->last_error();
                return state;
            }
        return UrmaScanState::FAILED;
    }

    UrmaScanState ring_doorbell(uint64_t address, uint32_t target) const {
        if constexpr (hbg_urma)
            if (control) {
                const auto state = control->run(
                    {simpler::urma::QueueAction::RingDoorbell, address, 0, 0, target, 0, 0, 0, 0}, mode, permission
                );
                sdk_error = control->last_error();
                return state;
            }
        return UrmaScanState::FAILED;
    }

    bool control_in_flight() const {
        return control != nullptr &&
               control->last_pending_cause() == simpler::urma::UrmaQueueControl::PendingCause::ControlInFlight;
    }

    bool control_budget_exhausted() const {
        return control != nullptr &&
               control->last_pending_cause() == simpler::urma::UrmaQueueControl::PendingCause::BudgetExhausted;
    }
};

inline UrmaRunBinding urma_run_binding(const DomainAllocation &alloc) {
    const uint32_t jetties = alloc.workspace_config.urma_jetties_per_aiv;
    return {
        reinterpret_cast<uint64_t>(alloc.urma_workspace.addr),
        alloc.urma_workspace.bytes,
        alloc.urma_row_owner,
        static_cast<uint32_t>(alloc.rank),
        alloc.urma_aiv_count * jetties,
        static_cast<uint32_t>(alloc.nranks),
        jetties
    };
}

inline UrmaScanState check_urma_domain(
    DomainAllocation &alloc, UrmaQueueDrainProgress *progress, UrmaWait mode, const UrmaLaunchPermission &permission
) {
    using State = UrmaScanState;
    if (alloc.urma_workspace.impl == nullptr || alloc.urma_workspace.bytes == 0) {
        if (!progress) return State::READY;
        progress->pending_snapshot = {};
        return State::FAILED;
    }
    if (!progress && alloc.urma_queue_control.has_command()) return State::PENDING;
    UrmaDeviceMemory memory{progress ? &alloc.urma_queue_control : nullptr, mode, permission};
    const auto state = simpler::urma::check_urma_queues(memory, urma_run_binding(alloc), progress, mode);
    if (progress) progress->error = memory.sdk_error;
    if (state == State::READY && alloc.urma_queue_control.has_command()) return State::FAILED;
    return state;
}

// One thread serves all stopped-queue checks for this Run. Its scan owns the
// domain handles, queue claims and partial receipts until the last row drains.
class HbgStoppedQueueScan final : public UrmaStoppedQueueScan {
public:
    using ThreadFactory = std::function<std::thread(std::function<void()>)>;

    explicit HbgStoppedQueueScan(aclrtContext context, ThreadFactory thread_factory = {}) :
        context_(context),
        thread_factory_(std::move(thread_factory)) {}

    explicit HbgStoppedQueueScan(
        aclrtContext context, std::vector<UrmaDomainLease> domains, ThreadFactory thread_factory = {}
    ) :
        context_(context),
        thread_factory_(std::move(thread_factory)) {
        held_.domains = std::move(domains);
    }

    ~HbgStoppedQueueScan() override {
        thread->stop_and_join();
        // Native Run normally releases us after READY. If its owner abandons
        // an unresolved check, no second sender may inherit the same rows.
        if (!retired_) {
            for (auto &domain : held_.domains) {
                if (domain.queue_claim) static_cast<DomainAllocation *>(domain.owner.get())->urma_scan_abandoned = true;
            }
        }
    }

    void retire() override {
        // The Run has handed its drained queues back. Later checks must not inspect a successor's work.
        std::lock_guard lock(thread->mutex);
        retired_ = true;
        thread->stopping = true;
        thread->changed.notify_all();
    }

    std::optional<UrmaPendingRowSnapshot> last_pending_snapshot() const override {
        std::lock_guard lock(thread->mutex);
        return last_pending_;
    }

    int last_error() const noexcept override {
        std::lock_guard lock(thread->mutex);
        return last_error_;
    }

    UrmaScanState check_once(
        const std::vector<UrmaDomainLease> &domains, UrmaWait mode, const UrmaLaunchPermission &permission
    ) override {
        using State = UrmaScanState;
        std::unique_lock lock(thread->mutex, std::defer_lock);
        if (!lock.try_lock()) {
            if (!mode.blocking()) return State::PENDING;
            lock.lock();
        }
        if (retired_) return State::READY;
        if (phase_ == Phase::Finished) {
            phase_ = Phase::Idle;
            return observed_urma_queue_state(result_);
        }
        if (thread->stopping) return State::PENDING;
        const bool started_here = phase_ == Phase::Idle;
        if (started_here) {
            if (mode.blocking() && mode.expired()) return State::PENDING;
            if (held_.domains.empty()) {
                if (std::none_of(domains.begin(), domains.end(), [](const auto &domain) {
                        return domain.queue_claim != nullptr;
                    }))
                    return State::READY;
                try {
                    held_.domains = domains;
                } catch (const std::bad_alloc &) {
                    held_.domains.clear();
                    return handle_thread_start_failure(ENOMEM);
                }
            }
            if (!thread->worker.joinable()) {
                try {
                    auto target = [this] {
                        run();
                    };
                    thread->worker =
                        thread_factory_ ? thread_factory_(std::move(target)) : std::thread(std::move(target));
                } catch (const std::system_error &err) {
                    const int code = err.code().value() != 0 ? err.code().value() : EAGAIN;
                    return handle_thread_start_failure(code);
                } catch (const std::bad_alloc &) {
                    return handle_thread_start_failure(ENOMEM);
                } catch (...) {
                    return handle_thread_start_failure(EAGAIN);
                }
            }
            consecutive_start_failures_ = 0;
            last_error_ = 0;
            mode_ = mode;
            held_.launch_permission = permission;
            phase_ = Phase::Scanning;
            thread->changed.notify_all();
        }
        if (!mode.blocking() || mode.expired()) return State::PENDING;
        const auto before = completed_;
        if (mode.deadline != UrmaWait::Clock::time_point{}) {
            if (!thread->changed.wait_until(lock, mode.deadline, [&] {
                    return thread->stopping || completed_ != before;
                }))
                return State::PENDING;
        } else {
            thread->changed.wait(lock, [&] {
                return thread->stopping || completed_ != before;
            });
        }
        if (retired_) return State::READY;
        if (phase_ == Phase::Finished) {
            phase_ = Phase::Idle;
            return started_here ? result_ : observed_urma_queue_state(result_);
        }
        if (thread->stopping) return State::PENDING;
        return observed_urma_queue_state(result_);
    }

private:
    friend struct HbgStoppedQueueScanTestPeer;

    enum class Phase { Idle, Scanning, Finished };

    UrmaScanState handle_thread_start_failure(int code) {
        // Saturate so a blocking check stops after a bounded burst. The next check can restart the worker.
        if (consecutive_start_failures_ < 3) ++consecutive_start_failures_;
        last_error_ = code != 0 ? code : -1;
        UrmaPendingRowSnapshot snap{};
        snap.valid = true;
        snap.reason = "scan-thread-start-failed";
        last_pending_ = snap;
        return consecutive_start_failures_ < 3 ? UrmaScanState::PENDING : UrmaScanState::FAILED;
    }

    void run() {
        std::unique_lock lock(thread->mutex);
        for (;;) {
            thread->changed.wait(lock, [&] {
                return thread->stopping || phase_ == Phase::Scanning;
            });
            if (thread->stopping) return;
            const auto mode = mode_;
            lock.unlock();
            auto result = UrmaScanState::PENDING;
            int scan_error = 0;
            std::optional<UrmaPendingRowSnapshot> pending_snapshot;
            try {
                const aclError rc = aclrtSetCurrentContext(context_);
                if (rc == ACL_SUCCESS) {
                    result = held_.check_stopped_queues_once(mode);
                    scan_error = held_.last_scan_error();
                    if (result != UrmaScanState::READY) pending_snapshot = held_.last_pending_snapshot();
                } else {
                    scan_error = static_cast<int>(rc);
                    result = UrmaScanState::FAILED;
                    LOG_ERROR("URMA stopped-queue thread could not bind the Run context: %d", scan_error);
                }
            } catch (...) {
                scan_error = -1;
                result = UrmaScanState::FAILED;
                LOG_ERROR("URMA stopped-queue check threw while retaining domain ownership");
            }
            if (result == UrmaScanState::READY) held_.domains.clear();
            lock.lock();
            result_ = result;
            last_error_ = scan_error;
            last_pending_ = pending_snapshot;
            phase_ = Phase::Finished;
            ++completed_;
            thread->changed.notify_all();
        }
    }

    const aclrtContext context_;
    ThreadFactory thread_factory_;
    UrmaRunLease held_;
    UrmaWait mode_ = UrmaWait::poll();
    bool retired_ = false;
    Phase phase_ = Phase::Idle;
    UrmaScanState result_ = UrmaScanState::PENDING;
    int last_error_ = 0;
    std::optional<UrmaPendingRowSnapshot> last_pending_;
    uint32_t consecutive_start_failures_ = 0;
    uint64_t completed_ = 0;
};

}  // namespace detail

// Only published CommContext addresses of this Worker can authorize queue access.
extern "C" int acquire_hbg_urma_run(void *handle, const uint64_t *scalars, int32_t count, UrmaRunLease *use) try {
    if constexpr (!hbg_urma) return 0;
    if (count == 0) return 0;
    if (!handle || !scalars || count < 0 || !use || !use->domains.empty() || use->stopped_scan)
        return COMM_DOMAIN_URMA_CONFIG_INVALID;
    auto *h = static_cast<CommHandle_ *>(handle);
    std::lock_guard guard(h->urma_domains_mutex);
    UrmaRunLease acquired;
    for (auto &[id, allocation] : h->domain_allocations) {
        auto &a = *allocation;
        if (a.published_urma_context == 0 ||
            std::find(scalars, scalars + count, a.published_urma_context) == scalars + count)
            continue;
        if (a.release_requested || h->destroy_requested) return COMM_DOMAIN_ADMISSION_STOPPED;
        if (a.cleanup_failed || h->cleanup_failed) return COMM_DOMAIN_URMA_CONFIG_INVALID;
        if (a.urma_run_active.exchange(true)) return COMM_DOMAIN_ADMISSION_STOPPED;
        // Roll back every earlier acquisition as well if a later domain is busy or allocation throws.
        std::shared_ptr<void> queue_claim(&a, [](void *value) {
            static_cast<DomainAllocation *>(value)->urma_run_active.store(false);
        });
        if (a.urma_scan_abandoned) return COMM_DOMAIN_ADMISSION_STOPPED;
        std::shared_ptr<void> owner(allocation.get(), [keep_alive = allocation](void *) noexcept {
            keep_alive->active_urma_leases.fetch_sub(1, std::memory_order_release);
        });
        a.active_urma_leases.fetch_add(1, std::memory_order_relaxed);
        acquired.domains.push_back(
            {detail::urma_run_binding(a), std::move(owner), std::move(queue_claim),
             [](void *value, UrmaQueueDrainProgress &progress, UrmaWait mode, const UrmaLaunchPermission &permission) {
                 return detail::check_urma_domain(*static_cast<DomainAllocation *>(value), &progress, mode, permission);
             }}
        );
    }
    if (!acquired.domains.empty()) {
        aclrtContext context = nullptr;
        const aclError rc = aclrtGetCurrentContext(&context);
        if (rc != ACL_SUCCESS || !context) {
            LOG_ERROR("URMA Run could not capture its ACL context: %d", static_cast<int>(rc));
            return COMM_DOMAIN_URMA_CONFIG_INVALID;
        }
        acquired.stopped_scan = std::make_shared<detail::HbgStoppedQueueScan>(context, acquired.domains);
    }
    *use = std::move(acquired);
    return 0;
} catch (const std::exception &error) {
    LOG_ERROR("URMA Run could not acquire domain ownership: %s", error.what());
    return COMM_DOMAIN_URMA_CONFIG_INVALID;
} catch (...) {
    LOG_ERROR("URMA Run could not acquire domain ownership");
    return COMM_DOMAIN_URMA_CONFIG_INVALID;
}

void bind_hbg_urma_comm(CommHandle comm, const std::shared_ptr<UrmaCommContext> &context) {
    if constexpr (hbg_urma) {
        std::lock_guard lock(context->mutex);
        comm->run_context = context;
        context->handle.store(comm, std::memory_order_release);
    }
}
