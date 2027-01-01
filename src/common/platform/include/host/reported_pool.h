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

#include <cstddef>
#include <cstdint>
#include <new>
#include <optional>
#include <utility>
#include <vector>

#include "host/acl_error_names.h"
#include "host/memory_allocator.h"
#include "runtime_c_api.h"

/**
 * A call owns its device region until last use. The pool owns only one idle
 * region and failed allocation outputs awaiting checked free. The runner
 * serializes access to leases and the pool with its result lock.
 */
class ReportedPool {
    enum class State { Cold, Reused, Initialized, AllocationFailed };
    struct Region {
        void *device_ptr{nullptr};
        size_t bytes{0};
        State state{State::Cold};
        bool observed_success{false};
    };

public:
    class Lease {
    public:
        Lease() = default;
        Lease(const Lease &) = delete;
        Lease &operator=(const Lease &) = delete;

        void *device_ptr() const { return region_.device_ptr; }
        size_t bytes() const { return region_.bytes; }
        bool reused() const { return region_.state == State::Reused; }
        bool follows_success() const { return reused() && region_.observed_success; }
        bool initialized() const { return region_.state == State::Initialized; }
        void mark_initialized() { region_.state = State::Initialized; }
        void abandon_after_reset() noexcept { region_ = {}; }

    private:
        friend class ReportedPool;
        Region region_;
    };

    explicit ReportedPool(MemoryAllocator &alloc) :
        alloc_(alloc) {}
    ReportedPool(const ReportedPool &) = delete;
    ReportedPool &operator=(const ReportedPool &) = delete;

    /** A nonnull allocation error remains in the lease until checked cleanup. */
    int acquire(uint32_t pipeline_slot, size_t bytes, Lease &lease, bool *free_failure = nullptr) {
        if (free_failure) *free_failure = false;
        if (bytes == 0) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
        auto &region = lease.region_;
        if (region.device_ptr != nullptr && region.state != State::AllocationFailed)
            return region.bytes >= bytes ? 0 : PTO_RUNTIME_ERR_INVALID_ARGUMENT;

        int rc = free_region(region);
        if (rc == 0) rc = free_pending(pipeline_slot);
        if (rc == 0 && idle_.bytes < bytes) rc = free_region(idle_);
        if (rc != 0) {
            if (free_failure) *free_failure = true;
            return rc;
        }
        if (idle_.device_ptr != nullptr) {
            region = std::exchange(idle_, {});
            if (region.state == State::Initialized) region.state = State::Reused;
            return 0;
        }
        void *ptr = nullptr;
        try {
            ptr = alloc_.alloc(bytes, &rc);
        } catch (const std::bad_alloc &) {
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        if (ptr == nullptr) return rc != 0 ? rc : PTO_RUNTIME_ERR_INTERNAL;
        region = {ptr, bytes, rc == 0 ? State::Cold : State::AllocationFailed};
        return rc;
    }

    /** Return a region after last use, preserving its cold initialization state. */
    int recycle(uint32_t pipeline_slot, Lease &lease, bool observed_success = false) {
        auto &region = lease.region_;
        if (region.device_ptr == nullptr) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
        if (region.state == State::AllocationFailed) {
            // Only the originating slot waits for this checked free on retry.
            try {
                pending_.push_back({pipeline_slot, region.device_ptr});
            } catch (const std::bad_alloc &) {
                return PTO_RUNTIME_ERR_INTERNAL;
            }
            region = {};
            return 0;
        }
        if (idle_.device_ptr != nullptr) return release(lease);
        // An unlaunched preparation or a failed reset must not inherit the preceding call's proof.
        region.observed_success = observed_success && lease.initialized();
        idle_ = std::exchange(region, {});
        return 0;
    }

    /** A failed free leaves the region with the caller for retry. */
    int release(Lease &lease) { return free_region(lease.region_); }

    int finalize(
        simpler::DeviceReleaseOutcome *outcome_out = nullptr, bool (*should_stop)(void *) = nullptr,
        void *stop_ctx = nullptr
    ) {
        simpler::DeviceReleaseOutcome outcome;
        auto stopped = [&]() {
            return should_stop != nullptr && should_stop(stop_ctx);
        };
        if (stopped()) {
            return (idle_.device_ptr != nullptr || !pending_.empty()) ? PTO_RUNTIME_ERR_INVALID_STATE : 0;
        }
        if (!outcome.record(free_region(idle_))) {
            if (outcome_out != nullptr) (void)outcome_out->merge(outcome);
            return outcome.reset_error;
        }
        int pending_rc = 0;
        if (stopped()) {
            if (!pending_.empty()) pending_rc = PTO_RUNTIME_ERR_INVALID_STATE;
        } else {
            pending_rc = free_pending(std::nullopt, &outcome, should_stop, stop_ctx);
        }
        if (outcome_out != nullptr) (void)outcome_out->merge(outcome);
        const int rc = outcome.error_or_reset();
        return rc != 0 ? rc : pending_rc;
    }

    /** Device reset has invalidated these addresses. */
    void abandon() {
        idle_ = {};
        pending_.clear();
    }

    void *idle_device_ptr() const { return idle_.device_ptr; }
    bool idle_region_initialized() const { return idle_.state == State::Initialized; }
    void *pending_failed_device_ptr() const { return pending_.empty() ? nullptr : pending_.front().device_ptr; }

private:
    struct PendingFree {
        uint32_t pipeline_slot;
        void *device_ptr;
    };

    int free_region(Region &region) {
        if (region.device_ptr == nullptr) return 0;
        const int rc = alloc_.free(region.device_ptr);
        if (rc == 0) region = {};
        return rc;
    }

    int free_pending(
        std::optional<uint32_t> pipeline_slot, simpler::DeviceReleaseOutcome *outcome_out = nullptr,
        bool (*should_stop)(void *) = nullptr, void *stop_ctx = nullptr
    ) {
        simpler::DeviceReleaseOutcome local;
        bool cut_off = false;
        for (auto it = pending_.begin(); it != pending_.end();) {
            if (pipeline_slot && it->pipeline_slot != *pipeline_slot) {
                ++it;
                continue;
            }
            if (should_stop != nullptr && should_stop(stop_ctx)) {
                cut_off = true;
                break;
            }
            const int rc = alloc_.free(it->device_ptr);
            if (rc == 0) {
                it = pending_.erase(it);
            } else {
                ++it;
                if (!local.record(rc)) break;
            }
        }
        if (outcome_out != nullptr) (void)outcome_out->merge(local);
        const int rc = local.error_or_reset();
        return (cut_off && rc == 0) ? PTO_RUNTIME_ERR_INVALID_STATE : rc;
    }

    MemoryAllocator &alloc_;
    Region idle_;
    std::vector<PendingFree> pending_;
};
