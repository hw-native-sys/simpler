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
#include <memory>
#include <mutex>
#include <utility>

#include "aicpu_topology_probe.h"
#include "runtime_status/error_codes.h"

namespace simpler::a5 {

struct CachedAicpuLaunchState {
    AicpuTopology topology{};
    AicpuLaunchPlan plan{};
};

// Thread-safe cache for A5's per-attach-lifetime AICPU occupancy, merged host
// topology, and derived launch plan.
//
// In depth-2 Program pipelining, slot 1 can enter prepare_execution() while
// slot 0 fails its fence wait and enters Program recovery
// (recover_device_or_mark_unusable() -> clear_aicpu_topology_cache()).
// Readers therefore acquire an immutable shared_ptr<const CachedAicpuLaunchState>
// snapshot under mutex_, and clear() increments generation_ while dropping the
// previous snapshot outside the lock. Cold probes capture generation_ before
// running unlocked device/driver queries and only publish into the cache if
// generation_ has not advanced and the runner is still usable.
class AicpuLaunchStateCache {
public:
    void clear() {
        AicpuTopology stale_topology;
        std::shared_ptr<const CachedAicpuLaunchState> stale_launch_state;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            ++generation_;
            occupancy_cached_ = false;
            occupancy_ = {};
            topology_cached_ = false;
            stale_topology = std::move(topology_);
            topology_ = {};
            stale_launch_state = std::move(launch_state_);
        }
    }

    uint64_t generation() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return generation_;
    }

    std::shared_ptr<const CachedAicpuLaunchState> cached_launch_state() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return launch_state_;
    }

    bool has_cached_launch_state() const { return cached_launch_state() != nullptr; }

    bool has_cached_topology() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return topology_cached_;
    }

    bool has_cached_occupancy() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return occupancy_cached_;
    }

    // Fast path returns cached occupancy under lock. Cold path invokes
    // `query_fn(occupancy)` outside the lock (so a failing device query can
    // enter recovery/clear() without deadlocking) and only caches the result if
    // generation_ is unchanged and `is_unusable()` is false.
    template <typename QueryFn, typename UnusableFn>
    int acquire_occupancy(AicpuDeviceOccupancy &out, QueryFn &&query_fn, UnusableFn &&is_unusable) {
        uint64_t observed_generation = 0;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (is_unusable()) return PTO_RUNTIME_ERR_INTERNAL;
            if (occupancy_cached_) {
                out = occupancy_;
                return 0;
            }
            observed_generation = generation_;
        }

        AicpuDeviceOccupancy occupancy{};
        const int rc = query_fn(occupancy);
        if (rc != 0) return rc;

        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (is_unusable()) return PTO_RUNTIME_ERR_INTERNAL;
            if (generation_ == observed_generation && !occupancy_cached_) {
                occupancy_ = occupancy;
                occupancy_cached_ = true;
            }
        }
        out = occupancy;
        return 0;
    }

    // Fast path returns cached topology under lock. Cold path invokes
    // `probe_fn(topology)` outside the lock and only caches the result if
    // generation_ is unchanged and `is_unusable()` is false.
    template <typename ProbeFn, typename UnusableFn>
    int acquire_topology(AicpuTopology &out, ProbeFn &&probe_fn, UnusableFn &&is_unusable) {
        uint64_t observed_generation = 0;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (is_unusable()) return PTO_RUNTIME_ERR_INTERNAL;
            if (topology_cached_) {
                out = topology_;
                return 0;
            }
            observed_generation = generation_;
        }

        AicpuTopology topology{};
        const int rc = probe_fn(topology);
        if (rc != 0) return rc;

        // Copy outside the lock so neither allocation nor deallocation runs
        // while holding mutex_.
        AicpuTopology cached_copy = topology;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (is_unusable()) return PTO_RUNTIME_ERR_INTERNAL;
            if (generation_ == observed_generation && !topology_cached_) {
                topology_ = std::move(cached_copy);
                topology_cached_ = true;
            }
        }
        out = std::move(topology);
        return 0;
    }

    // Fast path returns an immutable shared_ptr snapshot under lock (zero
    // vector/string copy). Cold path probes topology if needed and builds
    // AicpuLaunchPlan outside the lock, publishing into launch_state_ only if
    // generation_ did not advance and `is_unusable()` is false.
    template <typename ProbeTopologyFn, typename BuildPlanFn, typename UnusableFn>
    int acquire_launch_state(
        std::shared_ptr<const CachedAicpuLaunchState> &out, ProbeTopologyFn &&probe_topology_fn,
        BuildPlanFn &&build_plan_fn, UnusableFn &&is_unusable
    ) {
        out.reset();
        uint64_t observed_generation = 0;
        bool has_topology = false;
        AicpuTopology topology{};
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (is_unusable()) return PTO_RUNTIME_ERR_INTERNAL;
            if (launch_state_ != nullptr) {
                out = launch_state_;
                return 0;
            }
            observed_generation = generation_;
            if (topology_cached_) {
                topology = topology_;
                has_topology = true;
            }
        }

        if (!has_topology) {
            const int rc = probe_topology_fn(topology);
            if (rc != 0) return rc;
        }

        auto built = std::make_shared<CachedAicpuLaunchState>();
        built->topology = std::move(topology);
        const int plan_rc = build_plan_fn(built->topology, built->plan);
        if (plan_rc != 0) return plan_rc;

        std::shared_ptr<const CachedAicpuLaunchState> snapshot = std::move(built);
        std::shared_ptr<const CachedAicpuLaunchState> discarded;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (is_unusable()) return PTO_RUNTIME_ERR_INTERNAL;
            if (generation_ == observed_generation) {
                if (launch_state_ == nullptr) {
                    launch_state_ = snapshot;
                } else {
                    discarded = std::move(snapshot);
                    snapshot = launch_state_;
                }
            }
        }
        out = std::move(snapshot);
        return 0;
    }

private:
    mutable std::mutex mutex_;
    uint64_t generation_{0};
    bool occupancy_cached_{false};
    AicpuDeviceOccupancy occupancy_{};
    bool topology_cached_{false};
    AicpuTopology topology_{};
    std::shared_ptr<const CachedAicpuLaunchState> launch_state_;
};

}  // namespace simpler::a5
