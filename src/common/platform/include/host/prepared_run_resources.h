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
#include <cstddef>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "host/runtime_image_storage.h"
#include "host/scratch_pool.h"
#include "utils/device_arena.h"
#include "utils/device_reset_error.h"
#include "utils/retained_scheduler_storage.h"
#include "workspace_manager.h"

struct PreparedSubmissionStorage;

// Actual backing held by a prepared execution. Slot/bank caches may retain the
// same storage, but must replace it before writing while this owner holds it.
// Device cleanup belongs to the runner on a valid device context, not to the
// destruction of the last arbitrary host reference.
class PreparedRunResources {
    friend class DeviceRunnerBase;

public:
    struct CallableUse {};

    void *heap_base() const { return heap_lease_.base; }

    struct TemporaryStorage {
        void *base{nullptr};
        size_t capacity{0};
        WorkspaceManager::BackingLease backing;
        // Prepared runs that may still reach this block. The slot holds the
        // storage object itself, not a lease; growth and retirement key on this
        // explicit count rather than a shared_ptr count.
        std::atomic<size_t> run_leases{0};

        template <typename Free>
        int release(WorkspaceManager &workspace, Free free) {
            if (base == nullptr) return 0;
            if (workspace.owns(base)) {
                workspace.note_unpublished(base);
            } else {
                const int rc = free(base);
                if (rc != 0) return rc;
            }
            base = nullptr;
            capacity = 0;
            backing.reset();
            return 0;
        }
        void abandon() {
            base = nullptr;
            capacity = 0;
            backing.reset();
        }
    };

    using ImageStorage = RuntimeImageStorage;

    struct ArenaRegion {
        ArenaRegion(DeviceArena::AllocFn alloc, DeviceArena::FreeFn free_fn, void *ctx) :
            arena(alloc, free_fn, ctx) {}
        ArenaRegion(DeviceArena::AllocFn alloc, DeviceArena::StatusFreeFn free_fn, void *ctx) :
            arena(alloc, free_fn, ctx) {}
        DeviceArena arena;
        size_t cached_size{0};
        // A worker can order more invocations against the same instance.
        // A caller can retain and replay its instance independently.
        std::optional<WorkspaceRun::RetirementOwner> instance_owner;
        // Pooled GM heap generation bound when this runtime_pool region last
        // committed, or 0 for non-pooled / uncommitted regions.
        uint64_t instance_heap_generation{0};
    };

    struct ArenaBank {
        ArenaBank(DeviceArena::AllocFn alloc, DeviceArena::FreeFn free_fn, void *ctx) :
            gm_heap(std::make_shared<ArenaRegion>(alloc, free_fn, ctx)),
            gm_sm(std::make_shared<ArenaRegion>(alloc, free_fn, ctx)),
            runtime_pool(std::make_shared<ArenaRegion>(alloc, free_fn, ctx)) {}
        ArenaBank(DeviceArena::AllocFn alloc, DeviceArena::StatusFreeFn free_fn, void *ctx) :
            gm_heap(std::make_shared<ArenaRegion>(alloc, free_fn, ctx)),
            gm_sm(std::make_shared<ArenaRegion>(alloc, free_fn, ctx)),
            runtime_pool(std::make_shared<ArenaRegion>(alloc, free_fn, ctx)) {}
        std::shared_ptr<ArenaRegion> gm_heap;
        std::shared_ptr<ArenaRegion> gm_sm;
        std::shared_ptr<ArenaRegion> runtime_pool;

        std::shared_ptr<ArenaRegion> &region(size_t index) {
            if (index == 0) return gm_heap;
            if (index == 1) return gm_sm;
            return runtime_pool;
        }
    };

    // Retired regions keep their backing leased until their arena detaches it,
    // independently of other regions in the same bank.
    class RetiredRegion {
    public:
        int retain(const std::shared_ptr<ArenaRegion> &region, WorkspaceManager &workspace) {
            if (!region || region_) return PTO_RUNTIME_ERR_INVALID_STATE;
            WorkspaceManager::BackingLease backing;
            void *raw = region->arena.raw_backing();
            if (raw != nullptr && workspace.owns(raw)) {
                backing = workspace.retain_backing(raw);
                if (!backing) return PTO_RUNTIME_ERR_INVALID_STATE;
            }
            region_ = region;
            backing_ = std::move(backing);
            return 0;
        }

        bool in_use() const { return region_.use_count() > 1; }
        bool holds(const std::shared_ptr<ArenaRegion> &region) const { return region_ == region; }

        int reclaim(WorkspaceManager &workspace) {
            if (!region_) return 0;
            if (in_use()) return PTO_RUNTIME_ERR_INVALID_STATE;
            workspace.note_unpublished(region_->arena.raw_backing());
            const int release_rc = region_->arena.release();
            region_.reset();
            backing_.reset();
            return release_rc;
        }

        void abandon_after_device_failure() {
            if (region_) region_->arena.abandon_after_device_failure();
            region_.reset();
            backing_.reset();
        }

    private:
        std::shared_ptr<ArenaRegion> region_;
        WorkspaceManager::BackingLease backing_;
    };

    PreparedRunResources(
        std::shared_ptr<ImageStorage> image, std::shared_ptr<RetainedSchedulerStorage> scheduler,
        std::vector<std::shared_ptr<ArenaRegion>> regions, std::vector<WorkspaceManager::BackingLease> backing
    ) :
        image_(std::move(image)),
        scheduler_(std::move(scheduler)),
        regions_(std::move(regions)),
        backing_(std::move(backing)) {}

    PreparedRunResources(
        std::shared_ptr<ImageStorage> image, std::shared_ptr<RetainedSchedulerStorage> scheduler,
        std::shared_ptr<ArenaRegion> region, std::vector<WorkspaceManager::BackingLease> backing
    ) :
        PreparedRunResources(
            std::move(image), std::move(scheduler),
            region ? std::vector<std::shared_ptr<ArenaRegion>>{std::move(region)} :
                     std::vector<std::shared_ptr<ArenaRegion>>{},
            std::move(backing)
        ) {}

    // A candidate is published only after allocation succeeds; same-capacity
    // acquires also detach when an older prepared execution holds the bytes.
    template <typename Storage = ImageStorage>
    static int acquire_image(std::shared_ptr<Storage> &cache, size_t bytes, size_t alignment, void **out) {
        if (out == nullptr) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
        *out = nullptr;
        if (cache && cache.use_count() == 1) return cache->acquire(bytes, alignment, out);
        auto next = std::make_shared<Storage>();
        const int rc = next->acquire(bytes, alignment, out);
        if (rc == 0) cache = std::move(next);
        return rc;
    }

    template <typename AllocPinned, typename FreePinned>
    static int acquire_pinned_image(
        std::shared_ptr<AlignedImageStorage> &cache, std::vector<std::shared_ptr<AlignedImageStorage>> &retired,
        size_t bytes, size_t alignment, AllocPinned alloc_pinned, FreePinned free_pinned, void **out,
        bool *cleanup_failed = nullptr
    ) {
        if (cleanup_failed != nullptr) *cleanup_failed = false;
        if (out == nullptr) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
        *out = nullptr;
        if (bytes == 0 || alignment == 0 || (alignment & (alignment - 1)) != 0 || bytes > SIZE_MAX - (alignment - 1))
            return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
        const size_t needed = bytes + alignment - 1;
        if (cache && cache.use_count() == 1 && cache->is_pinned() && cache->pinned_capacity >= needed) {
            return cache->view_pinned(bytes, alignment, out);
        }
        // Pre-reserve before alloc_pinned so neither retiring the previous pinned
        // cache nor retaining a failed-cleanup candidate can allocate or throw on
        // the post-allocation error path.
        if (retired.size() > retired.max_size() - 2) return PTO_RUNTIME_ERR_INTERNAL;
        retired.reserve(retired.size() + 2);
        auto next = std::make_shared<AlignedImageStorage>();
        const int rc = next->acquire_pinned(bytes, alignment, alloc_pinned, free_pinned, out);
        if (rc != 0) {
            if (next->is_pinned()) {
                retired.push_back(std::move(next));
                if (cleanup_failed != nullptr) *cleanup_failed = true;
            }
            return rc;
        }
        if (cache && cache->is_pinned()) {
            if (cache.use_count() != 1) {
                retired.push_back(cache);
            } else {
                const int release_rc = cache->release_pinned(free_pinned);
                if (release_rc != 0) {
                    retired.push_back(cache);
                    if (simpler_error_requires_device_reset(release_rc)) {
                        // Device-reset fault while releasing the superseded pinned cache:
                        // retain both caches for fatal abandon without issuing a follow-up
                        // free, clear the caller pointer, and surface the fatal status.
                        retired.push_back(std::move(next));
                        cache.reset();
                        *out = nullptr;
                        if (cleanup_failed != nullptr) *cleanup_failed = true;
                        return release_rc;
                    }
                }
            }
        }
        cache = std::move(next);
        return 0;
    }

    template <typename Allocate, typename Free>
    static RetainedSchedulerStorage::Status acquire_scheduler(
        std::shared_ptr<RetainedSchedulerStorage> &cache,
        std::vector<std::shared_ptr<RetainedSchedulerStorage>> &retired, size_t bytes, size_t alignment,
        Allocate allocate, Free free, void **device_out
    ) {
        if (cache && (cache.use_count() == 1 || cache->covers_device(bytes, alignment)))
            return cache->acquire_device(bytes, alignment, allocate, free, device_out);
        // A launch can keep naming a smaller generation after a successor grows.
        if (cache) retired.reserve(retired.size() + 1);
        auto next = std::make_shared<RetainedSchedulerStorage>();
        const auto status = next->acquire_device(bytes, alignment, allocate, free, device_out);
        if (status == RetainedSchedulerStorage::Status::Ok) {
            if (cache) retired.push_back(cache);
            cache = std::move(next);
        }
        return status;
    }

    // Device resources referenced by the initial execution state, including
    // scheduler notifications and counters.
    void retain_shared_resources(std::vector<std::shared_ptr<const void>> resources) {
        shared_resources_ = std::move(resources);
    }

    // Program execution can return staging once its bindings are released,
    // even while the result awaits observation. A retained caller preparation
    // keeps its lease through its last use, including graph replay.
    void hold_temporary(std::shared_ptr<TemporaryStorage> storage) {
        temporary_ = std::move(storage);
        if (temporary_) {
            temporary_->run_leases.fetch_add(1, std::memory_order_relaxed);
            temporary_lease_held_ = true;
        }
    }
    void release_temporary_lease() const {
        if (!temporary_lease_held_ || !temporary_) return;
        temporary_->run_leases.fetch_sub(1, std::memory_order_relaxed);
        temporary_lease_held_ = false;
    }
    // Transfer ownership of a pooled heap lease to these prepared resources.
    void take_heap_lease(std::shared_ptr<ScratchPool> pool, ScratchPool::Lease lease) {
        heap_pool_ = std::move(pool);
        heap_lease_ = lease;
    }

    PreparedRunResources(const PreparedRunResources &) = delete;
    PreparedRunResources &operator=(const PreparedRunResources &) = delete;

    ~PreparedRunResources() {
        // The object is the lease holder; its destruction ends the last host
        // reference to this preparation. Drop backing leases before releasing
        // the ScratchPool lease so observers seeing live_leases == 0 happen-after
        // the BackingLease release.
        release_temporary_lease();
        backing_.clear();
        if (heap_pool_ != nullptr && heap_lease_.valid()) heap_pool_->release(heap_lease_);
    }

private:
    std::shared_ptr<const void> streams_;
    std::shared_ptr<TemporaryStorage> temporary_;
    mutable bool temporary_lease_held_{false};
    std::shared_ptr<const CallableUse> callable_;
    std::shared_ptr<PreparedSubmissionStorage> submission_;
    std::vector<std::shared_ptr<const void>> shared_resources_;
    std::shared_ptr<ImageStorage> image_;
    std::shared_ptr<RetainedSchedulerStorage> scheduler_;
    // The regions this preparation uses, independently of their bank numbers.
    std::vector<std::shared_ptr<ArenaRegion>> regions_;
    // The pooled context heap and this preparation's generation lease, when selected.
    std::shared_ptr<ScratchPool> heap_pool_;
    ScratchPool::Lease heap_lease_{};
    std::vector<WorkspaceManager::BackingLease> backing_;
};

// One use's obligations, independent of the immutable preparation and of its
// execution/result owner. Only the runner's proof-producing paths update it.
class PreparedRunUse {
public:
    explicit PreparedRunUse(std::shared_ptr<const PreparedRunResources> resources) :
        resources_(std::move(resources)) {}
    PreparedRunUse(const PreparedRunUse &) = delete;
    PreparedRunUse &operator=(const PreparedRunUse &) = delete;
    const std::shared_ptr<const PreparedRunResources> &resources() const { return resources_; }

    void note(WorkspaceManager::RunFact fact) {
        switch (fact) {
        case WorkspaceManager::RunFact::Launched:
            launched_ = true;
            break;
        case WorkspaceManager::RunFact::DrainProvedComplete:
            device_ended_ = true;
            break;
        case WorkspaceManager::RunFact::NoDeviceSubmission:
            not_submitted_ = true;
            break;
        case WorkspaceManager::RunFact::BindingsReleased:
            bindings_ended_ = true;
            break;
        case WorkspaceManager::RunFact::ContextDestroyed:
            host_ended_ = true;
            break;
        case WorkspaceManager::RunFact::DrainAttempted:
            break;
        }
    }
    void note_waits_consumed() { waits_ended_ = true; }
    bool obligations_ended() const {
        const bool unused = not_submitted_ && !launched_;
        return host_ended_ && bindings_ended_ && (unused || (device_ended_ && waits_ended_));
    }
    bool host_ended() const { return host_ended_; }

private:
    std::shared_ptr<const PreparedRunResources> resources_;
    bool launched_{false};
    bool not_submitted_{false};
    bool device_ended_{false};
    bool waits_ended_{false};
    bool bindings_ended_{false};
    bool host_ended_{false};
};
