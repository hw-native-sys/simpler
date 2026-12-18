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
 * Memory Allocator Implementation (Simulation)
 *
 * Uses aligned host allocation/free to simulate device memory operations.
 */

#include "host/memory_allocator.h"

#include <cstdlib>
#include "common/unified_log.h"
#include "host/aligned_allocation.h"
#include "runtime_status/error_codes.h"

MemoryAllocator::~MemoryAllocator() { finalize(); }

void *MemoryAllocator::alloc(size_t size, int *status) { return alloc(size, DevicePagePolicy::DEFAULT, status); }

void *MemoryAllocator::alloc(size_t size, DevicePagePolicy page_policy, int *status) {
    auto reservation = begin_reservation();
    return reservation.commit_alloc(size, page_policy, status);
}

int MemoryAllocator::free(void *ptr) {
    if (ptr == nullptr) {
        return 0;
    }

    std::scoped_lock<std::mutex> lk(mu_);
    auto it = ptr_size_map_.find(ptr);
    if (it == ptr_size_map_.end()) {
        return 0;
    }

    if (adopted_.count(ptr)) return release_adopted_locked(ptr);
    committed_bytes_ -= it->second.physical_bytes;
    std::free(ptr);
    ptr_size_map_.erase(it);
    return 0;
}

int MemoryAllocator::finalize() {
    std::scoped_lock<std::mutex> lk(mu_);
    if (int rc = sweep_adopted_locked()) return rc;
    for (const auto &kv : ptr_size_map_) {
        std::free(kv.first);
    }
    ptr_size_map_.clear();
    committed_bytes_ = 0;
    return 0;
}

void *MemoryAllocator::Reservation::commit_alloc(size_t size, int *status) {
    return commit_alloc(size, DevicePagePolicy::DEFAULT, status);
}

void *MemoryAllocator::Reservation::commit_alloc(size_t size, DevicePagePolicy page_policy, int *status) {
    if (status != nullptr) *status = PTO_RUNTIME_ERR_INTERNAL;
    if (!valid()) {
        LOG_ERROR("commit_alloc without a valid reservation (size=%zu)", size);
        return nullptr;
    }
    if (!validate_device_page_policy_request(size, page_policy)) {
        LOG_ERROR(
            "commit_alloc rejected invalid request (size=%zu, page_policy=%u)", size, static_cast<uint32_t>(page_policy)
        );
        if (status != nullptr) *status = PTO_RUNTIME_ERR_INVALID_ARGUMENT;
        return nullptr;
    }
    if (page_policy != DevicePagePolicy::DEFAULT) {
        if (status != nullptr) *status = PTO_RUNTIME_ERR_UNSUPPORTED;
        return nullptr;
    }
    void *ptr = simpler::platform::aligned_host_alloc(size);
    if (ptr == nullptr) {
        LOG_ERROR("malloc failed (size=%zu)", size);
        return nullptr;
    }
    // Under the lock this reservation has held since it was taken, into the
    // node it created then: no allocation, no rehash, nothing left to fail.
    node_.key() = ptr;
    node_.mapped() = AllocationRecord{size, size};
    owner_->ptr_size_map_.insert(std::move(node_));
    owner_->committed_bytes_ += size;
    if (status != nullptr) *status = 0;
    return ptr;
}

int MemoryAllocator::finalize_except(SweepClassifyFn classify, SweepRecordFn record, void *ctx) {
    std::scoped_lock<std::mutex> lk(mu_);
    if (int rc = sweep_adopted_locked(classify, record, ctx)) return rc;
    for (const auto &kv : ptr_size_map_) {
        const SweepAction acted =
            classify == nullptr ? SweepAction::FreeIt : classify(kv.first, kv.second.logical_bytes, ctx);
        if (acted == SweepAction::KeepIt) {
            relinquished_bytes_ += kv.second.physical_bytes;
        } else {
            std::free(kv.first);
        }
        if (record != nullptr) record(kv.first, 0, acted, ctx);
    }
    ptr_size_map_.clear();
    committed_bytes_ = 0;
    return 0;
}
