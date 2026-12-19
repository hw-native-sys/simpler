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
 * Memory Allocator Implementation
 *
 * This file implements centralized device memory management using the
 * Ascend CANN runtime API with RAII pattern.
 */

#include "host/memory_allocator.h"

#include <acl/acl.h>
#include <runtime/rt.h>

#include "host/acl_error_log.h"
#include "common/unified_log.h"
#include "runtime_status/error_codes.h"

MemoryAllocator::~MemoryAllocator() { finalize(); }

void *MemoryAllocator::alloc(size_t size, int *status) { return alloc(size, DevicePagePolicy::DEFAULT, status); }

void *MemoryAllocator::alloc(size_t size, DevicePagePolicy page_policy, int *status) {
    auto reservation = begin_reservation();
    int rc = 0;
    void *ptr = reservation.commit_alloc(size, page_policy, &rc);
    if (status != nullptr) *status = rc;
    return rc == 0 || status != nullptr ? ptr : nullptr;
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
    int rc = rtFree(ptr);
    if (rc != 0) {
        LOG_ERROR("rtFree failed: %d", rc);
        ACL_LOG_ERROR_DETAIL(rc);
        return rc;
    }

    committed_bytes_ -= it->second.physical_bytes;
    ptr_size_map_.erase(it);
    return 0;
}

int MemoryAllocator::finalize() {
    std::scoped_lock<std::mutex> lk(mu_);
    if (int rc = sweep_adopted_locked()) return rc;
    int last_error = 0;
    for (const auto &kv : ptr_size_map_) {
        int rc = rtFree(kv.first);
        if (rc != 0) {
            LOG_ERROR("rtFree failed during Finalize: %d", rc);
            last_error = rc;
        }
    }
    ptr_size_map_.clear();
    committed_bytes_ = 0;
    return last_error;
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
    size_t physical_bytes = size;
    if (!validate_device_page_policy_request(size, page_policy, &physical_bytes)) {
        LOG_ERROR(
            "commit_alloc rejected invalid request (size=%zu, page_policy=%u)", size, static_cast<uint32_t>(page_policy)
        );
        if (status != nullptr) *status = PTO_RUNTIME_ERR_INVALID_ARGUMENT;
        return nullptr;
    }
    const bool huge_only = page_policy == DevicePagePolicy::HUGE_ONLY;
    uint32_t mem_type = RT_MEMORY_HBM;
    if (huge_only) {
        mem_type |= RT_MEMORY_POLICY_HUGE_PAGE_ONLY;
    }
    void *ptr = nullptr;
    int rc = rtMalloc(&ptr, size, mem_type, 0);
    if (status != nullptr) *status = rc;
    if (rc != 0) {
        LOG_ERROR("rtMalloc failed: %d (size=%zu, page_policy=%u)", rc, size, static_cast<uint32_t>(page_policy));
        ACL_LOG_ERROR_DETAIL(rc);
    }
    if (ptr == nullptr) return nullptr;
    // Under the lock this reservation has held since it was taken, into the
    // node it created then: no allocation, no rehash, nothing left to fail.
    node_.key() = ptr;
    node_.mapped() = AllocationRecord{size, physical_bytes};
    owner_->ptr_size_map_.insert(std::move(node_));
    owner_->committed_bytes_ += physical_bytes;
    if (rc == 0 && huge_only) {
        aclrtPtrAttributes attrs{};
        const aclError attr_rc = aclrtPointerGetAttributes(ptr, &attrs);
        if (attr_rc != ACL_SUCCESS || attrs.pageSize != DEVICE_HUGE_PAGE_BYTES) {
            LOG_ERROR(
                "HUGE_ONLY verification failed for %p (size=%zu, attr_rc=%d, pageSize=%u, expected=%zu)", ptr, size,
                static_cast<int>(attr_rc), attrs.pageSize, DEVICE_HUGE_PAGE_BYTES
            );
            const int free_rc = rtFree(ptr);
            if (free_rc == 0) {
                owner_->committed_bytes_ -= physical_bytes;
                owner_->ptr_size_map_.erase(ptr);
            } else {
                // Keep the allocation tracked so finalize() retries freeing it.
                LOG_ERROR("rtFree failed while rolling back rejected HUGE_ONLY allocation %p: %d", ptr, free_rc);
                ACL_LOG_ERROR_DETAIL(free_rc);
            }
            if (status != nullptr) {
                *status = attr_rc != ACL_SUCCESS ? static_cast<int>(attr_rc) : PTO_RUNTIME_ERR_INTERNAL;
            }
            return nullptr;
        }
    }
    return rc == 0 || status != nullptr ? ptr : nullptr;
}

int MemoryAllocator::finalize_except(SweepClassifyFn classify, SweepRecordFn record, void *ctx) {
    int last_error = 0;
    size_t failed = 0;
    void *last_failed = nullptr;
    {
        std::scoped_lock<std::mutex> lk(mu_);
        if (int rc = sweep_adopted_locked(classify, record, ctx)) return rc;
        for (const auto &kv : ptr_size_map_) {
            const SweepAction acted =
                classify == nullptr ? SweepAction::FreeIt : classify(kv.first, kv.second.logical_bytes, ctx);
            int rc = 0;
            if (acted == SweepAction::KeepIt) {
                relinquished_bytes_ += kv.second.physical_bytes;
            } else {
                rc = rtFree(kv.first);
                if (rc != 0) {
                    last_error = rc;
                    last_failed = kv.first;
                    ++failed;
                }
            }
            if (record != nullptr) record(kv.first, rc, acted, ctx);
        }
        ptr_size_map_.clear();
        committed_bytes_ = 0;
    }
    // After the clear, and swallowed: the map must not keep addresses this call
    // has already decided about just because a diagnostic could not be written.
    if (failed != 0) {
        try {
            LOG_ERROR(
                "rtFree failed during Finalize: %d (%zu allocation(s), last %p)", last_error, failed, last_failed
            );
        } catch (...) {}
    }
    return last_error;
}
