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

#include "host/acl_error_names.h"
#include "host/memory_allocator.h"

#include <runtime/rt.h>

#include "host/acl_error_log.h"
#include "common/unified_log.h"

MemoryAllocator::~MemoryAllocator() { finalize(); }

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
    const int rc = release_locked(it);
    if (rc != 0) {
        ACL_LOG_ERROR_DETAIL(rc);
    }
    return rc;
}

int MemoryAllocator::release_locked(Allocations::iterator it) {
    const int rc = rtFree(it->first);
    if (rc != 0) {
        try {
            LOG_ERROR("rtFree failed (address=%p, status=%d)", it->first, rc);
        } catch (...) {}
        return rc;
    }
    committed_bytes_ -= it->second.bytes;
    ptr_size_map_.erase(it);
    return 0;
}

void *MemoryAllocator::Reservation::commit_alloc(size_t size, int *status) {
    if (status != nullptr) *status = -1;
    if (!valid()) {
        LOG_ERROR("commit_alloc without a valid reservation (size=%zu)", size);
        return nullptr;
    }
    void *ptr = nullptr;
    int rc = rtMalloc(&ptr, size, RT_MEMORY_HBM, 0);
    if (status != nullptr) *status = rc;
    if (rc != 0) {
        LOG_ERROR("rtMalloc failed: %d (size=%zu)", rc, size);
        ACL_LOG_ERROR_DETAIL(rc);
    }
    if (ptr == nullptr) return nullptr;
    // Under the lock this reservation has held since it was taken, into the
    // node it created then: no allocation, no rehash, nothing left to fail.
    node_.key() = ptr;
    node_.mapped().bytes = size;
    owner_->ptr_size_map_.insert(std::move(node_));
    owner_->committed_bytes_ += size;
    return rc == 0 || status != nullptr ? ptr : nullptr;
}

int MemoryAllocator::finalize_except(SweepClassifyFn classify, SweepRecordFn record, void *ctx) {
    int last_error = 0;
    int reset_error = 0;
    size_t failed = 0;
    void *last_failed = nullptr;
    {
        std::scoped_lock<std::mutex> lk(mu_);
        if (int rc = sweep_caller_locked(classify, record, ctx)) return rc;
        for (const auto &kv : ptr_size_map_) {
            const SweepAction acted = reset_error != 0    ? SweepAction::KeepIt :
                                      classify == nullptr ? SweepAction::FreeIt :
                                                            classify(kv.first, kv.second.bytes, ctx);
            int rc = 0;
            if (acted == SweepAction::KeepIt) {
                relinquished_bytes_ += kv.second.bytes;
            } else {
                rc = rtFree(kv.first);
                if (rc != 0) {
                    last_error = rc;
                    if (reset_error == 0 && acl_error_requires_device_reset(rc)) reset_error = rc;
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
                "rtFree failed during Finalize: %d (%zu allocation(s), last %p)",
                reset_error != 0 ? reset_error : last_error, failed, last_failed
            );
        } catch (...) {}
    }
    return reset_error != 0 ? reset_error : last_error;
}
