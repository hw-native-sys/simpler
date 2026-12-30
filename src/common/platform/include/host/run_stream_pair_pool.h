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
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <utility>
#include <vector>

#include "common/unified_log.h"
#include "run_stream_pair.h"

/**
 * Stream ownership for a runner that can enqueue a successor early.
 *
 * A stream-wide SDK verdict must not wait for a different Program call. A
 * joined Program run therefore leases an exclusive pair through observation,
 * even after its physical execution has retired. The pair returns to this
 * pool when that run releases its lease. Growth follows the high-water mark
 * of outstanding stream-owning calls, not the number of submissions.
 *
 * The shared pair serves paths that use the existing shared/caller contract.
 * All pairs observe code publication, recovery and teardown together.
 */
class RunStreamPairPool {
public:
    using InitializeFn = std::function<int(void *aicpu, void *aicore)>;

    RunStreamPairPool(
        RunStreamIdentities &ids, RunStreamPair::CreateFn create, RunStreamPair::DestroyFn destroy,
        InitializeFn initialize_exclusive = {}
    ) :
        identities_(ids),
        create_(std::move(create)),
        destroy_(std::move(destroy)),
        initialize_exclusive_(std::move(initialize_exclusive)),
        shared_(create_, destroy_) {}

    RunStreamPair &shared_pair() { return shared_; }
    const RunStreamPair &shared_pair() const { return shared_; }

    int acquire_exclusive(RunStreamPair *&pair, std::shared_ptr<void> &lease) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (pair != nullptr || lease) return PTO_RUNTIME_ERR_INVALID_STATE;
        RunStreamPair *selected = nullptr;
        for (const auto &candidate : exclusive_) {
            if (candidate->exclusive_available()) {
                selected = candidate.get();
                break;
            }
        }
        if (selected == nullptr) {
            try {
                if (exclusive_.size() == exclusive_.capacity()) exclusive_.reserve(2 * exclusive_.size() + 1);
                exclusive_.push_back(std::make_unique<RunStreamPair>(create_, destroy_, &identities_));
            } catch (const std::bad_alloc &) {
                return PTO_RUNTIME_ERR_INTERNAL;
            }
            selected = exclusive_.back().get();
        }
        bool created = false;
        const int rc = selected->ensure(&created);
        if (rc != 0) return rc;
        if (created && initialize_exclusive_) {
            const int init_rc = initialize_exclusive_(selected->aicpu(), selected->aicore());
            if (init_rc != 0) {
                // No lease has escaped. Failed destroys stay owned by the pool for retry.
                const int destroy_rc = selected->destroy();
                if (destroy_rc != 0) {
                    LOG_ERROR(
                        "Exclusive stream pair initialization failed (%d) and cleanup failed (%d)", init_rc, destroy_rc
                    );
                    return destroy_rc;
                }
                return init_rc;
            }
        }
        lease = selected->retain_aicore();
        pair = selected;
        return 0;
    }

    void mark_stale() {
        std::lock_guard<std::mutex> lock(mutex_);
        shared_.mark_stale();
        for (const auto &pair : exclusive_)
            pair->mark_stale();
    }

    int reclaim() {
        std::lock_guard<std::mutex> lock(mutex_);
        int first = shared_.reclaim();
        for (const auto &pair : exclusive_) {
            const int rc = pair->reclaim();
            if (first == 0) first = rc;
        }
        return first;
    }

    int destroy() {
        std::lock_guard<std::mutex> lock(mutex_);
        int first = shared_.destroy();
        for (const auto &pair : exclusive_) {
            const int rc = pair->destroy();
            if (first == 0) first = rc;
        }
        return first;
    }

    void abandon() {
        std::lock_guard<std::mutex> lock(mutex_);
        shared_.abandon();
        for (const auto &pair : exclusive_)
            pair->abandon();
    }

    bool retired() const {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!shared_.retired()) return false;
        for (const auto &pair : exclusive_)
            if (!pair->retired()) return false;
        return true;
    }

    size_t created_count() const {
        std::lock_guard<std::mutex> lock(mutex_);
        size_t count = shared_.created_count();
        for (const auto &pair : exclusive_)
            count += pair->created_count();
        return count;
    }

    bool grant_is_replaceable() const {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!shared_.grant_is_replaceable()) return false;
        for (const auto &pair : exclusive_)
            if (!pair->exclusive_available()) return false;
        return true;
    }

private:
    RunStreamIdentities &identities_;
    RunStreamPair::CreateFn create_;
    RunStreamPair::DestroyFn destroy_;
    InitializeFn initialize_exclusive_;
    RunStreamPair shared_;
    mutable std::mutex mutex_;
    std::vector<std::unique_ptr<RunStreamPair>> exclusive_;
};
