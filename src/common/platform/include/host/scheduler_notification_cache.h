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

#include "host/scheduler_notifications.h"
#include "runtime_status/error_codes.h"

#include <algorithm>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

class SchedulerNotificationQuotaExceeded : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class SchedulerNotificationStorage {
public:
    explicit SchedulerNotificationStorage(void *context) :
        context(context) {}
    virtual ~SchedulerNotificationStorage() = default;
    virtual size_t capacity() const = 0;
    virtual SchedulerDoneNotifications prepare(size_t count) = 0;
    virtual SchedulerDoneNotifications prepare_ordered(size_t /*minimum*/) {
        throw std::logic_error("ordered scheduler notifications are unsupported");
    }
    virtual int release() = 0;
    virtual void abandon() noexcept = 0;
    void *const context;
    bool retiring{false};
};

// Isolated publications prevent reuse, including captured runs. Ordered
// publications share immutable mappings; their execution order is caller-proven.
// The cache owns each pool until successful release or post-reset abandon.
template <class Mutex>
class BasicSchedulerNotificationCache {
public:
    template <class Create>
    int acquire(
        uint32_t slot, SchedulerNotificationPurpose purpose, void *context, size_t count, Create create,
        SchedulerDoneNotifications *out, bool can_wait_for_retirement = true
    ) {
        if (out == nullptr || context == nullptr) return -1;
        *out = {};
        if (count == 0) return 0;
        std::lock_guard lock(mutex_);
        if (closing_) return -1;
        auto &bank = pools_[{slot, purpose}];
        std::shared_ptr<SchedulerNotificationStorage> selected;
        for (const auto &pool : bank) {
            if (pool->context != context) return -1;
            if (pool.use_count() != 1 || pool->retiring) continue;
            if (!selected || (pool->capacity() >= count &&
                              (selected->capacity() < count || pool->capacity() < selected->capacity())))
                selected = pool;
        }
        for (auto it = bank.begin(); it != bank.end();) {
            if (*it == selected || it->use_count() != 1) {
                ++it;
                continue;
            }
            (*it)->retiring = true;
            const int rc = (*it)->release();
            if (rc != 0) return rc;
            it = bank.erase(it);
        }
        if (!selected) {
            selected = create(context, purpose);
            if (!selected || selected->context != context) return -1;
            bank.push_back(selected);
        }
        // Partial allocations consume quota until release succeeds. Failed releases remain retryable.
        const auto retire_selected = [&] {
            selected->retiring = true;
            const int rc = selected->release();
            if (rc == 0) bank.erase(std::find(bank.begin(), bank.end(), selected));
            return rc;
        };
        try {
            SchedulerDoneNotifications result;
            for (;;) {
                try {
                    result = selected->prepare(count);
                    break;
                } catch (const SchedulerNotificationQuotaExceeded &) {
                    if (!scheduler_notification_is_required(purpose)) throw;
                    bool reclaimed = false;
                    bool leased = false;
                    const auto calendar = purpose == SchedulerNotificationPurpose::CALENDAR_COUNTER;
                    const int rc = reclaim_idle(context, selected.get(), calendar, reclaimed, leased);
                    if (rc != 0) {
                        retire_selected();
                        return rc;
                    }
                    if (reclaimed) continue;
                    if (calendar && leased && can_wait_for_retirement) {
                        const int release_rc = retire_selected();
                        return release_rc != 0 ? release_rc : SIMPLER_RUNTIME_ERR_RESOURCE_WAIT;
                    }
                    throw;
                }
            }
            result.owner = selected;
            *out = std::move(result);
            return 0;
        } catch (...) {
            retire_selected();
            throw;
        }
    }

    template <class Create>
    // The caller orders every use of this context's grant, including counter initialization.
    int acquire_ordered(void *context, size_t count, Create create, SchedulerDoneNotifications *out) {
        if (out == nullptr || context == nullptr) return -1;
        *out = {};
        std::lock_guard lock(mutex_);
        if (closing_) return -1;
        if (ordered_pool_ && ordered_pool_->context != context) return -1;
        if (ordered_pool_ && ordered_pool_->retiring) {
            const int rc = ordered_pool_->release();
            if (rc != 0) return rc;
            ordered_pool_.reset();
        }
        if (!ordered_pool_) {
            ordered_pool_ = create(context, SchedulerNotificationPurpose::CALENDAR_COUNTER);
            if (!ordered_pool_ || ordered_pool_->context != context) return -1;
            try {
                ordered_mapping_ = ordered_pool_->prepare_ordered(count);
                ordered_mapping_.owner.reset();
            } catch (...) {
                ordered_pool_->retiring = true;
                throw;
            }
        }
        if (count > ordered_mapping_.addresses().size()) {
            throw SchedulerNotificationQuotaExceeded(
                "ordered calendar CntNotify grant exceeded: requested=" + std::to_string(count) +
                ", granted=" + std::to_string(ordered_mapping_.addresses().size())
            );
        }
        *out = ordered_mapping_;
        out->owner = ordered_pool_;
        return 0;
    }

    int reopen() {
        std::lock_guard lock(mutex_);
        if (ordered_pool_ || !pools_.empty()) return -1;
        closing_ = false;
        return 0;
    }

    int release() {
        std::lock_guard lock(mutex_);
        closing_ = true;
        if (ordered_pool_ && ordered_pool_.use_count() != 1) return -1;
        for (const auto &entry : pools_)
            for (const auto &pool : entry.second)
                if (pool.use_count() != 1) return -1;
        int first_error = 0;
        if (ordered_pool_) {
            ordered_pool_->retiring = true;
            first_error = ordered_pool_->release();
            if (first_error == 0) {
                ordered_pool_.reset();
                ordered_mapping_ = {};
            }
        }
        for (auto &entry : pools_) {
            auto &bank = entry.second;
            for (auto it = bank.begin(); it != bank.end();) {
                (*it)->retiring = true;
                const int rc = (*it)->release();
                if (rc == 0) it = bank.erase(it);
                else {
                    if (first_error == 0) first_error = rc;
                    ++it;
                }
            }
        }
        if (first_error == 0) {
            pools_.clear();
        }
        return first_error;
    }

    // The caller proves the old device generation has been reset. Destruction
    // of any remaining host lease must issue no per-resource SDK operations.
    void abandon() noexcept {
        std::lock_guard lock(mutex_);
        closing_ = true;
        if (ordered_pool_) ordered_pool_->abandon();
        ordered_pool_.reset();
        ordered_mapping_ = {};
        for (auto &entry : pools_)
            for (auto &pool : entry.second)
                pool->abandon();
        pools_.clear();
    }

private:
    // Called under mutex_. The cache is the sole owner only after all run and replay leases expire.
    int
    reclaim_idle(void *context, SchedulerNotificationStorage *selected, bool calendar, bool &reclaimed, bool &leased) {
        for (auto &[key, bank] : pools_) {
            if (!calendar && scheduler_notification_is_required(key.second)) continue;
            for (auto it = bank.begin(); it != bank.end();) {
                auto &pool = *it;
                if (pool.get() == selected || pool->context != context || pool->capacity() == 0) {
                    ++it;
                    continue;
                }
                if (pool.use_count() != 1) {
                    leased = true;
                    ++it;
                    continue;
                }
                pool->retiring = true;
                const int rc = pool->release();
                if (rc != 0) return rc;
                reclaimed = true;
                it = bank.erase(it);
            }
        }
        return 0;
    }

    Mutex mutex_;
    bool closing_{false};
    std::shared_ptr<SchedulerNotificationStorage> ordered_pool_;
    SchedulerDoneNotifications ordered_mapping_;
    std::map<
        std::pair<uint32_t, SchedulerNotificationPurpose>, std::vector<std::shared_ptr<SchedulerNotificationStorage>>>
        pools_;
};

using SchedulerNotificationCache = BasicSchedulerNotificationCache<std::mutex>;
