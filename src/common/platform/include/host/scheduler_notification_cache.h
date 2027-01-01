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

#include "host/acl_error_names.h"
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

class SchedulerNotificationResetError : public std::exception {
public:
    explicit SchedulerNotificationResetError(int rc) noexcept :
        rc_(rc) {}
    int rc() const noexcept { return rc_; }
    const char *what() const noexcept override { return "CntNotify device reset"; }

private:
    int rc_;
};

class SchedulerNotificationStorage {
public:
    explicit SchedulerNotificationStorage(void *context) :
        context(context) {}
    virtual ~SchedulerNotificationStorage() = default;
    virtual size_t capacity() const = 0;
    virtual SchedulerDoneNotifications prepare(size_t count) = 0;
    virtual SchedulerDoneNotifications
    prepare_with_stop(size_t count, bool (*should_stop)(void *), void *stop_ctx, bool *stopped_out) {
        if (should_stop != nullptr && should_stop(stop_ctx)) {
            retiring = true;
            if (stopped_out != nullptr) *stopped_out = true;
            return {};
        }
        return prepare(count);
    }
    virtual SchedulerDoneNotifications prepare_ordered(size_t /*minimum*/) {
        throw std::logic_error("ordered scheduler notifications are unsupported");
    }
    virtual SchedulerDoneNotifications
    prepare_ordered_with_stop(size_t minimum, bool (*should_stop)(void *), void *stop_ctx, bool *stopped_out) {
        if (should_stop != nullptr && should_stop(stop_ctx)) {
            retiring = true;
            if (stopped_out != nullptr) *stopped_out = true;
            return {};
        }
        return prepare_ordered(minimum);
    }
    virtual int release() = 0;
    virtual int release_with_outcome(
        simpler::DeviceReleaseOutcome *outcome_out, bool (*should_stop)(void *) = nullptr, void *stop_ctx = nullptr
    ) {
        if (should_stop != nullptr && should_stop(stop_ctx)) return PTO_RUNTIME_ERR_INVALID_STATE;
        const int rc = release();
        if (outcome_out != nullptr && rc != 0) (void)outcome_out->record(rc);
        return rc;
    }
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
        SchedulerDoneNotifications *out, bool can_wait_for_retirement = true, bool (*should_stop)(void *) = nullptr,
        void *stop_ctx = nullptr
    ) {
        if (out == nullptr || context == nullptr) return -1;
        *out = {};
        if (count == 0) return 0;
        std::lock_guard lock(mutex_);
        if (closing_) return -1;
        auto stopped = [&]() {
            return should_stop != nullptr && should_stop(stop_ctx);
        };
        if (stopped()) return PTO_RUNTIME_ERR_INVALID_STATE;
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
            if (stopped()) return PTO_RUNTIME_ERR_INVALID_STATE;
            (*it)->retiring = true;
            simpler::DeviceReleaseOutcome evict_outcome;
            const int rc = (*it)->release_with_outcome(&evict_outcome, should_stop, stop_ctx);
            if (rc != 0) return rc;
            it = bank.erase(it);
        }
        if (stopped()) return PTO_RUNTIME_ERR_INVALID_STATE;
        if (!selected) {
            selected = create(context, purpose);
            if (!selected || selected->context != context) return -1;
            bank.push_back(selected);
        }
        // Partial allocations consume quota until release succeeds. Failed releases remain retryable.
        const auto retire_selected = [&] {
            selected->retiring = true;
            if (stopped()) return static_cast<int>(PTO_RUNTIME_ERR_INVALID_STATE);
            simpler::DeviceReleaseOutcome retire_outcome;
            const int rc = selected->release_with_outcome(&retire_outcome, should_stop, stop_ctx);
            if (rc == 0) bank.erase(std::find(bank.begin(), bank.end(), selected));
            return rc;
        };
        try {
            SchedulerDoneNotifications result;
            for (;;) {
                if (stopped()) {
                    selected->retiring = true;
                    return PTO_RUNTIME_ERR_INVALID_STATE;
                }
                try {
                    bool prep_stopped = false;
                    result = selected->prepare_with_stop(count, should_stop, stop_ctx, &prep_stopped);
                    if (prep_stopped || stopped()) {
                        selected->retiring = true;
                        return PTO_RUNTIME_ERR_INVALID_STATE;
                    }
                    break;
                } catch (const SchedulerNotificationQuotaExceeded &) {
                    if (!scheduler_notification_is_required(purpose)) throw;
                    bool reclaimed = false;
                    bool leased = false;
                    const auto calendar = purpose == SchedulerNotificationPurpose::CALENDAR_COUNTER;
                    const int rc =
                        reclaim_idle(context, selected.get(), calendar, reclaimed, leased, should_stop, stop_ctx);
                    if (rc != 0) {
                        if (simpler_error_requires_device_reset(rc) || stopped()) {
                            selected->retiring = true;
                        } else {
                            const int retire_rc = retire_selected();
                            if (simpler_error_requires_device_reset(retire_rc)) return retire_rc;
                        }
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
        } catch (const SchedulerNotificationResetError &error) {
            selected->retiring = true;
            return error.rc();
        } catch (...) {
            if (stopped()) {
                selected->retiring = true;
                return PTO_RUNTIME_ERR_INVALID_STATE;
            }
            const int retire_rc = retire_selected();
            if (simpler_error_requires_device_reset(retire_rc)) return retire_rc;
            throw;
        }
    }

    template <class Create>
    // The caller orders every use of this context's grant, including counter initialization.
    int acquire_ordered(
        void *context, size_t count, Create create, SchedulerDoneNotifications *out,
        bool (*should_stop)(void *) = nullptr, void *stop_ctx = nullptr
    ) {
        if (out == nullptr || context == nullptr) return -1;
        *out = {};
        std::lock_guard lock(mutex_);
        if (closing_) return -1;
        auto stopped = [&]() {
            return should_stop != nullptr && should_stop(stop_ctx);
        };
        if (stopped()) return PTO_RUNTIME_ERR_INVALID_STATE;
        if (ordered_pool_ && ordered_pool_->context != context) return -1;
        if (ordered_pool_ && ordered_pool_->retiring) {
            simpler::DeviceReleaseOutcome retire_outcome;
            const int rc = ordered_pool_->release_with_outcome(&retire_outcome, should_stop, stop_ctx);
            if (rc != 0) return rc;
            ordered_pool_.reset();
        }
        if (stopped()) return PTO_RUNTIME_ERR_INVALID_STATE;
        if (!ordered_pool_) {
            ordered_pool_ = create(context, SchedulerNotificationPurpose::CALENDAR_COUNTER);
            if (!ordered_pool_ || ordered_pool_->context != context) return -1;
            try {
                bool prep_stopped = false;
                ordered_mapping_ =
                    ordered_pool_->prepare_ordered_with_stop(count, should_stop, stop_ctx, &prep_stopped);
                if (prep_stopped || stopped()) {
                    ordered_pool_->retiring = true;
                    ordered_mapping_ = {};
                    return PTO_RUNTIME_ERR_INVALID_STATE;
                }
                ordered_mapping_.owner.reset();
            } catch (const SchedulerNotificationResetError &error) {
                ordered_pool_->retiring = true;
                return error.rc();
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

    int release(
        simpler::DeviceReleaseOutcome *outcome_out = nullptr, bool (*should_stop)(void *) = nullptr,
        void *stop_ctx = nullptr
    ) {
        std::lock_guard lock(mutex_);
        closing_ = true;
        if (ordered_pool_ && ordered_pool_.use_count() != 1) return -1;
        for (const auto &entry : pools_)
            for (const auto &pool : entry.second)
                if (pool.use_count() != 1) return -1;
        simpler::DeviceReleaseOutcome local_outcome;
        auto finish = [&]() -> int {
            if (outcome_out != nullptr) (void)outcome_out->merge(local_outcome);
            return local_outcome.error_or_reset();
        };
        auto stopped = [&]() {
            return local_outcome.has_reset() || (should_stop != nullptr && should_stop(stop_ctx));
        };
        if (ordered_pool_) {
            if (stopped()) {
                const int rc = finish();
                return rc != 0 ? rc : PTO_RUNTIME_ERR_INVALID_STATE;
            }
            ordered_pool_->retiring = true;
            const int rc = ordered_pool_->release_with_outcome(&local_outcome, should_stop, stop_ctx);
            if (rc == 0) {
                ordered_pool_.reset();
                ordered_mapping_ = {};
            } else {
                (void)local_outcome.record(rc);
                if (local_outcome.has_reset()) return finish();
            }
        }
        for (auto &entry : pools_) {
            auto &bank = entry.second;
            for (auto it = bank.begin(); it != bank.end();) {
                if (stopped()) {
                    const int rc = finish();
                    return rc != 0 ? rc : PTO_RUNTIME_ERR_INVALID_STATE;
                }
                (*it)->retiring = true;
                const int rc = (*it)->release_with_outcome(&local_outcome, should_stop, stop_ctx);
                if (rc == 0) {
                    it = bank.erase(it);
                } else {
                    (void)local_outcome.record(rc);
                    ++it;
                    if (local_outcome.has_reset()) return finish();
                }
            }
        }
        if (local_outcome.error_or_reset() == 0) {
            pools_.clear();
        }
        return finish();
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
    int reclaim_idle(
        void *context, SchedulerNotificationStorage *selected, bool calendar, bool &reclaimed, bool &leased,
        bool (*should_stop)(void *) = nullptr, void *stop_ctx = nullptr
    ) {
        auto stopped = [&]() {
            return should_stop != nullptr && should_stop(stop_ctx);
        };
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
                if (stopped()) return PTO_RUNTIME_ERR_INVALID_STATE;
                pool->retiring = true;
                simpler::DeviceReleaseOutcome reclaim_outcome;
                const int rc = pool->release_with_outcome(&reclaim_outcome, should_stop, stop_ctx);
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
