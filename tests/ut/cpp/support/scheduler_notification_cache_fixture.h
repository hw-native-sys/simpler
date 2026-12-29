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

#include "host/scheduler_notification_cache.h"

namespace scheduler_notification_test {
struct Counters {
    int created{0};
    int prepared{0};
    int released{0};
    int abandoned{0};
    bool fail_release{false};
    size_t allocated{0};
    size_t mapped{0};
    size_t capacity_limit{SIZE_MAX};
};
class FakePool final : public SchedulerNotificationStorage {
public:
    FakePool(void *context, SchedulerNotificationPurpose purpose, Counters &counts) :
        SchedulerNotificationStorage(context),
        counts_(counts),
        purpose_(purpose) {
        ++counts_.created;
    }
    size_t capacity() const override { return addresses_.size(); }
    SchedulerDoneNotifications prepare(size_t count) override {
        ++counts_.prepared;
        grow(count);
        if (count > capacity() && scheduler_notification_is_required(purpose_))
            throw SchedulerNotificationQuotaExceeded("CntNotify exhausted");
        return table(count);
    }
    SchedulerDoneNotifications prepare_ordered(size_t minimum, size_t) override {
        if (counts_.capacity_limit == SIZE_MAX) throw std::logic_error("test requires a finite notification grant");
        ++counts_.prepared;
        const auto available = capacity() + counts_.capacity_limit - counts_.allocated;
        if (available < minimum) throw SchedulerNotificationQuotaExceeded("CntNotify exhausted");
        grow(available);
        return table(capacity());
    }
    int release() override {
        ++counts_.released;
        if (counts_.fail_release) return -7;
        counts_.allocated -= capacity();
        addresses_.clear();
        return 0;
    }
    void abandon() noexcept override {
        ++counts_.abandoned;
        counts_.allocated -= capacity();
        addresses_.clear();
    }

private:
    void grow(size_t count) {
        while (capacity() < count && counts_.allocated < counts_.capacity_limit) {
            addresses_.push_back(static_cast<uint64_t>(++counts_.mapped) * 32);
            ++counts_.allocated;
        }
    }
    SchedulerDoneNotifications table(size_t count) const {
        std::vector<uint64_t> addresses(count, 0);
        std::copy_n(addresses_.begin(), std::min(capacity(), count), addresses.begin());
        return {std::move(addresses), {}};
    }
    Counters &counts_;
    const SchedulerNotificationPurpose purpose_;
    std::vector<uint64_t> addresses_;
};
template <class Cache>
struct CacheFixture {
    Cache cache;
    Counters counts;
    int context{};
    int acquire_ordered(SchedulerDoneNotifications &out, size_t count) {
        return cache.acquire_ordered(
            &context, count, 2,
            [&](void *ctx, SchedulerNotificationPurpose purpose) {
                return std::make_shared<FakePool>(ctx, purpose, counts);
            },
            &out
        );
    }
    int acquire(
        SchedulerDoneNotifications &out, size_t size = 8,
        SchedulerNotificationPurpose purpose = SchedulerNotificationPurpose::TASK_STATE, uint32_t slot = 0,
        bool can_wait = true
    ) {
        return cache.acquire(
            slot, purpose, &context, size,
            [&](void *ctx, SchedulerNotificationPurpose purpose) {
                return std::make_shared<FakePool>(ctx, purpose, counts);
            },
            &out, can_wait
        );
    }
};

using Fixture = CacheFixture<SchedulerNotificationCache>;

}  // namespace scheduler_notification_test
