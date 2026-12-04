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
    size_t capacity() const override { return capacity_; }
    SchedulerDoneNotifications prepare(size_t count) override {
        ++counts_.prepared;
        if (count > capacity_) {
            const auto growth = std::min(count - capacity_, counts_.capacity_limit - counts_.allocated);
            capacity_ += growth;
            counts_.allocated += growth;
        }
        if (count > capacity_ && scheduler_notification_is_required(purpose_))
            throw SchedulerNotificationQuotaExceeded("CntNotify exhausted");
        SchedulerDoneNotifications result{std::vector<uint64_t>(count, 0), std::vector<uint64_t>(count, 0), {}};
        std::fill_n(result.addresses.begin(), std::min(capacity_, count), 32);
        if (scheduler_notification_uses_counter(purpose_))
            std::fill_n(result.add_addresses.begin(), std::min(capacity_, count), 40);
        return result;
    }
    int release() override {
        ++counts_.released;
        if (counts_.fail_release) return -7;
        counts_.allocated -= capacity_;
        capacity_ = 0;
        return 0;
    }
    void abandon() noexcept override { ++counts_.abandoned; }

private:
    Counters &counts_;
    const SchedulerNotificationPurpose purpose_;
    size_t capacity_{0};
};
struct Fixture {
    SchedulerNotificationCache cache;
    Counters counts;
    int context{};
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

}  // namespace scheduler_notification_test
