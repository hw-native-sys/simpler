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

namespace scheduler_test {
template <size_t SlotBytes = 32>
inline int acquire_notifications(SchedulerNotificationPurpose purpose, size_t count, SchedulerDoneNotifications *out) {
    if (out == nullptr) return -1;
    std::vector<uint64_t> addresses(count);
    std::shared_ptr<const void> owner;
    if (purpose == SchedulerNotificationPurpose::CALENDAR_COUNTER) {
        struct alignas(SlotBytes) CounterSlot {
            uint32_t set{0};
        };
        auto slots = std::make_shared<std::vector<CounterSlot>>(count);
        for (size_t i = 0; i < count; ++i) {
            addresses[i] = reinterpret_cast<uint64_t>(&(*slots)[i].set);
        }
        owner = std::move(slots);
    }
    *out = {std::move(addresses), std::move(owner)};
    return 0;
}
}  // namespace scheduler_test
