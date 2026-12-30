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
#include "wse/group_types.h"
#include "wse/host/notification_state.h"
#include "wse/sa_types.h"
#include <chrono>
#include <stdexcept>

namespace wse {
class SyncAgent {
public:
    void configure_core(uint32_t core, uint32_t capacity, uint32_t reserved) {
        notifications_.configure_core(core, capacity, reserved);
    }

    NotificationState &notifications() { return notifications_; }

    SaPort port() {
        return {
            &notifications_,
            [](void *p, uint32_t core, uintptr_t address, uint32_t initial) {
                static_cast<NotificationState *>(p)->init(core, address, initial);
            },
            [](void *p, uintptr_t address, uint32_t count) {
                static_cast<NotificationState *>(p)->publish(address, count);
            },
            [](void *p, uint64_t task, uint32_t core, uintptr_t address, uint32_t expected, uint32_t event) {
                static_cast<NotificationState *>(p)->subscribe(task, core, address, expected, event);
            },
            [](void *p, uint64_t task, uint32_t core, uint32_t event) {
                static_cast<NotificationState *>(p)->wait(task, core, event, std::chrono::seconds(GROUP_WAIT_SECONDS));
            },
            [](void *p, uint64_t task, uint32_t core) {
                if (static_cast<NotificationState *>(p)->has_pending_events(task, core))
                    throw std::logic_error("WSE SA task left an unconsumed event");
            },
            [](void *p) {
                static_cast<NotificationState *>(p)->abort();
            }
        };
    }

private:
    NotificationState notifications_;
};
}  // namespace wse
