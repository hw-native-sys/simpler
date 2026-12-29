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
#include "device_runner.h"
#include "host/scheduler_notification_address.h"
#include "common/acl_hal_device.h"
#include "common/unified_log.h"

#include <acl/acl.h>
#include <algorithm>
#include <ascend_hal.h>
#include <dlfcn.h>
#include <runtime/rts/rts_device.h>
#include <stdexcept>
#include <string>

namespace {
void check(int rc, const char *operation) {
    if (rc != 0) throw std::runtime_error(std::string("CntNotify ") + operation + ": " + std::to_string(rc));
}

size_t available_counters() {
    const auto query = reinterpret_cast<decltype(&halResourceInfoQuery)>(dlsym(RTLD_DEFAULT, "halResourceInfoQuery"));
    if (query == nullptr) throw std::runtime_error("CntNotify resource query is unavailable");
    int32_t device = -1;
    check(aclrtGetDevice(&device), "get device");
    const auto hal_device = pto::acl_to_hal_device_id(device);
    halResourceInfo resources{};
    // A5 has one TS shared by calendar words and lazily allocated stream events.
    constexpr uint32_t kA5TsId = 0;
    check(query(static_cast<uint32_t>(hal_device), kA5TsId, DRV_RESOURCE_CNT_NOTIFY_ID, &resources), "query resources");
    return resources.capacity > resources.usedNum ? resources.capacity - resources.usedNum : 0U;
}

struct Notification {
    aclrtCntNotify handle{nullptr};
    rtDevResInfo mapping{0, RT_PROCESS_CP1, RT_RES_TYPE_STARS_CNT_NOTIFY_RECORD, 0, 0};
    uint64_t address{0};
    bool mapped{false};
};

class NotificationPool final : public SchedulerNotificationStorage {
public:
    NotificationPool(void *context, SchedulerNotificationPurpose purpose) :
        SchedulerNotificationStorage(context),
        counter_(scheduler_notification_uses_counter(purpose)),
        required_(scheduler_notification_is_required(purpose)) {}
    size_t capacity() const override { return notifications_.size(); }

    SchedulerDoneNotifications prepare(size_t count) override {
        if (retiring) throw std::invalid_argument("invalid CntNotify pool acquire");
        notifications_.reserve(count);
        while (notifications_.size() < count) {
            if (const int rc = create_handle(); rc != 0) {
                if (required_) throw SchedulerNotificationQuotaExceeded("CntNotify create: " + std::to_string(rc));
                LOG_WARN(
                    "A5 scheduler: optional CntNotify capacity exhausted at %zu/%zu", notifications_.size(), count
                );
                break;
            }
            map_handle(notifications_.back());
        }
        return table(count);
    }

    SchedulerDoneNotifications prepare_ordered(size_t minimum, size_t stream_pairs) override {
        if (retiring) throw std::invalid_argument("invalid CntNotify pool acquire");
        const size_t available = available_counters();
        const size_t events = 2 * stream_pairs;
        const size_t limit = available > events ? available - events : 0;
        const size_t target = std::min(limit, std::max(minimum, available * 3 / 4));
        try {
            // The shared HAL snapshot can exceed the local allocation domain.
            // Verify one counter per fresh stream alongside the calendar grant,
            // then return those handles unmapped for the SDK's first event records.
            if (target >= minimum) {
                notifications_.reserve(target + events);
                while (notifications_.size() < target + events) {
                    if (create_handle() != 0) break;
                }
            }
            const size_t acquired = notifications_.size();
            const size_t grant = acquired > events ? acquired - events : 0;
            if (grant < minimum)
                throw SchedulerNotificationQuotaExceeded(
                    "CntNotify initial calendar grant shortfall: requested=" + std::to_string(minimum) +
                    ", granted=" + std::to_string(grant) + ", stream events=" + std::to_string(events)
                );
            while (notifications_.size() > grant) {
                check(aclrtCntNotifyDestroy(notifications_.back().handle), "return stream event capacity");
                notifications_.pop_back();
            }
            for (auto &notification : notifications_)
                map_handle(notification);
            return table(grant);
        } catch (...) {
            // No partial grant is published. Failed cleanup remains owned by
            // the cache for explicit close or a later acquisition to retry.
            const int release_rc = release();
            if (release_rc != 0) LOG_ERROR("A5 calendar CntNotify grant cleanup failed: %d", release_rc);
            throw;
        }
    }

private:
    int create_handle() {
        notifications_.emplace_back();
        auto &notification = notifications_.back();
        const auto rc = aclrtCntNotifyCreate(&notification.handle, 0);
        if (rc == ACL_ERROR_RT_NO_NOTIFY_RESOURCE || rc == ACL_ERROR_RT_RESOURCE_ALLOC_FAIL) {
            notifications_.pop_back();
            return rc;
        }
        check(rc, "create");
        return 0;
    }

    void map_handle(Notification &notification) const {
        check(aclrtCntNotifyGetId(notification.handle, &notification.mapping.resId), "get id");
        map(notification.mapping, notification.address, notification.mapped);
        if (required_ && a5_soc_sram_add_address(notification.address) == 0)
            throw std::runtime_error("scheduler requires an aligned SoC SRAM SET slot");
    }

    SchedulerDoneNotifications table(size_t count) const {
        std::vector<uint64_t> addresses(count, 0);
        size_t unavailable_counters = 0;
        for (size_t index = 0; index < count && index < notifications_.size(); ++index) {
            const auto &notification = notifications_[index];
            if (!notification.mapped) throw std::runtime_error("CntNotify pool has an incomplete mapping");
            addresses[index] = notification.address;
            if (counter_ && a5_soc_sram_add_address(notification.address) == 0) ++unavailable_counters;
        }
        if (unavailable_counters != 0)
            LOG_WARN("A5 HBG: %zu optional SoC SRAM mappings have no aligned ADD alias", unavailable_counters);
        return {std::move(addresses), {}};
    }

public:
    int release() override {
        retiring = true;
        aclrtContext previous = nullptr;
        const auto previous_rc = aclrtGetCurrentContext(&previous);
        if (previous_rc != ACL_SUCCESS || previous != context) {
            const auto rc = aclrtSetCurrentContext(context);
            if (rc != ACL_SUCCESS) return rc;
        }
        int error = 0;
        auto note = [&error](int rc) {
            if (error == 0 && rc != 0) error = rc;
        };
        for (auto &notification : notifications_) {
            if (notification.mapped) {
                const auto rc = rtReleaseDevResAddress(&notification.mapping);
                note(rc);
                if (rc == 0) notification.mapped = false;
            }
            if (!notification.mapped && notification.handle != nullptr) {
                const auto rc = aclrtCntNotifyDestroy(notification.handle);
                note(rc);
                if (rc == ACL_SUCCESS) notification.handle = nullptr;
            }
        }
        if (previous_rc == ACL_SUCCESS && previous != nullptr && previous != context)
            note(aclrtSetCurrentContext(previous));
        if (error == 0) notifications_.clear();
        return error;
    }

    void abandon() noexcept override {
        retiring = true;
        notifications_.clear();
    }

private:
    static void map(rtDevResInfo &mapping, uint64_t &address, bool &mapped) {
        uint32_t bytes = 0;
        rtDevResAddrInfo out{&address, &bytes};
        check(rtGetDevResAddress(&mapping, &out), "map");
        mapped = true;
        if (address == 0 || address % alignof(uint32_t) != 0 || bytes < sizeof(uint32_t))
            throw std::runtime_error("CntNotify invalid 32-bit register mapping");
    }
    // Explicit close owns SDK calls. A reset or a rejected close cannot cause
    // a member destructor to operate on a dead or still-borrowed context.
    std::vector<Notification> notifications_;
    const bool counter_;
    const bool required_;
};
}  // namespace

std::shared_ptr<SchedulerNotificationStorage>
DeviceRunner::make_scheduler_notification_storage(void *context, SchedulerNotificationPurpose purpose) {
    return std::make_shared<NotificationPool>(context, purpose);
}
