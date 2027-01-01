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
#include <ascend_hal.h>
#include <dlfcn.h>
#include <runtime/rts/rts_device.h>
#include <stdexcept>
#include <string>

namespace {
void check(int rc, const char *operation) {
    if (rc != 0) {
        if (simpler_error_requires_device_reset(rc)) throw SchedulerNotificationResetError(rc);
        throw std::runtime_error(std::string("CntNotify ") + operation + ": " + std::to_string(rc));
    }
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
        return prepare_with_stop(count, nullptr, nullptr, nullptr);
    }

    SchedulerDoneNotifications
    prepare_with_stop(size_t count, bool (*should_stop)(void *), void *stop_ctx, bool *stopped_out) override {
        if (retiring) throw std::invalid_argument("invalid CntNotify pool acquire");
        auto stopped = [&]() {
            return should_stop != nullptr && should_stop(stop_ctx);
        };
        auto abort_stopped = [&]() -> SchedulerDoneNotifications {
            retiring = true;
            if (stopped_out != nullptr) *stopped_out = true;
            return {};
        };
        if (stopped()) return abort_stopped();
        notifications_.reserve(count);
        while (notifications_.size() < count) {
            if (stopped()) return abort_stopped();
            if (const int rc = create_handle(); rc != 0) {
                if (required_) throw SchedulerNotificationQuotaExceeded("CntNotify create: " + std::to_string(rc));
                LOG_WARN(
                    "A5 scheduler: optional CntNotify capacity exhausted at %zu/%zu", notifications_.size(), count
                );
                break;
            }
            if (stopped()) return abort_stopped();
            if (!map_handle(notifications_.back(), should_stop, stop_ctx, stopped_out)) return abort_stopped();
        }
        if (stopped()) return abort_stopped();
        return table(count);
    }

    SchedulerDoneNotifications prepare_ordered(size_t minimum) override {
        return prepare_ordered_with_stop(minimum, nullptr, nullptr, nullptr);
    }

    SchedulerDoneNotifications
    prepare_ordered_with_stop(size_t minimum, bool (*should_stop)(void *), void *stop_ctx, bool *stopped_out) override {
        if (retiring) throw std::invalid_argument("invalid CntNotify pool acquire");
        auto stopped = [&]() {
            return should_stop != nullptr && should_stop(stop_ctx);
        };
        auto abort_stopped = [&]() -> SchedulerDoneNotifications {
            retiring = true;
            if (stopped_out != nullptr) *stopped_out = true;
            return {};
        };
        if (stopped()) return abort_stopped();
        const auto calendar_grant = [minimum](size_t available) {
            const size_t grant = available * 3 / 4;
            if (grant < minimum)
                throw SchedulerNotificationQuotaExceeded(
                    "CntNotify initial calendar grant shortfall: requested=" + std::to_string(minimum) +
                    ", granted=" + std::to_string(grant)
                );
            return grant;
        };
        size_t grant = calendar_grant(available_counters());
        try {
            notifications_.reserve(grant);
            while (notifications_.size() < grant) {
                if (stopped()) return abort_stopped();
                if (create_handle() == 0) continue;
                // The HAL snapshot can exceed the local SDK quota. Apply the
                // same split to the handles actually acquired before mapping.
                grant = calendar_grant(notifications_.size());
                while (notifications_.size() > grant) {
                    if (stopped()) return abort_stopped();
                    check(aclrtCntNotifyDestroy(notifications_.back().handle), "release excess CntNotify");
                    notifications_.pop_back();
                }
                break;
            }
            for (auto &notification : notifications_) {
                if (stopped()) return abort_stopped();
                if (!map_handle(notification, should_stop, stop_ctx, stopped_out)) return abort_stopped();
            }
            if (stopped()) return abort_stopped();
            return table(grant);
        } catch (const SchedulerNotificationResetError &) {
            // Device-reset fault during creation/mapping: skip SDK cleanup and
            // surface the reset status so the caller poisons admission.
            retiring = true;
            throw;
        } catch (...) {
            if (stopped()) return abort_stopped();
            // No partial grant is published. Failed cleanup remains owned by
            // the cache for explicit close or a later acquisition to retry.
            simpler::DeviceReleaseOutcome cleanup_outcome;
            const int release_rc = release_with_outcome(&cleanup_outcome, should_stop, stop_ctx);
            if (release_rc != 0) LOG_ERROR("A5 calendar CntNotify grant cleanup failed: %d", release_rc);
            if (simpler_error_requires_device_reset(release_rc)) throw SchedulerNotificationResetError(release_rc);
            if (stopped()) return abort_stopped();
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

    bool map_handle(Notification &notification, bool (*should_stop)(void *), void *stop_ctx, bool *stopped_out) const {
        check(aclrtCntNotifyGetId(notification.handle, &notification.mapping.resId), "get id");
        if (should_stop != nullptr && should_stop(stop_ctx)) {
            if (stopped_out != nullptr) *stopped_out = true;
            return false;
        }
        map(notification.mapping, notification.address, notification.mapped);
        if (required_ && a5_soc_sram_add_address(notification.address) == 0)
            throw std::runtime_error("scheduler requires an aligned SoC SRAM SET slot");
        return true;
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
    int release() override { return release_with_outcome(nullptr, nullptr, nullptr); }

    int release_with_outcome(
        simpler::DeviceReleaseOutcome *outcome_out, bool (*should_stop)(void *) = nullptr, void *stop_ctx = nullptr
    ) override {
        retiring = true;
        simpler::DeviceReleaseOutcome local_outcome;
        auto finish = [&]() -> int {
            if (outcome_out != nullptr) (void)outcome_out->merge(local_outcome);
            return local_outcome.error_or_reset();
        };
        auto stopped = [&]() {
            return local_outcome.has_reset() || (should_stop != nullptr && should_stop(stop_ctx));
        };
        if (stopped()) return PTO_RUNTIME_ERR_INVALID_STATE;
        aclrtContext previous = nullptr;
        const auto previous_rc = aclrtGetCurrentContext(&previous);
        if (simpler_error_requires_device_reset(previous_rc)) {
            (void)local_outcome.record(previous_rc);
            return finish();
        }
        if (previous_rc != ACL_SUCCESS || previous != context) {
            const auto rc = aclrtSetCurrentContext(context);
            if (rc != ACL_SUCCESS) {
                (void)local_outcome.record(rc);
                return finish();
            }
        }
        bool cut_off = false;
        for (auto &notification : notifications_) {
            if (stopped()) {
                cut_off = true;
                break;
            }
            if (notification.mapped) {
                const auto rc = rtReleaseDevResAddress(&notification.mapping);
                if (rc == 0) {
                    notification.mapped = false;
                } else {
                    (void)local_outcome.record(rc);
                    if (local_outcome.has_reset()) {
                        cut_off = true;
                        break;
                    }
                }
            }
            if (!notification.mapped && notification.handle != nullptr) {
                if (stopped()) {
                    cut_off = true;
                    break;
                }
                const auto rc = aclrtCntNotifyDestroy(notification.handle);
                if (rc == ACL_SUCCESS) {
                    notification.handle = nullptr;
                } else {
                    (void)local_outcome.record(rc);
                    if (local_outcome.has_reset()) {
                        cut_off = true;
                        break;
                    }
                }
            }
        }
        if (!cut_off && !stopped() && previous_rc == ACL_SUCCESS && previous != nullptr && previous != context) {
            const auto rc = aclrtSetCurrentContext(previous);
            if (rc != ACL_SUCCESS) (void)local_outcome.record(rc);
        }
        if (!cut_off && local_outcome.error_or_reset() == 0) notifications_.clear();
        const int rc = finish();
        return (cut_off && rc == 0) ? PTO_RUNTIME_ERR_INVALID_STATE : rc;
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
