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
#include "../../support/scheduler_notification_cache_fixture.h"
#include "host/scheduler_notification_address.h"
#include <chrono>
#include <condition_variable>
#include <functional>
#include <future>
#include <gtest/gtest.h>
#include <mutex>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace {
using scheduler_notification_test::FakePool;
using scheduler_notification_test::Fixture;

TEST(SchedulerNotificationCache, OrderedCalendarsShareTheWholeGrantWhileEarlierResultsRemainLive) {
    Fixture f;
    f.counts.capacity_limit = 8;
    SchedulerDoneNotifications rounds[4];
    ASSERT_EQ(f.acquire_ordered(rounds[0], 5), 0);
    ASSERT_EQ(f.acquire_ordered(rounds[1], 5), 0);
    ASSERT_EQ(f.acquire_ordered(rounds[2], 6), 0);
    ASSERT_EQ(f.acquire_ordered(rounds[3], 6), 0);
    EXPECT_EQ(f.counts.created, 1);
    EXPECT_EQ(f.counts.prepared, 1);
    EXPECT_EQ(f.counts.mapped, 8u);
    for (const auto &round : rounds) {
        EXPECT_EQ(round.owner, rounds[0].owner);
        EXPECT_EQ(round.mapping, rounds[0].mapping);
        ASSERT_EQ(round.addresses().size(), 8u);
        EXPECT_NE(round.addresses().front(), round.addresses().back());
    }
    for (auto &round : rounds)
        round = {};
    EXPECT_EQ(f.cache.release(), 0);
    EXPECT_EQ(f.counts.allocated, 0u);
}

TEST(SchedulerNotificationCache, OrderedGrantExhaustionDoesNotGrowOrInvalidateLiveMappings) {
    Fixture f;
    f.counts.capacity_limit = 6;
    SchedulerDoneNotifications first, rejected, next;
    ASSERT_EQ(f.acquire_ordered(first, 5), 0);
    f.counts.capacity_limit = 12;
    EXPECT_THROW(f.acquire_ordered(rejected, 7), SchedulerNotificationQuotaExceeded);
    EXPECT_FALSE(rejected.owner);
    EXPECT_TRUE(rejected.addresses().empty());
    ASSERT_EQ(f.acquire_ordered(next, 6), 0);
    EXPECT_EQ(next.mapping, first.mapping);
    EXPECT_EQ(f.counts.mapped, 6u);
    EXPECT_EQ(f.counts.prepared, 1);
    first = next = {};
    ASSERT_EQ(f.cache.release(), 0);
    ASSERT_EQ(f.cache.reopen(), 0);
    ASSERT_EQ(f.acquire_ordered(next, 12), 0);
    EXPECT_EQ(next.addresses().size(), 12u);
    EXPECT_EQ(f.counts.mapped, 18u);
    EXPECT_EQ(f.counts.prepared, 2);
    next = {};
    EXPECT_EQ(f.cache.release(), 0);
}

TEST(SchedulerNotificationCache, InsufficientFirstRequestDoesNotFreezeAnUnusableGrant) {
    for (const size_t initial_grant : {size_t{0}, size_t{4}}) {
        SCOPED_TRACE(initial_grant);
        Fixture f;
        f.counts.capacity_limit = initial_grant;
        SchedulerDoneNotifications lease;
        EXPECT_THROW(f.acquire_ordered(lease, 5), SchedulerNotificationQuotaExceeded);
        EXPECT_FALSE(lease.owner);
        EXPECT_TRUE(lease.addresses().empty());
        EXPECT_EQ(f.counts.allocated, 0u);
        EXPECT_EQ(f.counts.prepared, 1);
        f.counts.capacity_limit = 12;
        ASSERT_EQ(f.acquire_ordered(lease, 5), 0);
        EXPECT_EQ(lease.addresses().size(), 12u);
        EXPECT_EQ(f.counts.mapped, 12u);
        EXPECT_EQ(f.counts.prepared, 2);
        lease = {};
        EXPECT_EQ(f.cache.release(), 0);
    }
}

class ObservedMutex {
public:
    static inline thread_local std::promise<bool> *on_lock = nullptr;

    void lock() {
        std::unique_lock lock(mutex_);
        // The owner cannot unlock between observing contention and entering the wait.
        if (auto *probe = std::exchange(on_lock, nullptr)) probe->set_value(held_);
        if (!available_.wait_for(lock, std::chrono::seconds(10), [&] {
                return !held_;
            }))
            throw std::runtime_error("cache test mutex remained locked");
        held_ = true;
    }
    void unlock() {
        std::lock_guard lock(mutex_);
        held_ = false;
        available_.notify_one();
    }

private:
    std::mutex mutex_;
    std::condition_variable available_;
    bool held_{false};
};

TEST(SchedulerNotificationCache, OrderedCloseDuringColdAcquisitionPreservesThePublishedLease) {
    scheduler_notification_test::CacheFixture<BasicSchedulerNotificationCache<ObservedMutex>> f;
    f.counts.capacity_limit = 6;
    SchedulerDoneNotifications lease, refused;
    std::promise<void> creation_entered, continue_creation;
    std::promise<bool> close_contended;
    auto creating = creation_entered.get_future();
    auto resume_creation = continue_creation.get_future();
    auto closing = close_contended.get_future();
    auto acquisition = std::async(std::launch::async, [&] {
        return f.cache.acquire_ordered(
            &f.context, 5,
            [&](void *context, SchedulerNotificationPurpose purpose) {
                creation_entered.set_value();
                resume_creation.get();
                return std::make_shared<FakePool>(context, purpose, f.counts);
            },
            &lease
        );
    });
    if (creating.wait_for(std::chrono::seconds(10)) != std::future_status::ready) {
        continue_creation.set_value();
        FAIL() << "acquisition did not reach pool creation";
    }
    auto release = std::async(std::launch::async, [&] {
        ObservedMutex::on_lock = &close_contended;
        return f.cache.release();
    });
    const auto close_status = closing.wait_for(std::chrono::seconds(10));
    continue_creation.set_value();
    ASSERT_EQ(close_status, std::future_status::ready);
    ASSERT_TRUE(closing.get()) << "close did not contend with pool creation";
    ASSERT_EQ(acquisition.get(), 0);
    EXPECT_NE(release.get(), 0);
    EXPECT_EQ(f.counts.released, 0);
    EXPECT_EQ(f.counts.allocated, 6u);
    ASSERT_EQ(lease.addresses().size(), 6u);
    EXPECT_NE(f.acquire_ordered(refused, 5), 0);
    EXPECT_FALSE(refused.owner);
    lease = {};
    EXPECT_EQ(f.cache.release(), 0);
    EXPECT_EQ(f.counts.allocated, 0u);
}

TEST(SchedulerNotificationCache, OrderedCloseRetainsBorrowedAddressesAndStopsFurtherAcquisition) {
    Fixture f;
    f.counts.capacity_limit = 6;
    SchedulerDoneNotifications lease, refused;
    ASSERT_EQ(f.acquire_ordered(lease, 5), 0);
    EXPECT_NE(f.cache.release(), 0);
    EXPECT_EQ(f.counts.released, 0);
    EXPECT_EQ(f.counts.allocated, 6u);
    EXPECT_NE(f.acquire_ordered(refused, 5), 0);
    EXPECT_FALSE(refused.owner);
    lease = {};
    f.counts.fail_release = true;
    EXPECT_EQ(f.cache.release(), -7);
    EXPECT_EQ(f.counts.allocated, 6u);
    f.counts.fail_release = false;
    EXPECT_EQ(f.cache.release(), 0);
    EXPECT_EQ(f.counts.allocated, 0u);
}

TEST(SchedulerNotificationCache, OrderedResetAbandonsOldLeasesBeforeReopeningTheGrant) {
    Fixture f;
    f.counts.capacity_limit = 6;
    SchedulerDoneNotifications old, current;
    ASSERT_EQ(f.acquire_ordered(old, 5), 0);
    f.cache.abandon();
    EXPECT_EQ(f.counts.abandoned, 1);
    EXPECT_EQ(f.counts.released, 0);
    EXPECT_NE(f.acquire_ordered(current, 5), 0);
    ASSERT_EQ(f.cache.reopen(), 0);
    ASSERT_EQ(f.acquire_ordered(current, 5), 0);
    EXPECT_NE(current.owner, old.owner);
    EXPECT_NE(current.mapping, old.mapping);
    EXPECT_NE(current.addresses().front(), old.addresses().front());
    old = current = {};
    EXPECT_EQ(f.cache.release(), 0);
    EXPECT_EQ(f.counts.released, 1);
}

TEST(SchedulerNotificationCache, CalendarQuotaWaitsForLivePredecessorAndRetriesAcrossSlots) {
    Fixture f;
    f.counts.capacity_limit = 4;
    const auto calendar = SchedulerNotificationPurpose::CALENDAR_COUNTER;
    SchedulerDoneNotifications predecessor, successor;
    ASSERT_EQ(f.acquire(predecessor, 3, calendar, 0), 0);
    EXPECT_EQ(f.acquire(successor, 4, calendar, 1), SIMPLER_RUNTIME_ERR_RESOURCE_WAIT);
    EXPECT_FALSE(successor.owner);
    EXPECT_EQ(f.counts.allocated, 3u);
    // A replay lease has no eager predecessor to retire.
    EXPECT_THROW(f.acquire(successor, 4, calendar, 1, false), SchedulerNotificationQuotaExceeded);
    EXPECT_EQ(f.counts.allocated, 3u);
    predecessor = {};
    ASSERT_EQ(f.acquire(successor, 4, calendar, 1), 0);
    successor = {};
    EXPECT_THROW(f.acquire(successor, 5, calendar, 1), SchedulerNotificationQuotaExceeded);
    EXPECT_EQ(f.counts.allocated, 0u);
    EXPECT_EQ(f.cache.release(), 0);
}

TEST(SchedulerNotificationCache, FailedCalendarCleanupPreservesQuotaErrorAndRetriesBeforeReuse) {
    Fixture f;
    f.counts.capacity_limit = 2;
    f.counts.fail_release = true;
    const auto calendar = SchedulerNotificationPurpose::CALENDAR_COUNTER;
    SchedulerDoneNotifications lease;
    EXPECT_THROW(f.acquire(lease, 4, calendar), SchedulerNotificationQuotaExceeded);
    EXPECT_FALSE(lease.owner);
    EXPECT_EQ(f.counts.released, 1);
    EXPECT_EQ(f.counts.allocated, 2u);
    EXPECT_EQ(f.acquire(lease, 2, calendar), -7);
    EXPECT_FALSE(lease.owner);
    EXPECT_EQ(f.counts.prepared, 1);
    f.counts.fail_release = false;
    ASSERT_EQ(f.acquire(lease, 2, calendar), 0);
    EXPECT_EQ(f.counts.created, 2);
    lease = {};
    EXPECT_EQ(f.cache.release(), 0);
    EXPECT_EQ(f.counts.allocated, 0u);
}

TEST(SchedulerNotificationCache, CalendarReclaimsCollectedResultsPoolWhilePredecessorIsActive) {
    Fixture f;
    f.counts.capacity_limit = 6;
    const auto calendar = SchedulerNotificationPurpose::CALENDAR_COUNTER;
    SchedulerDoneNotifications result, predecessor, successor;
    ASSERT_EQ(f.acquire(result, 3, calendar, 0), 0);
    ASSERT_EQ(f.acquire(predecessor, 3, calendar, 0), 0);
    result = {};
    ASSERT_EQ(f.acquire(successor, 3, calendar, 1), 0);
    EXPECT_NE(predecessor.owner, successor.owner);
    EXPECT_EQ(f.counts.allocated, 6u);
    EXPECT_EQ(f.counts.released, 1);
    predecessor = successor = {};
    EXPECT_EQ(f.cache.release(), 0);
}

TEST(SchedulerNotificationCache, CapturedLeaseForcesAnotherPoolAndBlocksRelease) {
    Fixture f;
    SchedulerDoneNotifications first, second;
    ASSERT_EQ(f.acquire(first), 0);
    auto captured = first.owner;
    first = {};
    ASSERT_EQ(f.acquire(second), 0);
    EXPECT_NE(second.owner, captured);
    EXPECT_EQ(f.counts.created, 2);
    EXPECT_NE(f.cache.release(), 0);
    EXPECT_EQ(f.counts.released, 0);
    captured.reset();
    second = {};
    EXPECT_EQ(f.cache.release(), 0);
    EXPECT_EQ(f.counts.released, 2);
}

TEST(SchedulerNotificationCache, ReusesAndGrowsUnleasedPoolWithIndependentPurpose) {
    Fixture f;
    SchedulerDoneNotifications first;
    ASSERT_EQ(f.acquire(first), 0);
    auto *identity = first.owner.get();
    first = {};
    ASSERT_EQ(f.acquire(first, 16), 0);
    EXPECT_EQ(first.owner.get(), identity);
    SchedulerDoneNotifications mix;
    ASSERT_EQ(f.acquire(mix, 6, SchedulerNotificationPurpose::MIX_ACK), 0);
    EXPECT_NE(mix.owner, first.owner);
    EXPECT_EQ(f.counts.created, 2);
    first = {};
    mix = {};
    EXPECT_EQ(f.cache.release(), 0);
}

TEST(SchedulerNotificationCache, ReleaseFailureRetainsHandleForRetry) {
    Fixture f;
    SchedulerDoneNotifications lease;
    ASSERT_EQ(f.acquire(lease), 0);
    lease = {};
    f.counts.fail_release = true;
    EXPECT_EQ(f.cache.release(), -7);
    EXPECT_EQ(f.counts.released, 1);
    f.counts.fail_release = false;
    EXPECT_EQ(f.cache.release(), 0);
    EXPECT_EQ(f.counts.released, 2);
    EXPECT_EQ(f.cache.release(), 0);
    EXPECT_EQ(f.counts.released, 2);
}

TEST(SchedulerNotificationCache, PostResetAbandonDoesNotCallDeviceRelease) {
    Fixture f;
    SchedulerDoneNotifications lease;
    ASSERT_EQ(f.acquire(lease), 0);
    f.cache.abandon();
    EXPECT_EQ(f.counts.abandoned, 1);
    EXPECT_EQ(f.counts.released, 0);
    lease = {};
    EXPECT_EQ(f.counts.released, 0);
    EXPECT_EQ(f.cache.release(), 0);
}

TEST(SchedulerNotificationCache, RefusesReuseAcrossContextGenerations) {
    Fixture f;
    SchedulerDoneNotifications lease;
    ASSERT_EQ(f.acquire(lease), 0);
    lease = {};
    int another_context = 1;
    EXPECT_NE(
        f.cache.acquire(
            0, SchedulerNotificationPurpose::TASK_STATE, &another_context, 8,
            [&](void *ctx, SchedulerNotificationPurpose purpose) {
                return std::make_shared<FakePool>(ctx, purpose, f.counts);
            },
            &lease
        ),
        0
    );
    EXPECT_EQ(f.counts.created, 1);
    EXPECT_EQ(f.cache.release(), 0);
}
TEST(SchedulerNotificationCache, FailedHbgAllocationRetiresThePartialPoolAndCanBeRetried) {
    for (auto purpose :
         {SchedulerNotificationPurpose::HBG_REQUIRED_TASK_STATE,
          SchedulerNotificationPurpose::HBG_REQUIRED_COMPLETION_COUNTER}) {
        SCOPED_TRACE(static_cast<uint32_t>(purpose));
        Fixture f;
        f.counts.capacity_limit = 2;
        SchedulerDoneNotifications lease;
        EXPECT_THROW(f.acquire(lease, 4, purpose), std::runtime_error);
        EXPECT_EQ(lease.owner, nullptr);
        EXPECT_TRUE(lease.addresses().empty());
        EXPECT_EQ(f.counts.allocated, 0u);
        f.counts.capacity_limit = 4;
        ASSERT_EQ(f.acquire(lease, 4, purpose), 0);
        EXPECT_EQ(f.counts.released, 1);
        EXPECT_EQ(f.counts.created, 2);
        EXPECT_NE(lease.addresses().back(), 0u);
        lease = {};
        EXPECT_EQ(f.cache.release(), 0);
    }
}

TEST(SchedulerNotificationCache, LargerGraphReclaimsIdleOptionalPoolsButPreservesCapturedLease) {
    Fixture f;
    f.counts.capacity_limit = 8;
    SchedulerDoneNotifications supply, bootstrap, captured, required;
    ASSERT_EQ(f.acquire(supply, 3, SchedulerNotificationPurpose::CLAIM_SUPPLY), 0);
    ASSERT_EQ(f.acquire(bootstrap, 2, SchedulerNotificationPurpose::BOOTSTRAP_ARRIVAL), 0);
    ASSERT_EQ(f.acquire(captured, 2, SchedulerNotificationPurpose::BOOTSTRAP_ARRIVAL), 0);
    auto replay = captured.owner;
    supply = bootstrap = captured = {};
    ASSERT_EQ(f.acquire(required, 6, SchedulerNotificationPurpose::HBG_REQUIRED_COMPLETION_COUNTER), 0);
    EXPECT_NE(required.addresses().back(), 0u);
    EXPECT_EQ(f.counts.prepared, 5);
    EXPECT_EQ(f.counts.released, 2);
    EXPECT_EQ(f.counts.allocated, 8u);
    required = {};
    EXPECT_THROW(
        f.acquire(required, 7, SchedulerNotificationPurpose::HBG_REQUIRED_COMPLETION_COUNTER),
        SchedulerNotificationQuotaExceeded
    );
    EXPECT_EQ(required.owner, nullptr);
    EXPECT_EQ(f.counts.released, 3);
    EXPECT_EQ(f.counts.allocated, 2u);
    replay.reset();
    ASSERT_EQ(f.acquire(required, 7, SchedulerNotificationPurpose::HBG_REQUIRED_COMPLETION_COUNTER), 0);
    required = {};
    EXPECT_EQ(f.cache.release(), 0);
    EXPECT_EQ(f.counts.allocated, 0u);
}

TEST(SchedulerNotificationCache, FailedOptionalReclaimRetainsResourcesForRetry) {
    Fixture f;
    f.counts.capacity_limit = 4;
    SchedulerDoneNotifications lease;
    ASSERT_EQ(f.acquire(lease, 2, SchedulerNotificationPurpose::CLAIM_SUPPLY), 0);
    lease = {};
    ASSERT_EQ(f.acquire(lease, 2, SchedulerNotificationPurpose::HBG_REQUIRED_TASK_STATE), 0);
    EXPECT_EQ(f.counts.released, 0);
    lease = {};
    f.counts.fail_release = true;
    EXPECT_EQ(f.acquire(lease, 4, SchedulerNotificationPurpose::HBG_REQUIRED_TASK_STATE), -7);
    EXPECT_EQ(lease.owner, nullptr);
    EXPECT_EQ(f.counts.released, 2);
    EXPECT_EQ(f.counts.allocated, 4u);
    f.counts.fail_release = false;
    ASSERT_EQ(f.acquire(lease, 4, SchedulerNotificationPurpose::HBG_REQUIRED_TASK_STATE), 0);
    EXPECT_NE(lease.addresses().back(), 0u);
    lease = {};
    EXPECT_EQ(f.cache.release(), 0);
    EXPECT_EQ(f.counts.allocated, 0u);
}

TEST(SchedulerNotificationCache, CapacityFallbackZeroFillsUnavailableCountersAndKeepsLease) {
    Fixture f;
    f.counts.capacity_limit = 2;
    SchedulerDoneNotifications counter;
    ASSERT_EQ(f.acquire(counter, 4, SchedulerNotificationPurpose::COMPLETION_COUNTER), 0);
    ASSERT_EQ(counter.addresses().size(), 4u);
    EXPECT_EQ(counter.addresses()[0], 32u);
    EXPECT_EQ(counter.addresses()[2], 0u);
    EXPECT_NE(counter.owner, nullptr);
    EXPECT_NE(f.cache.release(), 0);
    counter = {};
    EXPECT_EQ(f.cache.release(), 0);
    EXPECT_EQ(f.counts.released, 1);
}

TEST(SchedulerNotificationCache, ReleaseStopsOnDeviceResetAndPreservesResetPastOrdinaryError) {
    constexpr int kResetFaultRc = 507899;

    struct ScriptedPool final : public SchedulerNotificationStorage {
        explicit ScriptedPool(void *ctx, std::vector<int> *log_out, int rc_in) :
            SchedulerNotificationStorage(ctx),
            log(log_out),
            rc(rc_in) {}
        size_t capacity() const override { return 1; }
        SchedulerDoneNotifications prepare(size_t count) override { return {std::vector<uint64_t>(count, 64u), {}}; }
        int release() override {
            log->push_back(rc);
            return rc;
        }
        void abandon() noexcept override {}
        std::vector<int> *log;
        int rc;
    };

    // Case 1: ordinary error on slot 0 followed by 507899 on slot 1 must stop
    // before slot 2 and preserve both first_error (-44) and reset_error (507899).
    {
        SchedulerNotificationCache cache;
        int ctx = 0;
        std::vector<int> released_rcs;
        const int rcs[3] = {-44, kResetFaultRc, 0};
        for (uint32_t slot = 0; slot < 3; ++slot) {
            SchedulerDoneNotifications lease;
            ASSERT_EQ(
                cache.acquire(
                    slot, SchedulerNotificationPurpose::TASK_STATE, &ctx, 1,
                    [&, slot](void *c, SchedulerNotificationPurpose) {
                        return std::make_shared<ScriptedPool>(c, &released_rcs, rcs[slot]);
                    },
                    &lease
                ),
                0
            );
        }
        simpler::DeviceReleaseOutcome outcome;
        EXPECT_EQ(cache.release(&outcome), kResetFaultRc);
        EXPECT_EQ(outcome.first_error, -44);
        EXPECT_EQ(outcome.reset_error, kResetFaultRc);
        ASSERT_EQ(released_rcs.size(), 2u);
        EXPECT_EQ(released_rcs[0], -44);
        EXPECT_EQ(released_rcs[1], kResetFaultRc);
        cache.abandon();
    }

    // Case 2: should_stop stops immediately before releasing remaining pools.
    {
        SchedulerNotificationCache cache;
        int ctx = 0;
        std::vector<int> released_rcs;
        for (uint32_t slot = 0; slot < 2; ++slot) {
            SchedulerDoneNotifications lease;
            ASSERT_EQ(
                cache.acquire(
                    slot, SchedulerNotificationPurpose::TASK_STATE, &ctx, 1,
                    [&](void *c, SchedulerNotificationPurpose) {
                        return std::make_shared<ScriptedPool>(c, &released_rcs, 0);
                    },
                    &lease
                ),
                0
            );
        }
        auto stop_after_one = +[](void *p) -> bool {
            return !static_cast<const std::vector<int> *>(p)->empty();
        };
        simpler::DeviceReleaseOutcome outcome;
        EXPECT_EQ(cache.release(&outcome, stop_after_one, &released_rcs), PTO_RUNTIME_ERR_INVALID_STATE);
        EXPECT_EQ(released_rcs.size(), 1u);
        cache.abandon();
    }
}

TEST(SchedulerNotificationCache, AcquirePreservesResetFromReclaimExceptionCleanupAndPrepareWithoutFollowUpRelease) {
    constexpr int kResetFaultRc = 507899;

    struct CustomPool final : public SchedulerNotificationStorage {
        CustomPool(
            void *ctx, std::function<SchedulerDoneNotifications(size_t)> prep, std::function<int()> rel,
            std::function<SchedulerDoneNotifications(size_t)> prep_ord = {}
        ) :
            SchedulerNotificationStorage(ctx),
            prepare_fn(std::move(prep)),
            release_fn(std::move(rel)),
            prepare_ordered_fn(std::move(prep_ord)) {}
        size_t capacity() const override { return 1; }
        SchedulerDoneNotifications prepare(size_t count) override { return prepare_fn(count); }
        SchedulerDoneNotifications prepare_ordered(size_t min) override { return prepare_ordered_fn(min); }
        int release() override { return release_fn(); }
        void abandon() noexcept override {}
        std::function<SchedulerDoneNotifications(size_t)> prepare_fn;
        std::function<int()> release_fn;
        std::function<SchedulerDoneNotifications(size_t)> prepare_ordered_fn;
    };

    // Case 1: quota exhaustion -> reclaim_idle returns 507899 -> suppresses
    // retire_selected() and surfaces 507899.
    {
        SchedulerNotificationCache cache;
        int ctx = 0;
        size_t idle_releases = 0;
        size_t selected_releases = 0;
        SchedulerDoneNotifications idle_lease;
        ASSERT_EQ(
            cache.acquire(
                0, SchedulerNotificationPurpose::CLAIM_SUPPLY, &ctx, 1,
                [&](void *c, SchedulerNotificationPurpose) {
                    return std::make_shared<CustomPool>(
                        c,
                        [](size_t n) {
                            return SchedulerDoneNotifications{std::vector<uint64_t>(n, 64u), {}};
                        },
                        [&]() {
                            ++idle_releases;
                            return kResetFaultRc;
                        }
                    );
                },
                &idle_lease
            ),
            0
        );
        idle_lease = {};
        SchedulerDoneNotifications req_lease;
        EXPECT_EQ(
            cache.acquire(
                1, SchedulerNotificationPurpose::CALENDAR_COUNTER, &ctx, 1,
                [&](void *c, SchedulerNotificationPurpose) {
                    return std::make_shared<CustomPool>(
                        c,
                        [](size_t) -> SchedulerDoneNotifications {
                            throw SchedulerNotificationQuotaExceeded("quota");
                        },
                        [&]() {
                            ++selected_releases;
                            return 0;
                        }
                    );
                },
                &req_lease
            ),
            kResetFaultRc
        );
        EXPECT_EQ(idle_releases, 1u);
        EXPECT_EQ(selected_releases, 0u);
        // Selected pool was marked retiring on reclaim_idle reset, so a
        // subsequent acquire() cannot reuse it without first retiring it.
        SchedulerDoneNotifications second_lease;
        bool stop_now = true;
        auto stop_fn = +[](void *p) -> bool {
            return *static_cast<const bool *>(p);
        };
        EXPECT_EQ(
            cache.acquire(
                1, SchedulerNotificationPurpose::CALENDAR_COUNTER, &ctx, 1,
                [&](void *c, SchedulerNotificationPurpose) {
                    return std::make_shared<CustomPool>(
                        c,
                        [](size_t n) {
                            return SchedulerDoneNotifications{std::vector<uint64_t>(n, 64u), {}};
                        },
                        []() {
                            return 0;
                        }
                    );
                },
                &second_lease, true, stop_fn, &stop_now
            ),
            PTO_RUNTIME_ERR_INVALID_STATE
        );
        EXPECT_EQ(selected_releases, 0u);
        cache.abandon();
    }

    // Case 2: prepare() throws ordinary error and retire_selected() hits
    // 507899 -> returns 507899 instead of losing it behind the exception.
    {
        SchedulerNotificationCache cache;
        int ctx = 0;
        SchedulerDoneNotifications lease;
        EXPECT_EQ(
            cache.acquire(
                0, SchedulerNotificationPurpose::TASK_STATE, &ctx, 1,
                [&](void *c, SchedulerNotificationPurpose) {
                    return std::make_shared<CustomPool>(
                        c,
                        [](size_t) -> SchedulerDoneNotifications {
                            throw std::runtime_error("ordinary map error");
                        },
                        [&]() {
                            return kResetFaultRc;
                        }
                    );
                },
                &lease
            ),
            kResetFaultRc
        );
        cache.abandon();
    }

    // Case 3: prepare() / prepare_ordered() throws SchedulerNotificationResetError
    // -> skips retire_selected() and returns 507899 directly.
    {
        SchedulerNotificationCache cache;
        int ctx = 0;
        size_t selected_releases = 0;
        SchedulerDoneNotifications lease;
        EXPECT_EQ(
            cache.acquire(
                0, SchedulerNotificationPurpose::TASK_STATE, &ctx, 1,
                [&](void *c, SchedulerNotificationPurpose) {
                    return std::make_shared<CustomPool>(
                        c,
                        [](size_t) -> SchedulerDoneNotifications {
                            throw SchedulerNotificationResetError(kResetFaultRc);
                        },
                        [&]() {
                            ++selected_releases;
                            return 0;
                        }
                    );
                },
                &lease
            ),
            kResetFaultRc
        );
        EXPECT_EQ(selected_releases, 0u);
        EXPECT_EQ(
            cache.acquire_ordered(
                &ctx, 1,
                [&](void *c, SchedulerNotificationPurpose) {
                    return std::make_shared<CustomPool>(
                        c,
                        [](size_t) -> SchedulerDoneNotifications {
                            return {};
                        },
                        [&]() {
                            ++selected_releases;
                            return 0;
                        },
                        [](size_t) -> SchedulerDoneNotifications {
                            throw SchedulerNotificationResetError(kResetFaultRc);
                        }
                    );
                },
                &lease
            ),
            kResetFaultRc
        );
        EXPECT_EQ(selected_releases, 0u);
        cache.abandon();
    }

    // Case 4: ordinary reclaim_idle error (-44) followed by 507899 during
    // retire_selected() surfaces 507899 instead of masking it behind -44,
    // and SchedulerNotificationResetError is nothrow-constructible.
    static_assert(std::is_nothrow_constructible_v<SchedulerNotificationResetError, int>);
    {
        SchedulerNotificationCache cache;
        int ctx = 0;
        SchedulerDoneNotifications idle_lease;
        ASSERT_EQ(
            cache.acquire(
                0, SchedulerNotificationPurpose::CLAIM_SUPPLY, &ctx, 1,
                [&](void *c, SchedulerNotificationPurpose) {
                    return std::make_shared<CustomPool>(
                        c,
                        [](size_t n) {
                            return SchedulerDoneNotifications{std::vector<uint64_t>(n, 64u), {}};
                        },
                        []() {
                            return -44;
                        }
                    );
                },
                &idle_lease
            ),
            0
        );
        idle_lease = {};
        SchedulerDoneNotifications req_lease;
        EXPECT_EQ(
            cache.acquire(
                1, SchedulerNotificationPurpose::CALENDAR_COUNTER, &ctx, 1,
                [&](void *c, SchedulerNotificationPurpose) {
                    return std::make_shared<CustomPool>(
                        c,
                        [](size_t) -> SchedulerDoneNotifications {
                            throw SchedulerNotificationQuotaExceeded("quota");
                        },
                        []() {
                            return kResetFaultRc;
                        }
                    );
                },
                &req_lease
            ),
            kResetFaultRc
        );
        cache.abandon();
    }

    // Case 5: concurrent poison during acquisition-time cleanup
    // (bank eviction, reclaim_idle, and acquire_ordered retry) halts after
    // unmap without issuing subsequent destroys or follow-up pool releases.
    {
        struct StopAwarePool final : public SchedulerNotificationStorage {
            StopAwarePool(
                void *ctx, bool *stop_flag, size_t *unmaps, size_t *destroys, bool flip_on_unmap,
                std::function<SchedulerDoneNotifications(size_t)> prep,
                std::function<SchedulerDoneNotifications(size_t)> prep_ord = {}
            ) :
                SchedulerNotificationStorage(ctx),
                stop_flag_(stop_flag),
                unmaps_(unmaps),
                destroys_(destroys),
                flip_on_unmap_(flip_on_unmap),
                prep_(std::move(prep)),
                prep_ord_(std::move(prep_ord)) {}
            size_t capacity() const override { return 1; }
            SchedulerDoneNotifications prepare(size_t count) override { return prep_(count); }
            SchedulerDoneNotifications prepare_ordered(size_t min) override { return prep_ord_(min); }
            int release() override { return release_with_outcome(nullptr, nullptr, nullptr); }
            int release_with_outcome(
                simpler::DeviceReleaseOutcome *, bool (*should_stop)(void *), void *stop_ctx
            ) override {
                if (should_stop != nullptr && should_stop(stop_ctx)) return PTO_RUNTIME_ERR_INVALID_STATE;
                ++(*unmaps_);
                if (flip_on_unmap_) *stop_flag_ = true;
                if (should_stop != nullptr && should_stop(stop_ctx)) return PTO_RUNTIME_ERR_INVALID_STATE;
                ++(*destroys_);
                return 0;
            }
            void abandon() noexcept override {}
            bool *stop_flag_;
            size_t *unmaps_;
            size_t *destroys_;
            bool flip_on_unmap_;
            std::function<SchedulerDoneNotifications(size_t)> prep_;
            std::function<SchedulerDoneNotifications(size_t)> prep_ord_;
        };

        auto is_stopped = +[](void *p) -> bool {
            return *static_cast<const bool *>(p);
        };

        // 5a: bank eviction in acquire()
        {
            SchedulerNotificationCache cache;
            int ctx = 0;
            bool stopped = false;
            size_t unmaps = 0;
            size_t destroys = 0;
            auto make_ok = [&](void *c, SchedulerNotificationPurpose) {
                return std::make_shared<StopAwarePool>(
                    c, &stopped, &unmaps, &destroys, /*flip_on_unmap=*/true, [](size_t n) {
                        return SchedulerDoneNotifications{std::vector<uint64_t>(n, 64u), {}};
                    }
                );
            };
            SchedulerDoneNotifications l0, l1, l2;
            ASSERT_EQ(cache.acquire(0, SchedulerNotificationPurpose::CLAIM_SUPPLY, &ctx, 1, make_ok, &l0), 0);
            ASSERT_EQ(cache.acquire(0, SchedulerNotificationPurpose::CLAIM_SUPPLY, &ctx, 1, make_ok, &l1), 0);
            ASSERT_EQ(cache.acquire(0, SchedulerNotificationPurpose::CLAIM_SUPPLY, &ctx, 1, make_ok, &l2), 0);
            l0 = {};
            l1 = {};
            l2 = {};
            SchedulerDoneNotifications next;
            EXPECT_EQ(
                cache.acquire(
                    0, SchedulerNotificationPurpose::CLAIM_SUPPLY, &ctx, 1, make_ok, &next, true, is_stopped, &stopped
                ),
                PTO_RUNTIME_ERR_INVALID_STATE
            );
            EXPECT_EQ(unmaps, 1u);
            EXPECT_EQ(destroys, 0u);
            cache.abandon();
        }

        // 5b: reclaim_idle() during quota exhaustion in acquire()
        {
            SchedulerNotificationCache cache;
            int ctx = 0;
            bool stopped = false;
            size_t idle_unmaps = 0;
            size_t idle_destroys = 0;
            size_t selected_unmaps = 0;
            size_t selected_destroys = 0;
            SchedulerDoneNotifications idle0, idle1;
            ASSERT_EQ(
                cache.acquire(
                    0, SchedulerNotificationPurpose::CLAIM_SUPPLY, &ctx, 1,
                    [&](void *c, SchedulerNotificationPurpose) {
                        return std::make_shared<StopAwarePool>(
                            c, &stopped, &idle_unmaps, &idle_destroys, true, [](size_t n) {
                                return SchedulerDoneNotifications{std::vector<uint64_t>(n, 64u), {}};
                            }
                        );
                    },
                    &idle0
                ),
                0
            );
            ASSERT_EQ(
                cache.acquire(
                    1, SchedulerNotificationPurpose::CLAIM_SUPPLY, &ctx, 1,
                    [&](void *c, SchedulerNotificationPurpose) {
                        return std::make_shared<StopAwarePool>(
                            c, &stopped, &idle_unmaps, &idle_destroys, true, [](size_t n) {
                                return SchedulerDoneNotifications{std::vector<uint64_t>(n, 64u), {}};
                            }
                        );
                    },
                    &idle1
                ),
                0
            );
            idle0 = {};
            idle1 = {};
            SchedulerDoneNotifications req;
            EXPECT_EQ(
                cache.acquire(
                    2, SchedulerNotificationPurpose::CALENDAR_COUNTER, &ctx, 1,
                    [&](void *c, SchedulerNotificationPurpose) {
                        return std::make_shared<StopAwarePool>(
                            c, &stopped, &selected_unmaps, &selected_destroys, false,
                            [](size_t) -> SchedulerDoneNotifications {
                                throw SchedulerNotificationQuotaExceeded("quota");
                            }
                        );
                    },
                    &req, true, is_stopped, &stopped
                ),
                PTO_RUNTIME_ERR_INVALID_STATE
            );
            EXPECT_EQ(idle_unmaps, 1u);
            EXPECT_EQ(idle_destroys, 0u);
            EXPECT_EQ(selected_unmaps, 0u);
            EXPECT_EQ(selected_destroys, 0u);
            cache.abandon();
        }

        // 5c: acquire_ordered() retiring-pool retry
        {
            SchedulerNotificationCache cache;
            int ctx = 0;
            bool stopped = false;
            size_t unmaps = 0;
            size_t destroys = 0;
            size_t create_calls = 0;
            SchedulerDoneNotifications ord;
            EXPECT_THROW(
                (void)cache.acquire_ordered(
                    &ctx, 1,
                    [&](void *c, SchedulerNotificationPurpose) {
                        ++create_calls;
                        return std::make_shared<StopAwarePool>(
                            c, &stopped, &unmaps, &destroys, true,
                            [](size_t n) {
                                return SchedulerDoneNotifications{std::vector<uint64_t>(n, 64u), {}};
                            },
                            [](size_t) -> SchedulerDoneNotifications {
                                throw std::runtime_error("ordered fail");
                            }
                        );
                    },
                    &ord, is_stopped, &stopped
                ),
                std::runtime_error
            );
            EXPECT_EQ(create_calls, 1u);
            EXPECT_EQ(
                cache.acquire_ordered(
                    &ctx, 1,
                    [&](void *c, SchedulerNotificationPurpose) {
                        ++create_calls;
                        return std::make_shared<StopAwarePool>(
                            c, &stopped, &unmaps, &destroys, false,
                            [](size_t n) {
                                return SchedulerDoneNotifications{std::vector<uint64_t>(n, 64u), {}};
                            },
                            [](size_t n) {
                                return SchedulerDoneNotifications{std::vector<uint64_t>(n, 64u), {}};
                            }
                        );
                    },
                    &ord, is_stopped, &stopped
                ),
                PTO_RUNTIME_ERR_INVALID_STATE
            );
            EXPECT_EQ(unmaps, 1u);
            EXPECT_EQ(destroys, 0u);
            EXPECT_EQ(create_calls, 1u);
            cache.abandon();
        }

        // 5d: concurrent poison between prepare_with_stop / prepare_ordered_with_stop
        // operations halts immediately and marks the pool retiring without issuing
        // follow-up SDK cleanup.
        {
            struct MidPreparePool final : public SchedulerNotificationStorage {
                MidPreparePool(void *ctx, bool *stop_flag, size_t *steps, size_t *releases) :
                    SchedulerNotificationStorage(ctx),
                    stop_flag_(stop_flag),
                    steps_(steps),
                    releases_(releases) {}
                size_t capacity() const override { return 0; }
                SchedulerDoneNotifications prepare(size_t) override { return {}; }
                SchedulerDoneNotifications
                prepare_with_stop(size_t, bool (*should_stop)(void *), void *stop_ctx, bool *stopped_out) override {
                    ++(*steps_);
                    *stop_flag_ = true;
                    if (should_stop != nullptr && should_stop(stop_ctx)) {
                        retiring = true;
                        if (stopped_out != nullptr) *stopped_out = true;
                        return {};
                    }
                    ++(*steps_);
                    return {std::vector<uint64_t>{64u}, {}};
                }
                SchedulerDoneNotifications prepare_ordered_with_stop(
                    size_t, bool (*should_stop)(void *), void *stop_ctx, bool *stopped_out
                ) override {
                    return prepare_with_stop(1, should_stop, stop_ctx, stopped_out);
                }
                int release() override {
                    ++(*releases_);
                    return 0;
                }
                void abandon() noexcept override {}
                bool *stop_flag_;
                size_t *steps_;
                size_t *releases_;
            };
            SchedulerNotificationCache cache;
            int ctx = 0;
            bool stopped = false;
            size_t steps = 0;
            size_t releases = 0;
            SchedulerDoneNotifications lease;
            EXPECT_EQ(
                cache.acquire(
                    0, SchedulerNotificationPurpose::CALENDAR_COUNTER, &ctx, 2,
                    [&](void *c, SchedulerNotificationPurpose) {
                        return std::make_shared<MidPreparePool>(c, &stopped, &steps, &releases);
                    },
                    &lease, true, is_stopped, &stopped
                ),
                PTO_RUNTIME_ERR_INVALID_STATE
            );
            EXPECT_EQ(steps, 1u);
            EXPECT_EQ(releases, 0u);

            stopped = false;
            steps = 0;
            EXPECT_EQ(
                cache.acquire_ordered(
                    &ctx, 2,
                    [&](void *c, SchedulerNotificationPurpose) {
                        return std::make_shared<MidPreparePool>(c, &stopped, &steps, &releases);
                    },
                    &lease, is_stopped, &stopped
                ),
                PTO_RUNTIME_ERR_INVALID_STATE
            );
            EXPECT_EQ(steps, 1u);
            EXPECT_EQ(releases, 0u);
            cache.abandon();
        }

        // 5e: concurrent poison observed during the final mapping step before
        // prepare_with_stop / prepare_ordered_with_stop returns prevents the
        // cache from publishing the lease and marks the pool retiring.
        {
            struct PostMapStopPool final : public SchedulerNotificationStorage {
                PostMapStopPool(void *ctx, bool *stop_flag, size_t *releases) :
                    SchedulerNotificationStorage(ctx),
                    stop_flag_(stop_flag),
                    releases_(releases) {}
                size_t capacity() const override { return 1; }
                SchedulerDoneNotifications prepare(size_t) override { return {}; }
                SchedulerDoneNotifications prepare_with_stop(size_t, bool (*)(void *), void *, bool *) override {
                    *stop_flag_ = true;
                    return {std::vector<uint64_t>{64u}, {}};
                }
                SchedulerDoneNotifications
                prepare_ordered_with_stop(size_t, bool (*)(void *), void *, bool *) override {
                    *stop_flag_ = true;
                    return {std::vector<uint64_t>{64u}, {}};
                }
                int release() override {
                    ++(*releases_);
                    return 0;
                }
                void abandon() noexcept override {}
                bool *stop_flag_;
                size_t *releases_;
            };
            SchedulerNotificationCache cache;
            int ctx = 0;
            bool stopped = false;
            size_t releases = 0;
            SchedulerDoneNotifications lease;
            EXPECT_EQ(
                cache.acquire(
                    0, SchedulerNotificationPurpose::CALENDAR_COUNTER, &ctx, 1,
                    [&](void *c, SchedulerNotificationPurpose) {
                        return std::make_shared<PostMapStopPool>(c, &stopped, &releases);
                    },
                    &lease, true, is_stopped, &stopped
                ),
                PTO_RUNTIME_ERR_INVALID_STATE
            );
            EXPECT_TRUE(lease.addresses().empty());
            EXPECT_EQ(lease.owner, nullptr);
            EXPECT_EQ(releases, 0u);

            stopped = false;
            EXPECT_EQ(
                cache.acquire_ordered(
                    &ctx, 1,
                    [&](void *c, SchedulerNotificationPurpose) {
                        return std::make_shared<PostMapStopPool>(c, &stopped, &releases);
                    },
                    &lease, is_stopped, &stopped
                ),
                PTO_RUNTIME_ERR_INVALID_STATE
            );
            EXPECT_TRUE(lease.addresses().empty());
            EXPECT_EQ(lease.owner, nullptr);
            EXPECT_EQ(releases, 0u);
            cache.abandon();
        }
    }
}
}  // namespace

TEST(SchedulerNotificationAddress, UnalignedSetMappingsDoNotExposeAnIncrementAlias) {
    EXPECT_EQ(a5_soc_sram_add_address(0), 0u);
    EXPECT_EQ(a5_soc_sram_add_address(UINT64_C(0x1004)), 0u);
    EXPECT_EQ(a5_soc_sram_add_address(UINT64_C(0x101c)), 0u);
}

TEST(SchedulerNotificationAddress, AlignedSetMappingsKeepTheVerifiedSlotOffset) {
    EXPECT_EQ(a5_soc_sram_add_address(UINT64_C(0x1000)), UINT64_C(0x1008));
    EXPECT_EQ(a5_soc_sram_add_address(UINT64_C(0x1020)), UINT64_C(0x1028));
    EXPECT_EQ(a5_soc_sram_add_address(UINT64_MAX - 31), UINT64_MAX - 23);
}
