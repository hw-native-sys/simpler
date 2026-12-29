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
#include <chrono>
#include <cstring>
#include <future>
#include <thread>

#include <gtest/gtest.h>

#include "calendar_sample_service.h"
#include "transport.h"

namespace {
using native_admission_transport::control;
using namespace std::chrono_literals;

class CalendarSampleTest : public ::testing::Test {
protected:
    void SetUp() override {
        ASSERT_EQ(control().bytes, 0u);
        control() = {};
        control().defer_downloads = true;
        ASSERT_EQ(aclrtGetCurrentContext(&original), 0);
        ASSERT_EQ(aclrtSetCurrentContext(this), 0);
    }

    void TearDown() override {
        EXPECT_EQ(service.close(), 0);
        EXPECT_EQ(control().bytes, 0u);
        EXPECT_EQ(control().live_host_allocations, 0u);
        EXPECT_EQ(aclrtSetCurrentContext(original), 0);
        control() = {};
    }

    int reserve(void *&device, std::shared_ptr<void> &owner, size_t bytes = 192) {
        size_t device_capacity{};
        return service.reserve(bytes, &device, device_capacity, owner, allocator, 2, 1000);
    }

    aclrtContext original{};
    MemoryAllocator allocator;
    CalendarSampleService service;
};

TEST_F(CalendarSampleTest, AdmissionCoversTheWholeJobAndUnsubmittedTicketsRollBack) {
    void *a{}, *b{}, *c{};
    std::shared_ptr<void> first, second, retry;
    ASSERT_EQ(reserve(a, first), 0);
    ASSERT_EQ(reserve(b, second), 0);
    EXPECT_NE(a, b);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(a) % 64, 0u);
    auto execution = first;
    first.reset();
    EXPECT_NE(reserve(c, retry), 0);
    EXPECT_EQ(c, nullptr);
    EXPECT_FALSE(retry);
    execution.reset();
    ASSERT_EQ(reserve(c, retry), 0);
    EXPECT_EQ(c, a);
    EXPECT_EQ(control().successful_allocations, 2u);
}

TEST_F(CalendarSampleTest, ReaderReusesGmWhileTrainingOwnsTheSnapshotAndExecutionStillHoldsItsTicket) {
    void *a{}, *b{}, *c{};
    std::shared_ptr<void> first, second, retry;
    std::promise<void> scoring, resume, second_dma;
    auto gate = resume.get_future();
    const auto owner_thread = std::this_thread::get_id();
    std::thread::id reader;
    int reads = 0;
    control().stream_sync_hook = [&] {
        aclrtContext current{};
        EXPECT_EQ(aclrtGetCurrentContext(&current), 0);
        EXPECT_EQ(current, this);
        EXPECT_NE(std::this_thread::get_id(), owner_thread);
        if (++reads == 1) reader = std::this_thread::get_id();
        else if (reads == 2) second_dma.set_value();
    };
    ASSERT_EQ(reserve(a, first), 0);
    std::memset(a, 11, 192);
    int trained = 0;
    service.submit(first, [&](const void *data) {
        EXPECT_NE(std::this_thread::get_id(), reader);
        EXPECT_NE(std::this_thread::get_id(), owner_thread);
        EXPECT_EQ(reinterpret_cast<uintptr_t>(data) % 64, 0u);
        scoring.set_value();
        EXPECT_EQ(gate.wait_for(5s), std::future_status::ready);
        EXPECT_EQ(static_cast<const uint8_t *>(data)[191], 11);
        ++trained;
    });
    service.submit(first, [](const void *) {
        ADD_FAILURE() << "a ticket submitted twice";
    });
    EXPECT_EQ(scoring.get_future().wait_for(5s), std::future_status::ready);
    if (reserve(b, second) == 0) {
        EXPECT_EQ(a, b);
        std::memset(b, 22, 192);
        service.submit(second, [&](const void *data) {
            EXPECT_EQ(static_cast<const uint8_t *>(data)[191], 22);
            ++trained;
        });
        EXPECT_EQ(second_dma.get_future().wait_for(5s), std::future_status::ready);
        EXPECT_NE(reserve(c, retry), 0);
        retry.reset();
    } else {
        ADD_FAILURE() << "second cold key could not reserve a snapshot";
    }
    resume.set_value();
    EXPECT_EQ(service.close(), 0);
    EXPECT_EQ(trained, 2);
    EXPECT_EQ(control().async_downloads.size(), 2u);
    EXPECT_EQ(control().successful_allocations, 1u);
    EXPECT_NE(reserve(c, retry), 0);
}

TEST_F(CalendarSampleTest, FailedDrainKeepsBothBuffersUntilCheckedCloseSucceeds) {
    void *a{};
    std::shared_ptr<void> first;
    ASSERT_EQ(reserve(a, first), 0);
    control().stream_sync_rc = -77;
    service.submit(std::move(first), [](const void *) {
        ADD_FAILURE();
    });
    EXPECT_EQ(service.close(), -77);
    EXPECT_GT(control().bytes, 0u);
    EXPECT_EQ(control().live_host_allocations, 1u);
    EXPECT_EQ(control().stream_destroy_calls, 0u);
    service.reopen();
    EXPECT_NE(reserve(a, first), 0);
    control().stream_sync_rc = 0;
    EXPECT_EQ(service.close(), 0);
    ASSERT_EQ(control().async_downloads.size(), 1u);
    EXPECT_TRUE(control().async_downloads.front().complete);
}

TEST_F(CalendarSampleTest, CleanReinitUsesTheNewContextAndStartsBothQueuesAgain) {
    void *device{};
    std::shared_ptr<void> owner;
    int trained = 0;
    for (aclrtContext context : {static_cast<aclrtContext>(this), original}) {
        ASSERT_EQ(aclrtSetCurrentContext(context), 0);
        service.reopen();
        control().stream_sync_hook = [context] {
            aclrtContext current{};
            EXPECT_EQ(aclrtGetCurrentContext(&current), 0);
            EXPECT_EQ(current, context);
        };
        ASSERT_EQ(reserve(device, owner), 0);
        service.submit(std::move(owner), [&](const void *) {
            ++trained;
        });
        EXPECT_EQ(service.close(), 0);
        EXPECT_NE(reserve(device, owner), 0);
    }
    EXPECT_EQ(trained, 2);
    EXPECT_EQ(control().stream_destroy_calls, 2u);
}

TEST_F(CalendarSampleTest, ColdMissRetriesOnlyThePendingDrainAndReopensAdmission) {
    void *a{}, *b{}, *c{};
    std::shared_ptr<void> first, second, retry;
    ASSERT_EQ(reserve(a, first), 0);
    ASSERT_EQ(reserve(b, second), 0);
    std::promise<void> discarded, draining, resume, trained;
    auto gate = resume.get_future();
    const auto caller = std::this_thread::get_id();
    int waits = 0;
    control().stream_sync_hook = [&] {
        EXPECT_NE(std::this_thread::get_id(), caller);
        control().stream_sync_rc = ++waits == 1 ? -77 : 0;
        if (waits == 2) {
            draining.set_value();
            EXPECT_EQ(gate.wait_for(5s), std::future_status::ready);
        }
    };
    auto on_discard = std::shared_ptr<void>(nullptr, [&](void *) {
        discarded.set_value();
    });
    service.submit(first, [on_discard = std::move(on_discard)](const void *) {
        ADD_FAILURE() << "a failed download cannot train";
    });
    EXPECT_EQ(discarded.get_future().wait_for(5s), std::future_status::ready);
    bool reclaimed = false;
    EXPECT_EQ(service.reclaim_idle_host(reclaimed), 0);
    EXPECT_FALSE(reclaimed);
    EXPECT_NE(reserve(c, retry), 0);
    EXPECT_EQ(draining.get_future().wait_for(5s), std::future_status::ready);
    EXPECT_EQ(service.reclaim_idle_host(reclaimed), 0);
    EXPECT_FALSE(reclaimed);
    EXPECT_NE(reserve(c, retry), 0);
    service.submit(second, [&](const void *) {
        trained.set_value();
    });
    resume.set_value();
    EXPECT_EQ(trained.get_future().wait_for(5s), std::future_status::ready);
    EXPECT_EQ(reserve(c, retry), 0);
    retry.reset();
    EXPECT_EQ(service.close(), 0);
    EXPECT_EQ(control().async_downloads.size(), 2u);
    ASSERT_EQ(control().observed_streams.size(), 3u);
    EXPECT_EQ(control().observed_streams[0], control().observed_streams[1]);
}

TEST_F(CalendarSampleTest, RejectedCopySkipsScoringAndTheNextJobStillRuns) {
    void *a{}, *b{};
    std::shared_ptr<void> first, second;
    ASSERT_EQ(reserve(a, first), 0);
    ASSERT_EQ(reserve(b, second), 0);
    control().failed_download_source = a;
    control().async_copy_rc = -12;
    bool called = false;
    service.submit(first, [](const void *) {
        ADD_FAILURE();
    });
    service.submit(second, [&](const void *) {
        called = true;
    });
    EXPECT_EQ(service.close(), 0);
    EXPECT_TRUE(called);
}

TEST_F(CalendarSampleTest, FailedHostReclaimKeepsTheBlockForCleanupOnly) {
    void *device{};
    std::shared_ptr<void> owner;
    ASSERT_EQ(reserve(device, owner), 0);
    owner.reset();
    control().host_free_rc = -82;
    bool reclaimed = false;
    EXPECT_EQ(service.reclaim_idle_host(reclaimed), -82);
    EXPECT_FALSE(reclaimed);
    EXPECT_EQ(reserve(device, owner), -82);
    EXPECT_FALSE(owner);
    EXPECT_EQ(control().live_host_allocations, 1u);
    control().host_free_rc = 0;
    EXPECT_EQ(service.reclaim_idle_host(reclaimed), 0);
    EXPECT_TRUE(reclaimed);
    EXPECT_EQ(control().live_host_allocations, 0u);
}

TEST_F(CalendarSampleTest, PartialAllocationAndFailedCleanupRemainTracked) {
    void *a{};
    std::shared_ptr<void> first;
    control().fail_allocation = 1;
    control().allocation_failure_with_storage = true;
    EXPECT_NE(reserve(a, first), 0);
    EXPECT_EQ(a, nullptr);
    EXPECT_FALSE(first);
    control().free_rc = -81;
    EXPECT_EQ(service.close(), -81);
    control().free_rc = 0;
    control().host_free_rc = -82;
    EXPECT_EQ(service.close(), -82);
    control().host_free_rc = 0;
}
}  // namespace
