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
#include "counter_service.h"
#include <gtest/gtest.h>
#include <chrono>
#include <cerrno>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <future>
#include <string>
#include <pthread.h>
#if defined(__linux__)
#include <sys/wait.h>
#include <unistd.h>
namespace {
thread_local bool owner_dies_during_wait = false;
}
extern "C" int __real_pthread_cond_timedwait(pthread_cond_t *, pthread_mutex_t *, const timespec *);
extern "C" int __wrap_pthread_cond_timedwait(pthread_cond_t *condition, pthread_mutex_t *mutex, const timespec *end) {
    if (!owner_dies_during_wait) return __real_pthread_cond_timedwait(condition, mutex, end);
    owner_dies_during_wait = false;
    pthread_mutex_unlock(mutex);
    const auto child = fork();
    if (child == 0) _exit(pthread_mutex_lock(mutex) == 0 ? 0 : 1);
    int status = 0;
    if (child < 0 || waitpid(child, &status, 0) != child || status != 0) return EINVAL;
    return pthread_mutex_lock(mutex);
}
#endif
namespace {
struct Image {
    WseGraphDescriptor descriptor{};
    WseCounterPlan plan{};
    uint32_t devices[2]{3, 4};
    char key[8] = "counter";
    explicit Image(uint32_t count = 2) {
        descriptor.descriptor_bytes = sizeof(*this);
        descriptor.counter_count = 1;
        descriptor.counters_offset = offsetof(Image, plan);
        plan.key_offset = offsetof(Image, key);
        plan.key_bytes = 7;
        plan.devices_offset = offsetof(Image, devices);
        plan.device_count = count;
        plan.wait_timeout_ms = 1000;
    }
};
NativeRunDescriptor identity(uint64_t run = 1) {
    NativeRunDescriptor native{};
    native.run_id = run;
    native.provenance.owner_instance_id[0] = 19;
    return native;
}
struct CounterServiceTest : testing::Test {
    std::string directory;
    void SetUp() override {
        auto name = (std::filesystem::temp_directory_path() / "wse-counter-ut-XXXXXX").string();
        ASSERT_NE(mkdtemp(name.data()), nullptr);
        directory = name;
    }
    void TearDown() override { std::filesystem::remove_all(directory); }
    bool empty() { return std::filesystem::is_empty(std::filesystem::path(directory) / "counters"); }
};
TEST_F(CounterServiceTest, CrossDomainValuesGenerationsAndDrain) {
    Image image;
    wse::CounterService a(directory, {4, 3}, 3), b(directory, {3, 4}, 4);
    auto first = a.prepare(image.descriptor, identity());
    auto second = b.prepare(image.descriptor, identity());
    first->await_ready();
    second->await_ready();
    auto pa = a.port(), pb = b.port();
    auto ra = pa.bind(pa.context, 0), rb = pb.bind(pb.context, 0);
    const wse::CounterEndpoint pe{0, 0, 2, 1};
    EXPECT_EQ(pa.arrive(pa.context, ra, pe), 0);
    EXPECT_EQ(pb.arrive(pb.context, rb, pe), 1);
    EXPECT_EQ(pa.arrive(pa.context, ra, pe), 2);
    EXPECT_EQ(pb.wait_until(pb.context, rb, 2, pe), 3);
    EXPECT_EQ(pa.wait_until(pa.context, ra, 0, pe), 3);
    first.reset();
    EXPECT_FALSE(empty());
    EXPECT_THROW(pa.wait_until(pa.context, ra, 0, pe), std::invalid_argument);
    second.reset();
    EXPECT_TRUE(empty());
    first = a.prepare(image.descriptor, identity(2));
    second = b.prepare(image.descriptor, identity(2));
    first->await_ready();
    second->await_ready();
    auto fresh = pa.bind(pa.context, 0);
    EXPECT_NE(fresh.generation, ra.generation);
    EXPECT_THROW(pa.arrive(pa.context, ra, pe), std::invalid_argument);
    EXPECT_EQ(pa.wait_until(pa.context, fresh, 0, pe), 0);
}
TEST_F(CounterServiceTest, AbortWakesAnEnteredWait) {
    Image image(1);
    wse::CounterService service(directory, {3}, 3);
    std::promise<void> entered;
    wse::BarrierTracePort trace{};
    trace.context = &entered;
    trace.counter = [](void *p, const wse::CounterRecord *r, const char *) noexcept {
        if (r->phase == wse::CounterEventPhase::WAIT) static_cast<std::promise<void> *>(p)->set_value();
    };
    auto run = service.prepare(image.descriptor, identity(), trace);
    run->await_ready();
    auto port = service.port();
    auto ref = port.bind(port.context, 0);
    auto waiter = std::async(std::launch::async, [&] {
        try {
            port.wait_until(port.context, ref, 1, {});
        } catch (const std::runtime_error &error) {
            return std::string(error.what());
        }
        return std::string("unexpected success");
    });
    auto started = entered.get_future();
    ASSERT_EQ(started.wait_for(std::chrono::seconds(2)), std::future_status::ready);
    service.abort("producer cancelled");
    EXPECT_EQ(waiter.get(), "producer cancelled");
}
TEST_F(CounterServiceTest, OverflowFailsTheCounter) {
    Image image(1);
    image.plan.initial_value = UINT64_MAX;
    wse::CounterService service(directory, {3}, 3);
    auto run = service.prepare(image.descriptor, identity());
    run->await_ready();
    auto port = service.port();
    auto ref = port.bind(port.context, 0);
    EXPECT_EQ(port.wait_until(port.context, ref, UINT64_MAX, {}), UINT64_MAX);
    EXPECT_THROW(port.arrive(port.context, ref, {}), std::overflow_error);
    EXPECT_THROW(port.wait_until(port.context, ref, 0, {}), std::runtime_error);
}
#if defined(__linux__)
TEST_F(CounterServiceTest, OwnerDeathOnWaitReacquirePreservesFailedState) {
    Image image(1);
    wse::CounterService service(directory, {3}, 3);
    auto run = service.prepare(image.descriptor, identity());
    run->await_ready();
    auto port = service.port();
    auto ref = port.bind(port.context, 0);
    owner_dies_during_wait = true;
    for (int attempt = 0; attempt < 2; ++attempt) {
        try {
            port.wait_until(port.context, ref, 1, {});
            FAIL() << "a dead counter owner cannot satisfy a wait";
        } catch (const std::runtime_error &error) {
            EXPECT_NE(std::string(error.what()).find("process died"), std::string::npos);
        }
    }
}
#endif
TEST_F(CounterServiceTest, MissingDeclarationRejectsLateArrivalAndDrains) {
    Image image;
    image.plan.wait_timeout_ms = 20;
    wse::CounterService a(directory, {3, 4}, 3), b(directory, {3, 4}, 4);
    auto first = a.prepare(image.descriptor, identity());
    EXPECT_THROW(first->await_ready(), std::runtime_error);
    EXPECT_THROW(b.prepare(image.descriptor, identity()), std::runtime_error);
    first.reset();
    EXPECT_TRUE(empty());
}
}  // namespace
