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

#include <dlfcn.h>
#include <gtest/gtest.h>
#include <pthread.h>
#include <sched.h>

#include <chrono>
#include <condition_variable>
#include <cstring>
#include <memory>
#include <mutex>

#include "driver/ascend_hal_base.h"
#include "driver/dsmi_common_interface.h"
#include "aicpu/dfx_execution_aicpu.h"
#include "aicpu/platform_aicpu_affinity.h"
#include "host/soc_frequency.h"
#include "soc_frequency.h"

namespace {
using namespace std::chrono_literals;
using namespace simpler::dfx;
constexpr auto feature = DfxExecutionFeature::ChipSwimlane;
constexpr int cpu = 3;

struct Probe {
    std::mutex mutex;
    std::condition_variable changed;
    bool fail_pin = false;
    bool hold_cpu_read = false;
    int attempts = 0;
    int core_reads = 0;
    int cpu_reads = 0;
    int hbm_reads = 0;
    int joined = 0;

    template <typename Ready>
    bool wait(Ready ready) {
        std::unique_lock<std::mutex> lock(mutex);
        return changed.wait_for(lock, 3s, ready);
    }

    void release() {
        std::lock_guard<std::mutex> lock(mutex);
        hold_cpu_read = false;
        changed.notify_all();
    }
};

Probe *probe;
thread_local bool pinned = false;

class DeviceFrequency : public testing::Test {
protected:
    Probe driver;
    DfxExecutionEndQueue queue{};
    ChipSwimlaneDataHeader header{};
    std::unique_ptr<FrequencyRing> ring;

    void SetUp() override { probe = &driver; }

    void begin() {
        if (!ring) {
            ring = std::make_unique<FrequencyRing>();
            ring->cpu = cpu;
        }
        ASSERT_EQ(device_execution::begin(reinterpret_cast<uint64_t>(&queue), 1, dfx_feature_bit(feature)), 0);
        header.frequency_ring = reinterpret_cast<uint64_t>(ring.get());
        const auto base = reinterpret_cast<uint64_t>(&header);
        prepare_frequency_sampling(base, 2);
        try_begin_frequency_sampling(base, 1);
    }

    FrequencyWindow end() {
        end_frequency_sampling();
        finish_dfx_execution_aicpu(0);
        const auto &record = queue.records[queue.tail - 1];
        return read_device_frequency(
            ring.get(), record.start_cycle, record.end_cycle, dfx_feature_end(record, feature).resource,
            [this](void *dst, const void *src, size_t bytes) {
                if (src == &ring->cursor)
                    *static_cast<uint64_t *>(dst) = __atomic_load_n(&ring->cursor, __ATOMIC_RELAXED);
                else std::memcpy(dst, src, bytes);
                return 0;
            }
        );
    }

    void TearDown() override {
        driver.release();
        stop_frequency_sampling();
        EXPECT_EQ(driver.joined, 2);
        if (device_execution::current.queue) finish_dfx_execution_aicpu(-1);
        probe = nullptr;
    }
};
}  // namespace

int32_t platform_aicpu_spare_callback(int32_t total, int32_t target) { return total == 2 && target == cpu ? 1 : -1; }

extern "C" {
void *__real_dlopen(const char *, int);
void *__wrap_dlopen(const char *name, int flags) {
    return __real_dlopen(name && std::strcmp(name, "libdrvdsmi.so") == 0 ? nullptr : name, flags);
}
int __real_pthread_join(pthread_t, void **);
int __wrap_pthread_join(pthread_t thread, void **result) {
    const int rc = __real_pthread_join(thread, result);
    if (probe && rc == 0) ++probe->joined;
    return rc;
}
int __wrap_sched_getcpu() { return cpu; }
int __wrap_sched_getaffinity(pid_t, size_t, cpu_set_t *mask) {
    CPU_ZERO(mask);
    return 0;
}
int __wrap_sched_setaffinity(pid_t, size_t, const cpu_set_t *mask) {
    std::lock_guard<std::mutex> lock(probe->mutex);
    ++probe->attempts;
    pinned = !probe->fail_pin && CPU_COUNT(mask) == 1 && CPU_ISSET(cpu, mask);
    probe->changed.notify_all();
    return pinned ? 0 : -1;
}

int halGetDeviceInfoByBuff(uint32_t device, int32_t module, int32_t info, void *out, int32_t *bytes) {
    EXPECT_TRUE(pinned);
    if (device || module != MODULE_TYPE_AICORE || info != INFO_TYPE_CURRENT_FREQ || *bytes != sizeof(unsigned))
        return -1;
    std::lock_guard<std::mutex> lock(probe->mutex);
    *static_cast<unsigned *>(out) = 1650;
    ++probe->core_reads;
    probe->changed.notify_all();
    return 0;
}
int dsmi_get_aicpu_info(int device, dsmi_aicpu_info_stru *info) {
    EXPECT_TRUE(pinned);
    std::unique_lock<std::mutex> lock(probe->mutex);
    ++probe->cpu_reads;
    probe->changed.notify_all();
    info->curFreq = probe->hold_cpu_read ? 9999 : 1500;
    probe->changed.wait(lock, [] {
        return !probe->hold_cpu_read;
    });
    return device;
}
int dsmi_get_device_frequency(int device, int type, unsigned *mhz) {
    EXPECT_TRUE(pinned);
    if (device || type != 6) return -1;
    std::lock_guard<std::mutex> lock(probe->mutex);
    *mhz = 4000;
    ++probe->hbm_reads;
    probe->changed.notify_all();
    return 0;
}
}

TEST_F(DeviceFrequency, RetriesFailedAffinityOnNextExecution) {
    driver.fail_pin = true;
    begin();
    ASSERT_TRUE(driver.wait([&] {
        return driver.attempts >= 2;
    }));
    end();
    {
        std::lock_guard<std::mutex> lock(driver.mutex);
        EXPECT_EQ(driver.attempts, 2);
        EXPECT_EQ(driver.core_reads + driver.cpu_reads + driver.hbm_reads, 0);
        driver.fail_pin = false;
    }
    begin();
    // The next call on each thread follows publication of the previous read.
    ASSERT_TRUE(driver.wait([&] {
        return driver.core_reads >= 2 && driver.hbm_reads >= 2;
    }));
    const auto result = end();
    EXPECT_FALSE(result.aicore.empty());
    EXPECT_FALSE(result.aicpu.empty());
    EXPECT_FALSE(result.hbm.empty());
}

TEST_F(DeviceFrequency, ReusesPollersAndDiscardsSlowReadAcrossEnd) {
    driver.hold_cpu_read = true;
    begin();
    ASSERT_TRUE(driver.wait([&] {
        return driver.cpu_reads == 1 && driver.core_reads >= 2;
    }));
    const auto first = end();
    EXPECT_FALSE(first.aicore.empty());
    EXPECT_TRUE(first.aicpu.empty());
    EXPECT_TRUE(first.hbm.empty());

    begin();
    driver.release();
    ASSERT_TRUE(driver.wait([&] {
        return driver.hbm_reads >= 2;
    }));
    const auto second = end();
    prepare_frequency_sampling(0, 0);
    // Inspect the paused ring before any timestamp filtering can hide the old read.
    for (uint64_t i = 0; i < ring->cursor; ++i)
        EXPECT_NE(ring->samples[i].mhz, 9999u);
    ASSERT_FALSE(second.aicpu.empty());
    for (const auto &point : second.aicpu)
        EXPECT_EQ(point.mhz, 1500u);
    ASSERT_FALSE(second.hbm.empty());
    EXPECT_EQ(second.hbm.front().mhz, 4000u);
    EXPECT_EQ(driver.attempts, 2);
}

TEST_F(DeviceFrequency, IncludesIdleSamplesOnceInTheNextExecution) {
    begin();
    ASSERT_TRUE(driver.wait([&] {
        return driver.hbm_reads >= 2;
    }));
    ASSERT_FALSE(end().aicore.empty());
    const auto previous_end = queue.records[0].end_cycle;
    int target;
    {
        std::lock_guard<std::mutex> lock(driver.mutex);
        target = driver.hbm_reads + 3;
    }
    ASSERT_TRUE(driver.wait([&] {
        return driver.hbm_reads >= target;
    }));
    begin();
    const auto second = end();
    const auto start = queue.records[1].start_cycle;
    for (const auto *points : {&second.aicore, &second.aicpu, &second.hbm}) {
        ASSERT_FALSE(points->empty());
        EXPECT_GE(points->front().cycle, previous_end);
        EXPECT_LT(points->front().cycle, start);
    }
    EXPECT_EQ(driver.attempts, 2);
}
