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

#include <gtest/gtest.h>
#include <cstring>
#include <future>
#include <memory>
#include <thread>

#include "driver/ascend_hal_base.h"
#include "aicpu/dfx_execution_aicpu.h"
#include "aicpu/chip_swimlane_collector_aicpu.h"
#include "aicpu/device_run_result_base_aicpu.h"
#include "aicpu/native_invocation_entry.h"
#include "aicpu/soc_frequency_aicpu.h"
#include "host/soc_frequency.h"

namespace {
using namespace simpler::dfx;
constexpr auto feature = DfxExecutionFeature::ChipSwimlane;
constexpr auto period = PLATFORM_PROF_SYS_CNT_FREQ / 1000;
constexpr int32_t cpus[] = {3, 4, 5};
constexpr int32_t roles[] = {0, 1, -1};
constexpr AicpuEntryGateResult scheduler{0, 0, true};
constexpr AicpuEntryGateResult orchestrator{1, 0, true};
constexpr AicpuEntryGateResult sampler{2, 0, false, true};

struct BlockedQuery {
    std::promise<void> entered;
    std::promise<void> release;
};

struct Probe {
    BlockedQuery *blocked{};
    uint64_t base{};
    uint64_t cycle{};
    int cpu{5};
    int queries{};
    int error{};
    uint64_t latency{};
};
Probe driver;

class DeviceFrequency : public testing::Test {
protected:
    DfxExecutionEndQueue queue{};
    ChipSwimlaneDataHeader header{};
    std::unique_ptr<FrequencyRing> ring = std::make_unique<FrequencyRing>();

    void SetUp() override {
        driver = {};
        driver.base = reinterpret_cast<uint64_t>(&header);
        header.frequency_ring = reinterpret_cast<uint64_t>(ring.get());
        for (const int cpu : cpus)
            ring->cpus.add(cpu, cpu);
    }

    void begin() {
        ASSERT_EQ(device_execution::begin(reinterpret_cast<uint64_t>(&queue), 1, dfx_feature_bit(feature)), 0);
    }

    std::vector<FrequencyPoint> end() {
        finish_dfx_execution_aicpu(0);
        const auto &record = queue.records[queue.tail - 1];
        FrequencyReader reader{ring.get(), [](void *dst, const void *src, size_t bytes) {
                                   std::memcpy(dst, src, bytes);
                                   return 0;
                               }};
        return reader.window(dfx_feature_end(record, feature).resource, record.end_cycle);
    }

    void TearDown() override {
        if (device_execution::current.queue) finish_dfx_execution_aicpu(-1);
    }
};
}  // namespace

extern "C" uint64_t get_platform_chip_swimlane_base() { return driver.base; }
extern "C" int __wrap_sched_getcpu() { return driver.cpu; }
extern "C" uint64_t __wrap__Z17get_sys_cnt_aicpuv() { return driver.cycle += period / 10; }

extern "C" int halGetDeviceInfoByBuff(uint32_t device, int32_t module, int32_t info, void *out, int32_t *bytes) {
    EXPECT_EQ(device, 0u);
    EXPECT_EQ(module, MODULE_TYPE_AICORE);
    EXPECT_EQ(info, INFO_TYPE_CURRENT_FREQ);
    EXPECT_EQ(*bytes, sizeof(uint32_t));
    *static_cast<uint32_t *>(out) = 1650;
    driver.cycle += driver.latency;
    // Finish a different executor during each read. The second query is
    // already in flight when the final executor exits.
    ++driver.queries;
    if (driver.blocked) {
        driver.blocked->entered.set_value();
        driver.blocked->release.get_future().wait();
        return -1;
    }
    switch (driver.queries) {
    case 1:
        finish_frequency_role(scheduler);
        break;
    case 2:
        finish_frequency_role(orchestrator);
        break;
    default:
        ADD_FAILURE() << "HAL query after all executors finished";
        driver.cpu = -1;
    }
    return driver.error;
}

TEST_F(DeviceFrequency, BlockedHalHoldsNativeCompletionAndPreservesExecutorFailure) {
    begin();
    ASSERT_EQ(select_frequency_sampler(cpus, roles, 3, 2), 2);
    ASSERT_EQ(aicpu_begin_native_invocation(3, 0), 0);
    NativeInvocationEntry invocation{3, 0, nullptr, nullptr, aicpu_finish_native_invocation};
    invocation.finish_dfx = finish_dfx_execution_aicpu;
    auto complete = [&](AicpuEntryGateResult role, int status) {
        return invocation.complete(
            role,
            [status] {
                return status;
            },
            [] {},
            [role] {
                finish_frequency_role(role);
                return 0;
            }
        );
    };
    BlockedQuery blocked;
    driver.blocked = &blocked;
    int result = 0;
    std::thread worker([&] {
        result = complete(sampler, 0);
        if (!driver.queries) blocked.entered.set_value();
    });
    blocked.entered.get_future().wait();
    EXPECT_EQ(driver.queries, 1);
    EXPECT_EQ(complete(scheduler, -12), 0);
    EXPECT_EQ(complete(orchestrator, 0), 0);
    // Both executors have contributed. Only releasing HAL lets the last
    // callback publish the error and END. No elapsed-time inference.
    EXPECT_EQ(queue.tail, 0u);
    blocked.release.set_value();
    worker.join();
    EXPECT_EQ(result, -12);
    EXPECT_EQ(queue.tail, 1u);
    EXPECT_EQ(queue.records[0].status, -12);
    EXPECT_EQ(dfx_feature_end(queue.records[0], feature).resource, 0u);
}

TEST_F(DeviceFrequency, SamplesUntilBothExecutorsFinishAndReselectsForTheNextLaunch) {
    begin();
    ASSERT_EQ(select_frequency_sampler(cpus, roles, 3, 2), 2);
    finish_frequency_role({3, 0, false});
    finish_frequency_role(sampler);
    const auto first = end();
    ASSERT_EQ(first.size(), 2u);
    EXPECT_EQ(first[0].mhz, 1650u);
    EXPECT_EQ(first[0].cycle, 3 * period / 10 + period / 20);
    EXPECT_EQ(first[1].cycle - first[0].cycle, period);
    EXPECT_LT(first[1].cycle, queue.records[0].end_cycle);

    driver.cycle += 10000 * period;
    driver.queries = 0;
    driver.cpu = 3;
    begin();
    const int32_t moved[] = {5, 4, 3};
    ASSERT_EQ(select_frequency_sampler(moved, roles, 3, 2), 2);
    finish_frequency_role(sampler);
    const auto next = end();
    ASSERT_EQ(next.size(), 2u);
    EXPECT_GE(next[0].cycle, queue.records[1].start_cycle);
    EXPECT_EQ(ring->cursor, 4u);
}

TEST_F(DeviceFrequency, SkipsMissedDeadlinesAndDropsFailedReads) {
    driver.latency = 2 * period;
    begin();
    ASSERT_EQ(select_frequency_sampler(cpus, roles, 3, 2), 2);
    finish_frequency_role(sampler);
    const auto points = end();
    ASSERT_EQ(points.size(), 2u);
    EXPECT_GE(points[1].cycle - points[0].cycle, 3 * period);

    driver.queries = 0;
    driver.error = -1;
    begin();
    ASSERT_EQ(select_frequency_sampler(cpus, roles, 3, 2), 2);
    finish_frequency_role(sampler);
    EXPECT_TRUE(end().empty());
    EXPECT_EQ(driver.queries, 2);
    EXPECT_EQ(ring->cursor, 2u);
}

TEST_F(DeviceFrequency, SkipsDisabledMissingRingAndFullyOccupiedLaunches) {
    EXPECT_EQ(select_frequency_sampler(cpus, roles, 3, 2), -1);
    begin();
    EXPECT_EQ(select_frequency_sampler(cpus, roles, 2, 2), -1);
    header.frequency_ring = 0;
    EXPECT_EQ(select_frequency_sampler(cpus, roles, 3, 2), -1);
    driver.base = 0;
    EXPECT_EQ(select_frequency_sampler(cpus, roles, 3, 2), -1);
    EXPECT_TRUE(end().empty());
}

TEST_F(DeviceFrequency, NoQueryAfterMigrationRejectionOrEarlyCompletion) {
    begin();
    ASSERT_EQ(select_frequency_sampler(cpus, roles, 3, 2), 2);
    driver.cpu = 4;
    finish_frequency_role(sampler);
    finish_frequency_role(scheduler);
    finish_frequency_role(orchestrator);
    EXPECT_TRUE(end().empty());
    driver.cpu = 5;
    begin();
    ASSERT_EQ(select_frequency_sampler(cpus, roles, 3, 2), 2);
    finish_frequency_role({2, -1, false, false});
    finish_frequency_role(orchestrator);
    finish_frequency_role(scheduler);
    finish_frequency_role(sampler);
    EXPECT_TRUE(end().empty());
    EXPECT_EQ(driver.queries, 0);
}

TEST(DeviceFrequencyReader, FailedAddressUploadLeavesSamplingDisabled) {
    auto ring = std::make_unique<FrequencyRing>();
    FrequencyExport sampling;
    sampling.open = [&] {
        return FrequencyReader{ring.get(), {}};
    };
    uint64_t address = 0;
    bool attempted = false;
    sampling.bind(
        address,
        [&](void *dst, const void *src, size_t size) {
            attempted = true;
            EXPECT_EQ(dst, &address);
            EXPECT_EQ(size, sizeof(address));
            EXPECT_EQ(*static_cast<const uint64_t *>(src), reinterpret_cast<uint64_t>(ring.get()));
            return -1;
        },
        0
    );
    EXPECT_TRUE(attempted);
    EXPECT_EQ(address, 0u);
    EXPECT_EQ(sampling.reader.ring, nullptr);
}

TEST(DeviceFrequencyReader, WrapsInOrderAndKeepsTheUnmodifiedSuffix) {
    auto ring = std::make_unique<FrequencyRing>();
    ring->cursor = FrequencyRing::capacity + 1;
    ring->samples[FrequencyRing::capacity - 1] = {100, 800};
    ring->samples[0] = {200, 1850};
    const auto cut = ring->seal(FrequencyRing::capacity - 1);
    FrequencyReader reader{ring.get(), [](void *dst, const void *src, size_t bytes) {
                               std::memcpy(dst, src, bytes);
                               return 0;
                           }};
    const auto points = reader.window(cut, 300);
    ASSERT_EQ(points.size(), 2u);
    EXPECT_EQ(points[0].mhz, 800u);
    EXPECT_EQ(points[1].mhz, 1850u);
    // Model a slow writer. Only the first of the two slots was overwritten.
    ring->cursor += FrequencyRing::capacity - 1;
    ring->samples[FrequencyRing::capacity - 1] = {500, 999, 0};
    uint64_t lost = 0;
    const auto remaining = reader.window(cut, 300, &lost);
    ASSERT_EQ(remaining.size(), 1u);
    EXPECT_EQ(remaining[0].mhz, 1850u);
    EXPECT_EQ(lost, 1u);
    ++ring->cursor;
    EXPECT_TRUE(reader.window(cut, 300, &lost).empty());
    EXPECT_EQ(lost, 2u);
    ring->cursor = FrequencyRing::capacity + 1;

    reader.copy = [](void *, const void *, size_t) {
        return -1;
    };
    EXPECT_TRUE(reader.window(cut, 300).empty());
}

TEST(DeviceFrequencyReader, LongLaunchAndCursorWrapKeepOnlyTheLatestRing) {
    auto ring = std::make_unique<FrequencyRing>();
    ring->cursor = (1ULL << 32) + 5;
    for (uint64_t i = 0; i < FrequencyRing::capacity; ++i)
        ring->samples[(i + 5) % FrequencyRing::capacity] = {100 + i, 800, 0};
    FrequencyReader reader{ring.get(), [](void *dst, const void *src, size_t bytes) {
                               std::memcpy(dst, src, bytes);
                               return 0;
                           }};
    uint64_t lost = 0;
    const uint64_t cut = ring->seal(ring->cursor - FrequencyRing::capacity - 7);
    const auto points = reader.window(cut, UINT64_MAX, &lost);
    ASSERT_EQ(points.size(), FrequencyRing::capacity);
    EXPECT_EQ(points.front().cycle, 100u);
    EXPECT_EQ(points.back().cycle, 99 + FrequencyRing::capacity);
    EXPECT_EQ(lost, 7u);
}

TEST(FrequencyCpus, ExcludesOccupiedPhysicalCoresAndRejectsUnknownPlacement) {
    FrequencyCpus pool{};
    pool.add(3, 1);
    pool.add(4, 1);
    pool.add(8, 2);
    pool.add(11, 3);
    const int32_t actual[] = {3, 4, 8, 8};
    const int32_t roles[] = {0, -1, -1, 1};
    // Core 3 is free, but there is no callback there. The other dropped
    // callbacks share a physical core with an executor or its SMT sibling.
    EXPECT_EQ(pool.sampler_index(actual, roles, 4), -1);
    EXPECT_EQ(pool.sampler_index(actual, roles, 3), 2);
    const int32_t spare[] = {3, 4, 11, 8};
    EXPECT_EQ(pool.sampler_index(spare, roles, 4), 2);
    const int32_t unknown[] = {-1, 4, 11, 8};
    EXPECT_EQ(pool.sampler_index(unknown, roles, 4), -1);
}
