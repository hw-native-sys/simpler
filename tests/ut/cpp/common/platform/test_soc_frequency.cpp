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
#include "host/soc_frequency.h"

#include <gtest/gtest.h>

#include <cstdlib>
#include <cstring>
#include <thread>

#include "support/frequency_driver.h"

extern "C" {
void unified_log_warn(const char *, const char *, ...) {}
void unified_log_debug(const char *, const char *, ...) {}
}

namespace {
using namespace frequency_driver;
using namespace std::chrono_literals;
using namespace simpler::dfx;
using namespace simpler::dfx::frequency;

TEST(SocFrequency, SelectsFirstSpareCpuAndDefersCopyUntilExport) {
    struct Cpu {
        int32_t cpu_id;
    };
    const std::vector<Cpu> cpus{{5}, {7}, {3}};
    int copies = 0;
    auto copy = [&](void *dst, const void *src, size_t bytes) {
        ++copies;
        std::memcpy(dst, src, bytes);
        return 0;
    };
    const auto config = DeviceFrequencyConfig::for_spare_cpu(cpus, {5}, copy);
    EXPECT_EQ(config.cpu, 7);
    ASSERT_TRUE(config.copy);
    EXPECT_EQ(copies, 0);
    int output = 0;
    EXPECT_EQ(config.copy(&output, &config.cpu, sizeof(output)), 0);
    EXPECT_EQ(output, 7);
    EXPECT_EQ(copies, 1);

    const auto busy = DeviceFrequencyConfig::for_spare_cpu(cpus, {3, 5, 7}, copy);
    EXPECT_EQ(busy.cpu, -1);
    EXPECT_FALSE(busy.copy);
}

TEST(SocFrequency, DeviceHistoryWrapsAndIsolatesDelayedExports) {
    auto ring = std::make_unique<FrequencyRing>();
    ring->cursor = FrequencyRing::capacity - 1;
    const auto begin = ring->cursor;
    ring->push({100, 1650, FrequencySource::AiCore});
    ring->push({120, 1500, FrequencySource::AiCpu});
    ring->push({130, 4000, FrequencySource::Hbm});
    ring->push({140, 1850, FrequencySource::AiCore});
    const auto cut = ring->seal(begin);
    ring->push({150, 875, FrequencySource::AiCore});
    const auto copy = [](void *dst, const void *src, size_t bytes) {
        std::memcpy(dst, src, bytes);
        return 0;
    };
    auto window = read_device_frequency(ring.get(), 100, 140, cut, copy);
    ASSERT_EQ(window.aicore.size(), 1u);
    EXPECT_EQ(window.aicore.front().mhz, 1650u);
    ASSERT_EQ(window.aicpu.size(), 1u);
    EXPECT_EQ(window.aicpu.front().cycle, 120u);
    ASSERT_EQ(window.hbm.size(), 1u);
    EXPECT_EQ(window.hbm.front().mhz, 4000u);
    EXPECT_EQ(read_device_frequency(ring.get(), 100, 160, cut, copy).aicore.size(), 2u);
    EXPECT_TRUE(read_device_frequency(ring.get(), 100, 160, 0, copy).aicore.empty());
    ring->cursor += FrequencyRing::capacity;
    EXPECT_TRUE(read_device_frequency(ring.get(), 100, 160, cut, copy).aicore.empty());
}

TEST(SocFrequency, DeviceCopyFailureAndOverwrittenHistoryNeverPublishPartialResults) {
    auto ring = std::make_unique<FrequencyRing>();
    ring->cursor = 0;
    ring->push({100, 1650, FrequencySource::AiCore});
    auto cut = ring->seal(0);
    const auto fail_cursor = [](void *dst, const void *src, size_t bytes) {
        if (bytes == sizeof(uint64_t)) return -1;
        std::memcpy(dst, src, bytes);
        return 0;
    };
    auto failed = read_device_frequency(ring.get(), 0, 200, cut, fail_cursor);
    EXPECT_TRUE(failed.aicore.empty());
    EXPECT_EQ(failed.issue, FrequencyIssue::ReadFailed);
    const auto copy = [](void *dst, const void *src, size_t bytes) {
        std::memcpy(dst, src, bytes);
        return 0;
    };
    ring->cursor = FrequencyRing::capacity;
    ring->push({101, 1850, FrequencySource::AiCore});
    auto overwritten = read_device_frequency(ring.get(), 0, 200, cut, copy);
    EXPECT_TRUE(overwritten.aicore.empty());
    EXPECT_EQ(overwritten.issue, FrequencyIssue::Overwritten);
    auto retained = read_device_frequency(ring.get(), 0, 200, ring->seal(0), copy);
    ASSERT_EQ(retained.aicore.size(), 1u);
    EXPECT_EQ(retained.aicore.front().mhz, 1850u);
    EXPECT_TRUE(read_device_frequency(ring.get(), 0, 200, ring->seal(ring->cursor), copy).aicore.empty());
}

template <typename T>
History<T> history(std::initializer_list<T> entries) {
    History<T> result(entries.size() + 1);
    for (auto entry : entries)
        result.push(entry);
    return result;
}

TEST(SocFrequency, FullHistoryReplacesOldestAndPreservesChronologicalOrder) {
    History<Sample> samples(kCoreSamples);
    const Clock::time_point t{};
    for (size_t i = 0; i < kCoreSamples; ++i)
        ASSERT_FALSE(samples.push({t + i * 1us, 900}));
    ASSERT_TRUE(samples.push({t + kCoreSamples * 1us, 1850}));
    ASSERT_EQ(samples.size(), kCoreSamples);
    EXPECT_EQ(samples[0].time, t + 1us);
    const auto anchors = history<Anchor>({{t, 100}, {t + kCoreSamples * 1us, 100 + kCoreSamples}});
    std::vector<FrequencyPoint> points;
    append_points(anchors, samples, 100, 101 + kCoreSamples, points);
    ASSERT_EQ(points.size(), kCoreSamples);
    EXPECT_EQ(points.front().cycle, 101u);
    EXPECT_EQ(points.back().mhz, 1850u);
}

TEST(SocFrequency, InterpolatesAcrossAnchorsAndCutsHalfOpenWindow) {
    const Clock::time_point t{};
    const auto anchors = history<Anchor>({{t, 100}, {t + 1ms, 200}, {t + 2ms, 400}});
    const auto samples = history<Sample>(
        {{t - 1us, 1}, {t + 490us, 2}, {t + 500us, 3}, {t + 1ms, 4}, {t + 1250us, 5}, {t + 1500us, 6}, {t + 3ms, 7}}
    );
    std::vector<FrequencyPoint> points;
    append_points(anchors, samples, 150, 300, points);
    ASSERT_EQ(points.size(), 3u);
    EXPECT_EQ(points[0].cycle, 150u);
    EXPECT_EQ(points[0].mhz, 3u);
    EXPECT_EQ(points[1].cycle, 200u);
    EXPECT_EQ(points[2].cycle, 250u);
}

TEST(SocFrequency, RejectsMissingStaleAndBackwardAnchors) {
    const Clock::time_point t{};
    const auto samples = history<Sample>({{t + 1ms, 850}});
    std::vector<FrequencyPoint> points;
    append_points(history<Anchor>({}), samples, 0, 1000, points);
    append_points(history<Anchor>({{t, 100}}), samples, 0, 1000, points);
    append_points(history<Anchor>({{t, 100}, {t + 3s, 200}}), samples, 0, 1000, points);
    append_points(history<Anchor>({{t, 200}, {t + 2ms, 100}}), samples, 0, 1000, points);
    EXPECT_TRUE(points.empty());
}

TEST(SocFrequency, MapsLogicalDevicesSharesPollersAndJoinsOnLastRelease) {
    setenv("ASCEND_RT_VISIBLE_DEVICES", "4,5", 1);
    for (auto start : {start_a2a3_frequency, start_a5_frequency}) {
        EXPECT_FALSE(start(2));
        bad_counter = true;
        EXPECT_FALSE(start(1));
        bad_counter = false;
        EXPECT_EQ(live_pollers.load(), 0);
        auto first = start(1);
        ASSERT_TRUE(first);
        auto second = start(1);
        EXPECT_EQ(second, first);
        first.reset();
        const auto limit = Clock::now() + 2s;
        FrequencyWindow window;
        do {
            std::this_thread::sleep_for(1ms);
            window = second->window(0, UINT64_MAX);
        } while ((window.aicore.empty() || window.aicpu.empty() || window.hbm.empty()) && Clock::now() < limit);
        ASSERT_FALSE(window.aicore.empty());
        ASSERT_FALSE(window.aicpu.empty());
        ASSERT_FALSE(window.hbm.empty());
        EXPECT_EQ(window.aicore.front().mhz, 1850u);
        EXPECT_EQ(window.aicpu.front().mhz, 2000u);
        EXPECT_EQ(window.hbm.front().mhz, 1600u);
        EXPECT_EQ(live_pollers.load(), 3);
        second.reset();
        EXPECT_EQ(live_pollers.load(), 0);
    }
    unsetenv("ASCEND_RT_VISIBLE_DEVICES");
}
}  // namespace
