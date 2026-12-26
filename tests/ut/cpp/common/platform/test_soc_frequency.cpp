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

TEST(SocFrequency, MapsLogicalDeviceAndJoinsOneHostPoller) {
    setenv("ASCEND_RT_VISIBLE_DEVICES", "4,5", 1);
    EXPECT_FALSE(start_host_frequency(2));
    bad_counter = true;
    auto sampler = start_host_frequency(1);
    ASSERT_TRUE(sampler);
    const auto limit = Clock::now() + 2s;
    while (!live_pollers.load() && Clock::now() < limit)
        std::this_thread::sleep_for(1ms);
    EXPECT_TRUE(sampler->window(0, UINT64_MAX).empty());
    bad_counter = false;
    std::vector<FrequencyPoint> points;
    do {
        std::this_thread::sleep_for(1ms);
        points = sampler->window(0, UINT64_MAX);
    } while (points.empty() && Clock::now() < limit);
    ASSERT_FALSE(points.empty());
    EXPECT_EQ(points.front().mhz, 1850u);
    EXPECT_EQ(live_pollers.load(), 1);
    sampler.reset();
    EXPECT_EQ(live_pollers.load(), 0);
    unsetenv("ASCEND_RT_VISIBLE_DEVICES");
}
}  // namespace
