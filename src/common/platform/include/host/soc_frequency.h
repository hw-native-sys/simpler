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

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <utility>
#include <vector>

#include "common/chip_swimlane_profiling.h"

namespace simpler::dfx {

// A5 owns the context and capture mode needed for synchronous GM reads on the writer.
struct DeviceFrequencyConfig {
    int cpu{-1};
    using Copy = std::function<int(void *, const void *, size_t)>;
    Copy copy;
    // The A5 runner retains this allocation across collector rebuilds.
    FrequencyRing **chip_ring{nullptr};

    template <typename LogicalCpu>
    static DeviceFrequencyConfig
    for_spare_cpu(const std::vector<LogicalCpu> &schedulable, const std::vector<int32_t> &active, Copy copy) {
        for (const auto &cpu : schedulable) {
            if (std::find(active.begin(), active.end(), cpu.cpu_id) == active.end())
                return {cpu.cpu_id, std::move(copy)};
        }
        return {};
    }
};

struct FrequencyPoint {
    uint64_t cycle;
    uint32_t mhz;
};

enum class FrequencyIssue { None, ReadFailed, Overwritten };

struct FrequencyWindow {
    std::vector<FrequencyPoint> aicore;
    std::vector<FrequencyPoint> aicpu;
    std::vector<FrequencyPoint> hbm;
    FrequencyIssue issue{FrequencyIssue::None};
};

// A recording owns a reference until its last execution is published. Overlapping
// recordings on the same device share the observation stream, never the window.
class SocFrequency {
public:
    static constexpr int64_t kPeriodNs = kFrequencyPeriodNs;
    static constexpr int64_t kSlowPeriodNs = kSlowFrequencyPeriodNs;
    using Factory = std::shared_ptr<SocFrequency> (*)(int device_id) noexcept;
    virtual ~SocFrequency() = default;
    virtual FrequencyWindow window(uint64_t start_cycle, uint64_t end_cycle, uint64_t resource = 0) noexcept = 0;
};

std::shared_ptr<SocFrequency> start_a2a3_frequency(int device_id) noexcept;
std::shared_ptr<SocFrequency> start_a5_frequency(int device_id) noexcept;

namespace frequency {
using Clock = std::chrono::steady_clock;

struct Anchor {
    Clock::time_point time;
    int64_t cycle;
};
struct Sample {
    Clock::time_point time;
    unsigned mhz;
};

constexpr size_t kCoreSamples = 60'000'000'000LL / kFrequencyPeriodNs;
constexpr size_t kSlowSamples = 60'000'000'000LL / kSlowFrequencyPeriodNs;
constexpr size_t kAnchors = 4096;
constexpr size_t kSampleCount = kCoreSamples + 2 * kSlowSamples;
constexpr size_t kHistoryBytes = kSampleCount * sizeof(Sample) + kAnchors * sizeof(Anchor);
constexpr size_t kDeviceWindowBytes = FrequencyRing::capacity * (sizeof(DeviceFrequencyPoint) + sizeof(FrequencyPoint));
constexpr size_t kWindowBytes = std::max(kDeviceWindowBytes, kSampleCount * sizeof(FrequencyPoint));

// Fixed storage keeps the history reservation valid even while replacing the oldest entry.
template <typename T>
class History {
public:
    explicit History(size_t capacity) :
        entries_(capacity) {}
    size_t size() const { return size_; }
    const T &operator[](size_t index) const { return entries_[(first_ + index) % entries_.size()]; }
    void pop_front() {
        first_ = (first_ + 1) % entries_.size();
        --size_;
    }
    bool push(T entry) {
        const bool full = size_ == entries_.size();
        if (entries_.empty()) return false;
        if (full) pop_front();
        entries_[(first_ + size_) % entries_.size()] = entry;
        ++size_;
        return full;
    }

private:
    std::vector<T> entries_;
    size_t first_{0};
    size_t size_{0};
};

void append_points(
    const History<Anchor> &anchors, const History<Sample> &samples, uint64_t start, uint64_t end,
    std::vector<FrequencyPoint> &points
);
}  // namespace frequency

template <typename Copy>
FrequencyWindow
read_device_frequency(const FrequencyRing *ring, uint64_t start, uint64_t end, uint64_t cut, Copy copy) {
    const uint64_t limit = cut >> FrequencyRing::count_bits;
    const uint64_t count = cut & ((1ULL << FrequencyRing::count_bits) - 1);
    if (!count || count > FrequencyRing::capacity || count > limit || start >= end) return {};
    const uint64_t begin = limit - count;
    std::vector<DeviceFrequencyPoint> points(count);
    for (uint64_t i = 0; i < count;) {
        const auto offset = (begin + i) % FrequencyRing::capacity;
        const auto n = std::min(count - i, FrequencyRing::capacity - offset);
        if (copy(points.data() + i, ring->samples + offset, n * sizeof(DeviceFrequencyPoint)) != 0)
            return {{}, {}, {}, FrequencyIssue::ReadFailed};
        i += n;
    }
    // Publication may trail many executions. Reject a copy raced by a lap.
    uint64_t cursor = 0;
    if (copy(&cursor, &ring->cursor, sizeof(cursor)) != 0 || cursor < limit)
        return {{}, {}, {}, FrequencyIssue::ReadFailed};
    if (cursor - begin > FrequencyRing::capacity) return {{}, {}, {}, FrequencyIssue::Overwritten};
    // Allocate each output once. Geometric vector growth could exceed the writer reservation.
    size_t core = 0, cpu = 0, hbm = 0;
    for (const auto &point : points) {
        switch (point.source) {
        case FrequencySource::AiCore:
            ++core;
            break;
        case FrequencySource::AiCpu:
            ++cpu;
            break;
        case FrequencySource::Hbm:
            ++hbm;
            break;
        }
    }
    FrequencyWindow result;
    result.aicore.reserve(core);
    result.aicpu.reserve(cpu);
    result.hbm.reserve(hbm);
    for (const auto &point : points) {
        // The sealed range starts at the preceding END, including idle time.
        if (!point.mhz || !point.cycle || point.cycle >= end) continue;
        FrequencyPoint sample{point.cycle, point.mhz};
        switch (point.source) {
        case FrequencySource::AiCore:
            result.aicore.push_back(sample);
            break;
        case FrequencySource::AiCpu:
            result.aicpu.push_back(sample);
            break;
        case FrequencySource::Hbm:
            result.hbm.push_back(sample);
            break;
        }
    }
    return result;
}

}  // namespace simpler::dfx
