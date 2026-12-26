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

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace simpler::dfx {

struct FrequencyPoint {
    uint64_t cycle;
    uint32_t mhz;
};

class SocFrequency {
public:
    static constexpr int64_t kPeriodNs = 1'000'000;
    using Factory = std::unique_ptr<SocFrequency> (*)(int device_id) noexcept;
    virtual ~SocFrequency() = default;
    virtual std::vector<FrequencyPoint> window(uint64_t start_cycle, uint64_t end_cycle) noexcept = 0;
};

std::unique_ptr<SocFrequency> start_host_frequency(int device_id) noexcept;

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

constexpr size_t kCoreSamples = 60'000'000'000LL / SocFrequency::kPeriodNs;
constexpr size_t kAnchors = 4096;
constexpr size_t kHistoryBytes = kCoreSamples * sizeof(Sample) + kAnchors * sizeof(Anchor);
constexpr size_t kWindowBytes = kCoreSamples * sizeof(FrequencyPoint);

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

}  // namespace simpler::dfx
