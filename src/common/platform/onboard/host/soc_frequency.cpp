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

#include <dlfcn.h>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>

#include "ascend_hal.h"
#include "common/acl_hal_device.h"
#include "common/unified_log.h"

namespace simpler::dfx {
namespace frequency {
void append_points(
    const History<Anchor> &anchors, const History<Sample> &samples, uint64_t start, uint64_t end,
    std::vector<FrequencyPoint> &points
) {
    using namespace std::chrono_literals;
    if (anchors.size() < 2 || start >= end) return;
    points.reserve(samples.size());
    size_t next = 1;
    for (size_t i = 0; i < samples.size(); ++i) {
        const auto &s = samples[i];
        while (next < anchors.size() && anchors[next].time < s.time)
            ++next;
        if (next == anchors.size()) break;
        const auto &left = anchors[next - 1];
        const auto &right = anchors[next];
        const auto span = right.time - left.time;
        if (s.time < left.time || span <= 0ns || span > 2s || right.cycle <= left.cycle) continue;
        const double fraction = double((s.time - left.time).count()) / double(span.count());
        const uint64_t cycle = left.cycle + static_cast<uint64_t>(fraction * (right.cycle - left.cycle) + 0.5);
        if (cycle >= start && cycle < end && (points.empty() || cycle > points.back().cycle))
            points.push_back({cycle, s.mhz});
    }
}

}  // namespace frequency

namespace {
using frequency::Anchor;
using frequency::Clock;
using frequency::History;
using frequency::Sample;
using namespace std::chrono_literals;

// Resolve both optional HAL queries once. Simulation does not link this file.
struct Driver {
    decltype(&halGetDeviceInfoByBuff) frequency{};
    decltype(&halGetDeviceInfo) counter{};

    Driver() {
        resolve(RTLD_DEFAULT);
        for (auto path : {"libascend_hal.so", "/usr/local/Ascend/driver/lib64/driver/libascend_hal.so"}) {
            if (frequency && counter) break;
            if (void *hal = dlopen(path, RTLD_LAZY | RTLD_LOCAL)) resolve(hal);
        }
    }

    void resolve(void *handle) {
        frequency = reinterpret_cast<decltype(frequency)>(dlsym(handle, "halGetDeviceInfoByBuff"));
        counter = reinterpret_cast<decltype(counter)>(dlsym(handle, "halGetDeviceInfo"));
    }
};

class Sampler final : public SocFrequency {
public:
    Sampler(const Driver &driver, int device) :
        driver_(driver),
        device_(device) {}

    void start() { poller_ = std::thread(&Sampler::poll, this); }

    ~Sampler() override {
        {
            std::lock_guard<std::mutex> lock(mu_);
            stop_ = true;
        }
        wake_.notify_one();
        if (poller_.joinable()) poller_.join();
    }

    std::vector<FrequencyPoint> window(uint64_t start, uint64_t end) noexcept override try {
        // Short runs may finish before the next periodic anchor.
        calibrate();
        std::vector<FrequencyPoint> points;
        std::lock_guard<std::mutex> lock(mu_);
        frequency::append_points(anchors_, samples_, start, end, points);
        return points;
    } catch (...) {
        return {};
    }

private:
    void poll() noexcept try {
        const auto period = std::chrono::nanoseconds(kPeriodNs);
        auto due = Clock::now();
        auto refresh = due;
        std::unique_lock<std::mutex> lock(mu_);
        while (!stop_) {
            lock.unlock();
            if (Clock::now() >= refresh) {
                calibrate();
                refresh = Clock::now() + 1s;
            }
            unsigned mhz = 0;
            int len = sizeof(mhz);
            const auto before = Clock::now();
            const int rc = driver_.frequency(device_, MODULE_TYPE_AICORE, INFO_TYPE_CURRENT_FREQ, &mhz, &len);
            const auto after = Clock::now();
            lock.lock();
            if (rc == 0 && len == sizeof(mhz) && mhz) samples_.push({before + (after - before) / 2, mhz});
            due += period;
            if (due < after) due = after;
            wake_.wait_until(lock, due, [this] {
                return stop_;
            });
        }
    } catch (...) {
        LOG_WARN("ChipSwimlane: AI Core frequency sampling stopped");
    }

    void calibrate() {
        std::lock_guard<std::mutex> serial(clock_mu_);
        Anchor best{};
        Clock::duration cost = 200us;
        for (int i = 0; i < 3; ++i) {
            int64_t tick = 0;
            const auto t0 = Clock::now();
            const int rc = driver_.counter(device_, MODULE_TYPE_SYSTEM, INFO_TYPE_SYS_COUNT, &tick);
            const auto elapsed = Clock::now() - t0;
            if (rc == 0 && tick > 0 && elapsed <= cost) {
                best = {t0 + elapsed / 2, tick};
                cost = elapsed;
            }
        }
        if (!best.cycle) return;
        std::lock_guard<std::mutex> lock(mu_);
        anchors_.push(best);
    }

    const Driver &driver_;
    const int device_;
    std::mutex mu_, clock_mu_;
    std::condition_variable wake_;
    bool stop_{false};
    std::thread poller_;
    History<Sample> samples_{frequency::kCoreSamples};
    History<Anchor> anchors_{frequency::kAnchors};
};

}  // namespace

std::unique_ptr<SocFrequency> start_host_frequency(int logical) noexcept try {
    const auto device = pto::try_acl_to_hal_device_id(logical, false);
    if (!device) return {};
    static const Driver driver;
    if (!driver.frequency || !driver.counter) return {};
    auto sampler = std::make_unique<Sampler>(driver, static_cast<int>(*device));
    sampler->start();
    return sampler;
} catch (...) {
    return {};
}

}  // namespace simpler::dfx
