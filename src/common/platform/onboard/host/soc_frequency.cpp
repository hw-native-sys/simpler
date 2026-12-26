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
#include <array>
#include <chrono>
#include <condition_variable>
#include <map>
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

enum class Source { AiCore, AiCpu, Hbm, Count };
constexpr size_t kSourceCount = static_cast<size_t>(Source::Count);

// dcmi_aicpu_info layout shared by the A3 and A5 driver APIs.
struct AiCpuInfo {
    unsigned max_freq;
    unsigned cur_freq;
    unsigned aicpu_num;
    unsigned util_rate[16];
};

// DCMI is installed with the driver and may be absent on build hosts.
struct Driver {
    using Init = int (*)();
    using Map = int (*)(int *, int *, unsigned);
    using Read = int (*)(int, int, int, unsigned *);
    using ReadV2 = int (*)(int, int, unsigned *);
    using ReadCpu = int (*)(int, int, AiCpuInfo *);
    using ReadCpuV2 = int (*)(int, AiCpuInfo *);
    Map map = nullptr;
    ReadCpu read_cpu = nullptr;
    ReadCpuV2 read_cpu_v2 = nullptr;
    Read read = nullptr;
    ReadV2 read_v2 = nullptr;
    decltype(&halGetDeviceInfo) info = nullptr;

    explicit Driver(bool v2) {
        void *dcmi = dlopen("libdcmi.so", RTLD_LAZY | RTLD_LOCAL);
        if (!dcmi) return;
        auto init = reinterpret_cast<Init>(dlsym(dcmi, v2 ? "dcmiv2_init" : "dcmi_init"));
        if (!init || init() != 0) return;
        if (v2) {
            read_cpu_v2 = reinterpret_cast<ReadCpuV2>(dlsym(dcmi, "dcmiv2_get_device_aicpu_info"));
            read_v2 = reinterpret_cast<ReadV2>(dlsym(dcmi, "dcmiv2_get_device_frequency"));
        } else {
            map = reinterpret_cast<Map>(dlsym(dcmi, "dcmi_get_card_id_device_id_from_logicid"));
            if (!map) return;
            read_cpu = reinterpret_cast<ReadCpu>(dlsym(dcmi, "dcmi_get_device_aicpu_info"));
            read = reinterpret_cast<Read>(dlsym(dcmi, "dcmi_get_device_frequency"));
        }
        // Use a private HAL handle. A missing counter disables only this sampler.
        info = reinterpret_cast<decltype(info)>(dlsym(RTLD_DEFAULT, "halGetDeviceInfo"));
        for (auto path : {"libascend_hal.so", "/usr/local/Ascend/driver/lib64/driver/libascend_hal.so"}) {
            if (info) break;
            if (void *hal = dlopen(path, RTLD_LAZY | RTLD_LOCAL)) {
                info = reinterpret_cast<decltype(info)>(dlsym(hal, "halGetDeviceInfo"));
            }
        }
    }

    unsigned frequency(Source source, int device, int card, int chip) const {
        if (source == Source::AiCpu) {
            AiCpuInfo cpu{};
            if (!read_cpu && !read_cpu_v2) return 0;
            const int rc = read_cpu_v2 ? read_cpu_v2(device, &cpu) : read_cpu(card, chip, &cpu);
            return rc == 0 ? cpu.cur_freq : 0;
        }
        constexpr int kAiCoreCurrent = 7;  // DCMI_FREQ_AICORE_CURRENT_
        constexpr int kHbm = 6;            // DCMI_FREQ_HBM
        const int type = source == Source::AiCore ? kAiCoreCurrent : kHbm;
        unsigned mhz = 0;
        if (!read && !read_v2) return 0;
        const int rc = read_v2 ? read_v2(device, type, &mhz) : read(card, chip, type, &mhz);
        return rc == 0 ? mhz : 0;
    }
};

class Sampler final : public SocFrequency {
public:
    Sampler(const Driver &driver, int device) :
        driver_(driver),
        device_(device) {}

    bool start() {
        const bool has_frequency = driver_.read || driver_.read_v2;
        const bool has_cpu = driver_.read_cpu || driver_.read_cpu_v2;
        if (!driver_.info || (!has_frequency && !has_cpu)) return false;
        if (driver_.map && driver_.map(&card_, &chip_, device_) != 0) return false;
        if (!calibrate()) return false;
        // Independent reads keep a slow HDC call from delaying the other sources.
        if (has_frequency) {
            pollers_.emplace_back(&Sampler::poll, this, Source::AiCore, false);
            pollers_.emplace_back(&Sampler::poll, this, Source::Hbm, !has_cpu);
        }
        if (has_cpu) pollers_.emplace_back(&Sampler::poll, this, Source::AiCpu, true);
        return true;
    }

    ~Sampler() override {
        {
            std::lock_guard<std::mutex> lock(mu_);
            stop_ = true;
        }
        wake_.notify_all();
        for (auto &poller : pollers_) {
            if (poller.joinable()) poller.join();
        }
    }

    FrequencyWindow window(uint64_t start, uint64_t end, uint64_t) noexcept override try {
        // Short executions may end before the next periodic clock reading.
        calibrate();
        FrequencyWindow result;
        std::lock_guard<std::mutex> lock(mu_);
        if (anchors_.size() < 2) return {};
        if (wrapped_ && static_cast<uint64_t>(anchors_[1].cycle) >= start)
            LOG_WARN("ChipSwimlane: SoC frequency history truncated");
        frequency::append_points(anchors_, samples_[static_cast<size_t>(Source::AiCore)], start, end, result.aicore);
        frequency::append_points(anchors_, samples_[static_cast<size_t>(Source::AiCpu)], start, end, result.aicpu);
        frequency::append_points(anchors_, samples_[static_cast<size_t>(Source::Hbm)], start, end, result.hbm);
        return result;
    } catch (...) {
        return {{}, {}, {}, FrequencyIssue::ReadFailed};
    }

private:
    static constexpr auto period_for(Source source) {
        return std::chrono::nanoseconds(source == Source::AiCore ? kPeriodNs : kSlowPeriodNs);
    }

    void poll(Source source, bool refresh_clock) noexcept try {
        const auto period = period_for(source);
        auto due = Clock::now();
        auto refresh = due + 1s;
        std::unique_lock<std::mutex> lock(mu_);
        while (!stop_) {
            lock.unlock();
            sample(source);
            if (refresh_clock && Clock::now() >= refresh) {
                calibrate();
                refresh = Clock::now() + 1s;
            }
            lock.lock();
            // Resume immediately after an overrun and pace subsequent reads from there.
            due += period;
            const auto now = Clock::now();
            if (due <= now) {
                due = now;
                continue;
            }
            wake_.wait_until(lock, due, [this] {
                return stop_;
            });
        }
    } catch (...) {
        LOG_WARN("ChipSwimlane: frequency sampling stopped");
    }

    void sample(Source source) {
        const auto t0 = Clock::now();
        const unsigned value = driver_.frequency(source, device_, card_, chip_);
        const auto time = t0 + (Clock::now() - t0) / 2;
        if (!value) return;
        std::lock_guard<std::mutex> lock(mu_);
        auto &samples = samples_[static_cast<size_t>(source)];
        if (samples.push({time, value})) wrapped_ = true;
    }

    bool calibrate() {
        std::lock_guard<std::mutex> serial(clock_mu_);
        Anchor best{};
        Clock::duration cost = 200us;
        for (int i = 0; i < 3; ++i) {
            int64_t tick = 0;
            const auto t0 = Clock::now();
            const int rc = driver_.info(device_, MODULE_TYPE_SYSTEM, INFO_TYPE_SYS_COUNT, &tick);
            const auto elapsed = Clock::now() - t0;
            if (rc == 0 && tick > 0 && elapsed <= cost) {
                best = {t0 + elapsed / 2, tick};
                cost = elapsed;
            }
        }
        if (!best.cycle) return false;
        std::lock_guard<std::mutex> lock(mu_);
        if (anchors_.push(best)) wrapped_ = true;
        // Retain the anchor before the shared history, including in-flight slow reads.
        while (anchors_.size() > 2 && anchors_[1].time < best.time - 60s) {
            anchors_.pop_front();
            wrapped_ = true;
        }
        return true;
    }

    const Driver &driver_;
    int device_, card_ = -1, chip_ = -1;
    std::mutex mu_, clock_mu_;
    std::condition_variable wake_;
    bool stop_ = false;
    std::vector<std::thread> pollers_;
    bool wrapped_ = false;
    std::array<History<Sample>, kSourceCount> samples_{
        History<Sample>(frequency::kCoreSamples), History<Sample>(frequency::kSlowSamples),
        History<Sample>(frequency::kSlowSamples)
    };
    History<Anchor> anchors_{frequency::kAnchors};
};

template <bool V2>
std::shared_ptr<SocFrequency> acquire(int logical) noexcept try {
    const auto device = pto::try_acl_to_hal_device_id(logical, false);
    if (!device) return {};
    static const Driver driver(V2);
    static std::mutex mu;
    static std::map<int, std::weak_ptr<Sampler>> devices;
    std::lock_guard<std::mutex> lock(mu);
    auto &slot = devices[static_cast<int>(*device)];
    if (auto active = slot.lock()) return active;
    auto sampler = std::make_shared<Sampler>(driver, static_cast<int>(*device));
    if (!sampler->start()) return {};
    slot = sampler;
    return sampler;
} catch (...) {
    return {};
}

}  // namespace

std::shared_ptr<SocFrequency> start_a2a3_frequency(int device_id) noexcept { return acquire<false>(device_id); }
std::shared_ptr<SocFrequency> start_a5_frequency(int device_id) noexcept { return acquire<true>(device_id); }

}  // namespace simpler::dfx
