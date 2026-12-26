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
#include "soc_frequency.h"

#include <chrono>
#include <condition_variable>
#include <dlfcn.h>
#include <mutex>
#include <pthread.h>
#include <sched.h>

#include <driver/ascend_hal_base.h>
#include <driver/dsmi_common_interface.h>

#include "aicpu/device_time.h"
#include "aicpu/dfx_execution_aicpu.h"
#include "aicpu/platform_aicpu_affinity.h"
#include "common/chip_swimlane_profiling.h"
#include "common/unified_log.h"

namespace {
using simpler::dfx::FrequencyRing;
using simpler::dfx::FrequencySource;
using Clock = std::chrono::steady_clock;

// Keep DSMI loaded across invocations. Only the slow poller resolves or calls it.
struct Dsmi {
    void *handle = dlopen("libdrvdsmi.so", RTLD_NOW | RTLD_LOCAL);
    decltype(&dsmi_get_aicpu_info) cpu =
        handle ? reinterpret_cast<decltype(cpu)>(dlsym(handle, "dsmi_get_aicpu_info")) : nullptr;
    decltype(&dsmi_get_device_frequency) frequency =
        handle ? reinterpret_cast<decltype(frequency)>(dlsym(handle, "dsmi_get_device_frequency")) : nullptr;
    ~Dsmi() {
        if (handle) dlclose(handle);
    }
};

// The DSO and GM ring live until Chip shutdown. END seals a prefix without
// waiting for HAL/DSMI. Subsequent samples belong to the next execution.
struct Sampler {
    std::mutex mutex;
    std::condition_variable wake;
    FrequencyRing *ring{nullptr};
    uint64_t generation{0};
    uint64_t launch{0};
    uint64_t begin{0};
    int32_t cpu{-1};
    bool stopping{false};
    pthread_t threads[2]{};
    bool started[2]{};

    template <typename Query>
    bool sample(uint64_t epoch, FrequencySource source, Query query) {
        const auto before = get_sys_cnt_aicpu();
        const uint32_t mhz = query();
        const auto after = get_sys_cnt_aicpu();
        std::lock_guard<std::mutex> lock(mutex);
        if (!ring || epoch != generation) return false;
        if (mhz) ring->push({before + (after - before) / 2, mhz, source});
        return true;
    }

    bool pin() const {
        // pthread_create inherits the callback's mask. If it permits migration,
        // constrain only our own poller, never the runtime callback.
        cpu_set_t mask;
        CPU_ZERO(&mask);
        if (sched_getaffinity(0, sizeof(mask), &mask) != 0 || CPU_COUNT(&mask) != 1 || !CPU_ISSET(cpu, &mask)) {
            CPU_ZERO(&mask);
            CPU_SET(cpu, &mask);
            return sched_setaffinity(0, sizeof(mask), &mask) == 0;
        }
        return true;
    }

    void poll(bool slow) {
        const auto period =
            std::chrono::nanoseconds(slow ? simpler::dfx::kSlowFrequencyPeriodNs : simpler::dfx::kFrequencyPeriodNs);
        bool pinned = false;
        uint64_t last_attempt = 0;
        std::unique_lock<std::mutex> lock(mutex);
        while (!stopping) {
            wake.wait(lock, [this, pinned, last_attempt] {
                return stopping || (ring && (pinned || launch != last_attempt));
            });
            if (stopping) return;
            const auto epoch = generation;
            if (!pinned) {
                // END invalidates in-flight reads. Only a new BEGIN retries a failed bind.
                const bool first = last_attempt == 0;
                last_attempt = launch;
                lock.unlock();
                pinned = pin();
                if (!pinned && first) LOG_WARN("ChipSwimlane: cannot pin frequency poller to AICPU %d", cpu);
                lock.lock();
                if (!pinned) continue;
            }
            auto due = Clock::now();
            while (ring && generation == epoch) {
                lock.unlock();
                if (!slow) {
                    sample(epoch, FrequencySource::AiCore, [] {
                        unsigned mhz = 0;
                        int len = sizeof(mhz);
                        const auto rc =
                            halGetDeviceInfoByBuff(0, MODULE_TYPE_AICORE, INFO_TYPE_CURRENT_FREQ, &mhz, &len);
                        return rc == 0 && len == sizeof(mhz) ? mhz : 0u;
                    });
                } else {
                    static const Dsmi dsmi;
                    if (sample(epoch, FrequencySource::AiCpu, [] {
                            dsmi_aicpu_info_stru info{};
                            return dsmi.cpu && dsmi.cpu(0, &info) == 0 ? info.curFreq : 0u;
                        })) {
                        sample(epoch, FrequencySource::Hbm, [] {
                            unsigned mhz = 0;
                            constexpr int hbm = 6;
                            return dsmi.frequency && dsmi.frequency(0, hbm, &mhz) == 0 ? mhz : 0u;
                        });
                    }
                }
                lock.lock();
                due += period;
                const auto now = Clock::now();
                if (due <= now) due = now;
                else
                    wake.wait_until(lock, due, [this, epoch] {
                        return !ring || generation != epoch;
                    });
            }
        }
    }
};

Sampler sampler;

FrequencyRing *frequency_ring(uint64_t chip_swimlane_base) {
    if (!chip_swimlane_base || !simpler::dfx::device_execution::enabled(DfxExecutionFeature::ChipSwimlane))
        return nullptr;
    auto *header = get_chip_swimlane_header(reinterpret_cast<void *>(chip_swimlane_base));
    return reinterpret_cast<FrequencyRing *>(header->frequency_ring);
}
}  // namespace

void prepare_frequency_sampling(uint64_t chip_swimlane_base, int32_t callbacks) {
    auto *ring = frequency_ring(chip_swimlane_base);
    if (ring) ring->callback = platform_aicpu_spare_callback(callbacks, ring->cpu);
    if (!ring || ring->callback < 0) {
        std::lock_guard<std::mutex> lock(sampler.mutex);
        sampler.ring = nullptr;
    }
}

void try_begin_frequency_sampling(uint64_t chip_swimlane_base, int32_t callback_index) {
    auto *ring = frequency_ring(chip_swimlane_base);
    if (!ring || ring->callback != callback_index) return;
    std::lock_guard<std::mutex> lock(sampler.mutex);
    if (ring->cpu < 0 || ring->cpu >= CPU_SETSIZE || sched_getcpu() != ring->cpu) {
        sampler.ring = nullptr;
        return;
    }
    if (sampler.cpu != -1 && sampler.cpu != ring->cpu) return;
    if (sampler.cpu == -1) sampler.cpu = ring->cpu;
    sampler.stopping = false;
    for (int i = 0; i < 2; ++i) {
        if (sampler.started[i]) continue;
        auto entry = [](void *arg) -> void * {
            sampler.poll(arg != nullptr);
            return nullptr;
        };
        const int rc = pthread_create(&sampler.threads[i], nullptr, entry, i ? &sampler : nullptr);
        sampler.started[i] = rc == 0;
        if (rc) LOG_WARN("ChipSwimlane: failed to create frequency poller %d (%d)", i, rc);
    }
    if (sampler.ring != ring) {
        sampler.begin = ring->cursor;
        ++sampler.generation;
        sampler.ring = ring;
    }
    ++sampler.launch;
    sampler.wake.notify_all();
}

void end_frequency_sampling() {
    if (!simpler::dfx::device_execution::enabled(DfxExecutionFeature::ChipSwimlane)) return;
    std::lock_guard<std::mutex> lock(sampler.mutex);
    if (!sampler.ring) return;
    simpler::dfx::device_execution::set_feature_resource(
        DfxExecutionFeature::ChipSwimlane, sampler.ring->seal(sampler.begin)
    );
    sampler.begin = sampler.ring->cursor;
    ++sampler.generation;  // Discard queries still in flight without waking sleeping pollers.
}

void stop_frequency_sampling() {
    {
        std::lock_guard<std::mutex> lock(sampler.mutex);
        sampler.ring = nullptr;
        sampler.stopping = true;
        sampler.wake.notify_all();
    }
    for (int i = 0; i < 2; ++i) {
        if (sampler.started[i]) pthread_join(sampler.threads[i], nullptr);
        sampler.started[i] = false;
    }
    sampler.cpu = -1;
}
