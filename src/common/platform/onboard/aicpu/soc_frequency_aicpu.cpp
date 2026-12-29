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
#include "aicpu/soc_frequency_aicpu.h"

#include <atomic>
#include <sched.h>
#include <driver/ascend_hal_base.h>

#include "aicpu/dfx_execution_aicpu.h"
#include "aicpu/chip_swimlane_collector_aicpu.h"
#include "aicpu/platform_aicpu_affinity.h"
#include "common/frequency_ring.h"
#include "common/unified_log.h"

namespace {
using simpler::dfx::FrequencyRing;
constexpr auto feature = DfxExecutionFeature::ChipSwimlane;
constexpr uint64_t period = PLATFORM_PROF_SYS_CNT_FREQ * simpler::dfx::kFrequencyPeriodNs / 1'000'000'000;

// The gate publishes these before releasing any callback. Launches are serialized.
FrequencyRing *samples{};
int32_t sampler_cpu{};
std::atomic<int32_t> remaining{0};

int32_t skip(const char *reason) {
    LOG_INFO(
        "AI Core frequency seq=%llu skipped=%s",
        static_cast<unsigned long long>(simpler::dfx::device_execution::sequence()), reason
    );
    return -1;
}

void append(FrequencyRing &ring, uint64_t cycle, uint32_t mhz) {
    // Reserve before overwriting. A3 requires explicit writeback before D2H.
    const auto position = ring.cursor;
    __atomic_store_n(&ring.cursor, position + 1, __ATOMIC_RELAXED);
    cache_flush_range(&ring.cursor, sizeof(ring.cursor));
    wmb();
    auto &point = ring.samples[position % FrequencyRing::capacity];
    point = {cycle, mhz, 0};
    cache_flush_range(&point, sizeof(point));
}

}  // namespace

int32_t select_frequency_sampler(const int32_t *cpus, const int32_t *roles, int32_t count, int32_t active) {
    samples = nullptr;
    if (!simpler::dfx::device_execution::enabled(feature)) return -1;
    if (count <= active) return skip("no_dropped_callback");
    auto *base = reinterpret_cast<void *>(get_platform_chip_swimlane_base());
    if (!base) return skip("no_header");
    auto *header = get_chip_swimlane_header(base);
    cache_invalidate_range(&header->frequency_ring, sizeof(header->frequency_ring));
    auto *ring = reinterpret_cast<FrequencyRing *>(header->frequency_ring);
    if (!ring) return skip("no_ring");
    cache_invalidate_range(&ring->cpus, sizeof(ring->cpus));
    const auto slot = ring->cpus.sampler_index(cpus, roles, count);
    if (slot < 0) return skip("no_verified_idle_core");
    samples = ring;
    sampler_cpu = cpus[slot];
    remaining.store(active, std::memory_order_relaxed);
    return slot;
}

void finish_frequency_role(const AicpuEntryGateResult &entry) {
    if (entry.status != 0 || !samples) return;
    if (entry.execute) {
        remaining.fetch_sub(1, std::memory_order_release);
        return;
    }
    if (!entry.sampler) return;

    // Wait only for schedulers and the orchestrator. END itself waits for
    // every callback, including this one, so the cut is published before END.
    auto &ring = *samples;
    cache_invalidate_range(&ring.cursor, sizeof(ring.cursor));
    const auto begin = ring.cursor;
    uint64_t due = 0, queries = 0, peak = 0;
    while (remaining.load(std::memory_order_acquire) != 0) {
        const auto now = get_sys_cnt_aicpu();
        if (now < due) continue;
        if (sched_getcpu() != sampler_cpu || remaining.load(std::memory_order_acquire) == 0) break;
        uint32_t mhz = 0;
        int len = sizeof(mhz);
        const auto before = get_sys_cnt_aicpu();
        // The AICPU process addresses its own device as 0, including on nonzero Host devices.
        const int rc = halGetDeviceInfoByBuff(0, MODULE_TYPE_AICORE, INFO_TYPE_CURRENT_FREQ, &mhz, &len);
        const auto after = get_sys_cnt_aicpu();
        ++queries;
        if (after - before > peak) peak = after - before;
        if (rc == 0 && len == sizeof(mhz) && mhz) append(ring, before + (after - before) / 2, mhz);
        // Skip missed deadlines instead of issuing catch-up queries.
        due = now + period;
        if (after > due) due = after + period;
    }
    simpler::dfx::device_execution::set_feature_resource(feature, ring.seal(begin));
    LOG_INFO(
        "AI Core frequency seq=%llu cpu=%d queries=%llu points=%llu max_hal_ticks=%llu",
        static_cast<unsigned long long>(simpler::dfx::device_execution::sequence()), sampler_cpu,
        static_cast<unsigned long long>(queries), static_cast<unsigned long long>(ring.cursor - begin),
        static_cast<unsigned long long>(peak)
    );
}
