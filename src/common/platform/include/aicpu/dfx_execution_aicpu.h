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

#include <atomic>

#include "aicpu/cache_maintenance.h"
#include "aicpu/profiler_device_engine.h"
#include "common/dfx_execution.h"
#include "common/memory_barrier.h"
#include "common/platform_config.h"

extern "C" int32_t
configure_dfx_execution_aicpu(uint64_t control_addr, uint64_t recording_key, uint32_t enabled_features);

namespace simpler::dfx::device_execution {

struct Execution {
    DfxExecutionEndQueue *queue{};
    uint64_t sequence{};
    uint64_t recording_key{};
    uint64_t start_cycle{};
    uint32_t enabled_features{};
};

struct FeatureCounters {
    std::atomic<uint64_t> published_buffers{0};
    std::atomic<uint64_t> dropped_records{0};
    std::atomic<uint64_t> resource{0};
    std::atomic<int32_t> status{0};
};

// The native entry gate has one initializer and the native completion cohort
// has one final publisher. Both belong to the same serialized execution domain.
inline __attribute__((visibility("hidden"))) Execution current;
inline __attribute__((visibility("hidden"))) FeatureCounters counters[DFX_EXECUTION_FEATURE_COUNT];

inline void fail(DfxExecutionEndQueue &queue) {
    queue.failed = 1;
    wmb();
    cache_flush_range(const_cast<const uint32_t *>(&queue.failed), sizeof(queue.failed));
}

inline int32_t begin(uint64_t control_addr, uint64_t recording_key, uint32_t enabled_features) {
    if (current.queue != nullptr) {
        fail(*current.queue);
        return -1;
    }
    if (control_addr == 0) return recording_key == 0 ? 0 : -1;
    auto &queue = *reinterpret_cast<DfxExecutionEndQueue *>(control_addr);
    cache_invalidate_range(const_cast<const uint64_t *>(&queue.tail), 64);
    rmb();
    if (queue.failed != 0) return -1;
    if (recording_key == 0 || enabled_features == 0 || (enabled_features & ~DFX_EXECUTION_FEATURE_MASK) != 0) {
        fail(queue);
        return -1;
    }
    const uint64_t tail = queue.tail;
    const uint64_t start = get_sys_cnt_aicpu();
    do {
        cache_invalidate_range(const_cast<const uint64_t *>(&queue.head), sizeof(queue.head));
        rmb();
        const uint64_t head = queue.head;
        if (head > tail || tail == UINT64_MAX) break;
        if (tail - head < DFX_EXECUTION_END_CAPACITY) {
            for (auto &feature : counters) {
                feature.published_buffers.store(0, std::memory_order_relaxed);
                feature.dropped_records.store(0, std::memory_order_relaxed);
                feature.resource.store(0, std::memory_order_relaxed);
                feature.status.store(0, std::memory_order_relaxed);
            }
            current = {&queue, tail + 1, recording_key, start, enabled_features};
            return 0;
        }
        SPIN_WAIT_HINT();
    } while (get_sys_cnt_aicpu() - start < PLATFORM_DFX_BACKPRESSURE_TIMEOUT_CYCLES);
    fail(queue);
    return -1;
}

inline uint64_t sequence() { return current.sequence; }
inline uint64_t recording_key() { return current.recording_key; }

inline bool enabled(DfxExecutionFeature feature) { return (current.enabled_features & dfx_feature_bit(feature)) != 0; }

inline void count_ready(DfxExecutionFeature feature, uint64_t count = 1) {
    if (enabled(feature))
        counters[static_cast<size_t>(feature)].published_buffers.fetch_add(count, std::memory_order_relaxed);
}

inline void count_dropped(DfxExecutionFeature feature, uint64_t count) {
    if (enabled(feature))
        counters[static_cast<size_t>(feature)].dropped_records.fetch_add(count, std::memory_order_relaxed);
}

inline void set_feature_resource(DfxExecutionFeature feature, uint64_t resource) {
    if (enabled(feature)) counters[static_cast<size_t>(feature)].resource.store(resource, std::memory_order_relaxed);
}

inline void note_feature_status(DfxExecutionFeature feature, int32_t status) {
    if (!enabled(feature) || status == 0) return;
    int32_t expected = 0;
    counters[static_cast<size_t>(feature)].status.compare_exchange_strong(expected, status, std::memory_order_relaxed);
}

}  // namespace simpler::dfx::device_execution

inline void finish_dfx_execution_aicpu(int32_t status) {
    auto &execution = simpler::dfx::device_execution::current;
    if (execution.queue == nullptr) return;
    auto &queue = *execution.queue;
    auto &record = queue.records[(execution.sequence - 1) % DFX_EXECUTION_END_CAPACITY];
    record.execution_sequence = execution.sequence;
    record.recording_key = execution.recording_key;
    record.start_cycle = execution.start_cycle;
    record.end_cycle = get_sys_cnt_aicpu();
    record.status = status;
    record.enabled_features = execution.enabled_features;
    for (size_t index = 0; index < DFX_EXECUTION_FEATURE_COUNT; ++index) {
        const auto &feature = simpler::dfx::device_execution::counters[index];
        record.features[index] = {
            feature.published_buffers.load(std::memory_order_relaxed),
            feature.dropped_records.load(std::memory_order_relaxed), feature.resource.load(std::memory_order_relaxed),
            feature.status.load(std::memory_order_relaxed), 0
        };
    }
    wmb();
    cache_flush_range(&record, sizeof(record));
    queue.tail = execution.sequence;
    wmb();
    cache_flush_range(const_cast<const uint64_t *>(&queue.tail), sizeof(queue.tail));
    execution = {};
}
