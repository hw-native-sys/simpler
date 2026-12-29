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

#include <cstddef>
#include <cstdint>

namespace simpler::dfx {
inline constexpr uint64_t kFrequencyPeriodNs = 1'000'000;

struct FrequencyPoint {
    uint64_t cycle;
    uint32_t mhz;
    uint32_t reserved;
};
static_assert(sizeof(FrequencyPoint) == 16 && offsetof(FrequencyPoint, mhz) == 8);
static_assert(__is_trivially_copyable(FrequencyPoint) && __is_standard_layout(FrequencyPoint));

// OS logical IDs index the schedulable pool. Zero means unknown or unavailable.
struct FrequencyCpus {
    uint8_t physical[64];

    void add(int32_t cpu, int32_t core) {
        if (cpu >= 0 && cpu < 64 && core >= 0 && core < 64) physical[cpu] = core + 1;
    }

    int32_t sampler_index(const int32_t *cpus, const int32_t *roles, int32_t count) const {
        uint64_t busy = 0;
        for (int32_t i = 0; i < count; ++i) {
            if (roles[i] < 0) continue;
            const auto cpu = cpus[i];
            if (cpu < 0 || cpu >= 64 || !physical[cpu]) return -1;
            busy |= uint64_t{1} << (physical[cpu] - 1);
        }
        if (!busy) return -1;
        // Only reuse a dropped callback. A free core with no callback
        // cannot sample, and an idle SMT sibling still shares a busy core.
        for (int32_t i = 0; i < count; ++i) {
            const auto cpu = cpus[i];
            if (roles[i] != -1 || cpu < 0 || cpu >= 64 || !physical[cpu]) continue;
            if (!(busy & (uint64_t{1} << (physical[cpu] - 1)))) return i;
        }
        return -1;
    }
};
static_assert(sizeof(FrequencyCpus) == 64);
static_assert(__is_trivially_copyable(FrequencyCpus) && __is_standard_layout(FrequencyCpus));

// Serialized launches share one cursor. Each END covers only its own launch.
struct FrequencyRing {
    static constexpr size_t capacity = 1u << 16;
    FrequencyCpus cpus;
    uint64_t cursor;
    uint64_t reserved[7];
    FrequencyPoint samples[capacity];

    // The high word is the exclusive end modulo 2^32. The low word is
    // the number produced, including overwritten points. At 1 ms it takes
    // over 49 days for a single window to exhaust that count.
    uint64_t seal(uint64_t begin) const {
        const uint64_t size = cursor - begin;
        return (cursor << 32) | (size > UINT32_MAX ? UINT32_MAX : size);
    }

    static size_t count(uint64_t cut) {
        const auto produced = static_cast<uint32_t>(cut);
        return produced < capacity ? produced : capacity;
    }
};
static_assert(offsetof(FrequencyRing, cursor) == 64);
static_assert(offsetof(FrequencyRing, samples) == 128);
static_assert(sizeof(FrequencyRing) == 128 + FrequencyRing::capacity * sizeof(FrequencyPoint));
static_assert(__is_trivially_copyable(FrequencyRing) && __is_standard_layout(FrequencyRing));
}  // namespace simpler::dfx
