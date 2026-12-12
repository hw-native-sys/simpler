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

inline constexpr uint64_t DFX_RECORDING_KEY_TAG = uint64_t{1} << 63;
inline constexpr uint64_t DFX_MAX_RECORDING_ORDINAL = (uint64_t{1} << 53) - 1;
inline constexpr size_t DFX_EXECUTION_END_CAPACITY = 8;

enum class DfxExecutionFeature : uint32_t {
    ChipSwimlane,
    ArgsDump,
    Pmu,
    ScopeStats,
    DepGen,
    CoreSwimlane,
    Count,
};

inline constexpr size_t DFX_EXECUTION_FEATURE_COUNT = static_cast<size_t>(DfxExecutionFeature::Count);

constexpr uint32_t dfx_feature_bit(DfxExecutionFeature feature) { return uint32_t{1} << static_cast<size_t>(feature); }

inline constexpr uint32_t DFX_EXECUTION_FEATURE_MASK = dfx_feature_bit(DfxExecutionFeature::Count) - 1;

struct DfxFeatureEndRecord {
    uint64_t published_buffers;
    uint64_t dropped_records;
    uint64_t resource;
    int32_t status;
    uint32_t reserved;
};

struct alignas(64) DfxExecutionEndRecord {
    uint64_t execution_sequence;
    uint64_t recording_key;
    uint64_t start_cycle;
    uint64_t end_cycle;
    int32_t status;
    uint32_t enabled_features;
    DfxFeatureEndRecord features[DFX_EXECUTION_FEATURE_COUNT];
};

constexpr const DfxFeatureEndRecord &dfx_feature_end(const DfxExecutionEndRecord &end, DfxExecutionFeature feature) {
    return end.features[static_cast<size_t>(feature)];
}

constexpr DfxFeatureEndRecord &dfx_feature_end(DfxExecutionEndRecord &end, DfxExecutionFeature feature) {
    return end.features[static_cast<size_t>(feature)];
}

// One queue per serialized device execution domain. Device owns tail and
// records; Host owns head. Writers never share a cache line.
struct DfxExecutionEndQueue {
    alignas(64) volatile uint64_t head;
    alignas(64) volatile uint64_t tail;
    volatile uint32_t failed;
    DfxExecutionEndRecord records[DFX_EXECUTION_END_CAPACITY];
};

static_assert(sizeof(DfxFeatureEndRecord) == 32, "DFX feature END size drift");
static_assert(sizeof(DfxExecutionEndRecord) == 256, "execution END size drift");
static_assert(__is_trivially_copyable(DfxExecutionEndRecord), "execution END must be memcpy-able");
static_assert(offsetof(DfxExecutionEndQueue, tail) == 64, "execution END tail cache line drift");
static_assert(offsetof(DfxExecutionEndQueue, records) == 128, "execution END slot alignment drift");
