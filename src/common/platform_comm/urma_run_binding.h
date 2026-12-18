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

#include <stdint.h>
#include <type_traits>

enum class UrmaQueueState : uint32_t { PENDING = 0, READY = 1, FAILED = 2 };

enum class UrmaDrainState : uint32_t { UNPROVEN = 0, READY, CORES_NOT_RETIRED, TIMED_OUT, FAILED };

enum class UrmaDrainReason : uint32_t {
    NONE = 0,
    BINDING,
    WORKSPACE,
    QUEUE_METADATA,
    QUEUE_READ,
    OWNER,
    QUEUE_COUNTERS,
    CQE_PENDING,
    CQE_ERROR,
    CQE_PREFIX,
    PUBLISH,
    BUDGET,
};

// Cleared on queue acquisition. The last AICPU participant sets published to 1 after flushing the verdict.
struct alignas(64) UrmaDrainReport {
    uint64_t published{0};
    UrmaDrainState state{UrmaDrainState::UNPROVEN};
    uint32_t domain_index{0};
    uint32_t row{0};
    uint32_t sq_head{0};
    uint32_t sq_tail{0};
    uint32_t cq_tail{0};
    uint32_t sq_depth{0};
    uint32_t cq_depth{0};
    UrmaDrainReason reason{UrmaDrainReason::NONE};
    int32_t cqe_error{0};
    uint64_t owner{0};
    uint64_t reserved{0};
};
static_assert(std::is_trivially_copyable_v<UrmaDrainReport> && std::is_standard_layout_v<UrmaDrainReport>);
static_assert(sizeof(UrmaDrainReport) == 64 && alignof(UrmaDrainReport) == 64);
static_assert(__builtin_offsetof(UrmaDrainReport, published) == 0);
static_assert(__builtin_offsetof(UrmaDrainReport, state) == 8);
static_assert(__builtin_offsetof(UrmaDrainReport, owner) == 48);

// Independent queue claims occupy separate A5 GM contention units.
struct alignas(128) UrmaRowOwner {
    static constexpr uint64_t inspecting = 1;
    static constexpr uint64_t publishing = 2;
    uint64_t value;
    // Valid in publishing state: the Core checked every CQE through this (CQE, BB) pair.
    uint64_t verified_targets;
    // An armed single-entry probe identifies both legal values of each tail.
    // A zero span means no exclusive publication can be in progress.
    uint64_t exclusive_targets;
    uint64_t exclusive_span;
};
static_assert(sizeof(UrmaRowOwner) == 128);

// The Run retains the native PTO workspace and a separate array with one owner per physical queue row.
// The array contains rank_count * rows_per_peer records.
struct UrmaRunBinding {
    uint64_t workspace;
    uint64_t workspace_bytes;
    uint64_t row_owner;
    uint32_t local_rank;
    uint32_t rows_per_peer;
    uint32_t rank_count;
    uint32_t jetties_per_core;
};

inline constexpr uint32_t URMA_RUN_BINDING_EXCLUSIVE_ROWS = 1U;

struct UrmaRunBindings {
    // Byte offset from PercounterControl to the first binding in the same published image.
    uint64_t offset;
    uint32_t count;
    uint32_t flags{0};
};
static_assert(std::is_trivially_copyable_v<UrmaRunBinding> && std::is_standard_layout_v<UrmaRunBinding>);
static_assert(sizeof(UrmaRunBinding) == 40);
static_assert(std::is_trivially_copyable_v<UrmaRunBindings> && std::is_standard_layout_v<UrmaRunBindings>);
static_assert(sizeof(UrmaRunBindings) == 16);
static_assert(__builtin_offsetof(UrmaRunBindings, offset) == 0);
static_assert(__builtin_offsetof(UrmaRunBindings, count) == 8);
static_assert(__builtin_offsetof(UrmaRunBindings, flags) == 12);
static_assert(std::is_trivially_copyable_v<UrmaRowOwner> && std::is_standard_layout_v<UrmaRowOwner>);
