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

/**
 * CallConfig carries per-task tracing and calendar options. Diagnostics
 * include `enable_chip_swimlane` (swimlane), `enable_core_swimlane`
 * (onboard hardware capture), `enable_dump_args`, `enable_pmu`, `enable_dep_gen`, and `enable_scope_stats`. All six
 * require `output_prefix` because they each write sibling artifacts into that directory
 * (`chip_swimlane_records.json` / `core_swimlane/` / `args_dump/` / `pmu.csv` / `deps.json` /
 * `scope_stats/scope_stats.jsonl`).
 *
 * There is no block_dim knob: a run always takes the whole device. Onboard that
 * is every cluster the AICore stream reports (aclrtGetStreamResLimit, capped by
 * PLATFORM_MAX_BLOCKDIM); sim takes SIM_AUTO_BLOCKDIM, deliberately narrower
 * than the modelled chip because sim runs one OS thread per AICore.
 * DeviceRunner::prepare_launch_shape() resolves the width before the graph is
 * built, and orchestration reads it back via rt_available_cluster_count().
 *
 * Lives here (rather than chip_worker.h) so distributed task slot state
 * can store it directly without pulling in the full ChipWorker header
 * (which depends on types.h).
 *
 * Wire-compatible POD — packed and laid out so that one memcpy moves the
 * whole struct between the parent and the forked child via the shared-memory
 * mailbox. `bool` fields are stored as int32 to keep the layout deterministic
 * across compilers (sizeof(bool) is implementation-defined).
 *
 * `output_prefix` is a NUL-terminated directory path under which all
 * diagnostic artifacts (chip_swimlane_records.json / core_swimlane/raw/ / args_dump/ / pmu.csv /
 * deps.json / scope_stats/scope_stats.jsonl) are written. The caller is
 * responsible for filling it whenever any diagnostic flag is enabled — `validate()` enforces
 * this contract at every submit/run entry point so the runtime never has to
 * invent a path.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <type_traits>

inline constexpr int RUNTIME_ENV_RING_COUNT = 4;
inline constexpr int RUNTIME_ENV_FIELD_GROUPS = 3;  // ring_task_window, ring_heap, ring_dep_pool
inline constexpr int RUNTIME_ENV_UINT64_FIELD_COUNT = RUNTIME_ENV_FIELD_GROUPS * RUNTIME_ENV_RING_COUNT + 1;

#pragma pack(push, 1)
// Worker ring capacities are copied at initialization. The platform determines the active AICPU threads.
// TMR consumes all rings. A2/A3 and A5 HBG use ring_task_window[0] and ring_heap[0];
// ring_heap[0] sets the context heap capacity (0 = 256 MiB). WSE uses only ring_task_window[0].
//
// Each ring capacity is a per-scope-depth-ring array (index 0..3). A 0 entry is
// unset and falls through to the next precedence tier: per-ring entry >
// compile-time default. ring_heap is bytes per ring.
// The Python/scene-test layer accepts a scalar and broadcasts it to every ring
// before populating these arrays, so a one-value "size all rings the same"
// request arrives here as [v, v, v, v].
struct alignas(uint64_t) RuntimeEnv {
    uint64_t ring_task_window[RUNTIME_ENV_RING_COUNT] = {};
    uint64_t ring_heap[RUNTIME_ENV_RING_COUNT] = {};
    uint64_t ring_dep_pool[RUNTIME_ENV_RING_COUNT] = {};
    uint64_t sdma_cmo = 0;  // Request full-width local CMO queues on an owned A5 Program Worker.

    bool any() const noexcept {
        if (sdma_cmo) return true;
        for (int i = 0; i < RUNTIME_ENV_RING_COUNT; ++i) {
            if (ring_task_window[i] != 0 || ring_heap[i] != 0 || ring_dep_pool[i] != 0) {
                return true;
            }
        }
        return false;
    }

    // Throws if a ring sizing override violates the ring buffer's constraints.
    void validate() const {
        if (sdma_cmo > 1) throw std::invalid_argument("RuntimeEnv: sdma_cmo must be 0 or 1");
        auto pow2 = [](uint64_t v) {
            return (v & (v - 1)) == 0;
        };
        auto validate_task_window = [&](uint64_t value) {
            if (value != 0 && (value < 4 || value > INT32_MAX || !pow2(value))) {
                throw std::invalid_argument("RuntimeEnv: ring_task_window must be a power of 2 in [4, INT32_MAX]");
            }
        };
        auto validate_heap = [&](uint64_t value) {
            if (value != 0 && value < 1024) {
                throw std::invalid_argument("RuntimeEnv: ring_heap must be >= 1024 (bytes per ring)");
            }
        };
        auto validate_dep_pool = [&](uint64_t value) {
            if (value != 0 && (value < 4 || value > INT32_MAX)) {
                throw std::invalid_argument("RuntimeEnv: ring_dep_pool must be in [4, INT32_MAX]");
            }
        };
        for (int i = 0; i < RUNTIME_ENV_RING_COUNT; ++i) {
            validate_task_window(ring_task_window[i]);
            validate_heap(ring_heap[i]);
            validate_dep_pool(ring_dep_pool[i]);
        }
    }
};

struct alignas(uint64_t) CallConfig {
    int32_t enable_chip_swimlane = 0;
    int32_t enable_core_swimlane =
        0;  // 0 = disabled; 1 = capture on hardware (writes <output_prefix>/core_swimlane/raw/)
    int32_t enable_dump_args = 0;
    int32_t enable_pmu = 0;  // 0 = disabled; >0 = enabled, value selects event type
    int32_t enable_dep_gen = 0;
    int32_t enable_scope_stats = 0;             // writes <output_prefix>/scope_stats/scope_stats.jsonl
    int32_t core_swimlane_ring_size_mib = 0;    // Per physical subcore; zero leaves the size unspecified.
    int32_t calendar_pgo_mode = 0;              // Train on cache miss: 0 = both, 1 = Graphs only, 2 = neither
    int32_t has_outer_calendar_hash = 0;        // 0 = unset, 1 = explicit outer_calendar_hash provided
    int32_t outer_calendar_hash_reserved_ = 0;  // Local mailbox alignment word, required to be zero.
    uint64_t outer_calendar_hash = 0;  // Top-level A5 HBG calendar bucket key when has_outer_calendar_hash == 1
    char output_prefix[1024] = {};

    bool diagnostics_any() const noexcept {
        return enable_chip_swimlane != 0 || enable_core_swimlane != 0 || enable_dump_args != 0 || enable_pmu != 0 ||
               enable_dep_gen != 0 || enable_scope_stats != 0;
    }

    bool output_prefix_set() const noexcept { return output_prefix[0] != '\0'; }
    bool outer_calendar_hash_set() const noexcept { return has_outer_calendar_hash != 0; }

    void set_outer_calendar_hash(uint64_t value) noexcept {
        has_outer_calendar_hash = 1;
        outer_calendar_hash = value;
    }

    void clear_outer_calendar_hash() noexcept {
        has_outer_calendar_hash = 0;
        outer_calendar_hash = 0;
    }

    // The L0 sampler's byte-length register is uint32_t.
    static constexpr int32_t kMaxCoreSwimlaneRingSizeMiB = UINT32_MAX >> 20;
    static constexpr int32_t kCalendarPgoDefault = 0;
    static constexpr int32_t kCalendarPgoGraphOnly = 1;
    static constexpr int32_t kCalendarPgoDisabled = 2;

    static void validate_core_swimlane_ring_size_mib(int32_t value) {
        if (value < 0 || value > kMaxCoreSwimlaneRingSizeMiB) {
            throw std::invalid_argument(
                "CallConfig: core_swimlane_ring_size_mib must be in [0, 4095] MiB per physical subcore"
            );
        }
    }

    static void validate_calendar_pgo_mode(int32_t value) {
        if (value < kCalendarPgoDefault || value > kCalendarPgoDisabled) {
            throw std::invalid_argument(
                "CallConfig: calendar_pgo_mode must be 0 (default), 1 (graph_only), or 2 (disabled)"
            );
        }
    }

    const char *outer_calendar_hash_error() const noexcept {
        if (outer_calendar_hash_reserved_ != 0) return "CallConfig.outer_calendar_hash_reserved_ must be 0";
        if (has_outer_calendar_hash != 0 && has_outer_calendar_hash != 1)
            return "CallConfig.has_outer_calendar_hash must be 0 or 1";
        if (!has_outer_calendar_hash && outer_calendar_hash != 0)
            return "CallConfig.outer_calendar_hash must be 0 when unset";
        return nullptr;
    }

    // Throws if a diagnostic flag is enabled but `output_prefix` is empty.
    // Called at every submit/run entry point so the failure surfaces as close
    // to the user's call site as possible (no IPC round-trip).
    void validate() const {
        if (diagnostics_any() && !output_prefix_set()) {
            throw std::invalid_argument(
                "CallConfig: output_prefix must be set whenever any of "
                "enable_chip_swimlane / enable_core_swimlane / enable_dump_args / enable_pmu / enable_dep_gen / "
                "enable_scope_stats is enabled"
            );
        }
        validate_core_swimlane_ring_size_mib(core_swimlane_ring_size_mib);
        validate_calendar_pgo_mode(calendar_pgo_mode);
        if (const auto *error = outer_calendar_hash_error()) throw std::invalid_argument(error);
    }
};
#pragma pack(pop)
static_assert(std::is_trivially_copyable_v<CallConfig> && std::is_standard_layout_v<CallConfig>);
static_assert(std::is_trivially_copyable_v<RuntimeEnv> && std::is_standard_layout_v<RuntimeEnv>);
static_assert(sizeof(RuntimeEnv) == RUNTIME_ENV_UINT64_FIELD_COUNT * sizeof(uint64_t), "RuntimeEnv layout drift");
static_assert(sizeof(CallConfig) == 10 * sizeof(int32_t) + sizeof(uint64_t) + 1024, "CallConfig wire layout drift");
static_assert(alignof(RuntimeEnv) == alignof(uint64_t) && alignof(CallConfig) == alignof(uint64_t));
static_assert(offsetof(CallConfig, has_outer_calendar_hash) == 8 * sizeof(int32_t));
static_assert(offsetof(CallConfig, outer_calendar_hash_reserved_) == 9 * sizeof(int32_t));
static_assert(offsetof(CallConfig, outer_calendar_hash) == 10 * sizeof(int32_t));
static_assert(offsetof(CallConfig, output_prefix) == 10 * sizeof(int32_t) + sizeof(uint64_t));
