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
#include <type_traits>

#include "aicore_teardown.h"
#include "aicpu/platform_aicpu_affinity.h"
#include "common/core_type.h"
#include "common/device_phase.h"
#include "common/launch_entry_args.h"
#include "common/platform_config.h"
#include "common/runtime_shared_state.h"

// =============================================================================
// Configuration Macros
// =============================================================================

#define RUNTIME_MAX_WORKER PLATFORM_MAX_CORES

// The AICore compiler defines these; host and AICPU builds compile the same
// declarations with them empty. Mirrors the guard in the a5 scheduler's
// scheduler_types.h so one helper can serve a device producer and a host test.
#ifndef __gm__
#define __gm__
#endif
#ifndef __aicore__
#define __aicore__
#endif

// =============================================================================
// Data Structures
// =============================================================================

/**
 * Handshake Structure - Shared between Host, AICPU, and AICore
 *
 * This structure facilitates communication and synchronization between
 * AICPU and AICore during task execution.
 *
 * Protocol State Machine:
 * 1. AICore publishes physical_core_id, core_type, and aicore_done on launch
 * 2. AICPU publishes the task pointer and opens the register window with DATA_MAIN_BASE=IDLE
 * 3. AICore observes window-open, reports initial idle state, and reads the task pointer
 * 4. Task Dispatch: AICPU writes DATA_MAIN_BASE after updating the per-core payload
 * 5. Task Execution: AICore reads the cached DispatchPayload and executes
 * 6. Task Completion: AICore writes FIN to COND; AICPU observes completion
 * 7. A2/A3 shutdown follows EXIT -> COND nonce -> close and readback -> GM release -> return
 *
 * Each AICore instance has its own handshake buffer to enable concurrent
 * task execution across multiple cores.
 */

/**
 * Handshake buffer for AICPU-AICore communication
 *
 * Each AICore has its own handshake buffer for synchronization with AICPU.
 * The structure is cache-line aligned (64 bytes) to prevent false sharing
 * between cores and optimize cache coherency operations.
 *
 * Field Access Patterns:
 * - aicpu_ready: the AICPU's per-worker start publication on WSE.
 *   A5 calendar lanes wait for START on the shared SoC SRAM word.
 * - aicore_done: AICore publishes this marker after physical_core_id and core_type.
 *   AICPU clears it after acknowledged retirement.
 *   A rejected A5 lane without a retirement owner withdraws its own marker.
 * - task: Written by AICPU before window-open and read by AICore after window-open.
 *   A5 obtains its calendar control address from scheduler_bootstrap.
 * - core_type: Written by AICore (with aicore_done), read by AICPU (CoreType::AIC or CoreType::AIV)
 * - physical_core_id: Written by AICore (with aicore_done), read by AICPU
 */
struct Handshake {
    volatile uint32_t aicpu_ready;  // WSE per-worker start publication
    volatile uint32_t aicore_done;  // AICore ready signal: 0=not ready, core_id+1=ready
    volatile uint64_t task;         // DispatchPayload* for dispatch-driven runtimes
    volatile CoreType core_type;    // Core type: CoreType::AIC or CoreType::AIV (reported by AICore with aicore_done)
    volatile uint32_t physical_core_id;   // Physical core ID (reported by AICore with aicore_done)
    volatile uint64_t work_start_cycle;   // First business kernel on this core; zero when no kernel executed
    volatile uint64_t work_end_cycle;     // Last business kernel on this core, after its output store barrier
    volatile uint32_t retired_lifecycle;  // Calendar EXIT generation echoed after quiescence
} __attribute__((aligned(64)));

// The AICore owns this line's writeback: it flushes the whole line with
// dcci(..., CACHELINE_OUT) on its report and again on exit. A word the AICPU
// must publish independently cannot live here — a stale line writeback would
// overwrite it. The post-close return gates live in
// Runtime::teardown_gates, one AICPU-owned request/release line per worker on both platforms.
static_assert(sizeof(Handshake) == 64);
static_assert(std::is_standard_layout_v<Handshake> && std::is_trivially_copyable_v<Handshake>);
// The payload offsets are the device-side wire contract: AICore writes them and
// the AICPU sweeps read them back, so a field that moved would mis-decode
// silently.
static_assert(offsetof(Handshake, aicpu_ready) == 0);
static_assert(offsetof(Handshake, aicore_done) == 4);
static_assert(offsetof(Handshake, task) == 8);
static_assert(offsetof(Handshake, core_type) == 16);
static_assert(offsetof(Handshake, physical_core_id) == 20);
static_assert(offsetof(Handshake, work_start_cycle) == 24);
static_assert(offsetof(Handshake, work_end_cycle) == 32);
static_assert(offsetof(Handshake, retired_lifecycle) == 40);

// Only the retirement owner can clear the Calendar ACK after releasing a worker.
inline void aicore_invalidate_retired_report(Handshake *report) {
    report->aicore_done = 0;
    report->aicpu_ready = 0;
    report->retired_lifecycle = 0;
}

// Read only after every core has retired. Missing endpoints invalidate the
// whole window. A business-kernel window may explicitly exclude idle cores
// with two zero endpoints; a half-written pair remains invalid.
inline bool
aicore_reduce_work_window(const Handshake *reports, int count, AicoreWorkWindow &out, bool allow_idle = false) {
    out = {};
    if (reports == nullptr || count <= 0) return false;
    AicoreWorkWindowAccumulator summary;
    for (int i = 0; i < count; ++i) {
        summary.add(reports[i].work_start_cycle, reports[i].work_end_cycle);
    }
    return summary.finish(out, allow_idle);
}

/**
 * Host-authored scheduler bootstrap inputs. The device reads them after launch.
 * A5 publishes the calendar mode and its shared control block. WSE publishes
 * the resident mode and the base of its worker-context array.
 *
 * A2/A3 leaves the unused storage zero. The dedicated cache line lets AICore
 * acquire these words without fetching fields another tier writes.
 */
struct alignas(64) SchedulerBootstrapInputs {
    volatile uint32_t runtime_mode;         // SCHEDULER_RUNTIME_MODE_*; 0 before publication
    uint32_t calendar_worker_limits;        // Exclusive A5 worker bounds: low 16 bits AIC, high 16 bits AIV.
    volatile uint64_t worker_context_base;  // A5 calendar control or WSE worker contexts
    uint64_t lifecycle_notify_address;      // A5 calendar SoC SRAM START/EXIT broadcast
    uint64_t rejected_exit_address;         // Launch-cleared per-worker slots for rejected discovery
};

static_assert(sizeof(SchedulerBootstrapInputs) == 64);
static_assert(
    std::is_standard_layout_v<SchedulerBootstrapInputs> && std::is_trivially_copyable_v<SchedulerBootstrapInputs>
);

/**
 * Host-published runtime fields. Shared worker state is addressed separately.
 * Kernel invocations carry this descriptor in RTS-owned launch storage.
 */
using RuntimeSharedState = RuntimeSharedStateStorage<Handshake, AicoreTeardownControl, RUNTIME_MAX_WORKER>;
static_assert(std::is_trivially_copyable_v<RuntimeSharedState> && std::is_standard_layout_v<RuntimeSharedState>);
static_assert(offsetof(RuntimeSharedState, workers) % 64 == 0);
static_assert(offsetof(RuntimeSharedState, teardown_gates) % 64 == 0);

struct alignas(64) DeviceRuntimeLaunchDesc {
    // Scheduler selection and the address its bootstrap starts from. Host-written
    // only; see SchedulerBootstrapInputs.
    SchedulerBootstrapInputs scheduler_bootstrap;
    uint64_t shared_state_addr;  // Borrowed address of RuntimeSharedState.

    int worker_count;  // Number of active workers

    // Execution parameters for AICPU scheduling.
    //
    // aicpu_thread_num is the total AICPU thread count launched on this run.
    // host_build_graph builds the task graph on the host, so there is no
    // on-device orchestrator: every thread is a scheduler that dispatches tasks
    // to AICore. The highest-index thread additionally performs the one-time
    // host-orch boot (attach SM, latch task count) before it starts dispatching.
    int aicpu_thread_num;
    uint64_t ccu_workspace_addr;

    // Filter-style affinity gate input (a2a3 onboard). Host fills these
    // before launch from AICPU OCCUPY, and the device gate keeps threads whose
    // sched_getcpu() lands on one of the cpu_ids. The array position is the
    // deterministic exec_idx used by AicpuExecutor for scheduler-thread
    // assignment; the highest active index additionally runs the host-orch boot.
    int32_t aicpu_allowed_cpus[MAX_GATE_THREADS];
    int32_t aicpu_allowed_cpu_count;
    int32_t aicpu_launch_count;

    // Reference to the active callable's registration-owned func_id ->
    // CoreCallable object address table: the device address of entry 0 and the
    // number of entries the table holds. The table itself lives in that
    // callable's retained registration block and is written by the single
    // registration copy that also delivers the code those addresses name, so a
    // run publishes the reference and never the contents. Both are zero until a
    // bind names a callable; a func_id at or past the length is unmapped.
    uint64_t callable_table_addr_;
    uint32_t callable_table_len_;

    // Total tasks the host orchestrator submitted, handed to the scheduler by
    // SchedulerContext::on_graph_attached. host_build_graph builds the whole
    // graph on the host, so this scalar is the count's only carrier: the shared
    // memory header holds no task counter for the boot thread to read.
    int32_t host_total_tasks;

    // Where this run's recorded Graph section is, and which kind of carrier
    // delivered it. The bytes themselves never travel here: on device they are
    // the tail of each AICPU thread's own launch argument package, which RTS
    // copies, and in simulation they are the run-owned host snapshot the runner
    // keeps until the run's last consumer ends.
    //
    //   graph_section_source  GraphSectionSource; None when this run submitted
    //                         no Graph task at all
    //   graph_section_base    the snapshot's address, for the simulated carrier
    //                         only; zero for a launch package, whose base is
    //                         per-thread and never shared
    //   graph_section_bytes   the section's length, checked against the reading
    //                         thread's own view before any offset inside it is
    //                         used
    //
    // One 64-byte block including its pad, because the descriptor's size has to
    // stay a multiple of a cache line for `cache_invalidate_range(sizeof(dev))`.
    uint64_t graph_section_base;
    uint32_t graph_section_bytes;
    uint32_t graph_section_source;
    // Per-invocation granularity travels in every descriptor publication.
    uint32_t chip_swimlane_level;
    uint32_t pmu_event_type;        // PmuEventType; zero while PMU is disabled.
    uint32_t dump_args_level;       // DumpArgsLevel; zero while argument dumping is disabled.
    uint32_t graph_section_offset;  // Packet-relative; zero for the simulated carrier.
    LaunchImageSection image_section;
    uint64_t calendar_start_gate_local;
    uint64_t calendar_start_gate_config;
    uint64_t calendar_start_gate_epoch;

    // Size of the shipped shared-memory image, argument pools included. Set by the
    // host before the image is copied; the AICPU cannot recompute it because the pool
    // extents are the bind's cursors, which only the host saw. It bounds the region at
    // attach and checks the int32 delta reach — it places no segment, since a payload
    // names its argument regions by delta.
    uint64_t sm_image_bytes;

    void *gm_sm_ptr_;  // GM pointer to shared memory (device)

    // Prebuilt-arena fast path. Set by the host before rtMemcpy'ing Runtime to
    // device; AICPU reads them in the boot path to skip runtime_create_from_sm
    // and reuse the pooled, prebuilt arena buffer (already populated by
    // runtime_init_data_from_layout + wire on host).
    void *prebuilt_arena_base_;
    size_t prebuilt_runtime_offset_;
};

inline constexpr size_t RUNTIME_LAUNCH_DESCRIPTOR_BYTES = sizeof(DeviceRuntimeLaunchDesc);

static_assert(
    std::is_standard_layout_v<DeviceRuntimeLaunchDesc>,
    "DeviceRuntimeLaunchDesc must be standard-layout: it is rtMemcpy'd to device"
);
static_assert(
    std::is_trivially_copyable_v<DeviceRuntimeLaunchDesc>,
    "DeviceRuntimeLaunchDesc must be trivially copyable: it is rtMemcpy'd to device"
);
static_assert(
    sizeof(DeviceRuntimeLaunchDesc) % 64 == 0,
    "DeviceRuntimeLaunchDesc size must be a multiple of 64 so cache_invalidate_range(sizeof(dev)) "
    "stays cache-line aligned"
);
