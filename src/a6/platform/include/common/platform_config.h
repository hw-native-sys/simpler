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
 * @file platform_config.h
 * @brief Platform-specific configuration and architectural constraints
 *
 * This header defines platform architectural parameters that affect
 * both platform and runtime layers. These configurations are derived from
 * hardware capabilities and platform design decisions.
 *
 * Configuration Hierarchy:
 * - Base: PLATFORM_MAX_BLOCKDIM (platform capacity)
 * - Derived: All other limits calculated from base configuration
 */

#pragma once

#include <cstdint>

// =============================================================================
// Base Platform Configuration
// =============================================================================

#include "common/hscb_group.h"
constexpr uint32_t PLATFORM_CALENDAR_GROUPS = simpler::hscb::GROUP_COUNT;
// Each die exposes 35 HAL slots, including disabled clusters.
constexpr uint32_t PLATFORM_AICORE_PER_DIE = 35;
constexpr uint32_t PLATFORM_SSBUF_SIZE = 2048;
constexpr uint64_t PLATFORM_CNTNOTIFY_ADD_OFFSET = 0x20;
constexpr int PLATFORM_MAX_BLOCKDIM = 54;
constexpr int PLATFORM_AIV_CORES_PER_BLOCKDIM = 1;
constexpr int PLATFORM_AIC_CORES_PER_BLOCKDIM = 1;
constexpr int PLATFORM_CORES_PER_BLOCKDIM = 2;
// SET, ADD, BIT_WR and BIT_CLR share one aligned notification slot.
constexpr uint64_t PLATFORM_CNTNOTIFY_SLOT_BYTES = 0x80;
// Bootstrap marker shared between the Host, AICPU and AICore.
constexpr uint32_t SCHEDULER_RUNTIME_MODE_CALENDAR = 5;

/**
 * Maximum AICPU scheduling threads
 * Determines parallelism level of the AICPU task scheduler.
 */
constexpr int PLATFORM_MAX_AICPU_THREADS = 5;

/**
 * Target active AICPU thread count. The platform caps it at the number
 * of stably reachable CPUs and requires at least two.
 */
constexpr int PLATFORM_DEFAULT_AICPU_THREAD_NUM = 5;  // 1 orch + 4 sched

/**
 * Compile-time upper bound on the number of AICPU threads CANN may
 * start per launch. The actual launch count is runtime-derived:
 * the host topology probe sets runtime.aicpu_launch_count =
 * popcount(OCCUPY), and DeviceRunner passes that count (not this
 * constant) to rtsLaunchCpuKernel.
 *
 * The bound sizes the per-launched-thread phase/task-timing storage and rejects
 * a runtime launch population beyond the supported A6 topology. The common
 * affinity gate has its own ABI bound, MAX_GATE_THREADS=16; keep this platform
 * limit at or below that independent common bound.
 *
 * Two over-subscription failure modes to keep in mind when choosing
 * the runtime launch count vs this bound:
 *   1. "Duplicate drop after barrier" — happens when CANN over-fills
 *      a subset of OCCUPY cpus (duplicates land on the sink cpu).
 *      The filter gate first barriers all launched threads, then
 *      classifies cpu_id and drops the duplicates (only the first
 *      thread to land on each ALLOWED slot survives). Safe.
 *   2. "Barrier never closes" — happens when launch_count exceeds
 *      popcount(OCCUPY) on the production AICPU kernel: contended
 *      init paths on the over-subscribed sink prevent some threads
 *      from reaching the barrier publish counter, the wait spins
 *      forever, and CANN reports aclrtSynchronizeStream rc=507000
 *      after the stream timeout. This is the reason the runtime
 *      uses popcount(OCCUPY) rather than this constant.
 *
 * The launch table retains 14 entries. Runtime selection is bounded by the
 * device occupancy mask, not the capacity of this table.
 */
constexpr int PLATFORM_MAX_AICPU_THREADS_JUST_FOR_LAUNCH = 14;

/**
 * Default AICore op execution timeout (microseconds).
 * Passed to aclrtSetOpExecuteTimeOutV2 so that STARS actively monitors
 * AICore task execution and kills ops that exceed this threshold.
 * Overridden at runtime by SIMPLER_OP_EXECUTE_TIMEOUT_US when that env var
 * is valid.
 */
constexpr uint64_t PLATFORM_OP_EXECUTE_TIMEOUT_US = 45000000;  // 45s

/**
 * Default AICPU scheduler no-progress timeout (milliseconds).
 * One value for every platform variant: onboard and sim run the same
 * no-progress watchdog, and a single constant keeps them from drifting.
 * Must stay below PLATFORM_OP_EXECUTE_TIMEOUT_US so that onboard the AICPU
 * declares the hang and flushes its diagnostics before STARS reaps the op.
 * Sized to outlast a slow CPU-sim kernel on an oversubscribed host, where
 * the AICPU scheduler threads share cores with the AICore threads.
 * Shared with host-side timeout ordering validation. Overridden at runtime
 * by SIMPLER_SCHEDULER_TIMEOUT_MS when that env var is valid.
 */
constexpr int32_t PLATFORM_SCHEDULER_TIMEOUT_MS = 20000;

/**
 * Tensor data spin-wait timeout defaults (milliseconds).
 * The AICPU platform variant selects one value as
 * PLATFORM_TENSOR_DATA_WAIT_TIMEOUT_MS in spin_hint.h. Simulation keeps a
 * larger budget because its AICPU and AICore threads share host CPU resources.
 */
constexpr int32_t PLATFORM_ONBOARD_TENSOR_DATA_WAIT_TIMEOUT_MS = 15000;
constexpr int32_t PLATFORM_SIM_TENSOR_DATA_WAIT_TIMEOUT_MS = 30000;

/**
 * Default host-side stream synchronization timeout (milliseconds).
 * Passed to aclrtSynchronizeStreamWithTimeout to detect stream sync hangs.
 * Must be longer than PLATFORM_OP_EXECUTE_TIMEOUT_US so the host waits for
 * STARS to reap the timed-out op and surface the error, rather than giving
 * up first. Overridden at runtime by SIMPLER_STREAM_SYNC_TIMEOUT_MS when that
 * env var is valid.
 */
constexpr int PLATFORM_STREAM_SYNC_TIMEOUT_MS = 50000;  // 50s (> op-exec 45s)

// Batch spare worker clears on the control stream to avoid synchronous H2D copies.
constexpr bool PLATFORM_BATCH_SPARE_WORKER_CLEARS = true;

// =============================================================================
// Derived Platform Limits
// =============================================================================

// A single AICPU thread may manage every active cluster.
constexpr int PLATFORM_MAX_AIC_PER_THREAD = PLATFORM_MAX_BLOCKDIM * PLATFORM_AIC_CORES_PER_BLOCKDIM;

constexpr int PLATFORM_MAX_AIV_PER_THREAD = PLATFORM_MAX_BLOCKDIM * PLATFORM_AIV_CORES_PER_BLOCKDIM;

constexpr int PLATFORM_MAX_CORES_PER_THREAD = PLATFORM_MAX_AIC_PER_THREAD + PLATFORM_MAX_AIV_PER_THREAD;  // 108

// =============================================================================
// Performance Profiling Configuration
// =============================================================================

/**
 * Maximum number of cores that can be profiled simultaneously
 * Both supported layouts provide capacity for 108 workers (36 x 3 or 54 x 2).
 */
constexpr int PLATFORM_MAX_CORES = PLATFORM_MAX_BLOCKDIM * PLATFORM_CORES_PER_BLOCKDIM;  // 108

/**
 * Performance buffer capacity per buffer
 * Number of ChipSwimlaneAicpuTaskRecord entries per dynamically allocated ChipSwimlaneAicpuTaskBuffer
 */
constexpr int PLATFORM_PROF_BUFFER_SIZE = 1000;

/**
 * Number of buffer slots per core/thread for dynamic profiling
 * Host dynamically allocates buffers and writes addresses into these slots.
 * Device reads slot addresses when switching buffers.
 * Using slots: provides full pipeline depth for buffer recycling.
 * Runtime drain never allocates; the host replenish slow path may batch-allocate
 * registered blocks to keep recycled lanes above their watermarks.
 */
constexpr int PLATFORM_PROF_SLOT_COUNT = 4;

/**
 * ChipSwimlaneAicpuTaskBuffer pre-allocation count per AICore.
 * 1 goes into the free_queue at init, the rest into the recycled pool.
 */
constexpr int PLATFORM_PROF_BUFFERS_PER_CORE = 8;

/**
 * Host preallocation count per AICPU thread for the two phase pools, split per
 * kind (sched vs orch) because their throughput is asymmetric — a single shared
 * value over-provisions the lighter one. 1 buffer seeds the free_queue at init,
 * the rest the recycled pool.
 *
 * Floor for both: SLOT_COUNT(4) + 1 = 5 (free_queue fillable + 1 active buffer).
 * Pure host preallocation — zero ABI (the device-visible ready_queue is decoupled
 * below, held at the original 16). Right-sized from 16 by the a2a3 audit and
 * mirrored here (arch-independent theory, A6 silicon validation pending); rationale
 * in docs/dfx/dfx-buffer-capacity-audit.md.
 */
constexpr int PLATFORM_PROF_SCHED_BUFFERS_PER_THREAD = 6;
constexpr int PLATFORM_PROF_ORCH_BUFFERS_PER_THREAD = 8;

/**
 * Host phase-record pool geometry (host_build_graph's bind path and host
 * orchestrator).
 *
 * Sized for its own producers rather than the sched/orch pools': a scheduler
 * thread emits tens of thousands of records per run, while one host orchestration
 * bind emits a few hundred per producer (a 40-layer decode: 12 bind segments +
 * ~325 submit-level operations). Inheriting PLATFORM_PHASE_RECORDS_PER_THREAD
 * here would allocate 4 MB to hold 11 KB.
 *
 * A bind has one producer per thread that records: the submitting thread plus one
 * per concurrently recorded Graph. Each claims whole buffers and fills
 * them alone, so `PLATFORM_HOST_PHASE_BUFFERS` must exceed the producer count or
 * a producer is denied a buffer and its records are dropped. The recorder pool
 * caps itself at MAX_RECORDED_GRAPHS_PER_RUN (16) threads, so 17 producers is the
 * ceiling; the buffer count is above that so a producer whose first buffer fills
 * can chain another.
 *
 * Per-buffer capacity is what a producer holds before chaining, not what a bind
 * needs: the widest observed single producer is a 1-Graph workload's lone
 * recorder at ~1900 records, which chains four 512-record buffers.
 */
constexpr int PLATFORM_HOST_PHASE_RECORDS_PER_BUFFER = 512;
constexpr int PLATFORM_HOST_PHASE_BUFFERS = 24;

/**
 * Per-core ChipSwimlaneAicoreTaskBuffer pre-allocation count.
 * 1 goes into the free_queue at init, the rest are recycled by host as
 * AICPU rotates per BUFFER_SIZE dispatches. Declared here so the ready-queue
 * formula below can include the AICore-pool worst-case burst depth.
 */
constexpr int PLATFORM_AICORE_BUFFERS_PER_CORE = 4;

/**
 * Ready queue capacity for performance data collection
 * Queue holds ReadyQueueEntry structs for buffers ready to be read by Host.
 * Sized to match pre-allocation total across all cores and threads.
 *
 * The phase term is sized to the ORIGINAL per-thread count (16), decoupled from
 * PLATFORM_PROF_{SCHED,ORCH}_BUFFERS_PER_THREAD, on purpose: this array sizes the
 * device-visible ChipSwimlaneDataHeader::queues[], so shrinking the host
 * preallocation must NOT shrink it (that would change the shm layout = ABI).
 */
constexpr int PLATFORM_PROF_READYQUEUE_BUFFERS_PER_THREAD = 16;
constexpr int PLATFORM_PROF_READYQUEUE_SIZE =
    PLATFORM_MAX_CORES * PLATFORM_PROF_BUFFERS_PER_CORE +
    2 * PLATFORM_MAX_AICPU_THREADS * PLATFORM_PROF_READYQUEUE_BUFFERS_PER_THREAD +
    PLATFORM_MAX_CORES * PLATFORM_AICORE_BUFFERS_PER_CORE;

// PLATFORM_PHASE_RECORDS_PER_THREAD lives in chip_swimlane_profiling.h (16384) —
// kept beside the buffer types that use it. Do not redeclare here.

/**
 * System counter frequency (get_sys_cnt)
 * Used to convert timestamps to microseconds.
 */
constexpr uint64_t PLATFORM_PROF_SYS_CNT_FREQ = 1000000000;  // 1000 MHz

// Event timestamps are interpreted as microseconds since device startup.
// The unit and alignment with normalized syscnt still need verification on A6.
constexpr uint64_t PLATFORM_ACL_EVENT_TIMESTAMP_FREQ_HZ = 1000000;
constexpr const char *PLATFORM_ACL_EVENT_TIMESTAMP_UNIT = "device_uptime_us";

/**
 * Unified spin-wait timeout for DFX subsystem backpressure gates (system-counter
 * cycles). Every DFX collector's park loop aborts after this budget on host
 * crash / hardware failure. Expressed against PLATFORM_PROF_SYS_CNT_FREQ so it
 * scales per arch and stays a 30 s wall-clock ceiling.
 */
constexpr uint64_t PLATFORM_DFX_BACKPRESSURE_TIMEOUT_CYCLES = PLATFORM_PROF_SYS_CNT_FREQ * 30;

/**
 * Timeout duration for performance data collection (seconds)
 */
constexpr int PLATFORM_PROF_TIMEOUT_SECONDS = 30;

/**
 * Number of empty polling iterations before checking timeout
 */
constexpr int PLATFORM_PROF_EMPTY_POLLS_CHECK_NUM = 1000;

inline double cycles_to_us(uint64_t cycles) {
    return (static_cast<double>(cycles) / PLATFORM_PROF_SYS_CNT_FREQ) * 1000000.0;
}

// Profiling-related runtime flags shared through AICPU-AICore handshake.
// "Profiling" is the umbrella; each bit is a parallel diagnostics sub-feature.
#define SIMPLER_DFX_FLAG_NONE 0u
#define SIMPLER_DFX_FLAG_DUMP_ARGS (1u << 0)
#define SIMPLER_DFX_FLAG_CHIP_SWIMLANE (1u << 1)
#define SIMPLER_DFX_FLAG_PMU (1u << 2)
#define SIMPLER_DFX_FLAG_DEP_GEN (1u << 3)
#define SIMPLER_DFX_FLAG_SCOPE_STATS (1u << 4)
#define SIMPLER_DFX_FLAG_L0_SWIMLANE (1u << 6)
#define SIMPLER_GET_DFX_FLAG(flags, bit) ((((uint32_t)(flags)) & ((uint32_t)(bit))) != 0u)
#define SIMPLER_SET_DFX_FLAG(flags, bit) ((flags) |= (uint32_t)(bit))
#define SIMPLER_CLEAR_DFX_FLAG(flags, bit) ((flags) &= ~((uint32_t)(bit)))

// =============================================================================
// Args Dump Configuration
// =============================================================================

/**
 * Number of ArgsDumpRecord entries per DumpMetaBuffer.
 * Each record is 128 bytes, so one buffer = RECORDS * 128 bytes.
 */
constexpr int PLATFORM_DUMP_RECORDS_PER_BUFFER = 256;

/**
 * Pre-allocated DumpMetaBuffer count per AICPU scheduling thread.
 * Controls initial buffer supply and arena sizing.
 */
constexpr int PLATFORM_DUMP_BUFFERS_PER_THREAD = 8;

/**
 * SPSC free_queue slot count for dump metadata buffers.
 */
constexpr int PLATFORM_DUMP_SLOT_COUNT = 4;

/**
 * Expected average tensor size in bytes.
 * Used together with BUFFERS_PER_THREAD and RECORDS_PER_BUFFER to compute
 * per-thread arena size:
 *   arena = BUFFERS_PER_THREAD * RECORDS_PER_BUFFER * AVG_TENSOR_BYTES
 * Default: 8 * 256 * 65536 = 128 MB per thread.
 */
constexpr uint64_t PLATFORM_DUMP_AVG_TENSOR_BYTES = 65536;

/**
 * Maximum tensor dimensions (matches MAX_TENSOR_DIMS).
 */
constexpr int PLATFORM_DUMP_MAX_DIMS = 5;

/**
 * Ready queue capacity for dump data per AICPU thread.
 */
constexpr int PLATFORM_DUMP_READYQUEUE_SIZE = PLATFORM_MAX_AICPU_THREADS * PLATFORM_DUMP_BUFFERS_PER_THREAD * 2;

/**
 * Idle timeout duration for args dump collection (seconds).
 */
constexpr int PLATFORM_DUMP_TIMEOUT_SECONDS = 30;

// =============================================================================
// PMU Profiling Configuration
// =============================================================================

/**
 * Number of PmuRecord entries per PmuBuffer.
 */
constexpr int PLATFORM_PMU_RECORDS_PER_BUFFER = 512;

/**
 * PMU counters each core reports per measured window.
 *
 * Here rather than beside the PMU record types: the scheduler state sizes its
 * per-subtask cells by this count, and those layouts are reached from kernel
 * translation units that must not pull in the records' `TaskId` dependency.
 */
constexpr int PMU_COUNTER_COUNT = 10;

/**
 * Per-core PMU staging ring depth (AICore-side dual-issue slots).
 *
 * Constraints: ≥ in-flight task
 * depth on a single core, and ideally a power of two so the
 * `task_id % RING_SIZE` slot index compiles to a mask. Decoupled from
 * the rotating PmuBuffer so the AICore write address is stable across
 * buffer flips.
 */
constexpr int PLATFORM_PMU_AICORE_RING_SIZE = 2;

/**
 * SPSC free-queue slot count per core (Host pushes, AICPU pops).
 */
constexpr int PLATFORM_PMU_SLOT_COUNT = 4;

/**
 * Number of PmuBuffers pre-allocated per core (initial pool size).
 * Sized at 2 = 2× the Little's Law need (L≈1: PMU records are produced at the
 * slow fixed sampling rate, decoupled from submit, and the 64 B record drains
 * instantly, so peak in-flight is 1). Was 4 (a 4× over-provision). Mirrors the
 * a2a3 change (validated zero-drop on a2a3 silicon); the L≈1 argument is
 * arch-independent, but **A6 silicon onboard validation is still pending**.
 * See docs/dfx/dfx-buffer-capacity-audit.md.
 */
constexpr int PLATFORM_PMU_BUFFERS_PER_CORE = 2;

/**
 * Ready queue capacity for PMU data per AICPU thread.
 */
constexpr int PLATFORM_PMU_READYQUEUE_SIZE = PLATFORM_MAX_CORES * PLATFORM_PMU_BUFFERS_PER_CORE;

/**
 * Idle timeout duration for PMU collection (seconds).
 */
constexpr int PLATFORM_PMU_TIMEOUT_SECONDS = 30;

// =============================================================================
// dep_gen (SubmitTrace) Configuration
// =============================================================================

/**
 * Four buffers hold 4096 DepGenRecord entries. Capacity still requires A6 workload validation.
 */
constexpr int PLATFORM_DEP_GEN_RECORDS_PER_BUFFER = 1024;

/**
 * SPSC free_queue slot count for dep_gen buffers (Host→Device hand-off depth).
 */
constexpr int PLATFORM_DEP_GEN_SLOT_COUNT = 4;

/**
 * Pre-allocated DepGenBuffer count per orchestrator instance.
 */
constexpr int PLATFORM_DEP_GEN_BUFFERS_PER_INSTANCE = 4;

/**
 * Ready queue capacity for dep_gen (per AICPU thread). dep_gen is single-
 * instance (orchestrator thread), but the queue array is per-thread to match
 * the ProfilerBase contract.
 */
constexpr int PLATFORM_DEP_GEN_READYQUEUE_SIZE = PLATFORM_DEP_GEN_BUFFERS_PER_INSTANCE * 2;

/**
 * Idle timeout duration for dep_gen collection (seconds).
 */
constexpr int PLATFORM_DEP_GEN_TIMEOUT_SECONDS = 30;

// =============================================================================
// scope_stats Configuration
// =============================================================================

/**
 * Number of ScopeStatsRecord entries per ScopeStatsBuffer.
 * Each record is 52 B. Larger buffers = fewer device-side switch_buffer
 * hand-offs (barriers, helps Orch) and fewer/larger device→host drain memcpys.
 * 512 records ≈ 27 KB/buffer (×8 buffers ≈ 213 KB).
 */
constexpr int PLATFORM_SCOPE_STATS_RECORDS_PER_BUFFER = 512;

/**
 * SPSC free_queue slot count for scope_stats buffers (Host→Device hand-off depth).
 */
constexpr int PLATFORM_SCOPE_STATS_SLOT_COUNT = 8;

/**
 * Pre-allocated ScopeStatsBuffer count per orchestrator instance.
 * Sized at 4 = 4× the Little's Law need (L≈1: scope_stats records are produced
 * per scope enter/exit, decoupled from submit volume, 52 B record drains
 * instantly, peak in-flight 1). Was 8 (an 8× over-provision). Mirrors the a2a3
 * change (validated zero-drop on a2a3); L≈1 is arch-independent, but
 * **A6 silicon validation still pending**. See
 * docs/dfx/dfx-buffer-capacity-audit.md.
 */
constexpr int PLATFORM_SCOPE_STATS_BUFFERS_PER_INSTANCE = 4;

/**
 * Ready queue capacity for scope_stats (per AICPU thread). scope_stats is
 * single-instance so headroom over BUFFERS_PER_INSTANCE is small.
 */
constexpr int PLATFORM_SCOPE_STATS_READYQUEUE_SIZE = PLATFORM_SCOPE_STATS_BUFFERS_PER_INSTANCE * 2;

/**
 * Idle timeout duration for scope_stats collection (seconds).
 */
constexpr int PLATFORM_SCOPE_STATS_TIMEOUT_SECONDS = 30;

// =============================================================================
// Register Communication Configuration
// =============================================================================

// Register IDs describe the command and reply roles on both platforms.
constexpr uint32_t REG_SPR_IPC0_OFFSET = 0x5500;  // IPC0, AICPU to AICore
constexpr uint32_t REG_SPR_IPC4_OFFSET = 0x5520;  // IPC4, AICore to AICPU
constexpr uint32_t REG_SPR_CTRL_OFFSET = 0x0;     // AICore internal CTRL SPR (bit0 = PMU enable)

// Exit signal for AICore shutdown
constexpr uint32_t AICORE_EXIT_SIGNAL = 0x7FFFFFF0;
// A calendar lifecycle word advances the START generation in bits 1–30 on each launch.
// EXIT sets the low bit.
constexpr uint32_t AICORE_LIFECYCLE_EXIT_BIT = 1U;
constexpr uint32_t AICORE_LIFECYCLE_GENERATION_MASK = 0x7ffffffeU;

// Physical core ID mask for get_coreid()
constexpr uint32_t AICORE_COREID_MASK = 0x0FFF;

// PMU offsets inherited from DAV_3510, pending validation on A6. Values ported from pypto
// aicore_prof_dav3510_pmu.h. Accessed by AICPU through the per-core PMU
// register block (separate from the AICore SPR block used for IPC0
// and IPC4). AICore does not touch these — it only toggles its internal
// CTRL SPR (REG_SPR_CTRL_OFFSET) for per-task counter gating.
constexpr uint32_t REG_MMIO_PMU_CTRL_0_OFFSET = 0x4200;      // PMU framework enable (GLB_PMU_EN | USER | SAMPLE)
constexpr uint32_t REG_MMIO_PMU_CTRL_1_OFFSET = 0x2400;      // PMU secondary control
constexpr uint32_t REG_MMIO_PMU_CNT0_OFFSET = 0x4210;        // Event counter 0
constexpr uint32_t REG_MMIO_PMU_CNT1_OFFSET = 0x4218;        // Event counter 1
constexpr uint32_t REG_MMIO_PMU_CNT2_OFFSET = 0x4220;        // Event counter 2
constexpr uint32_t REG_MMIO_PMU_CNT3_OFFSET = 0x4228;        // Event counter 3
constexpr uint32_t REG_MMIO_PMU_CNT4_OFFSET = 0x4230;        // Event counter 4
constexpr uint32_t REG_MMIO_PMU_CNT5_OFFSET = 0x4238;        // Event counter 5
constexpr uint32_t REG_MMIO_PMU_CNT6_OFFSET = 0x4240;        // Event counter 6
constexpr uint32_t REG_MMIO_PMU_CNT7_OFFSET = 0x4248;        // Event counter 7
constexpr uint32_t REG_MMIO_PMU_CNT8_OFFSET = 0x4250;        // Event counter 8
constexpr uint32_t REG_MMIO_PMU_CNT9_OFFSET = 0x4254;        // Event counter 9
constexpr uint32_t REG_MMIO_PMU_CNT_TOTAL0_OFFSET = 0x4260;  // Total cycle counter, low 32 bits
constexpr uint32_t REG_MMIO_PMU_CNT_TOTAL1_OFFSET = 0x4264;  // Total cycle counter, high 32 bits
constexpr uint32_t REG_MMIO_PMU_START_CYC0_OFFSET = 0x42A0;  // Counting-range start cycle, low 32 bits
constexpr uint32_t REG_MMIO_PMU_START_CYC1_OFFSET = 0x42A4;  // Counting-range start cycle, high 32 bits
constexpr uint32_t REG_MMIO_PMU_STOP_CYC0_OFFSET = 0x42A8;   // Counting-range stop cycle, low 32 bits
constexpr uint32_t REG_MMIO_PMU_STOP_CYC1_OFFSET = 0x42AC;   // Counting-range stop cycle, high 32 bits
constexpr uint32_t REG_MMIO_PMU_CNT0_IDX_OFFSET = 0x2500;    // Event selector for CNT0
constexpr uint32_t REG_MMIO_PMU_CNT1_IDX_OFFSET = 0x2504;    // Event selector for CNT1
constexpr uint32_t REG_MMIO_PMU_CNT2_IDX_OFFSET = 0x2508;    // Event selector for CNT2
constexpr uint32_t REG_MMIO_PMU_CNT3_IDX_OFFSET = 0x250C;    // Event selector for CNT3
constexpr uint32_t REG_MMIO_PMU_CNT4_IDX_OFFSET = 0x2510;    // Event selector for CNT4
constexpr uint32_t REG_MMIO_PMU_CNT5_IDX_OFFSET = 0x2514;    // Event selector for CNT5
constexpr uint32_t REG_MMIO_PMU_CNT6_IDX_OFFSET = 0x2518;    // Event selector for CNT6
constexpr uint32_t REG_MMIO_PMU_CNT7_IDX_OFFSET = 0x251C;    // Event selector for CNT7
constexpr uint32_t REG_MMIO_PMU_CNT8_IDX_OFFSET = 0x2520;    // Event selector for CNT8
constexpr uint32_t REG_MMIO_PMU_CNT9_IDX_OFFSET = 0x2524;    // Event selector for CNT9

constexpr uint32_t REG_MMIO_L0_EN_OFFSET = 0x00C4;
constexpr uint32_t REG_MMIO_L0_GLOBAL_EN_OFFSET = 0xB000;
constexpr uint32_t REG_MMIO_L0_BUF_LEN_OFFSET = 0xB004;
constexpr uint32_t REG_MMIO_L0_GLITCH_FILTER_OFFSET = 0xB008;
constexpr uint32_t REG_MMIO_L0_BASE_LO_OFFSET = 0xB00C;
constexpr uint32_t REG_MMIO_L0_BASE_HI_OFFSET = 0xB010;
constexpr uint32_t REG_MMIO_L0_WPTR_OFFSET = 0xB01C;
constexpr uint32_t REG_MMIO_L0_SAMP_WRT_OFFSET = 0xB028;

// PMU_CTRL_0 enable value: GLB_PMU_EN | (USER_PMU_MODE_EN << 1) | (SAMPLE_PMU_MODE_EN << 2)
constexpr uint32_t REG_MMIO_PMU_CTRL_0_ENABLE_VAL = 0x7;
// PMU_CTRL_1 enable value: GLB_PMU_EN in the second control register
constexpr uint32_t REG_MMIO_PMU_CTRL_1_ENABLE_VAL = 0x1;

/**
 * Register identifier for unified read_reg/write_reg interface.
 *
 * The PMU counter slots (PMU_CNT0..PMU_CNT9) and event selector slots
 * (PMU_CNT0_IDX..PMU_CNT9_IDX) are assigned contiguous values so that
 * reg_index(base, i) can index into them as arrays. Keep these runs
 * contiguous — static_asserts below enforce this.
 */
enum class RegId : uint8_t {
    IPC0 = 0,  // Task dispatch (AICPU→AICore)
    IPC4 = 1,  // Status (AICore→AICPU)
    CTRL = 2,  // AICore internal CTRL SPR (PMU enable, etc.) — AICore-only

    // PMU framework (AICPU-only; AICore does not access these)
    PMU_CTRL_0 = 3,
    PMU_CTRL_1 = 4,

    // PMU counters (10 contiguous slots)
    PMU_CNT0 = 5,
    PMU_CNT1 = 6,
    PMU_CNT2 = 7,
    PMU_CNT3 = 8,
    PMU_CNT4 = 9,
    PMU_CNT5 = 10,
    PMU_CNT6 = 11,
    PMU_CNT7 = 12,
    PMU_CNT8 = 13,
    PMU_CNT9 = 14,

    // PMU total cycle counter (64-bit split across two 32-bit regs)
    PMU_CNT_TOTAL0 = 15,
    PMU_CNT_TOTAL1 = 16,

    // PMU counting-range start/stop cycle bounds
    PMU_START_CYC0 = 17,
    PMU_START_CYC1 = 18,
    PMU_STOP_CYC0 = 19,
    PMU_STOP_CYC1 = 20,

    // PMU event selectors (10 contiguous slots, parallel to PMU_CNT0..CNT9)
    PMU_CNT0_IDX = 21,
    PMU_CNT1_IDX = 22,
    PMU_CNT2_IDX = 23,
    PMU_CNT3_IDX = 24,
    PMU_CNT4_IDX = 25,
    PMU_CNT5_IDX = 26,
    PMU_CNT6_IDX = 27,
    PMU_CNT7_IDX = 28,
    PMU_CNT8_IDX = 29,
    PMU_CNT9_IDX = 30,
    L0_EN = 31,
    L0_GLOBAL_EN = 32,
    L0_BUF_LEN = 33,
    L0_GLITCH_FILTER = 34,
    L0_BASE_LO = 35,
    L0_BASE_HI = 36,
    L0_WPTR = 37,
    L0_SAMP_WRT = 38,
};

static_assert(
    static_cast<int>(RegId::PMU_CNT9) - static_cast<int>(RegId::PMU_CNT0) == 9,
    "PMU_CNT0..PMU_CNT9 must be contiguous for reg_index()"
);
static_assert(
    static_cast<int>(RegId::PMU_CNT9_IDX) - static_cast<int>(RegId::PMU_CNT0_IDX) == 9,
    "PMU_CNT0_IDX..PMU_CNT9_IDX must be contiguous for reg_index()"
);

/**
 * Map RegId to hardware register offset
 */
constexpr uint32_t reg_offset(RegId reg) {
    switch (reg) {
    case RegId::IPC0:
        return REG_SPR_IPC0_OFFSET;
    case RegId::IPC4:
        return REG_SPR_IPC4_OFFSET;
    case RegId::CTRL:
        return REG_SPR_CTRL_OFFSET;
    case RegId::PMU_CTRL_0:
        return REG_MMIO_PMU_CTRL_0_OFFSET;
    case RegId::PMU_CTRL_1:
        return REG_MMIO_PMU_CTRL_1_OFFSET;
    case RegId::PMU_CNT0:
        return REG_MMIO_PMU_CNT0_OFFSET;
    case RegId::PMU_CNT1:
        return REG_MMIO_PMU_CNT1_OFFSET;
    case RegId::PMU_CNT2:
        return REG_MMIO_PMU_CNT2_OFFSET;
    case RegId::PMU_CNT3:
        return REG_MMIO_PMU_CNT3_OFFSET;
    case RegId::PMU_CNT4:
        return REG_MMIO_PMU_CNT4_OFFSET;
    case RegId::PMU_CNT5:
        return REG_MMIO_PMU_CNT5_OFFSET;
    case RegId::PMU_CNT6:
        return REG_MMIO_PMU_CNT6_OFFSET;
    case RegId::PMU_CNT7:
        return REG_MMIO_PMU_CNT7_OFFSET;
    case RegId::PMU_CNT8:
        return REG_MMIO_PMU_CNT8_OFFSET;
    case RegId::PMU_CNT9:
        return REG_MMIO_PMU_CNT9_OFFSET;
    case RegId::PMU_CNT_TOTAL0:
        return REG_MMIO_PMU_CNT_TOTAL0_OFFSET;
    case RegId::PMU_CNT_TOTAL1:
        return REG_MMIO_PMU_CNT_TOTAL1_OFFSET;
    case RegId::PMU_START_CYC0:
        return REG_MMIO_PMU_START_CYC0_OFFSET;
    case RegId::PMU_START_CYC1:
        return REG_MMIO_PMU_START_CYC1_OFFSET;
    case RegId::PMU_STOP_CYC0:
        return REG_MMIO_PMU_STOP_CYC0_OFFSET;
    case RegId::PMU_STOP_CYC1:
        return REG_MMIO_PMU_STOP_CYC1_OFFSET;
    case RegId::PMU_CNT0_IDX:
        return REG_MMIO_PMU_CNT0_IDX_OFFSET;
    case RegId::PMU_CNT1_IDX:
        return REG_MMIO_PMU_CNT1_IDX_OFFSET;
    case RegId::PMU_CNT2_IDX:
        return REG_MMIO_PMU_CNT2_IDX_OFFSET;
    case RegId::PMU_CNT3_IDX:
        return REG_MMIO_PMU_CNT3_IDX_OFFSET;
    case RegId::PMU_CNT4_IDX:
        return REG_MMIO_PMU_CNT4_IDX_OFFSET;
    case RegId::PMU_CNT5_IDX:
        return REG_MMIO_PMU_CNT5_IDX_OFFSET;
    case RegId::PMU_CNT6_IDX:
        return REG_MMIO_PMU_CNT6_IDX_OFFSET;
    case RegId::PMU_CNT7_IDX:
        return REG_MMIO_PMU_CNT7_IDX_OFFSET;
    case RegId::PMU_CNT8_IDX:
        return REG_MMIO_PMU_CNT8_IDX_OFFSET;
    case RegId::PMU_CNT9_IDX:
        return REG_MMIO_PMU_CNT9_IDX_OFFSET;
    case RegId::L0_EN:
        return REG_MMIO_L0_EN_OFFSET;
    case RegId::L0_GLOBAL_EN:
        return REG_MMIO_L0_GLOBAL_EN_OFFSET;
    case RegId::L0_BUF_LEN:
        return REG_MMIO_L0_BUF_LEN_OFFSET;
    case RegId::L0_GLITCH_FILTER:
        return REG_MMIO_L0_GLITCH_FILTER_OFFSET;
    case RegId::L0_BASE_LO:
        return REG_MMIO_L0_BASE_LO_OFFSET;
    case RegId::L0_BASE_HI:
        return REG_MMIO_L0_BASE_HI_OFFSET;
    case RegId::L0_WPTR:
        return REG_MMIO_L0_WPTR_OFFSET;
    case RegId::L0_SAMP_WRT:
        return REG_MMIO_L0_SAMP_WRT_OFFSET;
    }
    return 0;  // unreachable: all RegId cases handled above
}

/**
 * Index into a contiguous RegId run (e.g. reg_index(PMU_CNT0, 3) == PMU_CNT3).
 * Caller is responsible for keeping `i` within the run's length.
 */
constexpr RegId reg_index(RegId base, int i) { return static_cast<RegId>(static_cast<uint8_t>(base) + i); }

// =============================================================================
// Simulated Register Sparse Mapping Configuration
// =============================================================================

/**
 * The register layout is sparse with three non-contiguous regions:
 * - Page 0: 0x0000-0x0FFF  (AICore SPR low: CTRL at 0x0)
 * - Page 2: 0x2400-0x43FF  (PMU MMIO: CNT*_IDX 0x2500-0x2524, CTRL_1 0x2400,
 *                            CTRL_0 0x4200, CNT0-9 0x4210-0x4254, TOTAL 0x4260-64,
 *                            START/STOP_CYC 0x42A0-0x42AC)
 * - Page 1: 0x5000-0x5FFF  (AICore SPR high: IPC0 at 0x5500, IPC4 at 0x5520)
 *
 * To save memory, we allocate three separate pages per core instead of
 * a single 24KB block.
 */
constexpr uint32_t SIM_REG_PAGE0_SIZE = 0x1000;  // 4KB for page 0x0000-0x0FFF
constexpr uint32_t SIM_REG_PAGE2_SIZE = 0x2000;  // 8KB for PMU page 0x2400-0x43FF
constexpr uint32_t SIM_REG_PAGE1_SIZE = 0x1000;  // 4KB for page 0x5000-0x5FFF
constexpr uint32_t SIM_REG_PAGE2_BASE = 0x2400;  // Base address of PMU page
constexpr uint32_t SIM_REG_PAGE1_BASE = 0x5000;  // Base address of SPR high page

// Total size per core (three pages = 16KB)
constexpr uint32_t SIM_REG_TOTAL_SIZE = SIM_REG_PAGE0_SIZE + SIM_REG_PAGE2_SIZE + SIM_REG_PAGE1_SIZE;

/**
 * Calculate actual memory pointer for a hardware register offset in sparse layout
 *
 * Simple byte-pointer arithmetic for sparse register mapping.
 * Callers are responsible for casting to/from uint8_t*.
 *
 * @param reg_base  Base address of the sparse register block (page 0 start)
 * @param offset    Hardware register offset (e.g., 0x5500, 0x5520, 0x2500, 0x4210)
 * @return Pointer to the actual memory location (as uint8_t*)
 */
inline volatile uint8_t *sparse_reg_ptr(volatile uint8_t *reg_base, uint32_t offset) {
    if (offset < SIM_REG_PAGE2_BASE) {
        // Register in page 0 (0x0000-0x0FFF)
        return reg_base + offset;
    } else if (offset < SIM_REG_PAGE1_BASE) {
        // Register in page 2 (PMU, 0x2400-0x43FF)
        return reg_base + SIM_REG_PAGE0_SIZE + (offset - SIM_REG_PAGE2_BASE);
    } else {
        // Register in page 1 (0x5000-0x5FFF)
        return reg_base + SIM_REG_PAGE0_SIZE + SIM_REG_PAGE2_SIZE + (offset - SIM_REG_PAGE1_BASE);
    }
}

// =============================================================================
// Hardware Configuration Constants
// =============================================================================

/**
 * Number of sub-cores per AICore
 * Each cluster contains one Cube and the platform-specific number of Vector cores.
 */
constexpr uint32_t PLATFORM_SUB_CORES_PER_AICORE = PLATFORM_CORES_PER_BLOCKDIM;

// Physical IDs include inactive slots on both dies.
constexpr uint32_t PLATFORM_NUM_DIES = 2;
constexpr uint32_t PLATFORM_PHYSICAL_CLUSTERS = 70;
constexpr uint32_t PLATFORM_CORE_IDS_PER_DIE = 70;
constexpr uint32_t PLATFORM_PHYSICAL_CORE_IDS = 140;
static_assert(PLATFORM_CORE_IDS_PER_DIE == PLATFORM_AICORE_PER_DIE * PLATFORM_CORES_PER_BLOCKDIM);
static_assert(PLATFORM_PHYSICAL_CORE_IDS == PLATFORM_CORE_IDS_PER_DIE * PLATFORM_NUM_DIES);

// =============================================================================
// ACK/FIN Dual-State Register Protocol
// =============================================================================

/**
 * AICPU-AICore task handshake protocol via IPC4 register
 *
 * Register format: [bit 31: state | low 31 bits: task_id]
 * State: ACK (0) = task received, FIN (1) = task completed
 */

#define TASK_ID_MASK 0x7FFFFFFFU
#define TASK_STATE_MASK 0x80000000U

enum : uint8_t { TASK_ACK_STATE = 0, TASK_FIN_STATE = 1 };

#define EXTRACT_TASK_ID(regval) (static_cast<int>((regval) & TASK_ID_MASK))
#define EXTRACT_TASK_STATE(regval) (static_cast<int>(((regval) & TASK_STATE_MASK) >> 31))
#define MAKE_ACK_VALUE(task_id) (static_cast<uint64_t>((task_id) & TASK_ID_MASK))
#define MAKE_FIN_VALUE(task_id) (static_cast<uint64_t>(((task_id) & TASK_ID_MASK) | TASK_STATE_MASK))

// These values are RESERVED and must never be used as real task IDs.
// Valid task IDs: 0 to 0x7FFFFFEF (2147483631)
enum : uint32_t {
    AICORE_IDLE_TASK_ID = 0x7FFFFFFFU,
    AICORE_EXIT_TASK_ID = 0x7FFFFFFEU,
    AICPU_IDLE_TASK_ID = 0x7FFFFFFDU,
};
#define AICORE_IDLE_VALUE MAKE_FIN_VALUE(AICORE_IDLE_TASK_ID)

#define AICORE_EXITED_VALUE MAKE_FIN_VALUE(AICORE_EXIT_TASK_ID)

// Reserved FIN encodings excluded by the scheduler's task-ID allocator.
constexpr uint32_t AICORE_EXIT_NONCE_0 = 0xfffffff1U;
constexpr uint32_t AICORE_EXIT_NONCE_1 = 0xfffffff2U;

// =============================================================================
// Task State Constants
// =============================================================================

/**
 * Invalid task ID sentinel value
 * Used to indicate that pending_task_ids_ or running_task_ids_ slot is empty.
 */
constexpr int AICPU_TASK_INVALID = -1;
