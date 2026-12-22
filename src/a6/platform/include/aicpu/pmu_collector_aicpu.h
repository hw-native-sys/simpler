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
 * @file pmu_collector_aicpu.h
 * @brief AICPU-side PMU collection interface (a6)
 *
 * Initialization programs the per-core counters and acquires buffers.
 * IPC4 and Calendar use separate staging interfaces and share buffer
 * accounting, publication and register restoration. A6 HBG currently
 * rejects PMU requests.
 */

#pragma once

#include <cstdint>

#include "common/core_type.h"
#include "common/pmu_profiling.h"

extern "C" void set_platform_pmu_base(uint64_t pmu_data_base);
extern "C" uint64_t get_platform_pmu_base();
extern "C" void set_pmu_enabled(bool enable);
extern "C" bool is_pmu_enabled();

/**
 * Initialize PMU for all cores.
 *
 * For each logical core i in [0, num_cores):
 *   - Resolve the PMU MMIO base from physical_core_ids[i] via the platform's
 *     register-base table (`get_platform_regs()`).
 *   - Program event selectors (PMU_CNT0_IDX..CNT9_IDX).
 *   - Start counters (set PMU_CTRL_0 and PMU_CTRL_1).
 *   - Pop an initial PmuBuffer from the per-core free_queue.
 *   - Cache the per-core stable PmuAicoreRing pointer (host-published into
 *     PmuBufferState::aicore_ring_ptr at SHM init time) so the PMU
 *     complete-path can read AICore-written slots without touching SHM.
 *
 * AICore resolves its own MMIO base independently at kernel entry from the
 * same `regs` table via `regs[get_physical_core_id()]`, so this init does
 * **not** need to publish a separate per-core table for AICore.
 *
 * On sim (or when a core has no PMU reg addr), the core is skipped for MMIO
 * programming. AICore no-ops the read if its resolved reg_base is 0.
 *
 * Profiling state lives outside Handshake — this function does **not**
 * touch any Handshake field.
 *
 * @param physical_core_ids   Array of hardware physical core ids (length num_cores)
 * @param event_type         This invocation's published descriptor selection.
 * @param num_cores           Number of active AICore workers
 */
void pmu_aicpu_init(const uint32_t *physical_core_ids, int num_cores, PmuEventType event_type);

/**
 * On IPC4 FIN, validate the dispatch token and commit the matching
 * per-core ring slot. Buffer rotation leaves the ring address fixed.
 *
 * @param core_id     Logical core index
 * @param thread_idx  AICPU thread index (selects ready_queue)
 * @param reg_task_id Register dispatch token (slot match key)
 * @param task_id     Identity to store in the PmuRecord
 * @param func_id     kernel_id from the completed task slot
 * @param core_type   AIC or AIV
 */
void pmu_aicpu_complete_record(
    int core_id, int thread_idx, uint32_t reg_task_id, TaskId task_id, uint32_t func_id, CoreType core_type
);

/**
 * Commit a Calendar subtask snapshot supplied by the caller. Calendar
 * dispatches on-core, so AICPU receives no per-task IPC4 FIN.
 *
 * @param core_id       Logical core index the subtask executed on
 * @param thread_idx    AICPU thread index (selects ready_queue)
 * @param task_id       Identity to store in the PmuRecord
 * @param func_id       kernel_id of the executed subtask
 * @param core_type     AIC or AIV
 * @param total_cycles  PMU_CNT_TOTAL as the core read it
 * @param counters      PMU_COUNTER_COUNT event counters
 */
void pmu_aicpu_record_staged_task(
    int core_id, int thread_idx, TaskId task_id, uint32_t func_id, CoreType core_type, uint64_t total_cycles,
    const uint32_t *counters
);

/**
 * Per-thread PMU buffer flush. Mirrors a2a3 pmu_aicpu_flush_buffers().
 *
 * For each core in cur_thread_cores, enqueue its non-empty PmuBuffer into the
 * thread's ready_queue so the host collector can pick it up.
 *
 * @param thread_idx        AICPU thread index (selects ready_queue)
 * @param cur_thread_cores  Array of logical core ids owned by this thread
 * @param core_num          Entries in cur_thread_cores
 */
void pmu_aicpu_flush_buffers(int thread_idx, const int *cur_thread_cores, int core_num);

/**
 * Per-thread PMU finalize: restore CTRL registers for this thread's cores.
 *
 * @param cur_thread_cores  Array of logical core ids owned by this thread
 * @param core_num          Entries in cur_thread_cores
 */
void pmu_aicpu_finalize(const int *cur_thread_cores, int core_num);
/**
 * Name the bank array this collector's producers publish their per-run
 * accounting into, and which bank belongs to the launching run.
 *
 * One producer per core, so the bank holds `PLATFORM_MAX_CORES` entries. A zero
 * base is the default path: nothing is published, and the host owns the counter
 * reset and reads the live counters as it does without retention.
 */
extern "C" void set_platform_pmu_run_terminal(uint64_t bank);

/**
 * Settle one core's accounting for this run into its terminal entry, after
 * every path that can still change one of its counters.
 *
 * @param core_id Logical core index
 */
void pmu_aicpu_close_run(int core_id);

/**
 * Settle every core this thread owns, at the thread's own exit.
 *
 * Core ownership is a partition, so the thread retiring a core is the only one
 * that settles it and no core is settled twice. Runs before the registers are
 * restored and before the cores are retired: those are what stop the producer,
 * and this reads the counters the producer wrote.
 *
 * @param core_ids This thread's cores
 * @param core_num How many of them
 */
void pmu_aicpu_close_run_cores(const int32_t *core_ids, int32_t core_num);
