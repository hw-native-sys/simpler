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
#include "aicpu/native_invocation_entry.h"
#include "aicpu/soc_frequency_aicpu.h"
#include "aicpu/abort_aicore_startup.h"
#include "aicpu_loader/finalize_args.h"
#include "aicpu/cache_maintenance.h"
#include "common/memory_barrier.h"
#include <atomic>

#include "common/unified_log.h"
#include "common/kernel_args.h"
#include "common/execution_gate.h"
#include "common/platform_config.h"
#include "aicpu/platform_entry_args.h"
#include "aicpu/runtime_launch_view.h"
#include "aicpu/cache_maintenance.h"
#include "aicpu/hbg_execution_image.h"
#include "aicpu/aicpu_device_config.h"
#include "aicpu/dep_gen_collector_aicpu.h"
#include "aicpu/device_log.h"
#include "aicpu/device_phase_aicpu.h"
#include "aicpu/device_run_result_base_aicpu.h"
#include "aicpu/dfx_execution_aicpu.h"
#include "aicpu/device_time.h"
#include "aicpu/chip_swimlane_collector_aicpu.h"
#include "aicpu/pmu_collector_aicpu.h"
#include "aicpu/platform_regs.h"
#include "aicpu/platform_aicpu_affinity.h"
#include "aicpu/thread_scheduling.h"
#include "aicpu/scope_stats_collector_aicpu.h"
#include "aicpu/args_dump_aicpu.h"
#include "runtime.h"

// Device timing capture: KernelArgs.device_wall_data_base addresses a fixed
// header followed by per-thread phase records and an optional task-timing tail.
// Each callback records RunWall by launch index, including filtered callbacks.
// Selected callbacks record sub-phases by execution role. The last participant
// flags tail use so the host can skip its D2H when no task was tagged.

// Forward declaration of aicpu_execute (implemented in aicpu_executor.cpp).
// simpler_aicpu_register_callable is NOT declared/forwarded here: it is
// exported directly by the TMARB runtime (host_build_graph does not export it).
extern "C" int aicpu_execute(Runtime *arg);

static ParallelHbgExecutionImage execution_image;
// Small source ranges cost less to maintain serially than the cohort rendezvous.
// This conservative A3 cutoff keeps the parallel path for large launch images.
static constexpr size_t kParallelImageMinPacketBytes = 256 * 1024;
static bool parallel_execution_image{false};

/**
 * AICPU kernel main execution entry point.
 *
 * Called per-thread by the main aicpu_scheduler. Host registers this SO via
 * `rtsBinaryLoadFromFile` (JSON load, cpuKernelMode=0) and resolves this
 * symbol via `rtsFuncGetByName`; each per-task launch goes through
 * `rtsLaunchCpuKernel` on the cached `rtFuncHandle`. The bootstrap dispatcher
 * only writes this SO to the preinstall path — it does not dlsym this symbol
 * itself.
 *
 * @param arg Pointer to the front-less KernelArgs payload (runtime_args @ 0)
 * @return 0 on success, non-zero on error
 */
static void bind_platform_task(KernelArgs *k_args) {
    // Per-device invariants (log config, orch device id) were latched once by
    // simpler_aicpu_init at worker init; only the per-run register tables and
    // profiling-buffer bases are pushed here.
    set_platform_regs(k_args->regs);
    set_platform_dump_base(k_args->dump_data_base);
    set_platform_dump_args_run_terminal(k_args->args_dump_run_terminal_bank);
    set_dump_args_enabled(SIMPLER_GET_DFX_FLAG(k_args->enable_profiling_flag, SIMPLER_DFX_FLAG_DUMP_ARGS));
    set_platform_chip_swimlane_base(k_args->chip_swimlane_data_base);
    set_platform_chip_swimlane_run_terminal_bank(k_args->chip_swimlane_run_terminal_bank);
    set_platform_chip_swimlane_aicore_rotation_table(k_args->chip_swimlane_aicore_rotation_table);
    set_chip_swimlane_enabled(SIMPLER_GET_DFX_FLAG(k_args->enable_profiling_flag, SIMPLER_DFX_FLAG_CHIP_SWIMLANE));
    set_platform_pmu_base(k_args->pmu_data_base);
    set_platform_pmu_reg_addrs(k_args->pmu_reg_addrs);
    set_platform_pmu_run_terminal(k_args->pmu_run_terminal_bank);
    set_pmu_enabled(SIMPLER_GET_DFX_FLAG(k_args->enable_profiling_flag, SIMPLER_DFX_FLAG_PMU));
    set_platform_dep_gen_base(k_args->dep_gen_data_base);
    set_platform_dep_gen_run_terminal(k_args->dep_gen_run_terminal_bank);
    set_dep_gen_enabled(SIMPLER_GET_DFX_FLAG(k_args->enable_profiling_flag, SIMPLER_DFX_FLAG_DEP_GEN));
    set_scope_stats_enabled(SIMPLER_GET_DFX_FLAG(k_args->enable_profiling_flag, SIMPLER_DFX_FLAG_SCOPE_STATS));
    set_platform_scope_stats_base(k_args->scope_stats_data_base);
    set_platform_scope_stats_run_terminal(k_args->scope_stats_run_terminal_bank);
}

static int execute_platform_task(void *arg, Runtime *runtime, const PlatformEntryArgs &entry_args) {
    // Log severity was snapshot once by simpler_aicpu_init at worker init; the
    // resident SO keeps it across launches, so exec does not re-snapshot.
    if (arg == nullptr) {
        LOG_ERROR("%s", "Invalid kernel arguments: null pointer");
        return -1;
    }

    KernelArgs *k_args = reinterpret_cast<KernelArgs *>(arg);

    if (runtime == nullptr) {
        LOG_ERROR("%s", "Invalid runtime_args: null pointer");
        return -1;
    }

    // CANN workers retain their policy across calls; continuous RT polling
    // can exhaust the device's real-time CPU budget.
    const int scheduling_error = use_normal_aicpu_scheduling();
    if (scheduling_error != 0) {
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true, std::memory_order_relaxed)) {
            LOG_WARN("AICPU normal scheduling unavailable: errno=%d; retaining current policy", scheduling_error);
        }
    }

    // Publish the phase-buffer base so the finer preamble/so_load/graph_build/
    // post_orch + orch/sched phases stamped inside aicpu_execute / the scheduler
    // resolve their per-thread slot via platform_aicpu_affinity_thread_idx()
    // (no C++ thread_local — see docs/dynamic-linking.md). Idempotent across the
    // concurrent exec threads (same base).
    const uint64_t wall_base = k_args->device_wall_data_base;
    set_platform_phase_base(wall_base);
    // This thread's own view of the launch package, published under its gate
    // survivor index so no other thread writes the slot and no other thread's
    // arguments are borrowed. Base and offset stay separate: the runtime forms
    // the payload address only after checking both against its descriptor.
    const int32_t role = platform_aicpu_affinity_thread_idx();
    set_platform_entry_args(role, entry_args);

    const int rc = aicpu_time_executor(wall_base, role, [runtime] {
        return aicpu_execute(runtime);
    });
    if (rc != 0) {
        LOG_ERROR("simpler_aicpu_exec: aicpu_execute failed with rc=%d", rc);
    }
    return rc;
}

static ExecutionGateOutcome enter_execution_gate(const KernelArgs &args) {
    if (args.execution_gate_address == 0) {
        return args.execution_gate_identity == 0 && args.execution_gate_generation == 0 ? ExecutionGateOutcome::Go :
                                                                                          ExecutionGateOutcome::Invalid;
    }
    if (args.execution_gate_address % alignof(ExecutionGateRecord) != 0) return ExecutionGateOutcome::Invalid;
    auto *gate = reinterpret_cast<ExecutionGateRecord *>(args.execution_gate_address);
    cache_invalidate_range(&gate->header, sizeof(gate->header));
    const auto outcome = execution_gate_outcome(
        gate->header.version, gate->header.decision, gate->header.identity, gate->header.generation,
        args.execution_gate_identity, args.execution_gate_generation
    );
    __atomic_store_n(&gate->aicpu.outcome, static_cast<uint32_t>(outcome), __ATOMIC_RELEASE);
    cache_flush_range(&gate->aicpu, sizeof(gate->aicpu));
    return outcome;
}

extern "C" __attribute__((visibility("default"))) int simpler_aicpu_exec_abi2(void *arg) {
    if (arg == nullptr) return -1;
    auto *args = static_cast<KernelArgs *>(arg);
    const uint64_t wall_base = args->device_wall_data_base;
    const uint64_t wall_start = wall_base != 0 ? get_sys_cnt_aicpu() : 0;
    const auto gate = enter_execution_gate(*args);
    if (gate == ExecutionGateOutcome::Cancel) return 0;
    if (gate != ExecutionGateOutcome::Go) return -1;
    RuntimeLaunchView runtime_view;
    auto *runtime = runtime_view.bind(*args);
    const bool rejected_payload = runtime == nullptr;
    if (rejected_payload) {
        runtime = runtime_view.control_for_rejection();
        if (runtime == nullptr) return -1;
    }
    bind_platform_task(args);
    NativeInvocationEntry invocation{
        runtime->get_aicpu_launch_count(),
        args->run_result_data_base,
        aicpu_begin_native_invocation,
        aicpu_reset_execution_entry,
        aicpu_finish_native_invocation,
        runtime_view.execution_image(),
        [](const void *image, size_t bytes) {
            parallel_execution_image = bytes >= kParallelImageMinPacketBytes;
            if (parallel_execution_image) return execution_image.prepare(image, bytes, cache_invalidate_range);
            return restore_hbg_execution_image(image, bytes, cache_invalidate_range, cache_flush_range);
        },
        runtime_view.execution_image_bytes(),
        rejected_payload ? -1 : 0,
        args->dfx_execution_control,
        args->dfx_recording_key,
        args->dfx_enabled_features,
        configure_dfx_execution_aicpu,
        aicpu_finish_dfx_execution
    };
    auto initializer = invocation.initializer();
    initializer.select_sampler = select_frequency_sampler;
    const auto entry = platform_aicpu_entry_gate_filter(
        runtime->get_aicpu_allowed_cpus(), runtime->get_aicpu_allowed_cpu_count(), invocation.callbacks, initializer
    );
    const int status = invocation.complete(
        entry,
        [arg, runtime, args, &runtime_view, has_image = runtime_view.execution_image() != nullptr] {
            if (has_image && parallel_execution_image) {
                const int32_t index = platform_aicpu_affinity_thread_idx();
                const int32_t count = runtime->get_aicpu_allowed_cpu_count();
                const int32_t image_rc =
                    execution_image.restore(index, count, cache_invalidate_range, cache_flush_range);
                if (image_rc != 0) {
                    // Admission succeeded, so an effective participant owns
                    // cancellation. Its finish contribution follows retirement.
                    if (index == count - 1) (void)abort_aicore_startup(runtime, args->regs);
                    return image_rc;
                }
            }
            return execute_platform_task(arg, runtime, runtime_view.entry_args());
        },
        [runtime, args] {
            (void)abort_aicore_startup(runtime, args->regs);
        },
        [&entry] {
            finish_frequency_role(entry);
            return platform_aicpu_affinity_bind_thread(nullptr);
        }
    );
    if (wall_base != 0) {
        aicpu_record_run_wall(wall_base, entry.callback_index, wall_start, get_sys_cnt_aicpu());
    }
    return status;
}

/**
 * AICPU per-device init entry point.
 *
 * Worker init publishes the device configuration and SDMA address before
 * registering or executing any callable. The resident AICPU SO retains these
 * values across task launches.
 *
 * @param arg Pointer to an InitArgs payload
 * @return 0 on success, non-zero on error
 */
extern "C" __attribute__((visibility("default"))) int simpler_aicpu_init(void *arg) {
    init_log_switch();
    if (arg == nullptr) {
        LOG_ERROR("%s", "Invalid init kernel arguments: null pointer");
        return -1;
    }

    InitArgs *init_args = reinterpret_cast<InitArgs *>(arg);
    // One-shot for the Worker's life: this entry runs once and no host-side
    // set_level reaches here afterwards. Deliberate — see docs/logging.md.
    set_log_level(static_cast<int>(init_args->log_level));
    set_orch_device_id(static_cast<int>(init_args->device_id));
    set_scheduler_timeout_ms(static_cast<int>(init_args->scheduler_timeout_ms));
    for (int k = 0; k < DMA_WORKSPACE_KIND_COUNT; ++k) {
        set_dma_workspace_addr(k, init_args->dma_workspace_addr[k]);
    }
    set_dev_l2_cache_offset(init_args->l2_cache_offset);

    return 0;
}

// Each executor owns only its backend's persistent resources. The host calls
// this after supported eager runs retire, before unloading RTS registration.
extern "C" int32_t aicpu_release_callables();
extern "C" __attribute__((visibility("default"))) int simpler_aicpu_finalize(void *arg) {
    auto *args = static_cast<AicpuFinalizeArgs *>(arg);
    if (args == nullptr || args->result_addr == 0) return -1;
    auto *result = reinterpret_cast<AicpuFinalizeResult *>(args->result_addr);
    result->status = aicpu_release_callables();
    result->completed = 1;
    wmb();
    cache_flush_range(result, sizeof(*result));
    return 0;
}
