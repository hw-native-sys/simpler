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
#include "aicpu/abort_aicore_startup.h"
#include "aicpu_loader/finalize_args.h"
#include "aicpu/cache_maintenance.h"
#include "common/memory_barrier.h"
#include <atomic>

#include "common/unified_log.h"
#include "common/kernel_args.h"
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
#include "aicpu/device_time.h"
#include "aicpu/chip_swimlane_collector_aicpu.h"
#include "aicpu/pmu_collector_aicpu.h"
#include "aicpu/platform_regs.h"
#include "aicpu/platform_aicpu_affinity.h"
#include "aicpu/thread_scheduling.h"
#include "aicpu/scope_stats_collector_aicpu.h"
#include "aicpu/args_dump_aicpu.h"
#include "runtime.h"
#include "common/cpu7_device.h"

// Device timing capture: KernelArgs.device_wall_data_base addresses a fixed
// header followed by per-thread phase records and an optional task-timing tail.
// Every surviving simpler_aicpu_exec thread writes its own phase slot with
// plain stores. The final thread publishes whether the tail was used, allowing
// the host to skip that D2H when no task was tagged.

// Forward declaration of aicpu_execute (implemented in aicpu_executor.cpp).
// simpler_aicpu_register_callable is NOT declared/forwarded here: it is
// exported directly by the TMARB runtime (host_build_graph does not export it).
extern "C" int aicpu_execute(Runtime *arg);

// The TMR hook resolves within this executor image. Other runtimes use the
// ordinary executor even when they share this platform entry implementation.
__attribute__((weak, visibility("hidden"))) int
aicpu_execute_with_observer(Runtime *runtime, cpu7::Mode mode, bool confirmed);
// CPU fixtures can exercise the native entry against the simulator's gate.
__attribute__((
    weak, visibility("hidden")
)) decltype(platform_aicpu_entry_gate_filter_cpu7) platform_aicpu_entry_gate_filter_cpu7;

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

static int execute_platform_task(void *arg, Runtime *runtime, cpu7::Mode mode, bool confirmed) {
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
    // concurrent exec threads (same base). Run-wall is stamped here.
    set_platform_phase_base(k_args->device_wall_data_base);
    // This thread's own view of the launch package, published under its gate
    // survivor index so no other thread writes the slot and no other thread's
    // arguments are borrowed. Base and offset stay separate: the runtime forms
    // the payload address only after checking both against its descriptor.
    set_platform_entry_args(
        platform_aicpu_affinity_thread_idx(),
        PlatformEntryArgs{
            arg, k_args->entry_args_offset, k_args->entry_tensor_count, k_args->entry_scalar_count,
            k_args->entry_args_source, k_args->graph_section_offset, k_args->graph_section_bytes,
            k_args->graph_section_source, k_args->entry_cache_maintenance,
            k_args->entry_args_source == static_cast<uint32_t>(EntryArgsSource::KernelInvocation) ?
                k_args->runtime_section.descriptor_offset :
                0u,
            k_args->runtime_descriptor_bytes
        }
    );
    AicpuPhaseScope run_wall(AicpuPhase::RunWall);

    int rc = mode != cpu7::Mode::Off && aicpu_execute_with_observer != nullptr ?
                 aicpu_execute_with_observer(runtime, mode, confirmed) :
                 aicpu_execute(runtime);
    if (rc != 0) {
        LOG_ERROR("simpler_aicpu_exec: aicpu_execute failed with rc=%d", rc);
        return rc;
    }

    // Run-wall end is stamped by run_wall's destructor (covers the early return
    // above too); host reduces max(end) - min(start) → ns.
    return rc;
}

static int exec_with_observer(void *arg, cpu7::Mode mode) {
    if (arg == nullptr) return -1;
    auto *args = static_cast<KernelArgs *>(arg);
    RuntimeLaunchView runtime_view;
    auto *runtime = runtime_view.bind(*args);
    if (runtime == nullptr) return -1;
    bind_platform_task(args);
    NativeInvocationEntry invocation{
        runtime->get_aicpu_launch_count(),
        args->run_result_data_base,
        args->run_result_epoch,
        aicpu_begin_native_invocation,
        aicpu_reset_execution_entry,
        aicpu_finish_native_invocation,
        runtime_view.execution_image(),
        [](const void *image, size_t bytes) {
            return restore_hbg_execution_image(image, bytes, cache_invalidate_range, cache_flush_range);
        },
        runtime_view.execution_image_bytes()
    };
    bool confirmed = false;
    const auto *allowed = runtime->get_aicpu_allowed_cpus();
    const int32_t count = runtime->get_aicpu_allowed_cpu_count();
    const auto init = invocation.initializer();
    const auto entry =
        cpu7::requested(mode) && platform_aicpu_entry_gate_filter_cpu7 != nullptr ?
            platform_aicpu_entry_gate_filter_cpu7(allowed, count, invocation.callbacks, init, confirmed) :
            platform_aicpu_entry_gate_filter(allowed, count, invocation.callbacks, init);
    return invocation.complete(
        entry,
        [arg, runtime, mode, confirmed] {
            return execute_platform_task(arg, runtime, mode, confirmed);
        },
        [runtime, args] {
            (void)abort_aicore_startup(runtime, args->regs, args->run_result_epoch);
        },
        [] {
            return platform_aicpu_affinity_bind_thread(nullptr);
        }
    );
}

extern "C" __attribute__((visibility("default"))) int simpler_aicpu_exec(void *arg) {
    return exec_with_observer(arg, cpu7::Mode::Off);
}

extern "C" __attribute__((visibility("default"))) int simpler_aicpu_exec_cpu7(void *arg) {
    return exec_with_observer(arg, cpu7::Mode::On);
}
extern "C" __attribute__((visibility("default"))) int simpler_aicpu_exec_probe(void *arg) {
    return exec_with_observer(arg, cpu7::Mode::ProbeOff);
}
extern "C" __attribute__((visibility("default"))) int simpler_aicpu_exec_cpu7_probe(void *arg) {
    return exec_with_observer(arg, cpu7::Mode::ProbeOn);
}

/**
 * AICPU per-device init entry point.
 *
 * Launched at worker init (before any register_callable / exec), this latches
 * the per-device invariants into the resident AICPU SO globals. It is launched
 * again only when first-use provisioning adds an async-DMA workspace. Because
 * the inner SO stays dlopen'd across launches, the latest values survive every
 * subsequent per-task launch.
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
