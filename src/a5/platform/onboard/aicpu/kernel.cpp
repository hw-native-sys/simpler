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
#include <cstring>
#include "aicpu/native_invocation_entry.h"
#include "aicpu/soc_frequency_aicpu.h"
#include "aicpu/abort_aicore_startup.h"
#include "aicpu_loader/finalize_args.h"
#include "common/memory_barrier.h"

#include <driver/ascend_hal_base.h>

#include "common/unified_log.h"
#include "common/kernel_args.h"
#include "common/core_swimlane_profiling.h"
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
#include "aicpu/platform_regs.h"
#include "aicpu/platform_aicpu_affinity.h"
#include "aicpu/pmu_collector_aicpu.h"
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
void aicpu_prepare_calendar_launch(Runtime *runtime);
void aicpu_finish_rejected_calendar_launch(Runtime *runtime, bool cores_retired);

extern "C" __attribute__((visibility("default"))) int simpler_aicpu_query_topology(void *arg) {
    if (arg == nullptr) return -1;
    auto *query_args = reinterpret_cast<AicpuTopologyQueryArgs *>(arg);
    if (query_args->result_addr == 0) return -1;
    auto *result = reinterpret_cast<AicpuTopologyQueryResult *>(query_args->result_addr);
    int64_t value = 0;
    result->occupy_rc = halGetDeviceInfo(0, MODULE_TYPE_AICPU, INFO_TYPE_OCCUPY, &value);
    result->occupy = static_cast<uint64_t>(value);
    value = 0;
    result->pf_occupy_rc = halGetDeviceInfo(0, MODULE_TYPE_AICPU, INFO_TYPE_PF_OCCUPY, &value);
    result->pf_occupy = static_cast<uint64_t>(value);
    value = 0;
    result->os_sched_rc = halGetDeviceInfo(0, MODULE_TYPE_AICPU, INFO_TYPE_OS_SCHED, &value);
    result->os_sched = static_cast<uint64_t>(value);
    return result->occupy_rc == 0 ? 0 : -1;
}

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
static void bind_platform_task(const KernelArgs *k_args) {
    // Per-device invariants (log config, orch device id) were latched once by
    // simpler_aicpu_init at worker init. Profiling enable bits live on
    // KernelArgs::enable_profiling_flag now (no longer mirrored into
    // Handshake), so decode the umbrella bitmask once and hand it to the
    // existing platform-state setters.
    set_platform_regs(k_args->regs);
    core_swimlane_bind_launch_flags(k_args->enable_profiling_flag);
    set_platform_dump_base(k_args->dump_data_base);
    set_platform_dump_args_run_terminal(k_args->args_dump_run_terminal_bank);
    set_dump_args_enabled(SIMPLER_GET_DFX_FLAG(k_args->enable_profiling_flag, SIMPLER_DFX_FLAG_DUMP_ARGS));
    set_platform_chip_swimlane_base(k_args->chip_swimlane_data_base);
    set_platform_chip_swimlane_run_terminal_bank(k_args->chip_swimlane_run_terminal_bank);
    set_platform_chip_swimlane_aicore_rotation_table(k_args->chip_swimlane_aicore_rotation_table);
    set_chip_swimlane_enabled(SIMPLER_GET_DFX_FLAG(k_args->enable_profiling_flag, SIMPLER_DFX_FLAG_CHIP_SWIMLANE));
    set_chip_swimlane_recorded_window(
        SIMPLER_GET_DFX_FLAG(k_args->enable_profiling_flag, SIMPLER_DFX_FLAG_SWIMLANE_RECORDED_WINDOW)
    );
    set_platform_pmu_base(k_args->pmu_data_base);
    set_platform_pmu_run_terminal(k_args->pmu_run_terminal_bank);
    set_pmu_enabled(SIMPLER_GET_DFX_FLAG(k_args->enable_profiling_flag, SIMPLER_DFX_FLAG_PMU));
    set_platform_dep_gen_base(k_args->dep_gen_data_base);
    set_platform_dep_gen_run_terminal(k_args->dep_gen_run_terminal_bank);
    set_dep_gen_enabled(SIMPLER_GET_DFX_FLAG(k_args->enable_profiling_flag, SIMPLER_DFX_FLAG_DEP_GEN));
    set_scope_stats_enabled(SIMPLER_GET_DFX_FLAG(k_args->enable_profiling_flag, SIMPLER_DFX_FLAG_SCOPE_STATS));
    set_platform_scope_stats_base(k_args->scope_stats_data_base);
    set_platform_scope_stats_run_terminal(k_args->scope_stats_run_terminal_bank);
}

template <class Descriptor>
static bool valid_launch_image(const Descriptor &desc, const RuntimeLaunchView &view) {
    if constexpr (sizeof(Descriptor) == RUNTIME_LAUNCH_DESCRIPTOR_BYTES) {
        if (desc.host_total_tasks > 0)
            return valid_calendar_launch_image(
                view.execution_image(), view.execution_image_bytes(), desc.gm_sm_ptr_, desc.sm_image_bytes,
                cache_invalidate_range
            );
    }
    return true;
}

static int execute_platform_task(Runtime *runtime, const PlatformEntryArgs &entry_args, uint64_t wall_base) {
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

template <class Descriptor>
static bool has_packet_calendar(const Descriptor &desc) {
    if constexpr (sizeof(Descriptor) == RUNTIME_LAUNCH_DESCRIPTOR_BYTES) {
        return desc.scheduler_bootstrap.packet_calendar_offset != 0;
    }
    return false;
}

// The entry gate calls this once, before any scheduler can dispatch a task.
struct PlatformEntry {
    NativeInvocationEntry &invocation;
    const KernelArgs &args;
    Runtime *runtime;

    static int32_t initialize(void *context) {
        const auto &entry = *static_cast<const PlatformEntry *>(context);
        // All platform bindings are shared across this invocation.
        bind_platform_task(&entry.args);
        // One writer per invocation, including each replay. A5 is coherent and
        // the affinity gate releases all readers after this initializer.
        const uint64_t base = entry.args.device_wall_data_base;
        reset_device_phase_buffer(
            reinterpret_cast<void *>(base), PLATFORM_MAX_AICPU_THREADS_JUST_FOR_LAUNCH, entry.args.phase_generation
        );
        set_platform_phase_base(base);
        const int rc = NativeInvocationEntry::initialize(&entry.invocation);
        if (rc != 0) return rc;
        const int32_t bind_rc = bind_core_swimlane_execution(entry.args.core_swimlane_execution_control);
        if (bind_rc != 0) return bind_rc;
        if constexpr (sizeof(DeviceRuntimeLaunchDesc) == RUNTIME_LAUNCH_DESCRIPTOR_BYTES) {
            const int32_t active = entry.runtime->get_aicpu_allowed_cpu_count();
            if (entry.invocation.restored_image && has_packet_calendar(entry.runtime->dev) && active > 0 &&
                active <= entry.invocation.callbacks)
                aicpu_prepare_calendar_launch(entry.runtime);
        }
        return 0;
    }
};

extern "C" __attribute__((visibility("default"))) int simpler_aicpu_exec_abi2(void *arg) {
    if (arg == nullptr) return -1;
    auto *args = static_cast<KernelArgs *>(arg);
    const uint64_t wall_base = args->device_wall_data_base;
    const uint64_t wall_start = wall_base != 0 ? get_sys_cnt_aicpu() : 0;
    if (args->execution_gate_address != 0 || args->execution_gate_identity != 0 ||
        args->execution_gate_generation != 0) {
        return -1;
    }
    RuntimeLaunchView runtime_view;
    auto *runtime = runtime_view.bind(*args);
    const bool rejected_payload = runtime == nullptr;
    if (rejected_payload) {
        runtime = runtime_view.control_for_rejection();
        if (runtime == nullptr) return -1;
    }
    NativeInvocationEntry invocation{
        runtime->get_aicpu_launch_count(),
        args->run_result_data_base,
        aicpu_begin_native_invocation,
        aicpu_reset_execution_entry,
        aicpu_finish_native_invocation,
        runtime_view.execution_image(),
        [](const void *image, size_t bytes) {
            return restore_calendar_execution_image(image, bytes, cache_invalidate_range, cache_flush_range);
        },
        runtime_view.execution_image_bytes(),
        rejected_payload || !valid_launch_image(runtime->dev, runtime_view) ? -1 : 0,
        args->dfx_execution_control,
        args->dfx_recording_key,
        args->dfx_enabled_features,
        configure_dfx_execution_aicpu,
        aicpu_finish_dfx_execution
    };
    PlatformEntry platform_entry{invocation, *args, runtime};
    const auto entry = platform_aicpu_entry_gate_filter(
        runtime->get_aicpu_allowed_cpus(), runtime->get_aicpu_allowed_cpu_count(), invocation.callbacks,
        AicpuEntryGateInitializer{
            PlatformEntry::initialize, &platform_entry, has_packet_calendar(runtime->dev), invocation.preflight_status,
            select_frequency_sampler
        }
    );
    const int status = invocation.complete(
        entry,
        [runtime, &runtime_view, wall_base] {
            return execute_platform_task(runtime, runtime_view.entry_args(), wall_base);
        },
        [runtime, args] {
            const int32_t rc = abort_aicore_startup(runtime, args->regs);
            if constexpr (sizeof(DeviceRuntimeLaunchDesc) == RUNTIME_LAUNCH_DESCRIPTOR_BYTES) {
                if (has_packet_calendar(runtime->dev)) aicpu_finish_rejected_calendar_launch(runtime, rc == 0);
            }
        },
        [&entry] {
            finish_frequency_role(entry);
            return platform_aicpu_affinity_bind_thread(nullptr);
        }
    );
    if (invocation.restored_image) {
        // Dispatch arguments can name tensor descriptors in this RTS packet.
        // Keep it alive until every device reader has finished.
        HbgExecutionImage header{};
        std::memcpy(&header, invocation.execution_image, sizeof(header));
        if (header.reference_count != 0) aicpu_wait_for_native_invocation_callbacks();
    }
    if (wall_base != 0) {
        aicpu_record_run_wall(wall_base, entry.callback_index, wall_start, get_sys_cnt_aicpu());
    }
    return status;
}

/**
 * AICPU device initialization and sampler configuration entry point.
 *
 * Device initialization latches configuration into the resident AICPU SO at
 * worker init and when async-DMA workspaces are provisioned. A request with
 * a nonzero core_swimlane_capture.core_count configures only the sampler before a run.
 *
 * @param arg Pointer to an InitArgs payload
 * @return 0 on success, non-zero on error
 */
extern "C" __attribute__((visibility("default"))) int simpler_aicpu_init(void *arg) {
    if (arg != nullptr) {
        auto *args = static_cast<InitArgs *>(arg);
        if (args->core_swimlane_capture.core_count != 0)
            return configure_core_swimlane_capture(args->core_swimlane_capture);
    }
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
    return 0;
}
