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
 * Device Runner Implementation
 *
 * This file implements the device execution utilities for launching and
 * managing AICPU and AICore kernels on Ascend devices.
 */

#include "device_runner.h"

#include "run_retention_probe.h"

#include "common/strace.h"
#include "host_log.h"
#include "aicpu_loader/host/load_aicpu_op.h"

#include <dlfcn.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <string>
#include <thread>
#include <vector>
#include "acl/acl.h"
#include "acl/error_codes/rt_error_codes.h"
#include "host/acl_error_log.h"
#include "platform_comm/comm.h"
#include "runtime_c_api.h"
// rt.h does not pull this in; it declares rtGetL2CacheOffset.
#include "runtime/rt_preload_task.h"

// Include HAL constants from CANN (header only, library loaded dynamically)
#include "ascend_hal.h"
#include "aicpu_topology_probe.h"
#include "context_preparation.h"
#include "callable.h"
#include "callable_protocol.h"
#include "call_config.h"
#include "chip_callable_layout.h"
#include "utils/elf_build_id.h"
#include "host/dfx_run_config.h"
#include "host/host_graph_runs.h"
#include "common/hbg_thread_plan.h"
#include "host/host_regs.h"  // Register address retrieval
#include "host/raii_scope_guard.h"
#include "host/run_boundary.h"
#include "utils/fatal_shutdown_latch.h"

// dep_gen has two shapes, one per orchestration site, and each runtime provides
// the strong symbols for the one it uses:
//   - device orchestration (tensormap_and_ringbuffer): the AICPU writes a ring
//     of captured submits, the host collector drains it, and
//     `dep_gen_replay_emit_deps_json` (runtime/.../host/dep_gen_replay.cpp)
//     replays them into deps.json.
//   - host orchestration (host_build_graph): the graph is captured from the
//     orchestrator's own dependency path as it runs on the host, and
//     `dep_gen_host_graph_*` (runtime/.../host/dep_gen_host_graph.cpp) writes it
//     out directly — no ring, no collector, nothing to reconcile.
// A runtime links only its own half, so each half needs a weak fallback here.
// visibility=hidden keeps the stubs off the global dynamic symbol table so they
// can't accidentally shadow a strong symbol via RTLD_GLOBAL.
// LOG_DEBUG (not WARN): the runner picks the shape via
// `dep_gen_host_graph_active()`, so neither stub is reachable when dep_gen is on
// — they exist purely to keep the .so loadable.
extern "C" __attribute__((weak, visibility("hidden"))) int dep_gen_replay_emit_deps_json(
    const struct DepGenRecord * /*records*/, size_t /*num_records*/, const char * /*deps_json_path*/
) {
    LOG_DEBUG("dep_gen replay not implemented for this runtime — deps.json skipped");
    return -1;
}

extern "C" __attribute__((weak, visibility("hidden"))) bool dep_gen_host_graph_active() { return false; }
extern "C" __attribute__((weak, visibility("hidden"))) int dep_gen_host_graph_take(
    simpler::dfx::host_graph::HostGraphExport * /*out*/
) {
    // `NotCaptured`: this runtime builds no host graph, so there is nothing
    // on any thread to hand over.
    return static_cast<int>(simpler::dfx::host_graph::TakeOutcome::NotCaptured);
}
extern "C" __attribute__((weak, visibility("hidden"))) int dep_gen_host_graph_emit(const char * /*deps_json_path*/) {
    LOG_DEBUG("dep_gen host graph not implemented for this runtime — deps.json skipped");
    return -1;
}

// =============================================================================
// Lazy-loaded HAL (ascend_hal) for halHostRegister / halHostUnregister
// =============================================================================

namespace {
void *g_hal_handle = nullptr;

using HalHostRegisterFn = int (*)(void *dev_ptr, size_t size, unsigned int flags, int device_id, void **host_ptr);
using HalHostUnregisterFn = int (*)(void *host_ptr, int device_id);

int load_hal_if_needed() {
    if (g_hal_handle != nullptr) {
        return 0;
    }
    g_hal_handle = dlopen("libascend_hal.so", RTLD_NOW | RTLD_LOCAL);
    if (g_hal_handle == nullptr) {
        return -1;
    }
    return 0;
}

HalHostRegisterFn get_halHostRegister() {
    if (g_hal_handle == nullptr) {
        return nullptr;
    }
    return reinterpret_cast<HalHostRegisterFn>(dlsym(g_hal_handle, "halHostRegister"));
}

HalHostUnregisterFn get_halHostUnregister() {
    if (g_hal_handle == nullptr) {
        return nullptr;
    }
    return reinterpret_cast<HalHostUnregisterFn>(dlsym(g_hal_handle, "halHostUnregister"));
}

int unregister_collector_memory(void *dev_ptr, int device_id) {
    HalHostUnregisterFn fn = get_halHostUnregister();
    return fn != nullptr ? fn(dev_ptr, device_id) : PTO_RUNTIME_ERR_INTERNAL;
}

}  // namespace

// =============================================================================
// a2a3-only KernelArgsHelper extension
// =============================================================================

void DeviceRunner::fill_init_arch_fields(InitArgs &init_args) {
    uint64_t offset = 0;
    const int rc = rtGetL2CacheOffset(static_cast<uint32_t>(device_id_), &offset);
    if (rc == ACL_ERROR_RT_FEATURE_NOT_SUPPORT) {
        LOG_INFO("fill_init_arch_fields: device %d has no nocache alias; L2 bypass stays a no-op", device_id_);
        offset = 0;
    } else if (rc != RT_ERROR_NONE) {
        LOG_WARN(
            "fill_init_arch_fields: rtGetL2CacheOffset failed: %d (device_id=%d); L2 bypass stays a no-op", rc,
            device_id_
        );
        offset = 0;
    } else {
        LOG_INFO(
            "fill_init_arch_fields: device %d nocache alias offset=0x%llx", device_id_, (unsigned long long)offset
        );
    }
    init_args.l2_cache_offset = offset;
}

int kernel_args_init_ffts_base_addr(KernelArgsHelper &helper) {
    uint64_t ffts_base_addr{0};
    uint32_t ffts_len{0};
    int rc = rtGetC2cCtrlAddr(&ffts_base_addr, &ffts_len);
    if (rc != 0) {
        LOG_ERROR("rtGetC2cCtrlAddr failed: %d", rc);
        return rc;
    }
    helper.args.ffts_base_addr = ffts_base_addr;
    return 0;
}

// =============================================================================
// DeviceRunner Implementation
// =============================================================================

int DeviceRunner::ensure_aicpu_topology() {
    if (!aicpu_topology_.empty()) return 0;
    std::vector<simpler::a2a3::AicpuLogicalCpu> topology;
    if (!simpler::a2a3::probe_aicpu_topology(static_cast<uint32_t>(device_id_), topology))
        return PTO_RUNTIME_ERR_INTERNAL;
    aicpu_topology_ = std::move(topology);
    return 0;
}

int DeviceRunner::prepare_kernel_arch_context(rtStream_t /*control_stream*/) {
    int rc = ensure_aicore_reg_table(AicoreRegKind::Ctrl);
    if (rc != 0) return rc;
    rc = simpler::a2a3::ensure_c2c_ctrl_address(c2c_ctrl_address_, c2c_ctrl_address_valid_);
    if (rc != 0) return rc;
    return ensure_aicpu_topology();
}

DeviceRunner::~DeviceRunner() { finalize(); }

// `setup_static_arena`, `create_thread`, `attach_current_thread`,
// `configure_aicore_op_timeout`, and `ensure_device_initialized` live on
// `DeviceRunnerBase` — see
// `src/common/platform/onboard/host/device_runner_base.cpp`.

int DeviceRunner::ensure_acl_ready(int device_id) {
    if (device_id < 0) {
        LOG_ERROR("ensure_acl_ready: invalid device_id %d", device_id);
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    // aclInit / aclrtSetDevice below, and the aclFinalize this records
    // responsibility for, are acts of device ownership, so reaching this entry
    // makes the context a program context. Latching here rather than merely
    // testing is_kernel() closes the unclaimed path: ensure_acl_ready_ctx is a
    // standalone initialization entry that callers reach without simpler_init
    // (tests/ut/cpp/a2a3/hardware/test_comm_lifecycle.cpp), and an unlatched context
    // that took ACL ownership would later let a kernel latch coexist with
    // acl_ready_, whose finalize resets a device this context does not own.
    // Latching before the first ACL call is also what keeps the refusal
    // side-effect-free. The latch is write-once: an ACL failure below leaves
    // the identity in place, and a repeat call re-latches the same mode.
    const int mode_rc = execution_mode_latch().latch(SIMPLER_MODE_PROGRAM);
    if (mode_rc != 0) {
        LOG_ERROR("ensure_acl_ready: refused — this context already belongs to kernel mode");
        return mode_rc;
    }

    // aclInit is process-wide; CANN returns ACL_ERROR_REPEAT_INITIALIZE if it
    // has already been initialized (possibly by another owner), which we
    // treat as success.
    aclError aRet = aclInit(nullptr);
    if (aRet != ACL_SUCCESS && static_cast<int>(aRet) != ACL_ERROR_REPEAT_INITIALIZE) {
        LOG_ERROR("aclInit failed: %d", static_cast<int>(aRet));
        ACL_LOG_ERROR_DETAIL(aRet);
        return static_cast<int>(aRet);
    }

    // ACL device binding is per-thread; every caller must still hit it.
    aRet = aclrtSetDevice(device_id);
    if (aRet != ACL_SUCCESS) {
        LOG_ERROR("aclrtSetDevice(%d) failed: %d", device_id, static_cast<int>(aRet));
        ACL_LOG_ERROR_DETAIL(aRet);
        return static_cast<int>(aRet);
    }

    // Record that we are responsible for aclFinalize at teardown.
    acl_ready_ = true;
    if (device_id_ < 0) device_id_ = device_id;
    return 0;
}

void *DeviceRunner::create_comm_stream() {
    aclrtStream stream = nullptr;
    aclError aRet = aclrtCreateStream(&stream);
    if (aRet != ACL_SUCCESS) {
        LOG_ERROR("aclrtCreateStream failed: %d", static_cast<int>(aRet));
        ACL_LOG_ERROR_DETAIL(aRet);
        return nullptr;
    }
    return stream;
}

int DeviceRunner::destroy_comm_stream(void *stream) {
    if (stream == nullptr) return 0;

    // Best-effort teardown.  HcclBarrier submits async work on the stream;
    // if the caller never blocked for completion (or hit the HCCL 507018
    // barrier regression), aclrtDestroyStream will refuse with 507901
    // ("stream still has pending tasks").  We try to drain first, then
    // destroy anyway, and log failures without propagating them — leaking
    // a stream at teardown is strictly better than failing the teardown
    // itself, which would block device finalization.  This matches the
    // cleanup behavior of the HCCL C++ hardware UT.
    aclError sync_rc = aclrtSynchronizeStream(static_cast<aclrtStream>(stream));
    if (sync_rc != ACL_SUCCESS) {
        LOG_ERROR("aclrtSynchronizeStream during stream teardown failed: %d", static_cast<int>(sync_rc));
    }
    aclError destroy_rc = aclrtDestroyStream(static_cast<aclrtStream>(stream));
    if (destroy_rc != ACL_SUCCESS) {
        LOG_ERROR("aclrtDestroyStream failed (leaking stream): %d", static_cast<int>(destroy_rc));
    }
    return 0;
}

// `ensure_aicpu_runtime_registered`, `query_max_block_dim`, and `validate_block_dim`
// live on `DeviceRunnerBase` — see
// `src/common/platform/onboard/host/device_runner_base.cpp`.

void DeviceRunner::configure_dep_gen_retention(bool enabled, std::size_t budget_bytes) {
    dep_gen_collector_.configure_retained_runs(enabled, budget_bytes);
}

bool DeviceRunner::dep_gen_retains_runs() const { return dep_gen_collector_.retains_runs(); }

int DeviceRunner::admit_dep_gen_run(
    const DfxRunConfig &dfx, uint64_t recording_key, simpler::dfx::runs::AdmissionRefusal *why
) {
    if (!dfx.dep_gen_enabled || dep_gen_host_graph_active()) return 0;
    if (!dep_gen_collector_.retains_runs()) {
        // Default path: the window is opened, then the threads that serve it
        // start. A counter reset that did not reach the device withholds this
        // run's file rather than failing the run, so the result is logged by
        // the collector and the launch proceeds.
        (void)dep_gen_collector_.begin_run();
        auto thread_factory = [this](std::function<void()> fn) {
            return create_thread(std::move(fn));
        };
        dep_gen_collector_.start(thread_factory);
        return 0;
    }
    auto thread_factory = [this](std::function<void()> fn) {
        return create_thread(std::move(fn));
    };
    dep_gen_collector_.start(thread_factory);
    if (!dep_gen_collector_.run_begin(recording_key, dfx.output.directory().string(), why)) {
        LOG_ERROR(
            "dep_gen: run %llu was not admitted for retained collection", static_cast<unsigned long long>(recording_key)
        );
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    return 0;
}

bool DeviceRunner::dep_gen_can_admit_joined_run(uint64_t recording_key) const {
    // A host-orch runtime builds the graph on the host and has no device
    // producer, so there is nothing for a successor to publish into and nothing
    // the pair decision could make safe.
    if (dep_gen_host_graph_active()) return false;
    if (!dep_gen_collector_.device_publishes_run_terminal()) return false;
    if (!dep_gen_collector_.can_admit_retained_run()) return false;
    return dep_gen_collector_.can_take_run_terminal_bank(recording_key);
}

bool DeviceRunner::dep_gen_retained_runs_outstanding() const { return !dep_gen_collector_.retained_runs_idle(); }

void DeviceRunner::install_dep_gen_credit_release_notifier(const std::function<void()> &notify) {
    dep_gen_collector_.set_credit_release_notifier(notify);
}

int DeviceRunner::open_dep_gen_run_terminal_banks(const DfxRunConfig &dfx) {
    if (!dfx.dep_gen_enabled || dep_gen_host_graph_active()) return 0;
    if (!dep_gen_collector_.retains_runs() || dep_gen_collector_.device_publishes_run_terminal()) return 0;
    if (dep_gen_collector_.open_run_terminal_banks(DEP_GEN_TERMINAL_PRODUCERS)) return 0;
    LOG_ERROR("DepGen: per-run terminal backing could not be initialized");
    return PTO_RUNTIME_ERR_INTERNAL;
}

uint64_t DeviceRunner::dep_gen_run_terminal_bank(uint64_t recording_key) const {
    if (dep_gen_host_graph_active()) return 0;
    return dep_gen_collector_.run_terminal_bank_address(recording_key);
}

void DeviceRunner::withdraw_dep_gen_run(uint64_t recording_key) noexcept {
    if (!dep_gen_collector_.retains_runs()) return;
    dep_gen_collector_.abandon_run(recording_key);
}

bool DeviceRunner::dep_gen_flush_retained(int timeout_ms, std::string *error) {
    return dep_gen_collector_.flush_retained_runs(timeout_ms, error);
}

void DeviceRunner::dep_gen_finish_retained() { dep_gen_collector_.finish_retained_runs(); }

int DeviceRunner::prepare_execution_streams(PreparedExecution &prepared, std::shared_ptr<const void> *lease) {
    if (execution_mode_latch().is_kernel()) return DeviceRunnerBase::prepare_execution_streams(prepared, lease);
    // Program binds under the launch claim. Preparing a successor must not
    // replace the current pair while earlier calls still own observation.
    lease->reset();
    return 0;
}

int DeviceRunner::prepare_execution(
    Runtime &runtime, const CallConfig &config, uint32_t pipeline_slot, const NativeRunIdentity &identity,
    std::unique_ptr<PreparedExecution> *prepared
) {
    if (prepared == nullptr || *prepared != nullptr) return PTO_RUNTIME_ERR_INTERNAL;
    if (config.enable_core_swimlane != 0) {
        LOG_ERROR("Core Swimlane hardware capture requires onboard A5");
        return PTO_RUNTIME_ERR_UNSUPPORTED;
    }
    // The caller closes result backing even when a later preparation step fails.
    *prepared = std::make_unique<PreparedExecution>(identity, runtime, config, pipeline_slot);
    auto &execution = *prepared;
    if (execution->dfx.device_features(!dep_gen_host_graph_active()) != 0) {
        execution->kernel_args.args.dfx_recording_key = dfx_execution_.allocate_recording_key();
        if (execution->kernel_args.args.dfx_recording_key == 0) return SIMPLER_RUNTIME_ERR_DIAGNOSTIC_CAPACITY_FULL;
    }
    execution->scheduler_runtime_mode = last_scheduler_runtime_mode();
    // Resolved from this run's own CallConfig rather than read off the runner:
    // apply_call_config() is skipped when this prepare overlaps an in-flight
    // predecessor, so the members still describe that predecessor.
    const DfxRunConfig &dfx = execution->dfx;
    execution->resources_owned = true;
    auto prepare_rollback = RAIIScopeGuard([this, &execution]() {
        cleanup_execution(*execution, /*retire_aicore=*/false);
    });
    const int block_dim = runtime.get_worker_count() / cores_per_blockdim_;
    // A prior AICore launch/sync error poisoned the device context and the
    // in-place drain could not clear it. Refuse to run rather than cascade into
    // rtMalloc 507899 / halResMap rc=62 (init_aicore_register_addresses). A soft
    // close()+reset does NOT clear the poison, but finalize() force-resets the
    // card on this path so the next Worker re-inits clean in the same process
    // (see force_reset_device()). Failing fast here turns the rest of an xdist
    // worker session's tests from a slow, confusing failure cascade into a
    // single fast, self-explanatory error; the runner is then recovered at
    // finalize.
    if (device_unusable_.load(std::memory_order_acquire)) {
        LOG_ERROR(
            "DeviceRunner marked unusable by a prior AICore failure; refusing to enqueue. "
            "A soft reset does not clear the poison; finalize() will force-reset "
            "the card so the next Worker on it inits clean."
        );
        return PTO_RUNTIME_ERR_INTERNAL;
    }

    int rc = ensure_device_initialized();
    if (rc != 0) {
        LOG_ERROR("ensure_device_initialized failed: %d", rc);
        return rc;
    }

    rc = ensure_device_wall_buffer(pipeline_slot, execution->kernel_args);
    if (rc != 0) return rc;

    // Kernel execution keeps its invocation identity without requesting private
    // detail when diagnostics are off. Program retains its structured errors.
    rc = ensure_device_run_result_region(identity, execution->kernel_args, execution->dfx);
    if (rc != 0) return rc;

    if (block_dim < 1) {
        LOG_ERROR("prepare_execution computed block_dim < 1 from worker_count=%d", runtime.get_worker_count());
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    int num_aicore = block_dim * cores_per_blockdim_;

    // The register tables are device constants, so the runner commits each once
    // per device context and every run on every pipeline slot reuses the
    // addresses.
    rc = ensure_aicore_reg_table(AicoreRegKind::Ctrl);
    if (rc != 0) return rc;
    execution->kernel_args.args.regs = aicore_ctrl_reg_table_dev_;

    // PMU counters live on a distinct MMIO page (AIC_PMU_CTRL), queried only
    // once a run asks for PMU. The table then stays committed, including across
    // later runs that leave PMU off; a run with PMU off publishes 0 so the
    // device-side collector early-outs.
    if (dfx.pmu_enabled) {
        rc = ensure_aicore_reg_table(AicoreRegKind::Pmu);
        if (rc != 0) return rc;
    }
    execution->kernel_args.args.pmu_reg_addrs = dfx.pmu_enabled ? aicore_pmu_reg_table_dev_ : 0;

    // The AICore-visible half of this — the profiling flag and the swimlane /
    // PMU ring tables — is built by `arm_collectors_for_run` at launch and
    // reaches the device through a refreshed KernelArgs copy.

    // a2a3 onboard now uses the same host-computed, device-filtered affinity
    // shape as a5. Host probes the AICPU user pool once, chooses the active
    // cpu_ids deterministically, writes them into Runtime, and the AICPU-side
    // gate only matches sched_getcpu() against this table.
    {
        std::vector<int32_t> allowed;
        runtime.set_aicpu_allowed_cpu_count(0);
        runtime.set_aicpu_launch_count(0);
        if (ensure_aicpu_topology() != 0) {
            LOG_ERROR("A2A3 AICPU topology probe failed; cannot configure affinity gate");
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        const auto &user_cpus = aicpu_topology_;
        const bool has_graphs = runtime.has_recorded_graphs();
        const int usable = static_cast<int>(user_cpus.size());
        const auto plan = simpler::a2a3::HbgThreadPlan::resolve(usable, has_graphs);
        if (!plan.valid()) {
            LOG_ERROR("A2A3 cannot fit active AICPU threads: usable=%d graph=%d", usable, has_graphs);
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        const int resolved_aicpu = plan.active_count;
        if (!simpler::a2a3::compute_allowed_cpus(user_cpus, resolved_aicpu, allowed, plan.colocated_count())) {
            LOG_ERROR(
                "A2A3 AICPU topology has %zu user cpus, cannot fit %d active threads", user_cpus.size(), resolved_aicpu
            );
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        runtime.set_aicpu_thread_num(resolved_aicpu);
        execution->launch_aicpu_num = resolved_aicpu;
        const size_t cap = runtime.aicpu_allowed_cpus_capacity();
        if (allowed.size() > cap) {
            LOG_ERROR("A2A3 compute_allowed_cpus returned %zu > cap %zu", allowed.size(), cap);
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        int32_t *allowed_cpus = runtime.get_aicpu_allowed_cpus();
        for (size_t i = 0; i < allowed.size(); ++i)
            allowed_cpus[i] = allowed[i];
        runtime.set_aicpu_allowed_cpu_count(static_cast<int32_t>(allowed.size()));
        int32_t launch_n = static_cast<int32_t>(user_cpus.size());
        if (launch_n > PLATFORM_MAX_AICPU_THREADS_JUST_FOR_LAUNCH) {
            launch_n = PLATFORM_MAX_AICPU_THREADS_JUST_FOR_LAUNCH;
        }
        runtime.set_aicpu_launch_count(launch_n);

        std::string dump;
        for (size_t i = 0; i < allowed.size(); ++i) {
            if (i) dump += ", ";
            dump += std::to_string(allowed[i]);
            if (i + 1 == allowed.size()) dump += "(last)";
        }
        LOG_INFO(
            "A2A3 AICPU ALLOWED_CPUS = [%s] (active=%d, launch=%d, user_cpus=%zu)", dump.c_str(),
            runtime.get_aicpu_thread_num(), runtime.get_aicpu_launch_count(), user_cpus.size()
        );
    }

    rc = validate_active_callable(runtime);
    if (rc != 0) {
        LOG_ERROR("validate_active_callable failed: %d", rc);
        return rc;
    }

    SlotPersistentArgs &slot_args = slot_persistent_args(execution->pipeline_slot);
    rc = init_runtime_args_with_metadata(runtime, execution->kernel_args, slot_args);
    if (rc != 0) return rc;

    if (execution_mode_latch().is_kernel()) {
        if (!c2c_ctrl_address_valid_) return PTO_RUNTIME_ERR_INVALID_STATE;
        execution->kernel_args.args.ffts_base_addr = c2c_ctrl_address_;
        rc = 0;
    } else {
        rc = kernel_args_init_ffts_base_addr(execution->kernel_args);
    }
    if (rc != 0) {
        LOG_ERROR("init_ffts_base_addr failed: %d", rc);
        return rc;
    }

    execution->num_aicore = num_aicore;
    rc = prepare_submission_resources(*execution);
    if (rc != 0) return rc;
    prepare_rollback.dismiss();
    return 0;
}

int DeviceRunner::poll_execution(const ActiveExecution &active) { return poll_stream_pair_execution(active); }

int DeviceRunner::retire_completed_execution(ActiveExecution &active) { return retire_stream_execution(active, false); }

int DeviceRunner::retire_execution_after_wait(ActiveExecution &active) { return retire_stream_execution(active, true); }

int DeviceRunner::retire_stream_execution(ActiveExecution &active, bool after_wait) {
    return retire_stream_pair_execution(
        active, after_wait,
        [this](PreparedExecution &prepared) {
            collect_retirement_diagnostics(prepared);
        },
        [this](PreparedExecution &prepared) {
            cleanup_execution(prepared, true);
        }
    );
}

void DeviceRunner::collect_retirement_diagnostics(PreparedExecution &prepared) {
    if (prepared.execution_gate) {
        int rc = validate_execution_gate(prepared);
        const bool cancelled = prepared.execution_gate->cancelled();
        if (rc == 0 && cancelled) rc = withdraw_gate_cancelled_swimlane(prepared);
        if (rc != 0 || cancelled) {
            prepared.retirement_diagnostics_rc = rc;
            if (rc != 0) mark_device_unusable(rc);
            return;
        }
    }
    const int end_rc = settle_dfx_execution(prepared, true);
    const int diagnostics_rc = prepared.caller_owns_submission ? 0 :
                                                                 teardown_shared_collectors_after_run(
                                                                     prepared.dfx, prepared.pipeline_slot,
                                                                     prepared.kernel_args.args.dfx_recording_key, true
                                                                 );
    prepared.retirement_diagnostics_rc = end_rc != 0 ? end_rc : diagnostics_rc;
    read_device_wall_ns(prepared.pipeline_slot);
    emit_device_dep_gen_graph(
        prepared.dfx, prepared.kernel_args.args.dfx_recording_key, true, false, program_dfx_end(prepared)
    );
    print_handshake_results(prepared.kernel_args, prepared.num_aicore);
}

DrainOutcome DeviceRunner::drain_execution(ActiveExecution &active) {
    if (active.prepared == nullptr) return DrainOutcome::device_error(PTO_RUNTIME_ERR_INTERNAL);
    PreparedExecution &prepared = *active.prepared;
    if (!prepared.resources_owned) {
        const int rc = wait_run_fence(prepared);
        if (rc != 0) {
            log_run_failure(prepared, rc);
            recover_device_or_mark_unusable(rc);
        }
        return DrainOutcome{rc, prepared.retirement_diagnostics_rc, prepared.physical_complete};
    }
    auto drain_cleanup = RAIIScopeGuard([this, &prepared]() {
        cleanup_execution(prepared, /*retire_aicore=*/true);
    });

    // This run's diagnostics ownership result, kept apart from every device
    // result below: it must not pick the cleanup path, retire a stream or
    // reach `recover_device_or_mark_unusable`, and it is returned only once
    // the device side has finished normally.
    int diagnostics_rc = 0;
    int rc = reap_run(prepared, &diagnostics_rc);
    if (rc != 0) {
        // The device/sync error remains authoritative over teardown errors.
        return DrainOutcome::device_error(rc, prepared.physical_complete);
    }

    // Both this run's boundaries completed, so every wait queued on one of them
    // is discharged here — before anything this run owns is released, and while
    // a fallible call can still report. Nothing waits on a successor's kernels:
    // a cross-run wait is proved by the event recorded immediately behind it.
    rc = discharge_boundary_waits(prepared, /*boundaries_complete=*/true);
    if (rc != 0) return DrainOutcome::device_error(rc, prepared.physical_complete);

    // A proven-complete stream is reusable until a code publication marks it
    // stale. Publish retirement so cleanup does not replace it with an
    // unproven state after the device result has already been established.
    prepared.aicore_retirement_attempted = true;
    rc = retire_run_aicore_stream(prepared, RunStreamPair::CompletionStatus::Complete);
    if (rc != 0) return DrainOutcome::device_error(rc, prepared.physical_complete);

    if (prepared.execution_gate && prepared.execution_gate->cancelled())
        return DrainOutcome::device_complete(diagnostics_rc);
    // Reads device memory, so it must precede KernelArgs/runtime cleanup. Sized
    // by this run's own core count rather than the runner's, which describes
    // whichever run launched last.
    print_handshake_results(prepared.kernel_args, prepared.num_aicore);
    // Every device step above completed and published its own proof, so the
    // device half is settled here. The diagnostics half still fails the run for
    // the caller, and says nothing about the device.
    return DrainOutcome::device_complete(diagnostics_rc);
}

void DeviceRunner::cleanup_execution(PreparedExecution &prepared, bool retire_aicore) noexcept {
    if (!prepared.resources_owned) return;

    // Before anything is released, on the paths that did not reach the drain's
    // fallible discharge: a queued stream wait naming one of this run's
    // boundaries must not outlive the events it names. No proof is available
    // here — this run's completion was never established — so the ladder falls
    // through to the synchronize and, failing that, poisons. On the abandon
    // branch completion is unproven and no per-resource device calls are issued.
    if (!device_unusable_.load(std::memory_order_acquire)) {
        discharge_boundary_waits_noexcept(prepared, /*boundaries_complete=*/false);
    }

    // Discharge can poison the runner. Retirement uses the resulting state:
    // a poisoned card permits no per-resource frees or stream destroys.
    // An owned device is force-reset at finalize; a borrowed device's recovery
    // belongs to the caller.
    const bool abandon = device_unusable_.load(std::memory_order_acquire);

    // Collectors must stop before their backing arguments are released; the
    // per-run stream retires last. Each cleanup operation is idempotent.
    // The collectors' device resources are not per-run, and neither are the
    // slot's KernelArgs / runtime blocks or the device's AICore register
    // tables: the slot blocks are released in finalize() and the register
    // tables in finalize_common(), both for the worker's lifetime. A run only
    // stops naming them here.
    if (abandon) {
        prepared.kernel_args.abandon_after_device_failure();
        abandon_slot_persistent_args(slot_persistent_args(prepared.pipeline_slot));
    } else {
        prepared.kernel_args.release_run_view();
        slot_persistent_args(prepared.pipeline_slot).staged_launch_metadata.clear();
    }
    prepared.kernel_args.args.regs = 0;
    prepared.kernel_args.args.pmu_reg_addrs = 0;
    if (retire_aicore && !abandon && !prepared.aicore_retirement_attempted) {
        prepared.aicore_retirement_attempted = true;
        (void)retire_run_aicore_stream(prepared, RunStreamPair::CompletionStatus::Unproven);
    }
    // The fence's arming, not its events: the slot keeps those for its next
    // run. A fatal teardown has already invalidated the whole device
    // generation, so finalize's abandon owns that case instead.
    if (!abandon) retire_run_fence(prepared);
    prepared.resources_owned = false;
}

void DeviceRunner::abandon_prepared_execution(PreparedExecution &prepared) noexcept {
    cleanup_execution(prepared, /*retire_aicore=*/true);
}

int DeviceRunner::create_run_stream(void **out) {
    if (out == nullptr) return PTO_RUNTIME_ERR_INTERNAL;
    *out = nullptr;

    rtStream_t stream = nullptr;
    int rc = rtStreamCreate(&stream, 0);
    if (rc != 0) {
        LOG_ERROR("rtStreamCreate (run stream) failed: %d", rc);
        ACL_LOG_ERROR_DETAIL(rc);
        return rc;
    }

    // CANN 9.0.0 + driver 26.0.rc1 needs the host to observe an SDMA-generation
    // AICore fault before the device reaches DEV_RUNNING_DOWN; otherwise reset
    // walks the 48 CP-process streams and blocks in a 300-second remote event.
    // Keep this workaround strictly on Workers that actually provisioned SDMA.
    // Ordinary a2a3 and every a5 stream retain their normal error/diagnostic
    // contract (for example 507046 rather than the early 507015).
    if (dma_workspace_handle_ != nullptr) {
        aclError acl_rc = aclrtSetStreamFailureMode(stream, ACL_STOP_ON_FAILURE);
        if (acl_rc != ACL_SUCCESS) {
            LOG_ERROR("aclrtSetStreamFailureMode (SDMA run stream) failed: %d", static_cast<int>(acl_rc));
            (void)rtStreamDestroy(stream);
            return static_cast<int>(acl_rc);
        }
    }

    *out = stream;
    return 0;
}

int DeviceRunner::ensure_run_streams() {
    int rc = run_streams_.shared_pair().ensure();
    if (rc != 0) {
        LOG_ERROR("ensure_run_streams failed: %d", rc);
        ACL_LOG_ERROR_DETAIL(rc);
    }
    return rc;
}

// Both kinds fold in the live AICore power-gating/occupancy bitmap, so a
// committed table is a snapshot taken at first use. That is already the
// contract for Ctrl — the dispatch addresses the AICPU handshakes through have
// never been refreshed once committed — and committing Pmu the same way makes
// the two tables agree on one snapshot instead of letting a late PMU run
// observe a newer mask than the dispatch table it is measuring. A gating change
// mid-worker is not something a per-run PMU re-query could have made safe.
int DeviceRunner::ensure_aicore_reg_table(AicoreRegKind kind) {
    if (kind == AicoreRegKind::Ctrl)
        return simpler::a2a3::ensure_ctrl_table(
            mem_alloc_, device_id_, aicore_ctrl_reg_table_dev_, aicore_ctrl_reg_table_committed_
        );
    const bool is_pmu = kind == AicoreRegKind::Pmu;
    uint64_t &table = is_pmu ? aicore_pmu_reg_table_dev_ : aicore_ctrl_reg_table_dev_;
    bool &committed = is_pmu ? aicore_pmu_reg_table_committed_ : aicore_ctrl_reg_table_committed_;
    if (committed) return 0;
    // `table` may already hold an address a previous failed release retained;
    // passing it back in is what lets the driver entry reuse that block instead
    // of stranding it.
    const int rc = init_aicore_register_addresses(&table, static_cast<uint64_t>(device_id_), mem_alloc_, kind);
    if (rc != 0) {
        LOG_ERROR("init_aicore_register_addresses(%s) failed: %d", is_pmu ? "Pmu" : "Ctrl", rc);
        return rc;
    }
    committed = true;
    return 0;
}

int DeviceRunner::retire_run_aicore_stream(
    const PreparedExecution &owner, RunStreamPair::CompletionStatus completion_status
) {
    if (owner.stream_owner == nullptr) return 0;
    int rc = owner.stream_owner->retire(completion_status, &owner);
    if (rc != 0) {
        LOG_ERROR("rtStreamDestroy (run AICore stream) failed: %d, the handle is retained for teardown", rc);
    }
    return rc;
}

int DeviceRunner::destroy_run_streams() {
    // No pre-destroy sync, for the reason finalize_common() documents for the
    // bootstrap pair: rtStreamDestroy is the supported teardown for a stream
    // left in the error state by an op-timeout.
    int rc = run_streams_.destroy();
    if (rc != 0) {
        LOG_ERROR("destroy_run_streams: a stream survived teardown: %d", rc);
    }
    return rc;
}

LaunchTransactionResult DeviceRunner::launch_execution_impl(PreparedExecution &prepared, LaunchPermit permit) {
    // Prepared is admitted as well as Published: publication happens inside
    // `launch_run`, once this run holds the stream it will submit on. What a
    // kernel submission requires is Published, which `launch_run` establishes
    // before it submits anything.
    if (!prepared.kernel_args.launchable()) {
        LOG_ERROR("launch_execution: this run holds no Runtime descriptor to publish");
        return LaunchTransactionResult{PTO_RUNTIME_ERR_INVALID_STATE, LaunchProgress::NotStarted, LaunchReceipt{}};
    }

    return launch_run(prepared, std::move(permit));
}

LaunchTransactionResult DeviceRunner::launch_run(PreparedExecution &prepared, LaunchPermit permit) {
    Runtime &runtime = *prepared.runtime;
    const int num_aicore = prepared.num_aicore;
    const int launch_aicpu_num = prepared.launch_aicpu_num;
    // KernelLaunch is the pipeline boundary: this method submits exactly the
    // AICore and AICPU kernels. It intentionally performs no stream
    // synchronization, per-run cleanup or handshake reset. AICPU retires
    // each accepted report before the worker array can be reused.
    //
    // Kernel preparation binds its borrowed streams before capture. Program
    // selects its pair here under the execution claim, preserving earlier
    // generations until their observation owners have released them.
    if (!prepared.streams.ready()) {
        const bool exclusive = (prepared.joinable_boundary || prepared.execution_gate) &&
                               prepared.caller_stream == nullptr && !execution_mode_latch().is_kernel();
        if (exclusive) {
            const int rc = run_streams_.acquire_exclusive(prepared.stream_owner, prepared.stream_lifetime);
            if (rc != 0) return LaunchTransactionResult{rc, LaunchProgress::NotStarted, LaunchReceipt{}};
        } else {
            const int rc = ensure_run_streams();
            if (rc != 0) return LaunchTransactionResult{rc, LaunchProgress::NotStarted, LaunchReceipt{}};
            prepared.stream_owner = &run_streams_.shared_pair();
        }
        prepared.streams = {
            static_cast<rtStream_t>(prepared.stream_owner->aicpu()),
            static_cast<rtStream_t>(prepared.stream_owner->aicore())
        };
    }
    if (prepared.stream_owner == nullptr) prepared.stream_owner = &run_streams_.shared_pair();
    if (!prepared.stream_lifetime) prepared.stream_lifetime = prepared.stream_owner->retain_aicore();
    if (prepared.caller_stream != nullptr) prepared.streams.aicpu = prepared.caller_stream;
    const auto &streams = prepared.streams;
    if (prepared.caller_stream != nullptr && !execution_mode_latch_.is_kernel()) {
        const int rc = validate_caller_stream(prepared.caller_stream);
        if (rc != 0) {
            return LaunchTransactionResult{rc, LaunchProgress::NotStarted, LaunchReceipt{}};
        }
    }
    LaunchTransactionResult result = exact_launch_transaction(
        prepared.identity, std::move(permit),
        [&](LaunchProgressSink &sink) -> int {
            // Arming precedes any execution-visible submission, so its failures —
            // including a thread-spawn or allocation throw — are reported as an rc
            // and leave the run safely rollback-able. Taking the completion fence
            // belongs here for the same reason: creating its events can fail, and
            // here that failure costs the run nothing.
            try {
                activate_launch_shape(runtime);
                if (int fence_rc = arm_run_fence(prepared); fence_rc != 0) return fence_rc;
                if (!prepared.caller_owns_submission) {
                    if (int arm_rc = arm_collectors_for_run(runtime, prepared); arm_rc != 0) return arm_rc;
                    // This run's own core types, resolved from its own prepared
                    // runtime and handed to admission. The resident copy the
                    // collector keeps is set below and belongs to whichever run
                    // launched last, which under an early-enqueued successor is not
                    // the run whose bucket is being opened here.
                    std::vector<CoreType> core_types;
                    if (prepared.dfx.chip_swimlane_enabled() && chip_swimlane_collector_.is_initialized()) {
                        core_types.resize(static_cast<size_t>(num_aicore));
                        for (int i = 0; i < num_aicore; i++)
                            core_types[static_cast<size_t>(i)] = runtime.core_type_rule(i);
                    }
                    const RunLocalDfxMetadata run_metadata{
                        core_types.empty() ? nullptr : core_types.data(),
                        static_cast<int>(core_types.size()),
                        host_orchestrated_for_slot(prepared.pipeline_slot),
                        &prepared.artifact_identity,
                        &prepared.scope_stats_capacity,
                        prepared.kernel_args.args.dfx_recording_key,
                        prepared.host_invocation
                    };
                    // One all-or-nothing admission across every enabled owner.
                    // A capacity shortage is reported as its own code and nothing
                    // is submitted, so the caller parks on the credit signal and
                    // re-attempts rather than failing a run whose slots are merely
                    // in use; any other refusal is this run's failure.
                    DiagnosticAdmission admission;
                    if (int collect_rc = start_shared_collectors_for_run(prepared.dfx, run_metadata, &admission);
                        collect_rc != 0) {
                        return admission.refusal == simpler::dfx::runs::AdmissionRefusal::Capacity ?
                                   SIMPLER_RUNTIME_ERR_DIAGNOSTIC_CAPACITY_FULL :
                                   collect_rc;
                    }
                    if (prepared.execution_gate && prepared.dfx.chip_swimlane_enabled())
                        prepared.gate_swimlane_admitted = true;
                    // dep_gen admits last and rolls the others back itself, for the
                    // same reason: an export slot held by a run that never reaches
                    // a boundary is never given back. Through the same undo the
                    // all-or-nothing guard takes, so a decline here neither wakes its
                    // own retry nor hides a withdrawal that restored nothing.
                    simpler::dfx::runs::AdmissionRefusal dep_why = simpler::dfx::runs::AdmissionRefusal::None;
                    if (int dep_rc =
                            admit_dep_gen_run(prepared.dfx, prepared.kernel_args.args.dfx_recording_key, &dep_why);
                        dep_rc != 0) {
                        undo_admission_attempt(prepared.dfx, prepared.kernel_args.args.dfx_recording_key);
                        return dep_why == simpler::dfx::runs::AdmissionRefusal::Capacity ?
                                   SIMPLER_RUNTIME_ERR_DIAGNOSTIC_CAPACITY_FULL :
                                   dep_rc;
                    }
                    // Every owner has now admitted this run, so each one's bank is
                    // reserved and its address is resolvable. Written here rather
                    // than during arming because dep_gen admits last, and a run
                    // whose arming resolved an address it was later refused would
                    // hand the device a bank it does not hold.
                    auto &dfx_args = prepared.kernel_args.args;
                    resolve_run_terminal_banks(prepared.dfx, dfx_args.dfx_recording_key, prepared.kernel_args);
                    if (const int open_rc = open_dfx_execution(dfx_args); open_rc != 0) return open_rc;
                    // The resident copy, which the serial non-retained path reads at
                    // its own close.
                    if (!core_types.empty()) {
                        chip_swimlane_collector_.set_core_types(core_types.data(), num_aicore);
                    }
                }

                // Launch the AICore worker BEFORE the AICPU Run task — mirrors the a5 path
                // so the two arches stay symmetric. First-launch latency optimization +
                // op-timeout-family defense-in-depth: with the AICPU Run task launched first
                // it occupies the device (spinning in the handshake), and the first AICore
                // launch — which lazily loads the kernel binary onto the device inside
                // rtKernelLaunchWithHandleV2 — is slow; launching AICore first does that load
                // on an idle device. The handshake is launch-order-independent. The ~1.4 s
                // slow-launch / 207001 wedge was measured on a5; this mirror is UNVERIFIED on
                // a2a3 silicon (the dev box is a5-only), relying on CI. See
                // docs/investigations/2026-06-pa-unroll-207001-optimeout-window.md.
            } catch (...) {
                LOG_ERROR("launch_run: arming failed before any stream submission");
                return PTO_RUNTIME_ERR_INTERNAL;
            }

            // Publishing query/drain ownership is a state change, so it sits past
            // the arming block: everything the block covers is rollback-free.
            int rc = prepared.caller_owns_submission ?
                         0 :
                         prepared.stream_owner->mark_submitted(
                             &prepared, prepared.streams.aicore,
                             execution_mode_latch().is_kernel() ? prepared.streams.aicpu : nullptr
                         );
            if (rc != 0) {
                LOG_ERROR("launch_run: failed to publish the run stream pair: %d", rc);
                return rc;
            }

            if (prepared.execution_gate) {
                const int gate_rc = prepared.execution_gate->enqueue_waits(
                    streams.aicpu, streams.aicore, sink, prepared.kernel_args.args.dfx_recording_key
                );
                if (gate_rc != 0) return gate_rc;
            }
            if (prepared.join.predecessor_owner != nullptr) {
                const int join_rc = queue_cross_run_wait(prepared, streams.aicpu, sink);
                if (join_rc != 0) return join_rc;
            }
            if (int caller_rc = queue_run_entry(prepared, sink); caller_rc != 0) return caller_rc;

            // After any cross-run wait and before the kernel: the instant this stream was
            // released to begin this run's AICore work. A record is not a wait and no stream
            // waits on it, so a successor's marker cannot stand in for the production wait
            // above. A failed record does not fail the run; it makes the position unavailable.
            if (!prepared.caller_owns_submission)
                (void)mark_run_boundary(RunBoundaryMarks::Position::AicoreStart, prepared, streams.aicore);

            LOG_INFO("=== launch_aicore_kernel ===");
            int launch_rc = launch_aicore_kernel(streams.aicore, prepared.kernel_args);
            if (launch_rc != 0) {
                LOG_ERROR("launch_aicore_kernel failed: %d", launch_rc);
                if (!prepared.caller_owns_submission) recover_device_or_mark_unusable(launch_rc);
                return launch_rc;
            }
            sink.mark_submitted();
            // Nothing else enters this stream between the kernel and its
            // boundary, so the boundary completes exactly when the kernel exits.
            return record_run_boundary(prepared, RunCompletionFence::StreamRole::Aicore);
        },
        [&](LaunchProgressSink &sink) -> int {
            int aicpu_launch_n =
                (runtime.get_aicpu_launch_count() > 0) ? runtime.get_aicpu_launch_count() : launch_aicpu_num;
            STRACE_HOST_SPAN_AT("chip.run.runner_run.aicpu_launch", STRACE_NOW_NS(), 0, 2);
            int launch_rc = launch_aicpu_payload(
                streams.aicpu, prepared.kernel_args.launch_payload(), prepared.kernel_args.launch_payload_bytes(),
                host::KernelNames::RunName, aicpu_launch_n
            );
            if (launch_rc != 0) {
                LOG_ERROR("launch_aicpu_payload (main) failed: %d", launch_rc);
                return launch_rc;
            }
            sink.mark_submitted();
            // The AICPU kernel spins in the handshake until the AICore workers
            // publish, but it returns on its own schedule: the AICore kernel may
            // still be in its tail. Queueing this run's own AICore boundary ahead
            // of the AICPU boundary record is what makes that record cover both
            // kernels, and it is the only thing a successor can safely be
            // ordered behind.
            //
            // A caller-bound run requires this reference; reservation failure
            // fails its launch. Without a caller, an optional successor boundary
            // can degrade to non-joinable. Once the wait is attempted, failure
            // is Partial because the stream may already hold the reference.
            void *core_done = nullptr;
            bool whole_operator = false;
            const bool needs_join = prepared.joinable_boundary || prepared.caller_stream != nullptr;
            const int own_rc = needs_join ? open_own_boundary_wait(prepared, &core_done) : 0;
            if (prepared.caller_stream != nullptr && own_rc != 0) return own_rc;
            if (needs_join && own_rc == 0) {
                int wait_rc = queue_own_boundary_wait(prepared, streams.aicpu, core_done);
                if (wait_rc != 0) return wait_rc;
                whole_operator = true;
                // Behind that wait and ahead of the boundary record: the instant this run's own
                // AICore kernel had returned, which is what makes the time a *whole-operator*
                // end rather than an AICPU-kernel end. Recorded only on this path, because only
                // here does the stream position carry that meaning.
                if (!prepared.caller_owns_submission)
                    (void)mark_run_boundary(RunBoundaryMarks::Position::WholeOperatorEnd, prepared, streams.aicpu);
            }
            const int boundary_rc =
                record_run_boundary(prepared, RunCompletionFence::StreamRole::Aicpu, -1, whole_operator);
            if (boundary_rc != 0) return boundary_rc;
            return queue_caller_exit(prepared);
        }
    );
    if (result.rc != 0 && prepared.execution_gate && result.progress != LaunchProgress::NotStarted) {
        (void)release_execution_gate(prepared, ExecutionGateDecision::Cancel);
    }
    return result;
}

int DeviceRunner::queue_own_boundary_wait(PreparedExecution &prepared, rtStream_t aicpu_stream, void *core_done) {
    if (prepared.caller_owns_submission) return aclrtStreamWaitEvent(static_cast<aclrtStream>(aicpu_stream), core_done);
    const aclError wait_rc = aclrtStreamWaitEvent(static_cast<aclrtStream>(aicpu_stream), core_done);
    // The API documents no guarantee that a failure means the wait was not
    // queued, so the reference is committed either way: a revoked reservation
    // would let this run's own boundary events be destroyed while its stream may
    // still name one.
    int commit_rc = commit_boundary_wait(QueuedStreamWaits::Shape::Own, prepared);
    if (wait_rc != ACL_SUCCESS) {
        LOG_ERROR("aclrtStreamWaitEvent (own AICore boundary) failed: %d", static_cast<int>(wait_rc));
        ACL_LOG_ERROR_DETAIL(wait_rc);
        return static_cast<int>(wait_rc);
    }
    return commit_rc;
}

int DeviceRunner::queue_cross_run_wait(
    PreparedExecution &prepared, rtStream_t waiter_stream, LaunchProgressSink &sink
) {
    void *predecessor_boundary = nullptr;
    int rc = open_cross_run_wait(prepared, &predecessor_boundary);
    // Nothing has been submitted yet, so a refusal here leaves the run
    // rollback-able and the caller's launch reports it as never started.
    if (rc != 0) return rc;

    const aclError wait_rc = aclrtStreamWaitEvent(static_cast<aclrtStream>(waiter_stream), predecessor_boundary);
    // The wait is an execution-visible submission, and on a non-zero return the
    // API does not say it was refused. Both facts point the same way: the
    // reference is committed and the launch is graded as having reached the
    // device, so a rollback cannot free an event the device may still name.
    sink.mark_submitted();
    int commit_rc = commit_boundary_wait(QueuedStreamWaits::Shape::CrossRun, prepared);
    if (wait_rc != ACL_SUCCESS) {
        LOG_ERROR("aclrtStreamWaitEvent (predecessor whole-operator boundary) failed: %d", static_cast<int>(wait_rc));
        ACL_LOG_ERROR_DETAIL(wait_rc);
        return static_cast<int>(wait_rc);
    }
    if (commit_rc != 0) return commit_rc;
    // Recorded immediately behind the wait, so it completes when the wait is
    // consumed — not when this run finishes. That is what lets the predecessor
    // retire its boundary without waiting for this run's kernels.
    return record_cross_run_proof(prepared, waiter_stream);
}

int DeviceRunner::reap_run(PreparedExecution &prepared, int *diagnostics_rc) {
    if (!prepared.streams.ready()) {
        LOG_ERROR("reap_run: this run has no stream binding");
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    const DfxRunConfig &dfx = prepared.dfx;
    const uint32_t pipeline_slot = prepared.pipeline_slot;
    int rc = wait_run_fence(prepared);
    if (rc != 0) {
        log_run_failure(prepared, rc);
        // The fence wait surfaces the AICore op-timeout (STARS-reaped op ->
        // 507000/507018/507046 at the boundary or, on the no-fence fallback, at
        // stream sync). The op-timeout leaves the device context poisoned for
        // the SAME DeviceRunner's next run, so attempt recovery / mark-unusable
        // here too, not only on the launch-error path above.
        recover_device_or_mark_unusable(rc);
        if (prepared.execution_gate && (prepared.execution_gate->pending() || prepared.execution_gate->cancelled())) {
            // No drain proof means neither producer reconciliation nor withdrawal can release the bank.
            prepared.retirement_diagnostics_rc = PTO_RUNTIME_ERR_INVALID_STATE;
            if (diagnostics_rc != nullptr) *diagnostics_rc = PTO_RUNTIME_ERR_INVALID_STATE;
            return rc;
        }
        // On an AICPU-detected scheduler hang the device flushed its diagnostic
        // buffers during emergency_shutdown before returning the timeout rc.
        // Export them here too — otherwise the success-only teardown below is
        // skipped and the dumped tensors (the stuck task's inputs plus every
        // completed task's in/out) are streamed to .bin but left without the
        // JSON manifest, i.e. unusable for triage. reconcile/export are not
        // idempotent, so this runs only on the error return; the success path
        // still exports exactly once below.
        // The device error that brought this path here stays authoritative, so
        // a diagnostics ownership failure only logs on it.
        (void)settle_dfx_execution(prepared, false);
        const int teardown_rc = prepared.caller_owns_submission ?
                                    0 :
                                    teardown_shared_collectors_after_run(
                                        dfx, pipeline_slot, prepared.kernel_args.args.dfx_recording_key, false
                                    );
        if (teardown_rc != 0) {
            LOG_ERROR("Diagnostics teardown reported %d on the error path; run error %d is kept", teardown_rc, rc);
        }
        emit_device_dep_gen_graph(
            dfx, prepared.kernel_args.args.dfx_recording_key, /*device_execution_complete=*/false,
            /*device_producers_stopped=*/false
        );
        return rc;
    }

    if (prepared.execution_gate) {
        const int gate_rc = validate_execution_gate(prepared);
        if (gate_rc != 0) {
            mark_device_unusable(gate_rc);
            return gate_rc;
        }
        if (prepared.execution_gate->cancelled()) {
            const int withdrawal_rc = withdraw_gate_cancelled_swimlane(prepared);
            if (withdrawal_rc != 0) mark_device_unusable(withdrawal_rc);
            prepared.retirement_diagnostics_rc = withdrawal_rc;
            if (diagnostics_rc != nullptr) *diagnostics_rc = withdrawal_rc;
            return 0;
        }
    }
    read_device_wall_ns(pipeline_slot);

    // Tear down collectors. stop() joins mgmt then collector in the only safe
    // order (mgmt's final-drain pass into L2 has poll as its consumer).
    // A retained diagnostics close that could not prove it owns this run's
    // collected content fails the run — but it is not a device result, and this
    // function's return is one: the caller treats any non-zero here as a device
    // or sync error and takes the unproven-completion cleanup path, which
    // retires a proven-complete stream as unproven and can poison the card. So
    // it travels out of band and the caller returns it once the device side is
    // finished.
    const int end_rc = settle_dfx_execution(prepared, true);
    const int teardown_rc =
        prepared.caller_owns_submission ?
            0 :
            teardown_shared_collectors_after_run(dfx, pipeline_slot, prepared.kernel_args.args.dfx_recording_key, true);
    if (diagnostics_rc != nullptr) *diagnostics_rc = end_rc != 0 ? end_rc : teardown_rc;
    emit_device_dep_gen_graph(
        dfx, prepared.kernel_args.args.dfx_recording_key, /*device_execution_complete=*/true,
        /*device_producers_stopped=*/false, program_dfx_end(prepared)
    );

    return 0;
}

void DeviceRunner::emit_device_dep_gen_graph(
    const DfxRunConfig &dfx, uint64_t recording_key, bool device_execution_complete, bool device_producers_stopped,
    const DfxExecutionEndRecord *end
) {
    // The host-orch shape emits at the end of bind instead, where its capture
    // window closes — see `emit_host_dep_gen_graph` in c_api_shared.cpp.
    if (!dfx.dep_gen_enabled || dep_gen_host_graph_active()) return;
    if (device_execution_complete && (end == nullptr || !dep_gen_collector_.settle_execution_end(recording_key, *end)))
        LOG_ERROR("DepGen: execution completion could not be established");
    if (dep_gen_collector_.retains_runs()) {
        // The retained path keeps the drain and the terminal read on this
        // boundary and hands the replay, the serialization and the write to
        // the writer. It is the whole of this run's emission — the default
        // body below must not also run.
        dep_gen_collector_.run_close(recording_key, device_execution_complete);
        simpler::dfx::runs::settle_failed_run_terminal_bank(
            dep_gen_collector_, recording_key, device_execution_complete, device_producers_stopped
        );
        return;
    }
    dep_gen_collector_.quiesce();
    // reconcile_counters() is the completeness gate: an un-flushed device buffer
    // or a dropped record makes it false and no deps.json is written, so a run
    // that failed mid-flight yields a whole graph or none — never a partial one.
    const auto report = dep_gen_collector_.reconcile_report();
    if (!simpler::dfx::dep_gen_runs::publishable(report)) {
        // The same refusals the retained path takes, reported the way this
        // path always has: a log line, no sticky error and no change to the
        // run's return code. Withholding the file is the change — a graph
        // whose completeness nothing established is not this run's graph, and
        // `deps.json` has nowhere to say so.
        LOG_ERROR("dep_gen: no graph is written for this run: %s", simpler::dfx::dep_gen_runs::first_refusal(report));
        return;
    }
    const auto execution = dfx.output.execution(report.execution_sequence);
    if (execution.empty()) {
        LOG_ERROR("dep_gen: no execution directory for deps.json");
        return;
    }
    const std::string deps = make_deps_json_path(execution.string());
    // One deps.json describes one graph. A window with no records still gets a
    // file — an empty graph is this run's answer, and suppressing it would make
    // "nothing submitted" indistinguishable from "collection failed". Several
    // runs in one window is the only case that cannot be emitted, because the
    // path would have to name which run; that belongs with session output.
    uint64_t dep_gen_recording_key = 0;
    const std::vector<DepGenRecord> *records = dep_gen_collector_.window_records(&dep_gen_recording_key);
    if (records == nullptr) {
        LOG_ERROR(
            "dep_gen collected %zu runs in one window — deps.json not produced", dep_gen_collector_.runs().size()
        );
        return;
    }
    int rc = dep_gen_replay_emit_deps_json(records->data(), records->size(), deps.c_str());
    if (rc != 0) {
        LOG_ERROR("dep_gen replay failed (%d) — deps.json not produced", rc);
    }
}

// `print_handshake_results`, `validate_active_callable`, `register_callable`,
// `record_host_orch_callable`, `unregister_callable`, `has_callable`,
// `bind_callable_to_runtime`, and `upload_chip_callable_buffer` live on
// `DeviceRunnerBase`.

void DeviceRunner::mark_device_unusable(int runtime_rc) {
    device_unusable_.store(true, std::memory_order_release);
    if (execution_mode_latch_.is_kernel()) kernel_exec_state_.poison(runtime_rc);
}

void DeviceRunner::recover_device_or_mark_unusable(int aicore_rc) {
    mark_device_unusable(aicore_rc);
    // A borrowed context cannot drain or reset the caller's entire device.
    // Poison stops this runner's admission; recovery belongs to the caller.
    if (execution_mode_latch_.is_kernel()) {
        LOG_ERROR("Execution error %d: borrowed device context marked unusable", aicore_rc);
        return;
    }

    // An AICore launch failure (207001) or an op-timeout reaped by STARS
    // (surfaced as 507000/507018/507046 at stream sync) leaves the device
    // context in a sticky-error state: the streams stay poisoned and the
    // SAME DeviceRunner's next enqueue fails early — observed on a2a3 as
    // `rtMalloc failed: 507899`, and on a5 as `halResMap failed (rc=62)` in
    // init_aicore_register_addresses. Reused across a session (the L2
    // st_worker pool hands one ChipWorker to every test class on a device),
    // that one error poisons every later test in the xdist worker process.
    //
    // Best-effort BOUNDED drain (aclrtSynchronizeDeviceWithTimeout, NOT an
    // unbounded aclrtSynchronizeStream* on the error-state stream — the latter
    // wedges subsequent tests, see DeviceRunnerBase::finalize_common). But DO
    // NOT gate recovery on the drain's rc: the bounded drain can return success
    // on a still-poisoned card — a false-negative that left force_reset_device()
    // untriggered and cascaded into 16 skipped L2 cases on CI run 27742754024
    // (st-onboard-a2a3 gw3). The op-timeout sticky-error is only cleared by a
    // force reset (a soft reset/drain does not), so always mark the runner
    // unusable here: admission fails fast and finalize() force-resets the card,
    // so the next Worker.init lands clean regardless of what the drain reported.
    int sync_rc = aclrtSynchronizeDeviceWithTimeout(timeout_config_.stream_sync_timeout_ms);
    if (sync_rc != ACL_SUCCESS) {
        LOG_ERROR(
            "AICore error %d: bounded device drain failed: %d (force reset will follow in finalize)", aicore_rc, sync_rc
        );
    } else {
        LOG_WARN(
            "AICore error %d: device drained, but force-resetting in finalize regardless "
            "(drain success does not prove the card is clean)",
            aicore_rc
        );
    }
}

namespace {

// RAII: bring ACL up if needed, and finalize on scope exit ONLY if this guard
// is the one that initialized it. On the L2 poison path the rt-layer runner
// never brought ACL up (acl_ready_ is false, so finalize() did a bare
// rtDeviceReset and no aclFinalize), so aclInit here genuinely initializes ACL
// and we own its teardown. If some other owner already init'd ACL, aclInit
// returns 100002 and we leave it alone — finalizing it would tear ACL down for
// the rest of the process.
class AclInitGuard {
public:
    AclInitGuard() {
        aclError rc = aclInit(nullptr);
        if (rc == ACL_SUCCESS) {
            owns_ = true;
            ok_ = true;
        } else if (static_cast<int>(rc) == ACL_ERROR_REPEAT_INITIALIZE) {
            ok_ = true;
        } else {
            LOG_ERROR("force_reset_device: aclInit failed: %d", static_cast<int>(rc));
        }
    }
    ~AclInitGuard() {
        if (owns_) {
            (void)aclFinalize();
        }
    }
    AclInitGuard(const AclInitGuard &) = delete;
    AclInitGuard &operator=(const AclInitGuard &) = delete;
    bool ok() const { return ok_; }

private:
    bool owns_{false};
    bool ok_{false};
};

// RAII: bind the device to this thread for the force reset, and unbind it on
// scope exit so the per-thread device reference does not leak into the next
// Worker on this card.
class DeviceBindGuard {
public:
    explicit DeviceBindGuard(int device_id) :
        device_id_(device_id) {
        aclError rc = aclrtSetDevice(device_id_);
        if (rc == ACL_SUCCESS) {
            bound_ = true;
        } else {
            LOG_ERROR("force_reset_device: aclrtSetDevice(%d) failed: %d", device_id_, static_cast<int>(rc));
        }
    }
    ~DeviceBindGuard() {
        if (bound_) {
            (void)aclrtResetDevice(device_id_);
        }
    }
    DeviceBindGuard(const DeviceBindGuard &) = delete;
    DeviceBindGuard &operator=(const DeviceBindGuard &) = delete;
    bool bound() const { return bound_; }

    // A successful force reset has already destroyed the bound default
    // context. Suppress the ordinary reset that otherwise balances a live
    // binding; issuing it after force reset reports 507007 and pollutes ACL's
    // recent-error state even though the requested teardown succeeded.
    void dismiss_after_force_reset() { bound_ = false; }

private:
    int device_id_;
    bool bound_{false};
};

}  // namespace

int DeviceRunner::force_reset_device() {
    if (device_id_ < 0) {
        teardown_recorder_.note_stage(TEARDOWN_STAGE_REFUSED);
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    // aclrtResetDeviceForce would reset the caller's device and ACL context;
    // a kernel-mode context owns neither (see ensure_acl_ready()), so error
    // recovery on that path never resets the device out from under the host
    // process.
    if (execution_mode_latch().is_kernel()) {
        LOG_ERROR("force_reset_device: refused — a kernel-mode context does not own the caller's device");
        teardown_recorder_.note_stage(TEARDOWN_STAGE_REFUSED);
        return PTO_RUNTIME_ERR_INVALID_STATE;
    }
    // aclrtResetDeviceForce is an ACL API; bring ACL up for the whole sequence,
    // released on scope exit so a repeated poison-then-reset cycle in a
    // long-lived process leaks no ACL state.
    AclInitGuard acl_guard;
    if (!acl_guard.ok()) {
        LOG_ERROR("force_reset_device: ACL init failed; cannot reset device %d", device_id_);
        teardown_recorder_.note_stage(TEARDOWN_STAGE_PREAMBLE_FAILED);
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    {
        // Reset phase. Bind the device, best-effort drain (the op-timeout
        // sticky-error sometimes settles with a drain first) *inside* this valid
        // ACL/bound context — finalize() may have already torn ACL down via
        // aclFinalize/rtDeviceReset, so the drain must live here, not in the
        // caller — then force-reset. The bind is released at the end of this
        // block so the probe below holds the only active device reference.
        DeviceBindGuard bind_guard(device_id_);
        if (!bind_guard.bound()) {
            LOG_ERROR("force_reset_device: could not bind device %d; reset skipped", device_id_);
            teardown_recorder_.note_stage(TEARDOWN_STAGE_PREAMBLE_FAILED);
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        (void)aclrtSynchronizeDeviceWithTimeout(timeout_config_.stream_sync_timeout_ms);
        aclError rc = aclrtResetDeviceForce(device_id_);
        teardown_recorder_.note_reset_api(TEARDOWN_RESET_API_ACL_RESET_DEVICE_FORCE, static_cast<int>(rc));
        if (rc != ACL_SUCCESS) {
            LOG_ERROR("force_reset_device: aclrtResetDeviceForce(%d) failed: %d", device_id_, static_cast<int>(rc));
            teardown_recorder_.note_stage(TEARDOWN_STAGE_API_FAILED);
            return static_cast<int>(rc);
        }
        // Past this point the reset call succeeded and the probe below is what
        // the attempt's verdict rests on, so the stage names both facts.
        teardown_recorder_.note_stage(TEARDOWN_STAGE_API_OK_PROBE_RUN);
        bind_guard.dismiss_after_force_reset();
    }
    // Post-reset self-check: a 0 rc from aclrtResetDeviceForce does not by itself
    // prove the card is usable. Re-bind (fresh guard, balanced on exit) and
    // exercise both poison surfaces — a trivial stream create/destroy (a5 poison:
    // rtStreamCreate / halResMap) and an HBM alloc/free (a2a3 poison: rtMalloc
    // 507899) — checking every rc so any failure (incl. the frees) returns
    // non-zero and finalize() keeps the card flagged for the layer above
    // (st_worker poison-skip + #1110 dispatcher retry).
    DeviceBindGuard probe_bind(device_id_);
    if (!probe_bind.bound()) {
        LOG_ERROR("force_reset_device: post-reset DeviceBindGuard failed for device %d", device_id_);
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    aclrtStream probe_stream = nullptr;
    aclError stream_rc = aclrtCreateStream(&probe_stream);
    if (stream_rc != ACL_SUCCESS) {
        LOG_ERROR(
            "force_reset_device: post-reset probe aclrtCreateStream on device %d failed: %d (card still poisoned)",
            device_id_, static_cast<int>(stream_rc)
        );
        return static_cast<int>(stream_rc);
    }
    aclError destroy_rc = aclrtDestroyStream(probe_stream);
    if (destroy_rc != ACL_SUCCESS) {
        LOG_ERROR(
            "force_reset_device: post-reset probe aclrtDestroyStream on device %d failed: %d", device_id_,
            static_cast<int>(destroy_rc)
        );
        return static_cast<int>(destroy_rc);
    }
    void *probe_ptr = nullptr;
    int probe_rc = rtMalloc(&probe_ptr, 64, RT_MEMORY_HBM, 0);
    if (probe_rc != 0) {
        LOG_ERROR(
            "force_reset_device: post-reset probe rtMalloc on device %d failed: %d (card still poisoned)", device_id_,
            probe_rc
        );
        return probe_rc;
    }
    int free_rc = rtFree(probe_ptr);
    if (free_rc != 0) {
        LOG_ERROR("force_reset_device: post-reset probe rtFree on device %d failed: %d", device_id_, free_rc);
        return free_rc;
    }
    LOG_WARN(
        "force_reset_device: aclrtResetDeviceForce(%d) established a usable device generation (probe confirmed)",
        device_id_
    );
    // The reset may or may not have cleared the process's exception-callback
    // slot — that is unmeasured — so the registration is remade rather than
    // assumed to have survived into this device generation. The evidence this
    // generation accumulated retires here either way.
    teardown_recorder_.note_probe_confirmed();
    (void)retire_device_generation_after_confirmed_reset();
    return 0;
}

void *DeviceRunner::register_device_memory_to_host(void *dev_ptr, std::size_t bytes) {
    if (dev_ptr == nullptr || bytes == 0) {
        return nullptr;
    }
    if (device_id_ < 0) {
        LOG_ERROR("register_device_memory_to_host: invalid device_id %d", device_id_);
        return nullptr;
    }
    if (load_hal_if_needed() != 0) {
        LOG_ERROR("register_device_memory_to_host: failed to load ascend_hal: %s", dlerror());
        return nullptr;
    }
    HalHostRegisterFn fn = get_halHostRegister();
    if (fn == nullptr) {
        LOG_ERROR("register_device_memory_to_host: halHostRegister symbol not found: %s", dlerror());
        return nullptr;
    }
    void *host_va = nullptr;
    int rc = fn(dev_ptr, bytes, DEV_SVM_MAP_HOST, device_id_, &host_va);
    if (rc != 0) {
        LOG_ERROR("register_device_memory_to_host: halHostRegister failed for dev_ptr %p (rc=%d)", dev_ptr, rc);
        return nullptr;
    }
    return host_va;
}

int DeviceRunner::unregister_device_memory_from_host(void *dev_ptr) {
    if (dev_ptr == nullptr) {
        return 0;  // nothing was mapped
    }
    // Every early exit below leaves the range mapped, so each reports failure:
    // an owner that read "unmapped" from one of them would release storage this
    // process still holds a host address over.
    if (device_id_ < 0) {
        LOG_ERROR("unregister_device_memory_from_host: invalid device_id %d", device_id_);
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    if (load_hal_if_needed() != 0) {
        LOG_ERROR("unregister_device_memory_from_host: failed to load ascend_hal: %s", dlerror());
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    // halHostUnregister is keyed by the device pointer; the HAL maps it back to
    // the host VA internally.
    HalHostUnregisterFn fn = get_halHostUnregister();
    if (fn == nullptr) {
        LOG_ERROR("unregister_device_memory_from_host: halHostUnregister symbol not found: %s", dlerror());
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    int rc = fn(dev_ptr, device_id_);
    if (rc != 0) {
        LOG_ERROR("unregister_device_memory_from_host: halHostUnregister failed for dev_ptr %p (rc=%d)", dev_ptr, rc);
    }
    return rc;
}

int DeviceRunner::finalize_impl() {
    // Unknown device readers remain owned until the reset and probes confirm
    // generation end; host readers stop without draining device queues.
    if (device_unusable_.load(std::memory_order_acquire)) {
        teardown_recorder_.begin(TEARDOWN_PATH_FATAL, device_id_);
        // Join host users before resetting their backing. Already admitted
        // host entries may finish; no final device-queue drain is requested.
        begin_fatal_close();
        stop_shared_collectors_for_device_failure();
        dep_gen_collector_.stop_for_device_failure();
        // A Worker that provisioned SDMA holds 48 CP-process streams, which is
        // what makes both the handoff delay and the single reset attempt below
        // necessary. Read before abandon_common_after_device_failure() clears
        // the handle.
        const bool sdma_provisioned = dma_workspace_handle_ != nullptr;

        // CANN exposes no retirement fence for its CP-process SDMA streams.
        // On the package named above, repeated hardware A/B runs established
        // this handoff delay as a containment workaround, not a portable
        // runtime guarantee. Do not delay ordinary (non-SDMA) failures.
        if (sdma_provisioned) {
            constexpr uint64_t kCANN900FatalHandoffMs = 10000;
            constexpr uint64_t kDeviceDownSettleMarginMs = 5000;
            const uint64_t op_timeout_ms = (timeout_config_.op_execute_timeout_us + 999) / 1000;
            const uint64_t configured_handoff_ms = op_timeout_ms + kDeviceDownSettleMarginMs;
            const uint64_t reset_delay_ms = std::max(kCANN900FatalHandoffMs, configured_handoff_ms);
            LOG_WARN(
                "SDMA fatal teardown workaround (CANN 9.0.0/driver 26.0.rc1): "
                "waiting %llu ms before force reset; no runtime retirement fence is available",
                static_cast<unsigned long long>(reset_delay_ms)
            );
            std::this_thread::sleep_for(std::chrono::milliseconds(reset_delay_ms));
        }

        // force_reset_device() drains before it resets and returns 0 only when
        // its post-reset probe confirms the card, so a second pass runs against
        // a settled card and can recover a poison the first pass could not
        // (verified on a2a3). An SDMA-provisioned card gets a single attempt:
        // there a non-confirming reset already blocks on the driver's
        // remote-event timeout, which a retry only multiplies.
        // A kernel-mode context owns neither the device nor its ACL state, so
        // force_reset_device() refuses. Asking anyway would log that refusal
        // once per attempt and then report a reset that "did not confirm
        // clean", which reads as a failed reset rather than the designed
        // refusal it is.
        const bool owns_device_reset = execution_mode_latch().latched_mode() == SIMPLER_MODE_PROGRAM;
        if (!owns_device_reset) teardown_recorder_.note_stage(TEARDOWN_STAGE_REFUSED);
        constexpr int kFatalResetAttempts = 3;
        int reset_rc = owns_device_reset && !terminal_reset_confirmed() ?
                           attempt_fatal_reset(
                               [this]() {
                                   teardown_recorder_.note_recovery_attempt();
                                   return force_reset_device();
                               },
                               sdma_provisioned ? 1 : kFatalResetAttempts
                           ) :
                           0;
        // The wrapper's verdict, which the post-reset probe is part of, is a
        // different value from the reset call's own return.
        if (owns_device_reset) teardown_recorder_.note_recovery_sequence(reset_rc);
        const bool reset_confirmed = owns_device_reset && terminal_reset_confirmed();
        if (!reset_confirmed && owns_device_reset) {
            LOG_ERROR(
                "Fatal teardown: force reset of device %d did not confirm clean (rc=%d); "
                "quarantining old handles without per-resource RTS calls",
                device_id_, reset_rc
            );
        }

        if (!reset_confirmed) {
            if (!owns_device_reset) {
                kernel_exec_state_.poison(PTO_RUNTIME_ERR_INVALID_STATE);
                LOG_ERROR(
                    "Fatal teardown: kernel context on borrowed device %d quarantined — resources stay pinned for the "
                    "process lifetime; no later close can retire them",
                    device_id_
                );
            }
            teardown_recorder_.finish(owns_device_reset ? reset_rc : PTO_RUNTIME_ERR_INVALID_STATE);
            return owns_device_reset && reset_rc != 0 ? reset_rc : PTO_RUNTIME_ERR_INVALID_STATE;
        }
        abandon_shared_collectors_after_device_reset();
        dep_gen_collector_.abandon_after_device_reset();
        run_streams_.abandon();
        int abandon_rc = abandon_common_after_device_failure();

        // Only finalize the ACL owner after force reset established a clean
        // generation. On reset failure, aclFinalize may itself walk poisoned
        // stream resources and enter the same remote-event timeout.
        if (acl_ready_) {
            const int finalize_rc = aclFinalize();
            if (finalize_rc != 0) {
                LOG_ERROR("aclFinalize failed during fatal finalize: %d", finalize_rc);
                if (abandon_rc == 0) abandon_rc = finalize_rc;
            } else {
                acl_ready_ = false;
            }
        }

        if (abandon_rc == 0) {
            aicpu_topology_.clear();
            c2c_ctrl_address_valid_ = false;
            c2c_ctrl_address_ = 0;
            device_id_ = -1;
            device_unusable_.store(false, std::memory_order_release);
        }
        LOG_WARN("DeviceRunner finalized after fatal device failure");
        int fatal_rc = abandon_rc != 0 ? abandon_rc : reset_rc;
        teardown_recorder_.finish(fatal_rc);
        return fatal_rc;
    }

    teardown_recorder_.begin(TEARDOWN_PATH_NORMAL, device_id_);

    // A kernel-mode context runs on the caller's already-current device, so
    // this thread needs no bind and the context owns no device state to adopt.
    int rc = 0;
    if (!execution_mode_latch().is_kernel()) {
        rc = bind_current_thread(device_id_);
        if (rc != 0) {
            LOG_ERROR("Failed to attach finalize thread to device %d: %d", device_id_, rc);
            teardown_recorder_.finish(rc);
            return rc;
        }
    }

    // Cleanup performance profiling (including a2a3's dep_gen). Normally
    // already done by drain or enqueue rollback; this is the backstop
    // for the no-run-since-init case.
    const int collector_rc = finalize_collectors();
    // A failed terminal release still owns memory in this allocator/context.
    // Preserve both for a later close, before any allocator sweep or reset.
    if (terminal_backing_retained()) {
        teardown_recorder_.finish(collector_rc);
        return collector_rc;
    }

    // The run stream pair is this subclass's own RTS-owning member, so it is
    // released here, while RTS is live and before the device reset below — the
    // same window finalize_common() uses for the bootstrap pair.
    int stream_rc = destroy_run_streams();

    // Shared cleanup body — streams, kernel_args, callable/orch maps,
    // chip-callable buffer pool, the three arenas, device_wall,
    // mem_alloc_.finalize(), and cached arena sizes.
    rc = finalize_common();
    if (rc == 0) rc = stream_rc;
    // Ordinary release failures retain backing for retry. Sticky device errors
    // use the shared owned-reset policy; borrowed contexts never take that path.
    if (rc != 0) return recover_failed_close(rc);

    // Reset device AFTER all device memory is freed. Two paths:
    //
    // - acl_ready_=true (HCCL / comm path):  aclrtResetDevice + aclFinalize
    //   tear down both the device runtime and the ACL bring-up that
    //   ensure_acl_ready() did.
    //
    // - acl_ready_=false (pure rt path, the common case for non-HCCL tests):
    //   rtDeviceReset is still needed to clear any per-device runtime state
    //   the test left behind — without this, an AICPU exception / stuck
    //   kernel on this DeviceRunner wedges the device for the next
    //   ChipWorker that initializes on the same id (rtStreamCreate then
    //   returns 507899). a5 has been doing this unconditionally; a2a3 was
    //   missing the rt-path reset, which is the root cause of the chronic
    //   "test_dedup_shared_so_independent_unregister → 507899 cascade"
    //   pattern seen across PR CI all session.
    if (device_id_ >= 0) {
        if (acl_ready_) {
            int reset_rc = aclrtResetDevice(device_id_);
            teardown_recorder_.note_reset_api(TEARDOWN_RESET_API_ACL_RESET_DEVICE, reset_rc);
            // No probe follows this arm, so a zero here is a reset call that
            // returned, never a confirmed device generation.
            teardown_recorder_.note_stage(reset_rc == 0 ? TEARDOWN_STAGE_API_OK_NO_PROBE : TEARDOWN_STAGE_API_FAILED);
            if (reset_rc != 0) {
                LOG_ERROR("aclrtResetDevice(%d) failed during finalize: %d", device_id_, reset_rc);
                // Keep the device owner reachable until its reset succeeds.
                teardown_recorder_.finish(reset_rc);
                return reset_rc;
            }
            int finalize_rc = aclFinalize();
            if (finalize_rc != 0) {
                LOG_ERROR("aclFinalize failed during finalize: %d", finalize_rc);
                if (rc == 0) rc = finalize_rc;
            }
            acl_ready_ = false;
        } else if (!execution_mode_latch().is_kernel()) {
            int reset_rc = rtDeviceReset(device_id_);
            teardown_recorder_.note_reset_api(TEARDOWN_RESET_API_RT_DEVICE_RESET, reset_rc);
            teardown_recorder_.note_stage(reset_rc == 0 ? TEARDOWN_STAGE_API_OK_NO_PROBE : TEARDOWN_STAGE_API_FAILED);
            if (reset_rc != 0) {
                LOG_ERROR("rtDeviceReset(%d) failed during finalize: %d", device_id_, reset_rc);
                // Keep the device owner reachable until its reset succeeds.
                teardown_recorder_.finish(reset_rc);
                return reset_rc;
            }
        }
    }

    // A poisoned card returned from the fatal branch at the top of finalize(),
    // which owns the force reset, so the card reaching here is not poisoned.
    // Resource cleanup and the device reset have succeeded here.
    aicpu_topology_.clear();
    c2c_ctrl_address_valid_ = false;
    c2c_ctrl_address_ = 0;
    device_id_ = -1;
    device_unusable_.store(false, std::memory_order_release);
    // Last in priority, and after every device decision has been taken: a
    // diagnostics failure found while releasing the collectors is reported only
    // when the device side reported nothing, and it never diverts teardown.
    if (rc == 0 && collector_rc != 0) rc = collector_rc;
    teardown_recorder_.finish(rc);
    return rc;
}

// `launch_aicpu_payload` and `launch_aicore_kernel` live on `DeviceRunnerBase`.

int DeviceRunner::arm_collectors_for_run(const Runtime &runtime, PreparedExecution &prepared) {
    auto &args = prepared.kernel_args.args;
    args.chip_swimlane_run_terminal_bank = 0;
    const int rc = prepare_collector_storage(runtime, prepared);
    if (rc != 0) return rc;
    const int bind_rc = bind_dfx_execution(args, prepared.dfx.device_features(!dep_gen_host_graph_active()));
    if (bind_rc != 0 || !prepared.dfx.chip_swimlane_enabled()) return bind_rc;
    args.chip_swimlane_run_terminal_bank = arm_chip_swimlane_run_terminal_bank(args.dfx_recording_key);
    return 0;
}

int DeviceRunner::prepare_collector_storage(const Runtime &runtime, PreparedExecution &prepared) {
    if (terminal_backing_retained()) return PTO_RUNTIME_ERR_INTERNAL;
    const DfxRunConfig &dfx = prepared.dfx;
    const int num_aicore = prepared.num_aicore;
    const int launch_aicpu_num = prepared.launch_aicpu_num;
    const int aicpu_thread_num = runtime.get_aicpu_thread_num();

    // Collectors stay initialized across runs, so pools built for an earlier
    // run's core / AICPU-thread counts have to go before this run seeds pools
    // and recycled lanes at different ones. Releasing them frees device memory
    // the collectors hold, which is only safe while no other run is executing
    // against them — so the whole block runs here, where this run holds the
    // execution claim, rather than during its preparation.
    if (collector_shape_is_stale(num_aicore, aicpu_thread_num, launch_aicpu_num)) {
        // Holding the execution claim says no run is *executing*; it does not
        // say no writer is *reading*. A retained predecessor's writer outlives
        // that run's native retirement by design, and the release below frees
        // the pools it is reading — so a rebuild waits for those writers
        // instead, reported as a capacity block and bounded by this run's own
        // admission deadline. The joined gate declines a stale shape outright;
        // this is the ordinary front, which that gate never sees.
        if (retained_consumers_outstanding()) {
            LOG_INFO(
                "Collector rebuild: deferring, a retained run's writer still holds the pools this shape would release"
            );
            return SIMPLER_RUNTIME_ERR_DIAGNOSTIC_CAPACITY_FULL;
        }
        // A rebuild's own release can report a diagnostics failure; it is
        // sticky in the collector's summary, so the next flush reports it and
        // this run is not failed for a predecessor's output.
        const int rebuild_rc = finalize_collectors();
        if (terminal_backing_retained()) return rebuild_rc;
        if (rebuild_rc != 0) {
            LOG_ERROR("Collector rebuild: diagnostics collectors reported %d while being released", rebuild_rc);
        }
    }
    latch_collector_shape(num_aicore, aicpu_thread_num, launch_aicpu_num);

    // Between the stale-shape release and the init: finalize() resets
    // host_orchestrated_, and initialize() reads it when it decides whether to
    // size a device orch phase pool. Publishing before the release would lose
    // that state.
    publish_host_phase_run_to_collector(prepared.pipeline_slot);

    int rc = 0;
    if (dfx.chip_swimlane_enabled()) {
        rc =
            init_chip_swimlane(num_aicore, aicpu_thread_num, device_id_, prepared.kernel_args, dfx.chip_swimlane_level);
        if (rc != 0) {
            LOG_ERROR("init_chip_swimlane failed: %d", rc);
            return rc;
        }
    }

    if (dfx.dump_args_enabled()) {
        rc = init_args_dump(runtime, device_id_, prepared.kernel_args, dfx.dump_args_level);
        if (rc != 0) {
            LOG_ERROR("init_args_dump failed: %d", rc);
            return rc;
        }
    }

    if (dfx.pmu_enabled) {
        rc = init_pmu(num_aicore, launch_aicpu_num, device_id_, prepared.kernel_args);
        if (rc != 0) {
            LOG_ERROR("init_pmu failed: %d", rc);
            return rc;
        }
    }

    // A host-orch runtime already holds the graph in host memory; standing up
    // the device ring and its collector would allocate shared memory and a
    // drain thread for a stream that never produces a record.
    if (dfx.dep_gen_enabled && !dep_gen_host_graph_active()) {
        rc = init_dep_gen(launch_aicpu_num, device_id_, prepared.kernel_args);
        if (rc != 0) {
            LOG_ERROR("init_dep_gen failed: %d", rc);
            return rc;
        }
    }

    if (dfx.scope_stats_enabled) {
        rc = init_scope_stats(launch_aicpu_num, device_id_, prepared.kernel_args);
        if (rc != 0) {
            LOG_ERROR("init_scope_stats failed: %d", rc);
            return rc;
        }
    }

    // Built here rather than during preparation because the dep_gen bit depends
    // on the same host-orch check the init above makes, and because a run that
    // degrades a channel must not ship a flag that still advertises it.
    // a2a3 carries an extra dep_gen bit.
    // Each enabled owner's bank array, mapped once and skipped afterwards.
    // After the inits above, which is what creates the allocator and the
    // producer counts the arrays are dimensioned by, and before the launch
    // that first needs an address out of one.
    if (int terminal_rc = open_run_terminal_banks_for_enabled_owners(dfx); terminal_rc != 0) return terminal_rc;

    uint32_t enable_profiling_flag = SIMPLER_DFX_FLAG_NONE;
    if (dfx.dump_args_enabled()) SIMPLER_SET_DFX_FLAG(enable_profiling_flag, SIMPLER_DFX_FLAG_DUMP_ARGS);
    if (dfx.chip_swimlane_enabled()) SIMPLER_SET_DFX_FLAG(enable_profiling_flag, SIMPLER_DFX_FLAG_CHIP_SWIMLANE);
    if (dfx.pmu_enabled) SIMPLER_SET_DFX_FLAG(enable_profiling_flag, SIMPLER_DFX_FLAG_PMU);
    // The device flag drives the AICPU writer only; a host-orch runtime has no
    // device-side dep_gen to switch on.
    if (dfx.dep_gen_enabled && !dep_gen_host_graph_active()) {
        SIMPLER_SET_DFX_FLAG(enable_profiling_flag, SIMPLER_DFX_FLAG_DEP_GEN);
    }
    if (dfx.scope_stats_enabled) SIMPLER_SET_DFX_FLAG(enable_profiling_flag, SIMPLER_DFX_FLAG_SCOPE_STATS);
    prepared.kernel_args.args.enable_profiling_flag = enable_profiling_flag;

    return 0;
}

int DeviceRunner::init_chip_swimlane(
    int num_aicore, int aicpu_thread_num, int device_id, KernelArgsHelper &kernel_args,
    ChipSwimlaneLevel chip_swimlane_level
) {
    auto alloc_cb = [this](size_t size) -> void * {
        return mem_alloc_.alloc(size);
    };

    auto register_cb = [](void *dev_ptr, size_t size, int device_id, void **host_ptr) -> int {
        if (load_hal_if_needed() != 0) {
            LOG_ERROR("Failed to load ascend_hal for profiling: %s", dlerror());
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        HalHostRegisterFn fn = get_halHostRegister();
        if (fn == nullptr) {
            LOG_ERROR("halHostRegister symbol not found: %s", dlerror());
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        return fn(dev_ptr, size, DEV_SVM_MAP_HOST, device_id, host_ptr);
    };

    auto free_cb = [this](void *dev_ptr) -> int {
        return mem_alloc_.free(dev_ptr);
    };

    int rc = chip_swimlane_collector_.initialize(
        num_aicore, aicpu_thread_num, device_id, chip_swimlane_level, alloc_cb, register_cb, free_cb,
        unregister_collector_memory
    );
    if (rc != 0) {
        return rc;
    }

    kernel_args.args.chip_swimlane_data_base =
        reinterpret_cast<uint64_t>(chip_swimlane_collector_.get_chip_swimlane_setup_device_ptr());
    kernel_args.args.chip_swimlane_aicore_rotation_table =
        reinterpret_cast<uint64_t>(chip_swimlane_collector_.get_aicore_ring_addr_table_device_ptr());
    return 0;
}

int DeviceRunner::init_args_dump(
    const Runtime &runtime, int device_id, KernelArgsHelper &kernel_args, DumpArgsLevel dump_args_level
) {
    int num_dump_threads = runtime.get_aicpu_thread_num();

    auto alloc_cb = [this](size_t size) -> void * {
        return mem_alloc_.alloc(size);
    };

    auto register_cb = [](void *dev_ptr, size_t size, int device_id, void **host_ptr) -> int {
        if (load_hal_if_needed() != 0) {
            LOG_ERROR("Failed to load ascend_hal for args dump: %s", dlerror());
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        HalHostRegisterFn fn = get_halHostRegister();
        if (fn == nullptr) {
            LOG_ERROR("halHostRegister symbol not found: %s", dlerror());
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        return fn(dev_ptr, size, DEV_SVM_MAP_HOST, device_id, host_ptr);
    };

    auto free_cb = [this](void *dev_ptr) -> int {
        return mem_alloc_.free(dev_ptr);
    };

    int rc = dump_collector_.initialize(
        num_dump_threads, device_id, dump_args_level, alloc_cb, register_cb, free_cb, unregister_collector_memory
    );
    if (rc != 0) {
        return rc;
    }

    kernel_args.args.dump_data_base = reinterpret_cast<uint64_t>(dump_collector_.get_dump_shm_device_ptr());
    return 0;
}

int DeviceRunner::init_pmu(int num_cores, int num_threads, int device_id, KernelArgsHelper &kernel_args) {
    auto alloc_cb = [this](size_t size) -> void * {
        return mem_alloc_.alloc(size);
    };

    auto register_cb = [](void *dev_ptr, size_t size, int device_id, void **host_ptr) -> int {
        if (load_hal_if_needed() != 0) {
            LOG_ERROR("Failed to load ascend_hal for PMU: %s", dlerror());
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        HalHostRegisterFn fn = get_halHostRegister();
        if (fn == nullptr) {
            LOG_ERROR("halHostRegister symbol not found: %s", dlerror());
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        return fn(dev_ptr, size, DEV_SVM_MAP_HOST, device_id, host_ptr);
    };

    auto free_cb = [this](void *dev_ptr) -> int {
        return mem_alloc_.free(dev_ptr);
    };

    int rc = pmu_collector_.init(
        num_cores, num_threads, alloc_cb, register_cb, free_cb, device_id, unregister_collector_memory
    );
    if (rc != 0) {
        return rc;
    }

    kernel_args.args.pmu_data_base = reinterpret_cast<uint64_t>(pmu_collector_.get_pmu_shm_device_ptr());
    return 0;
}

int DeviceRunner::init_dep_gen(int num_threads, int device_id, KernelArgsHelper &kernel_args) {
    auto alloc_cb = [this](size_t size) -> void * {
        return mem_alloc_.alloc(size);
    };

    auto register_cb = [](void *dev_ptr, size_t size, int device_id, void **host_ptr) -> int {
        if (load_hal_if_needed() != 0) {
            LOG_ERROR("Failed to load ascend_hal for dep_gen: %s", dlerror());
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        HalHostRegisterFn fn = get_halHostRegister();
        if (fn == nullptr) {
            LOG_ERROR("halHostRegister symbol not found: %s", dlerror());
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        return fn(dev_ptr, size, DEV_SVM_MAP_HOST, device_id, host_ptr);
    };

    auto free_cb = [this](void *dev_ptr) -> int {
        return mem_alloc_.free(dev_ptr);
    };

    int rc =
        dep_gen_collector_.init(num_threads, alloc_cb, register_cb, free_cb, device_id, unregister_collector_memory);
    if (rc != 0) {
        return rc;
    }

    kernel_args.args.dep_gen_data_base = reinterpret_cast<uint64_t>(dep_gen_collector_.get_dep_gen_shm_device_ptr());
    return 0;
}

int DeviceRunner::init_scope_stats(int num_threads, int device_id, KernelArgsHelper &kernel_args) {
    auto alloc_cb = [this](size_t size) -> void * {
        return mem_alloc_.alloc(size);
    };

    auto register_cb = +[](void *dev_ptr, size_t size, int device_id, void **host_ptr) -> int {
        if (load_hal_if_needed() != 0) {
            LOG_ERROR("Failed to load ascend_hal for scope_stats: %s", dlerror());
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        HalHostRegisterFn fn = get_halHostRegister();
        if (fn == nullptr) {
            LOG_ERROR("halHostRegister symbol not found: %s", dlerror());
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        return fn(dev_ptr, size, DEV_SVM_MAP_HOST, device_id, host_ptr);
    };

    auto free_cb = [this](void *dev_ptr) -> int {
        return mem_alloc_.free(dev_ptr);
    };

    int rc = scope_stats_collector_.init(
        num_threads, alloc_cb, register_cb, free_cb, device_id, unregister_collector_memory
    );
    if (rc != 0) {
        return rc;
    }

    kernel_args.args.scope_stats_data_base =
        reinterpret_cast<uint64_t>(scope_stats_collector_.get_scope_stats_shm_device_ptr());
    return 0;
}

bool DeviceRunner::terminal_backing_retained() const {
    return dump_collector_.terminal_backing_retained() || pmu_collector_.terminal_backing_retained() ||
           dep_gen_collector_.terminal_backing_retained() || scope_stats_collector_.terminal_backing_retained();
}

int DeviceRunner::finalize_collectors(bool abandon_device_resources) {
    clear_collector_shape();
    auto healthy_unregister_cb = [](void *dev_ptr, int device_id) -> int {
        HalHostUnregisterFn fn = get_halHostUnregister();
        if (fn != nullptr) {
            return fn(dev_ptr, device_id);
        }
        return PTO_RUNTIME_ERR_INTERNAL;
    };
    auto no_op_unregister_cb = [](void *, int) -> int {
        return 0;
    };
    auto unregister_cb = abandon_device_resources ? no_op_unregister_cb : healthy_unregister_cb;
    auto free_cb = [this, abandon_device_resources](void *dev_ptr) -> int {
        if (abandon_device_resources) return 0;
        return mem_alloc_.free(dev_ptr);
    };

    if (chip_swimlane_collector_.is_initialized()) {
        chip_swimlane_collector_.finalize(unregister_cb, free_cb);
    }
    // The one collector whose finalize can discover a failure of its own:
    // retained ArgsDump does its last host sealing here, which is after the
    // caller's own diagnostic flush has already run and returned. Its result is
    // carried out of this function rather than logged, and the caller keeps its
    // first device error ahead of it.
    int rc = 0;
    if (dump_collector_.is_initialized()) {
        rc = dump_collector_.finalize(unregister_cb, free_cb);
    }
    if (pmu_collector_.is_initialized()) {
        pmu_collector_.finalize(unregister_cb, free_cb);
    }
    if (dep_gen_collector_.is_initialized()) {
        dep_gen_collector_.finalize(unregister_cb, free_cb);
    }
    if (scope_stats_collector_.is_initialized()) {
        scope_stats_collector_.finalize(unregister_cb, free_cb);
    }
    if (terminal_backing_retained() && rc == 0) rc = PTO_RUNTIME_ERR_INTERNAL;
    return rc;
}

// =============================================================================
// Group Z — #2267's late-read retention fixture (see run_retention_probe.h)
// =============================================================================

int RunRetentionProbePeer::retire_predecessor_ownership(DeviceRunnerBase &runner, PreparedExecution &prepared) {
    auto &self = static_cast<DeviceRunner &>(runner);
    // Publishing the attempt before the call is what `drain_execution` does, and
    // for the same reason: it keeps this run's later cleanup from replacing a
    // proven Complete retirement with an Unproven one.
    prepared.aicore_retirement_attempted = true;
    // The probe retains the pair through observation and lends the same
    // handles to the successor after this retirement succeeds.
    return self.retire_run_aicore_stream(prepared, RunStreamPair::CompletionStatus::Complete);
}

void RunRetentionProbePeer::adopt_drain_ownership(DeviceRunnerBase &, const PreparedExecution &) {
    // Poll and drain here key on the submitting run's own pointer, which a
    // successor's launch does not overwrite, so a predecessor stays drainable
    // through the ordinary entry with nothing restored.
}
