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

#include "acl/acl.h"
#include "common/strace.h"
#include "host/acl_error_log.h"
#include "host_log.h"
#include "platform_comm/comm.h"
#include "runtime_c_api.h"
#include "runtime_status/error_codes.h"
#include "runtime_status/error_names.h"
#include "runtime_status/kernel_validation_log.h"

#include <dlfcn.h>

#include "aicpu_loader/host/load_aicpu_op.h"

#include <cstddef>
#include <future>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

#include "aicpu_topology_probe.h"
#include "context_preparation.h"
#include "callable.h"
#include "callable_protocol.h"
#include "call_config.h"
#include "utils/elf_build_id.h"
#include "utils/fnv1a_64.h"
#include "host/host_regs.h"  // Register address retrieval
#include "host/dfx_run_config.h"
#include "host/host_graph_runs.h"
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
//     `dep_gen_host_graph_*` (common/host_build_graph/host/dep_gen_host_graph.cpp)
//     writes it out directly — no ring, no collector, nothing to reconcile.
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

// Each host_runtime.so links one runtime source set. A5 HBG replaces this
// no-op with the publisher for its resident scheduler state.
extern "C" __attribute__((weak, visibility("hidden"))) bool publish_runtime_chip_swimlane_extensions(
    Runtime * /*runtime*/, uint64_t /*dfx_recording_key*/
) noexcept {
    return true;
}

// =============================================================================
// DeviceRunner Implementation
// =============================================================================

DeviceRunner::~DeviceRunner() {
    calendar_faults_.stop();
    finalize();
}

// `setup_static_arena`, `attach_current_thread`, `configure_aicore_op_timeout`,
// `ensure_device_initialized`, `ensure_aicpu_runtime_registered`, `query_max_block_dim`,
// and `validate_block_dim` live on `DeviceRunnerBase`.

int DeviceRunner::capture_owned_context(int device_id) {
    if (owned_context_ != nullptr) return 0;
    rtContext_t context = nullptr;
    const int rc = rtCtxGetCurrent(&context);
    if (rc != 0 || context == nullptr) {
        // The acquisition already succeeded. Make it reachable by finalize().
        device_id_ = device_id;
        LOG_ERROR("Failed to obtain owned context for device %d: %d", device_id, rc);
        return rc != 0 ? rc : PTO_RUNTIME_ERR_INVALID_STATE;
    }
    owned_context_ = context;
    return scheduler_notifications_.reopen();
}

int DeviceRunner::bind_current_thread(int device_id) {
    if (device_id < 0 || (device_id_ >= 0 && device_id_ != device_id)) return PTO_RUNTIME_ERR_INVALID_STATE;
    if (execution_mode_latch().is_kernel()) return PTO_RUNTIME_ERR_INVALID_STATE;
    if (acl_device_ref_) {
        return owned_context_ != nullptr ? rtCtxSetCurrent(owned_context_) : PTO_RUNTIME_ERR_INVALID_STATE;
    }
    // STARS discovery uses ACLNN at Worker initialization, before a domain
    // can acquire ACL. Leave device_id_ unset until attach_current_thread
    // configures this owned device's timeout.
    std::lock_guard<std::mutex> lock(acl_init_mutex_);
    return acquire_acl_device(device_id);
}

std::thread DeviceRunner::create_thread(std::function<void()> fn) {
    if (execution_mode_latch().is_kernel()) return DeviceRunnerBase::create_thread(std::move(fn));
    if (owned_context_ == nullptr) throw std::runtime_error("Device thread has no owned context");

    std::promise<int> binding;
    auto bound = binding.get_future();
    std::thread thread([context = owned_context_, fn = std::move(fn), binding = std::move(binding)]() mutable {
        const int rc = rtCtxSetCurrent(context);
        binding.set_value(rc);
        if (rc == 0) fn();
    });
    int rc;
    try {
        rc = bound.get();
    } catch (...) {
        thread.join();
        throw;
    }
    if (rc != 0) {
        thread.join();
        throw std::runtime_error("Device thread context binding failed: " + std::to_string(rc));
    }
    return thread;
}

int DeviceRunner::acquire_acl_init_reference() {
    if (!acl_init_ref_) {
        constexpr int kAclRepeatInit = 100002;
        const int rc = aclInit(nullptr);
        if (rc != ACL_SUCCESS && rc != kAclRepeatInit) {
            LOG_ERROR("aclInit failed: %d", rc);
            ACL_LOG_ERROR_DETAIL(rc);
            return rc;
        }
        // Both results acquire a process-wide ACL reference.
        acl_init_ref_ = true;
    }
    return 0;
}

int DeviceRunner::ensure_host_mapping_acl() {
    std::lock_guard<std::mutex> lock(acl_init_mutex_);
    return acquire_acl_init_reference();
}

int DeviceRunner::ensure_acl_ready(int device_id) {
    std::lock_guard<std::mutex> lock(acl_init_mutex_);
    if (device_id < 0 || (device_id_ >= 0 && device_id_ != device_id)) return PTO_RUNTIME_ERR_INVALID_STATE;

    // This entry can run before simpler_init, so claim program mode before ACL.
    const int mode_rc = execution_mode_latch().latch(SIMPLER_MODE_PROGRAM);
    if (mode_rc != 0) return mode_rc;
    const int rc = acquire_acl_device(device_id);
    if (rc == 0 && device_id_ == -1) device_id_ = device_id;
    return rc;
}

int DeviceRunner::acquire_acl_device(int device_id) {
    if (acl_device_ref_) {
        return owned_context_ != nullptr ? aclrtSetCurrentContext(owned_context_) : PTO_RUNTIME_ERR_INVALID_STATE;
    }
    const int init_rc = acquire_acl_init_reference();
    if (init_rc != 0) return init_rc;

    const int rc = aclrtSetDevice(device_id);
    if (rc != ACL_SUCCESS) {
        LOG_ERROR("aclrtSetDevice(%d) failed: %d", device_id, rc);
        ACL_LOG_ERROR_DETAIL(rc);
        return rc;
    }
    acl_device_ref_ = true;
    return capture_owned_context(device_id);
}

int DeviceRunner::finalize_unbound() {
    if (!acl_init_ref_) return 0;
    const int rc = aclFinalizeReference(nullptr);
    if (rc == ACL_SUCCESS) {
        acl_init_ref_ = false;
    } else {
        LOG_ERROR("aclFinalizeReference failed: %d", rc);
    }
    return rc;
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

int DeviceRunner::prepare_kernel_arch_context(rtStream_t control_stream) {
    const int rc = ensure_aicore_reg_table();
    if (rc != 0) return rc;
    simpler::a5::AicpuTopology topology;
    return query_aicpu_topology(topology, control_stream);
}

int DeviceRunner::acquire_scheduler_notifications(
    uint32_t slot, SchedulerNotificationPurpose purpose, size_t count, SchedulerDoneNotifications *out
) {
    if (!can_accept_run()) return PTO_RUNTIME_ERR_INVALID_STATE;
    const int context_rc = validate_current_context();
    if (context_rc != 0) {
        if (acl_error_requires_device_reset(context_rc)) note_device_unusable(context_rc);
        return context_rc;
    }
    aclrtContext context = nullptr;
    const auto rc = aclrtGetCurrentContext(&context);
    if (rc != ACL_SUCCESS) {
        if (acl_error_requires_device_reset(rc)) note_device_unusable(rc);
        return rc;
    }
    auto stopped = +[](void *ctx) -> bool {
        return !static_cast<const DeviceRunner *>(ctx)->can_accept_run();
    };
    int acquire_rc = 0;
    try {
        if (purpose == SchedulerNotificationPurpose::CALENDAR_COUNTER && has_ordered_calendar_reservation(slot)) {
            acquire_rc = scheduler_notifications_.acquire_ordered(
                context, count, make_scheduler_notification_storage, out, stopped, this
            );
        } else {
            const bool can_wait =
                purpose == SchedulerNotificationPurpose::CALENDAR_COUNTER && has_retirable_predecessor(slot);
            acquire_rc = scheduler_notifications_.acquire(
                slot, purpose, context, count, make_scheduler_notification_storage, out, can_wait, stopped, this
            );
        }
    } catch (const SchedulerNotificationResetError &error) {
        note_device_unusable(error.rc());
        return error.rc();
    }
    if (acl_error_requires_device_reset(acquire_rc)) note_device_unusable(acquire_rc);
    return acquire_rc;
}

int DeviceRunner::release_idle_stream_events(bool &released) {
    // A retained result can move the previous slot backing into retirement.
    // Its events have their own lifetime, guarded by arm and retire.
    std::lock_guard<std::mutex> lock(prepared_storage_mutex_);
    if (!can_accept_run()) return PTO_RUNTIME_ERR_INVALID_STATE;
    auto stopped = [](void *ctx) -> bool {
        return !static_cast<DeviceRunner *>(ctx)->can_accept_run();
    };
    const auto release_idle = [&](const auto &slots) {
        for (const auto &storage : slots) {
            if (!can_accept_run()) return static_cast<int>(PTO_RUNTIME_ERR_INVALID_STATE);
            if (int rc = storage->caller_order->release_idle_events(released, stopped, this); rc != 0) return rc;
            if (!can_accept_run()) return static_cast<int>(PTO_RUNTIME_ERR_INVALID_STATE);
            if (int rc = storage->fence->release_idle_events(released, stopped, this); rc != 0) return rc;
        }
        return 0;
    };
    if (int rc = release_idle(submission_storage_); rc != 0) return rc;
    if (int rc = release_idle(retired_submission_storage_); rc != 0) return rc;
    if (!can_accept_run()) return PTO_RUNTIME_ERR_INVALID_STATE;
    return queued_waits_->release_idle_events(released, stopped, this);
}

int DeviceRunner::admit_program_streams(void *aicpu, void *aicore) {
    std::lock_guard<std::mutex> lock(stream_admission_mu_);
    if (!can_accept_run()) return PTO_RUNTIME_ERR_INVALID_STATE;
    // Only the runner owns the lifetime of both default streams. A new
    // caller stream can reuse the address of one the caller destroyed.
    const bool default_pair = aicpu == stream_aicpu_ && aicore == stream_aicore_;
    if (default_pair && default_streams_admitted_) return 0;
    // Retry any failed destruction before acquiring another event.
    const int retry_rc = release_stream_admission_event();
    if (retry_rc != 0) {
        if (acl_error_requires_device_reset(retry_rc)) note_device_unusable(retry_rc);
        return retry_rc;
    }
    if (!can_accept_run()) return PTO_RUNTIME_ERR_INVALID_STATE;
    aclrtEvent event = nullptr;
    int rc = aclrtCreateEventExWithFlag(&event, ACL_EVENT_SYNC);
    if (rc != ACL_SUCCESS) {
        if (acl_error_requires_device_reset(rc)) note_device_unusable(rc);
        return rc;
    }
    stream_admission_event_ = event;
    // Check our own stream before touching a caller's queue. Only an SDK
    // record shortage can benefit from dropping retired event bindings.
    bool released = false;
    for (void *stream : {aicore, aicpu}) {
        if (!can_accept_run()) return PTO_RUNTIME_ERR_INVALID_STATE;
        rc = aclrtRecordEvent(event, stream);
        if (!released && (rc == ACL_ERROR_RT_RESOURCE_ALLOC_FAIL || rc == ACL_ERROR_RT_NO_NOTIFY_RESOURCE)) {
            const int reclaim_rc = release_idle_stream_events(released);
            if (reclaim_rc != 0) {
                rc = reclaim_rc;
            } else if (!can_accept_run()) {
                return PTO_RUNTIME_ERR_INVALID_STATE;
            } else if (released) {
                rc = aclrtRecordEvent(event, stream);
            }
        }
        if (rc != ACL_SUCCESS) break;
    }
    if (acl_error_requires_device_reset(rc)) {
        note_device_unusable(rc);
        return rc;
    }
    if (!can_accept_run()) return PTO_RUNTIME_ERR_INVALID_STATE;
    // This event has no waiters. Its last successful record can hold a
    // counter even after a refused pair's streams have been destroyed.
    const int destroy_rc = release_stream_admission_event();
    if (destroy_rc != 0 && rc != ACL_SUCCESS) {
        LOG_ERROR("A5 stream admission record failed (%d) and event cleanup failed (%d)", rc, destroy_rc);
    }
    if (destroy_rc != 0) {
        if (acl_error_requires_device_reset(destroy_rc)) note_device_unusable(destroy_rc);
        return destroy_rc;
    }
    if (rc == ACL_SUCCESS && default_pair) default_streams_admitted_ = true;
    return rc;
}

int DeviceRunner::release_stream_admission_event() {
    if (stream_admission_event_ == nullptr) return 0;
    const auto rc = aclrtDestroyEvent(stream_admission_event_);
    if (rc == ACL_SUCCESS) stream_admission_event_ = nullptr;
    return rc;
}

int DeviceRunner::release_arch_context_resources(bool abandon_device_resources) {
    return release_arch_context_resources_with_outcome(abandon_device_resources, nullptr);
}

int DeviceRunner::release_arch_context_resources_with_outcome(
    bool abandon_device_resources, simpler::DeviceReleaseOutcome *outcome_out
) {
    default_streams_admitted_ = false;
    if (abandon_device_resources) {
        run_streams_.abandon();
        stream_admission_event_ = nullptr;
        scheduler_notifications_.abandon();
    } else {
        auto stopped = +[](void *ctx) -> bool {
            return !static_cast<const DeviceRunner *>(ctx)->can_accept_run();
        };
        if (!can_accept_run()) return PTO_RUNTIME_ERR_INVALID_STATE;
        const int stream_rc = run_streams_.destroy(outcome_out);
        if (stream_rc != 0) return stream_rc;
        if (!can_accept_run()) return PTO_RUNTIME_ERR_INVALID_STATE;
        const int event_rc = release_stream_admission_event();
        if (event_rc != 0) {
            if (outcome_out != nullptr) (void)outcome_out->record(event_rc);
            return event_rc;
        }
        if (!can_accept_run()) return PTO_RUNTIME_ERR_INVALID_STATE;
        const int notify_rc = scheduler_notifications_.release(outcome_out, stopped, this);
        if (notify_rc != 0) {
            LOG_ERROR("A5 CntNotify resource release failed: %d", notify_rc);
            return notify_rc;
        }
        if (!can_accept_run()) return PTO_RUNTIME_ERR_INVALID_STATE;
    }
    std::lock_guard<std::mutex> probe_lock(aicpu_topology_probe_mutex_);
    if (abandon_device_resources) {
        aicpu_topology_query_result_ = nullptr;
        aicpu_topology_query_pending_ = false;
        aicpu_topology_query_stream_ = nullptr;
        return 0;
    }
    const int rc = simpler::a5::release_aicpu_query_result(
        mem_alloc_, aicpu_topology_query_stream_, aicpu_topology_query_result_, aicpu_topology_query_pending_
    );
    if (rc == 0) aicpu_topology_query_stream_ = nullptr;
    else if (outcome_out != nullptr) (void)outcome_out->record(rc);
    return rc;
}

int DeviceRunner::query_aicpu_device_occupancy(simpler::a5::AicpuDeviceOccupancy &out, rtStream_t control_stream) {
    return aicpu_launch_state_cache_.acquire_occupancy(
        out,
        [this, control_stream](simpler::a5::AicpuDeviceOccupancy &occupancy) -> int {
            int rc = 0;
            bool need_recovery = false;
            {
                std::lock_guard<std::mutex> probe_lock(aicpu_topology_probe_mutex_);
                if (!aicpu_topology_query_pending_) aicpu_topology_query_stream_ = control_stream;
                rc = simpler::a5::query_device_aicpu_occupancy(
                    mem_alloc_, load_aicpu_op_, control_stream, aicpu_topology_query_result_,
                    aicpu_topology_query_pending_, occupancy
                );
                if (rc != 0) {
                    // Borrowed Kernel cleanup can prove this same control stream later;
                    // Program retains its existing owned-device recovery policy.
                    need_recovery = aicpu_topology_query_pending_ && !execution_mode_latch().is_kernel();
                } else {
                    aicpu_topology_query_stream_ = nullptr;
                }
            }
            if (need_recovery) recover_device_or_mark_unusable(rc);
            return rc;
        },
        [this]() {
            return device_unusable_.load(std::memory_order_acquire);
        }
    );
}

int DeviceRunner::query_aicpu_topology(simpler::a5::AicpuTopology &out, rtStream_t control_stream) {
    return aicpu_launch_state_cache_.acquire_topology(
        out,
        [this, control_stream](simpler::a5::AicpuTopology &topology) -> int {
            simpler::a5::AicpuDeviceOccupancy occupancy;
            const int rc = query_aicpu_device_occupancy(occupancy, control_stream);
            if (rc != 0) return rc;
            if (!simpler::a5::probe_aicpu_topology(static_cast<uint32_t>(device_id_), occupancy, topology))
                return PTO_RUNTIME_ERR_INTERNAL;
            return 0;
        },
        [this]() {
            return device_unusable_.load(std::memory_order_acquire);
        }
    );
}

int DeviceRunner::acquire_aicpu_launch_state(
    std::shared_ptr<const simpler::a5::CachedAicpuLaunchState> &out, rtStream_t control_stream
) {
    return aicpu_launch_state_cache_.acquire_launch_state(
        out,
        [this, control_stream](simpler::a5::AicpuTopology &topology) -> int {
            if (query_aicpu_topology(topology, control_stream) != 0) {
                LOG_ERROR("AICPU topology probe failed; affinity gate will not launch");
                return PTO_RUNTIME_ERR_INTERNAL;
            }
            return 0;
        },
        [](const simpler::a5::AicpuTopology &topology, simpler::a5::AicpuLaunchPlan &built) -> int {
            std::string plan_error;
            if (!simpler::a5::build_aicpu_launch_plan(topology, built, plan_error)) {
                LOG_ERROR(
                    "cannot build AICPU launch plan: soc=%s scenario=%s occupy=0x%llx reason=%s",
                    topology.soc_name.empty() ? "(unknown)" : topology.soc_name.c_str(),
                    simpler::a5::aicpu_scenario_name(topology.scenario_type),
                    static_cast<unsigned long long>(topology.device_occupancy.occupy), plan_error.c_str()
                );
                return PTO_RUNTIME_ERR_INTERNAL;
            }
            return 0;
        },
        [this]() {
            return device_unusable_.load(std::memory_order_acquire);
        }
    );
}

void DeviceRunner::clear_aicpu_topology_cache() { aicpu_launch_state_cache_.clear(); }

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

int DeviceRunner::prepare_execution(
    Runtime &runtime, const CallConfig &config, uint32_t pipeline_slot, const NativeRunIdentity &identity,
    std::unique_ptr<PreparedExecution> *prepared
) {
    if (prepared == nullptr || *prepared != nullptr) return PTO_RUNTIME_ERR_INTERNAL;
    // The caller closes result backing even when a later preparation step fails.
    *prepared = std::make_unique<PreparedExecution>(identity, runtime, config, pipeline_slot);
    auto &execution = *prepared;
    if (execution->dfx.device_features(!dep_gen_host_graph_active()) != 0) {
        execution->kernel_args.args.dfx_recording_key = dfx_execution_.allocate_recording_key();
        if (execution->kernel_args.args.dfx_recording_key == 0) return SIMPLER_RUNTIME_ERR_DIAGNOSTIC_CAPACITY_FULL;
    }
    execution->scheduler_runtime_mode = last_scheduler_runtime_mode();
    execution->resources_owned = true;
    auto prepare_rollback = RAIIScopeGuard([this, &execution]() {
        cleanup_execution(*execution, /*launched=*/false);
    });
    const int block_dim = runtime.get_worker_count() / cores_per_blockdim_;
    // A prior AICore launch/sync error poisoned the device context and the
    // in-place drain could not clear it. Refuse to run rather than cascade
    // into halResMap rc=62 (init_aicore_register_addresses) or rtMalloc
    // 507899. A soft close()+reset does NOT clear the poison on a5, but
    // finalize() force-resets the card on this path so the next Worker re-inits
    // clean in the same process (see force_reset_device()). Failing fast here
    // turns the rest of an xdist worker session's tests from a slow, confusing
    // failure cascade into a single fast, self-explanatory error; the runner is
    // then recovered at finalize.
    if (device_unusable_.load(std::memory_order_acquire)) {
        LOG_ERROR(
            "DeviceRunner marked unusable by a prior AICore failure; refusing to enqueue. "
            "A soft reset does not clear the poison on a5; finalize() will force-reset "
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

    // Training consumes a positive result before stream observation. Normal Calendar calls only need errors.
    const bool errors_only = execution->scheduler_runtime_mode == SCHEDULER_RUNTIME_MODE_CALENDAR &&
                             runtime_completion_feedback_impl && !runtime_completion_feedback_impl(&runtime);
    rc = ensure_device_run_result_region(identity, execution->kernel_args, execution->dfx, errors_only);
    if (rc != 0) return rc;

    if (block_dim < 1) {
        LOG_ERROR("prepare_execution computed block_dim < 1 from worker_count=%d", runtime.get_worker_count());
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    int num_aicore = block_dim * cores_per_blockdim_;

    // The register table is a property of the device, not of the run, so the
    // runner commits it once per device context and every run on every pipeline
    // slot reuses it. a5's AICore re-reads `regs` at every kernel entry to
    // resolve its PMU base, so one stable per-device address is strictly safer
    // here than a per-slot address that alternates between runs.
    rc = ensure_aicore_reg_table();
    if (rc != 0) return rc;
    execution->kernel_args.args.regs = aicore_ctrl_reg_table_dev_;

    // The AICore-visible half of this — the profiling flag and the swimlane /
    // PMU ring tables — is built by `arm_collectors_for_run` at launch and
    // reaches the device through a refreshed KernelArgs copy.

    // a5-specific: probe the AICPU topology + compute ALLOWED_CPUS for the
    // filter-style gate (see src/common/platform/onboard/aicpu/
    // platform_aicpu_affinity.cpp::platform_aicpu_affinity_gate_filter).
    // Convention: indices 0..active-2 are scheduler slots and the last slot
    // is the orchestrator. The reachable pool must fit both roles.
    {
        runtime.set_aicpu_allowed_cpu_count(0);
        const rtStream_t control_stream =
            execution_mode_latch().is_kernel() ?
                static_cast<rtStream_t>(kernel_exec_state_.hidden_stream(KernelStreamKind::Aicpu)) :
                stream_aicpu_;
        std::shared_ptr<const simpler::a5::CachedAicpuLaunchState> launch_state;
        const int plan_rc = acquire_aicpu_launch_state(launch_state, control_stream);
        if (plan_rc != 0 || launch_state == nullptr) {
            return plan_rc != 0 ? plan_rc : PTO_RUNTIME_ERR_INTERNAL;
        }
        const auto &topology = launch_state->topology;
        const auto &launch_plan = launch_state->plan;
        const auto &allowed = launch_plan.allowed_cpus;
        const int active_aicpu_num = launch_plan.effective_active_count;
        execution->launch_aicpu_num = active_aicpu_num;
        runtime.set_aicpu_thread_num(active_aicpu_num);
        {
            const size_t cap = runtime.aicpu_allowed_cpus_capacity();
            if (allowed.size() > cap) {
                LOG_ERROR("AICPU selection returned %zu > cap %zu", allowed.size(), cap);
                return PTO_RUNTIME_ERR_INTERNAL;
            }
            int32_t *allowed_cpus = runtime.get_aicpu_allowed_cpus();
            for (size_t i = 0; i < allowed.size(); ++i)
                allowed_cpus[i] = allowed[i];
            runtime.set_aicpu_allowed_cpu_count(static_cast<int32_t>(allowed.size()));
            runtime.set_aicpu_launch_count(launch_plan.launch_count);
            const bool info_enabled = HostLogger::get_instance().is_enabled(simpler::log::LogLevel::INFO);
            if (launch_plan.warn_cpu_topology_unavailable || launch_plan.warn_stable_reachable_below_default ||
                info_enabled) {
                std::string dump;
                for (size_t i = 0; i < allowed.size(); ++i) {
                    if (i) dump += ", ";
                    dump += std::to_string(allowed[i]);
                    if (i + 1 == allowed.size()) dump += "(orch)";
                }
                if (launch_plan.warn_cpu_topology_unavailable) {
                    LOG_WARN(
                        "AICPU CPU_TOPO unavailable; using %s: soc=%s occupy=0x%llx "
                        "stable_reachable=%d effective=%d affinity=[%s]%s",
                        simpler::a5::aicpu_topology_source_name(topology.source),
                        topology.soc_name.empty() ? "(unknown)" : topology.soc_name.c_str(),
                        static_cast<unsigned long long>(topology.device_occupancy.occupy),
                        launch_plan.stable_reachable_count, active_aicpu_num, dump.c_str(),
                        topology.source == simpler::a5::AicpuTopologySource::kOccupyFallback ?
                            "; physical/SMT/cluster/die placement is unknown" :
                            ""
                    );
                }
                if (launch_plan.warn_stable_reachable_below_default) {
                    LOG_WARN(
                        "AICPU stable reachable CPUs below active capacity: soc=%s scenario=%s occupy=0x%llx "
                        "stable_reachable=%d capacity=%d effective=%d affinity=[%s]",
                        topology.soc_name.empty() ? "(unknown)" : topology.soc_name.c_str(),
                        simpler::a5::aicpu_scenario_name(topology.scenario_type),
                        static_cast<unsigned long long>(topology.device_occupancy.occupy),
                        launch_plan.stable_reachable_count, PLATFORM_DEFAULT_AICPU_THREAD_NUM, active_aicpu_num,
                        dump.c_str()
                    );
                }
                if (info_enabled) {
                    LOG_INFO(
                        "AICPU ALLOWED_CPUS = [%s] (scenario=%s active=%d launch=%d user_cpus=%zu)", dump.c_str(),
                        simpler::a5::aicpu_scenario_name(topology.scenario_type), active_aicpu_num,
                        launch_plan.launch_count, topology.os_schedulable_cpus.size()
                    );
                }
            }
        }
    }

    rc = validate_active_callable(runtime);
    if (rc != 0) {
        LOG_ERROR("validate_active_callable failed: %d", rc);
        return rc;
    }
    SlotPersistentArgs &slot_args = slot_persistent_args(execution->pipeline_slot);
    rc = init_runtime_args_with_metadata(runtime, execution->kernel_args, slot_args);
    if (rc != 0) return rc;

    execution->num_aicore = num_aicore;
    rc = prepare_submission_resources(*execution);
    if (rc != 0) return rc;
    if (execution->scheduler_runtime_mode == SCHEDULER_RUNTIME_MODE_CALENDAR && !execution_mode_latch_.is_kernel() &&
        execution->caller_stream == nullptr && !execution->caller_owns_submission && stream_aicpu_ != nullptr &&
        !device_unusable_.load(std::memory_order_acquire)) {
        bool idle_sole_owner = false;
        {
            std::lock_guard<std::mutex> lk(native_run_mu_);
            if (active_native_run_count_ == 0 && native_run_observations_.size() == 1) {
                const void *sole_owner = nullptr;
                bool reservations_ok = true;
                for (const NativeRunReservation &res : native_run_reservations_) {
                    if (res.owner == nullptr) continue;
                    if (sole_owner != nullptr || res.independent_preparation || res.identity != execution->identity) {
                        reservations_ok = false;
                        break;
                    }
                    sole_owner = res.owner;
                }
                const auto &[owner, caller_owned] = *native_run_observations_.begin();
                idle_sole_owner = reservations_ok && sole_owner != nullptr && !caller_owned && owner == sole_owner;
            }
        }
        if (idle_sole_owner) {
            LaunchProgressSink prepublish_sink;
            try {
                rc = publish_for_launch(execution->kernel_args, stream_aicpu_, prepublish_sink);
            } catch (...) {
                rc = PTO_RUNTIME_ERR_INTERNAL;
            }
            if (rc == 0 && prepublish_sink.submitted()) {
                rc = aclrtSynchronizeStreamWithTimeout(stream_aicpu_, timeout_config_.stream_sync_timeout_ms);
            }
            if (rc != 0) {
                if (prepublish_sink.submitted()) {
                    // An H2D copy was submitted without a stream-drain proof; enter
                    // partial-launch device recovery so admission stops and rollback
                    // quarantines the slot's pinned source and device targets.
                    recover_device_or_mark_unusable(rc);
                }
                return rc;
            }
        }
    }
    prepare_rollback.dismiss();
    return 0;
}

LaunchTransactionResult DeviceRunner::launch_execution_impl(PreparedExecution &prepared, LaunchPermit permit) {
    // Prepared is admitted as well as Published: publication happens below,
    // once this run holds the stream it will submit on. What a kernel
    // submission requires is Published, which the transaction's entry fork
    // establishes before it submits either kernel.
    if (!prepared.kernel_args.launchable()) {
        LOG_ERROR("launch_execution: this run holds no Runtime descriptor to publish");
        return LaunchTransactionResult{PTO_RUNTIME_ERR_INVALID_STATE, LaunchProgress::NotStarted, LaunchReceipt{}};
    }

    if (prepared.dfx.core_swimlane_enabled()) {
        const int rc = validate_core_swimlane_ring_size(prepared.config.core_swimlane_ring_size_mib);
        if (rc != 0) return LaunchTransactionResult{rc, LaunchProgress::NotStarted, LaunchReceipt{}};
    }

    // Reserve the predecessor's pair before its first submission. A later join
    // cannot move queued work away from a stream-wide SDK observer.
    const bool exclusive = (prepared.joinable_boundary || prepared.join.predecessor_owner != nullptr) &&
                           !execution_mode_latch_.is_kernel() && !prepared.caller_owns_submission &&
                           prepared.caller_stream == nullptr;
    if (exclusive && prepared.stream_owner == nullptr) {
        const int rc = run_streams_.acquire_exclusive(prepared.stream_owner, prepared.stream_lifetime);
        if (rc != 0) return LaunchTransactionResult{rc, LaunchProgress::NotStarted, LaunchReceipt{}};
    }
    if (prepared.stream_owner != nullptr) {
        prepared.streams = {prepared.stream_owner->aicpu(), prepared.stream_owner->aicore()};
    } else {
        prepared.streams =
            execution_mode_latch_.is_kernel() ? borrowed_run_streams() : RunStreams{stream_aicpu_, stream_aicore_};
    }
    if (prepared.caller_stream != nullptr) prepared.streams.aicpu = prepared.caller_stream;
    const auto &streams = prepared.streams;
    const auto submit_kernel = [&](auto &&submit) -> int {
        if (!owns_core_stream(prepared)) return submit();
        std::lock_guard<std::mutex> lock(calendar_submit_mu_);
        if (!can_accept_run()) return PTO_RUNTIME_ERR_INVALID_STATE;
        return submit();
    };

    if (prepared.caller_stream != nullptr && !execution_mode_latch_.is_kernel()) {
        const int rc = validate_caller_stream(prepared.caller_stream);
        if (rc != 0) {
            return LaunchTransactionResult{rc, LaunchProgress::NotStarted, LaunchReceipt{}};
        }
    }
    if (prepared.stream_owner == nullptr && !prepared.caller_owns_submission &&
        execution_mode_latch_.latched_mode() == SIMPLER_MODE_PROGRAM) {
        const int rc = admit_program_streams(streams.aicpu, streams.aicore);
        if (rc != 0) return LaunchTransactionResult{rc, LaunchProgress::NotStarted, LaunchReceipt{}};
    }

    Runtime &runtime = *prepared.runtime;
    const int num_aicore = prepared.num_aicore;
    const int launch_aicpu_num = prepared.launch_aicpu_num;

    LaunchTransactionResult transaction = exact_launch_transaction(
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
                    // dep_gen rolls earlier admissions back on refusal, for the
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
                    if (prepared.dfx.core_swimlane_enabled()) {
                        if (int core_swimlane_rc = start_core_swimlane_capture(prepared); core_swimlane_rc != 0) {
                            undo_admission_attempt(prepared.dfx, prepared.kernel_args.args.dfx_recording_key);
                            return core_swimlane_rc;
                        }
                    }
                    // All enabled owners now hold their own run's backing.
                    auto &dfx_args = prepared.kernel_args.args;
                    dfx_args.dfx_enabled_features = prepared.dfx.device_features(!dep_gen_host_graph_active());
                    if (dfx_args.dfx_enabled_features == 0) {
                        dfx_args.dfx_execution_control = 0;
                        dfx_args.dfx_recording_key = 0;
                    }
                    resolve_run_terminal_banks(prepared.dfx, dfx_args.dfx_recording_key, prepared.kernel_args);
                    if (const int open_rc = open_dfx_execution(dfx_args); open_rc != 0) return open_rc;
                    // The resident copy, which the serial non-retained path reads at
                    // its own close.
                    if (!core_types.empty()) {
                        chip_swimlane_collector_.set_core_types(core_types.data(), num_aicore);
                    }
                }

                // Launch the AICore worker BEFORE the AICPU Run task. This is a first-launch
                // latency optimization, not a correctness requirement (the handshake is
                // launch-order-independent). When the AICPU Run task is launched first it
                // immediately occupies the device (spinning in handshake_all_cores), and the
                // first AICore launch — which lazily loads the kernel binary onto the device
                // inside rtKernelLaunchWithHandleV2 — then takes ~1.4 s instead of ~0.4 ms
                // (measured a5; the exact device-side contention is not pinned, see the
                // investigation doc). Submitting the AICore first does that load on an idle
                // device, then the AICPU spins and finds the AICore already up.
                //
                // Defense-in-depth for the op-timeout family (#1019): that ~1.4 s slow launch
                // is what trips the op-execute timeout when it is tight. #1035 widened the
                // timeout 1 s -> 3 s so the slow launch no longer wedges, but this ordering
                // removes the slow launch itself, so the wedge cannot return if the timeout
                // is ever tightened or a slower device pushes the launch past it. See
                // docs/investigations/2026-06-pa-unroll-207001-optimeout-window.md.
            } catch (...) {
                LOG_ERROR("launch_execution: arming failed before any stream submission");
                return PTO_RUNTIME_ERR_INTERNAL;
            }

            if (!prepared.caller_owns_submission) prepared.device_progress.publish(RunProgressState::Enqueuing);

            if (const int rc = queue_program_inputs(prepared, sink); rc != 0) return rc;
            // The successor's CPU stream may differ from its predecessor's.
            if (prepared.join.predecessor_owner != nullptr) {
                const int join_rc = queue_cross_run_wait(prepared, streams.aicpu, sink);
                if (join_rc != 0) return join_rc;
            }
            if (prepared.dfx.core_swimlane_enabled()) {
                const int warm_rc = warmup_core_swimlane_sampler(streams.aicpu, sink);
                if (warm_rc != 0) return warm_rc;
            }
            const int entry_rc = queue_run_entry(prepared, sink);
            if (entry_rc != 0) return entry_rc;

            LOG_INFO("=== launch_aicore_kernel ===");
            if (!prepared.caller_owns_submission) prepared.device_progress.publish(RunProgressState::Submitted);
            const int launch_rc = submit_kernel([&] {
                return launch_aicore_kernel(streams.aicore, prepared.kernel_args);
            });
            if (launch_rc != 0) {
                LOG_ERROR("launch_aicore_kernel failed: %d", launch_rc);
                if (!prepared.caller_owns_submission && !device_unusable_.load(std::memory_order_acquire))
                    recover_device_or_mark_unusable(launch_rc);
                return launch_rc;
            }
            sink.mark_submitted();
            // Nothing else enters this stream between the kernel and its
            // boundary, so the boundary completes exactly when the kernel exits.
            return record_run_boundary(prepared, RunCompletionFence::StreamRole::Aicore);
        },
        [&](LaunchProgressSink &sink) -> int {
            // launch_count = popcount(OCCUPY) from the topology probe — one thread
            // per user-schedulable cpu_id. The filter gate barriers exactly this
            // many threads (runtime.aicpu_launch_count is read on the device side
            // by kernel.cpp). The fallback is defensive; normal runs always publish
            // the topology-derived launch count above.
            int aicpu_launch_n =
                (runtime.get_aicpu_launch_count() > 0) ? runtime.get_aicpu_launch_count() : launch_aicpu_num;
            // A Program lane owns its stream pair and poisons all its joined
            // successors on failure. Caller streams have independent owners.
            DeviceTaskFaultWatch notice;
            DeviceFaultMonitor *monitor = nullptr;
            if (prepared.scheduler_runtime_mode == SCHEDULER_RUNTIME_MODE_CALENDAR &&
                !execution_mode_latch_.is_kernel() && prepared.caller_stream == nullptr &&
                !prepared.caller_owns_submission) {
                monitor = fault_monitor_if_held();
                if (monitor != nullptr) notice.start(*monitor);
            }
            STRACE_HOST_SPAN_AT("chip.run.runner_run.aicpu_launch", STRACE_NOW_NS(), 0, 2);
            const int launch_rc = submit_kernel([&] {
                return launch_aicpu_payload(
                    streams.aicpu, prepared.kernel_args.launch_payload(), prepared.kernel_args.launch_payload_bytes(),
                    host::KernelNames::RunName, aicpu_launch_n, prepared.kernel_args.launch_relocations()
                );
            });
            if (launch_rc != 0) {
                LOG_ERROR("launch_aicpu_payload (main) failed: %d", launch_rc);
                return launch_rc;
            }
            sink.mark_submitted();
            int32_t stream_id = -1;
            if (monitor != nullptr) {
                uint32_t task_id = 0;
                const int task_rc = aclrtGetThreadLastTaskId(&task_id);
                const int stream_rc = aclrtStreamGetId(streams.aicpu, &stream_id);
                if (task_rc == ACL_SUCCESS && stream_rc == ACL_SUCCESS && stream_id >= 0) {
                    notice.bind(
                        DeviceFaultNotice{
                            static_cast<uint32_t>(device_id_), static_cast<uint32_t>(stream_id), task_id,
                            ACL_ERROR_RT_AICPU_EXCEPTION, 0
                        }
                    );
                    prepared.aicpu_fault_watch = arm_calendar_fault(prepared, *monitor, std::move(notice));
                } else {
                    LOG_WARN(
                        "A5 Calendar slot %u: AICPU fault watch unbound (task rc=%d id=%u, stream rc=%d id=%d)",
                        prepared.pipeline_slot, task_rc, task_id, stream_rc, stream_id
                    );
                    if (stream_rc != ACL_SUCCESS) stream_id = -1;
                }
            }
            // AICPU can return while AICore is still writing. Caller exit and
            // output DMA require this join. A successor-only boundary can lose
            // joinability if reservation fails. A failed enqueue is always
            // Partial because the stream may already hold the reference.
            void *core_done = nullptr;
            bool whole_operator = false;
            const bool required_join = prepared.caller_stream != nullptr || prepared.output_staging != nullptr;
            const bool needs_join = prepared.joinable_boundary || required_join;
            const int own_rc = needs_join ? open_own_boundary_wait(prepared, &core_done) : 0;
            if (required_join && own_rc != 0) return own_rc;
            if (needs_join && own_rc == 0) {
                const int wait_rc = queue_own_boundary_wait(prepared, streams.aicpu, core_done);
                if (wait_rc != 0) return wait_rc;
                whole_operator = true;
            }
            if (prepared.urma_report_target != nullptr) {
                const int rc = rtMemcpyAsync(
                    prepared.urma_report_target, sizeof(UrmaDrainReport),
                    reinterpret_cast<const void *>(prepared.urma_report_source), sizeof(UrmaDrainReport),
                    RT_MEMCPY_DEVICE_TO_HOST, streams.aicpu
                );
                if (rc != 0) {
                    LOG_ERROR("URMA drain report enqueue failed: %d", rc);
                    return rc;
                }
            }
            const int output_rc = queue_program_outputs(prepared, streams.aicpu);
            if (output_rc != 0) return output_rc;
            const int boundary_rc =
                record_run_boundary(prepared, RunCompletionFence::StreamRole::Aicpu, stream_id, whole_operator);
            if (boundary_rc != 0) return boundary_rc;
            return queue_caller_exit(prepared);
        }
    );

    return transaction;
}

int DeviceRunner::poll_execution(const ActiveExecution &active) {
    if (active.prepared == nullptr) return SIMPLER_NATIVE_RUN_POLL_ERROR;
    PreparedExecution &prepared = *active.prepared;
    const RunProgressState state = prepared.device_progress.state();
    if (state == RunProgressState::DeviceComplete) {
        return SIMPLER_NATIVE_RUN_POLL_COMPLETE;
    }
    if (state == RunProgressState::Drained) {
        return prepared.physical_complete ? SIMPLER_NATIVE_RUN_POLL_COMPLETE : SIMPLER_NATIVE_RUN_POLL_ERROR;
    }
    if (state != RunProgressState::Submitted || !prepared.resources_owned) return SIMPLER_NATIVE_RUN_POLL_ERROR;

    if (run_stream_abort_error(prepared) != 0) return SIMPLER_NATIVE_RUN_POLL_ERROR;
    if (calendar_fault_pending(prepared)) return SIMPLER_NATIVE_RUN_POLL_NOT_READY;
    const int rc = poll_run_fence(prepared);
    if (rc == SIMPLER_NATIVE_RUN_POLL_ERROR && calendar_fault_pending(prepared, true))
        return SIMPLER_NATIVE_RUN_POLL_NOT_READY;
    if (rc == SIMPLER_NATIVE_RUN_POLL_COMPLETE) {
        if (!retire_calendar_fault(prepared, false)) return SIMPLER_NATIVE_RUN_POLL_NOT_READY;
        prepared.device_progress.publish(RunProgressState::DeviceComplete);
    }
    return rc;
}

int DeviceRunner::run_stream_abort_error(const PreparedExecution &prepared) const {
    if (prepared.physical_complete) return 0;
    const int rc = calendar_stream_abort_rc_.load(std::memory_order_acquire);
    if (rc == 0 || !owns_core_stream(prepared)) return 0;
    // A query can prove this execution complete before its explicit observer or
    // resource retirement runs. A successor's abort cannot erase that proof.
    return prepared.device_progress.state() == RunProgressState::DeviceComplete ? 0 : rc;
}

CalendarFaultRecovery::Watch DeviceRunner::arm_calendar_fault(
    const PreparedExecution &prepared, DeviceFaultMonitor &monitor, DeviceTaskFaultWatch notice
) {
    try {
        return calendar_faults_.arm(
            {prepared.identity, prepared.streams.aicpu, prepared.streams.aicore, std::move(notice),
             prepared.kernel_args.run_result},
            monitor, [this, context = owned_context_](const CalendarFaultRecovery::Run &run, int failure) {
                // Use the owned context only on a matched fault. No caller
                // stream or borrowed context participates in this observer.
                if (rtCtxSetCurrent(context) != 0) return CalendarFaultRecovery::Outcome::Retry;
                return recover_calendar_fault(run, failure);
            }
        );
    } catch (const std::exception &error) {
        LOG_WARN("Could not arm A5 Calendar recovery: %s", error.what());
        return {};
    }
}

bool DeviceRunner::retire_calendar_fault(PreparedExecution &prepared, bool blocking) {
    if (!calendar_faults_.retire(prepared.aicpu_fault_watch, blocking)) return false;
    prepared.aicpu_fault_watch.reset();
    return true;
}

bool DeviceRunner::calendar_fault_pending(const PreparedExecution &prepared, bool sdk_error) {
    return calendar_faults_.pending(prepared.aicpu_fault_watch, sdk_error);
}

CalendarFaultRecovery::Outcome
DeviceRunner::recover_calendar_fault(const CalendarFaultRecovery::Run &fault, int failure) {
    using Outcome = CalendarFaultRecovery::Outcome;
    const auto slot = fault.identity.pipeline_slot;
    const int read_rc = read_device_run_result(fault.run_result, /*failure_only=*/true);
    bool core_done = false;
    if (run_fence(slot).query_boundary(fault.identity, RunCompletionFence::StreamRole::Aicore, &core_done) == 0 &&
        core_done)
        return Outcome::Retired;
    if (read_rc != 0) return Outcome::Retry;
    const DeviceRunTerminal terminal = device_run_terminal(fault.run_result);
    if (terminal.state == DeviceRunTerminalState::Succeeded) return Outcome::Retired;
    if (terminal.state != DeviceRunTerminalState::Failed) return Outcome::Retry;

    mark_device_unusable(failure);
    int abort_rc;
    {
        // Finish an enqueue already inside the driver. Future enqueues see
        // the poison under this same gate before calling the SDK.
        std::lock_guard<std::mutex> lock(calendar_submit_mu_);
        abort_rc = aclrtStreamAbort(fault.aicore_stream);
    }
    if (abort_rc == ACL_SUCCESS) skip_next_fatal_drain_.store(true, std::memory_order_release);
    // Abort can discard event records and leave cross-stream waits pending.
    // Preserve the failure and quarantine backing without claiming last use.
    const char *name =
        terminal.code < 0 && terminal.code >= -PTO_RUNTIME_LATCHED_CODE_MAX ? error_name(-terminal.code) : "unknown";
    LOG_ERROR(
        "A5 Calendar slot %u: runtime error %d (%s), AICPU error %d, AICore stream abort returned %d", slot,
        terminal.code, name, failure, abort_rc
    );
    // An aborted watch settles once and quarantines the run.
    // Its committed failure snapshot is immutable and pinned by the watch.
    const auto &region = fault.run_result->region;
    log_kernel_validation(terminal.code, region.payload, region.payload_bytes);
    calendar_stream_abort_rc_.store(failure, std::memory_order_release);
    return Outcome::Aborted;
}

int DeviceRunner::settle_calendar_fault(PreparedExecution &prepared, int sdk_rc) {
    if (calendar_fault_pending(prepared, sdk_rc == ACL_ERROR_RT_AICPU_EXCEPTION))
        calendar_faults_.wait(prepared.aicpu_fault_watch);
    return sdk_rc;
}

int DeviceRunner::wait_with_aicpu_fault_watch(PreparedExecution &prepared) {
    if (prepared.aicpu_fault_sdk_rc != 0) return settle_calendar_fault(prepared, prepared.aicpu_fault_sdk_rc);
    if (!prepared.aicpu_fault_watch || prepared.physical_complete) return run_stream_abort_error(prepared);
    auto &fence = run_fence(prepared.pipeline_slot);
    if (!fence.fenced(prepared.identity)) return run_stream_abort_error(prepared);
    for (;;) {
        if (calendar_fault_pending(prepared)) (void)settle_calendar_fault(prepared, 0);
        if (const int failure = run_stream_abort_error(prepared); failure != 0) return failure;
        const auto rc = fence.wait_slice(
            prepared.identity, timeout_config_.stream_sync_timeout_ms, 20, ACL_ERROR_RT_EVENT_SYNC_TIMEOUT,
            FaultClock::now()
        );
        if (!rc) continue;
        if (*rc == 0) (void)retire_calendar_fault(prepared, true);
        return settle_calendar_fault(prepared, *rc);
    }
}

int DeviceRunner::wait_execution_proofs(ActiveExecution &active) {
    if (active.prepared != nullptr) {
        const int failure = wait_with_aicpu_fault_watch(*active.prepared);
        if (failure != 0) return failure;
    }
    return DeviceRunnerBase::wait_execution_proofs(active);
}

std::optional<int> DeviceRunner::progress_execution_proofs(ActiveExecution &active) {
    if (active.prepared != nullptr && active.prepared->aicpu_fault_watch) {
        auto &prepared = *active.prepared;
        if (prepared.aicpu_fault_sdk_rc != 0) {
            if (calendar_fault_pending(prepared)) return std::nullopt;
            return prepared.aicpu_fault_sdk_rc;
        }
        if (const int failure = run_stream_abort_error(prepared); failure != 0) return failure;
        if (calendar_fault_pending(prepared)) return std::nullopt;
        const auto rc =
            run_fence(prepared.pipeline_slot)
                .progress_wait(prepared.identity, timeout_config_.stream_sync_timeout_ms, FaultClock::now());
        if (!rc) return std::nullopt;
        if (*rc != 0) {
            prepared.aicpu_fault_sdk_rc = *rc;
            return calendar_fault_pending(prepared, *rc == ACL_ERROR_RT_AICPU_EXCEPTION) ? std::nullopt : rc;
        }
        if (!retire_calendar_fault(prepared, false)) return std::nullopt;
    }
    return DeviceRunnerBase::progress_execution_proofs(active);
}

int DeviceRunner::start_core_swimlane_capture(PreparedExecution &prepared) {
    const bool retained = retains_runs();
    int rc = PTO_RUNTIME_ERR_INTERNAL;
    try {
        // On a borrowed context the submitter is already bound to the caller's
        // context. Both live readers and the retained writer bind it for GM reads.
        rtContext_t context = owned_context_;
        rc = context == nullptr ? rtCtxGetCurrent(&context) : 0;
        if (rc == 0) {
            rc = core_swimlane_runs_.initialize(
                retained, device_id_, PLATFORM_MAX_CORES, prepared.kernel_args.args.regs,
                [this](size_t bytes, void *&ptr) -> int {
                    int status = 0;
                    ptr = mem_alloc_.alloc(bytes, &status);
                    if (!ptr && status == ACL_ERROR_RT_MEMORY_ALLOCATION)
                        return SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE;
                    if (status != 0) return status;
                    return ptr ? 0 : PTO_RUNTIME_ERR_INTERNAL;
                },
                [this](void *ptr) {
                    return mem_alloc_.free(ptr);
                },
                [context]() -> int {
                    return context != nullptr ? rtCtxSetCurrent(context) : PTO_RUNTIME_ERR_INVALID_STATE;
                },
                [this] {
                    note_diagnostic_credit_released();
                },
                [this](void *ack) {
                    return stop_core_swimlane_session(ack);
                }
            );
        }
        if (rc == 0)
            rc = core_swimlane_runs_.run_begin(
                prepared.kernel_args.args.dfx_recording_key, prepared.dfx.output.directory().string(),
                prepared.config.core_swimlane_ring_size_mib, &prepared.kernel_args.args.core_swimlane_execution_control
            );
    } catch (const std::bad_alloc &) {
        rc = SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE;
    } catch (const std::exception &error) {
        LOG_WARN("Core Swimlane setup failed: %s", error.what());
        rc = PTO_RUNTIME_ERR_INTERNAL;
    }
    if (core_swimlane_runs_.poisoned()) {
        if (rc == 0) rc = PTO_RUNTIME_ERR_INVALID_STATE;
        mark_device_unusable(rc);
        stop_shared_collectors_for_device_failure();
        dep_gen_collector_.stop_for_device_failure();
        return rc;
    }
    const bool requested_allocation_failed =
        prepared.config.core_swimlane_ring_size_mib != 0 && rc == SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE;
    if (rc == 0 || retained || rc == PTO_RUNTIME_ERR_INVALID_STATE || rc == PTO_RUNTIME_ERR_INVALID_ARGUMENT ||
        requested_allocation_failed || rc == SIMPLER_RUNTIME_ERR_DIAGNOSTIC_CAPACITY_FULL)
        return rc;

    // Deliver the collection error after the business kernels and their output copy.
    LOG_WARN(
        "Core Swimlane setup failed for run %llu (%d); continuing without hardware capture",
        static_cast<unsigned long long>(prepared.kernel_args.args.dfx_recording_key), rc
    );
    prepared.dfx.enable_core_swimlane = false;
    prepared.kernel_args.args.enable_profiling_flag &= ~SIMPLER_DFX_FLAG_CORE_SWIMLANE;
    return 0;
}

bool DeviceRunner::withdraw_core_swimlane_run(uint64_t recording_key) noexcept {
    try {
        return core_swimlane_runs_.withdraw(recording_key);
    } catch (...) {
        mark_device_unusable(PTO_RUNTIME_ERR_INTERNAL);
        return false;
    }
}

int DeviceRunner::launch_core_swimlane_payload(rtStream_t stream, const CoreSwimlaneConfigArgs &config) {
    InitArgs args{};
    args.core_swimlane_capture = config;
    return launch_aicpu_payload(stream, &args, sizeof(args), host::KernelNames::InitName, 1);
}

int DeviceRunner::warmup_core_swimlane_sampler(rtStream_t stream, LaunchProgressSink &sink) {
    bool submitted = false;
    const int rc = core_swimlane_runs_.submit_warmup(
        [&](uint64_t pool) {
            CoreSwimlaneConfigArgs config{};
            config.dfx_shm = pool;
            config.core_count = 1;
            config.mode = CORE_SWIMLANE_CONFIG_WARMUP;
            return launch_core_swimlane_payload(stream, config);
        },
        submitted
    );
    if (rc != 0 || !submitted) return rc;
    sink.mark_submitted();
    // The cold sampler configuration must finish while AICore workers are
    // idle. The native execution later leases the already active first ring.
    STRACE("chip.run.core_swimlane_warmup");
    return aclrtSynchronizeStreamWithTimeout(stream, timeout_config_.stream_sync_timeout_ms);
}

int DeviceRunner::stop_core_swimlane_session(void *ack) {
    // At healthy close all runs and their writers have retired. The runner's
    // control stream and InitName are still live until finalize_common().
    rtStream_t stream = static_cast<rtStream_t>(kernel_exec_state_.hidden_stream(KernelStreamKind::Aicpu));
    if (stream == nullptr) stream = stream_aicpu_;
    if (stream == nullptr) return PTO_RUNTIME_ERR_INVALID_STATE;

    uint32_t stopped = 0;
    if (ack == nullptr) return PTO_RUNTIME_ERR_INVALID_STATE;

    CoreSwimlaneConfigArgs config{};
    config.core_count = 1;
    config.mode = CORE_SWIMLANE_CONFIG_STOP_SESSION;
    config.dfx_shm = reinterpret_cast<uint64_t>(ack);
    int rc = copy_to_device(ack, &stopped, sizeof(stopped));
    if (rc == 0) rc = launch_core_swimlane_payload(stream, config);
    if (rc == 0) rc = aclrtSynchronizeStreamWithTimeout(stream, timeout_config_.stream_sync_timeout_ms);
    if (rc == 0) rc = copy_from_device(&stopped, ack, sizeof(stopped));
    if (rc != 0 || stopped != 1) {
        // The allocator keeps the word with the ring backing for fatal cleanup.
        LOG_ERROR(
            "Core Swimlane session stop unconfirmed on device %d (rc=%d, acknowledgement=%u)", device_id_, rc, stopped
        );
        return rc != 0 ? rc : PTO_RUNTIME_ERR_INVALID_STATE;
    }
    return 0;
}

int DeviceRunner::close_core_swimlane_run(
    PreparedExecution &prepared, bool device_execution_complete, const DfxExecutionEndRecord *end
) noexcept {
    if (!prepared.dfx.core_swimlane_enabled()) {
        // Setup can disable the sampler for this run while keeping the original request.
        return prepared.config.enable_core_swimlane ? SIMPLER_RUNTIME_ERR_CORE_SWIMLANE_INITIALIZATION : 0;
    }
    int rc;
    try {
        // Only this run's own fence can hand its slot to the writer. A whole
        // stream synchronize here would couple its host retirement to later runs.
        rc = core_swimlane_runs_.run_close(
            prepared.kernel_args.args.dfx_recording_key, device_execution_complete && can_accept_run(), end
        );
    } catch (...) {
        rc = PTO_RUNTIME_ERR_INTERNAL;
        // The writer may still hold this run's backing.
        mark_device_unusable(rc);
    }
    if (!can_accept_run()) {
        prepared.retirement_device_rc = rc != 0 ? rc : PTO_RUNTIME_ERR_INVALID_STATE;
        mark_device_unusable(prepared.retirement_device_rc);
        stop_shared_collectors_for_device_failure();
        dep_gen_collector_.stop_for_device_failure();
        return prepared.retirement_device_rc;
    }
    return rc;
}

int DeviceRunner::teardown_collectors_after_run(PreparedExecution &prepared, bool device_execution_complete) {
    if (prepared.caller_owns_submission) return 0;
    const int end_rc = settle_dfx_execution(prepared, device_execution_complete);
    const int core_swimlane_rc =
        close_core_swimlane_run(prepared, device_execution_complete, program_dfx_end(prepared));
    if (prepared.retirement_device_rc != 0) return prepared.retirement_device_rc;
    const int rc = teardown_shared_collectors_after_run(
        prepared.dfx, prepared.pipeline_slot, prepared.kernel_args.args.dfx_recording_key, device_execution_complete
    );
    return end_rc != 0 ? end_rc : (rc != 0 ? rc : core_swimlane_rc);
}

int DeviceRunner::retire_completed_execution(ActiveExecution &active) {
    if (active.prepared == nullptr) return SIMPLER_NATIVE_RUN_POLL_ERROR;
    PreparedExecution &prepared = *active.prepared;
    if (prepared.retirement_device_rc != 0) return SIMPLER_NATIVE_RUN_POLL_ERROR;
    if (!prepared.resources_owned)
        return prepared.physical_complete ? SIMPLER_NATIVE_RUN_POLL_COMPLETE : SIMPLER_NATIVE_RUN_POLL_ERROR;
    const int poll_rc = poll_execution(active);
    if (poll_rc != SIMPLER_NATIVE_RUN_POLL_COMPLETE) return poll_rc;
    prepared.physical_complete = true;
    const int wait_rc = poll_boundary_waits(prepared);
    if (wait_rc != SIMPLER_NATIVE_RUN_POLL_COMPLETE) return wait_rc;
    read_device_wall_ns(prepared.pipeline_slot, prepared.phase_staging);
    if (prepared.dfx.chip_swimlane_enabled() && prepared.kernel_args.runtime_args_published() &&
        !publish_runtime_chip_swimlane_extensions(prepared.runtime, prepared.kernel_args.args.dfx_recording_key)) {
        LOG_WARN("Runtime chip-swimlane extension publication failed");
    }
    prepared.retirement_diagnostics_rc = teardown_collectors_after_run(prepared, true);
    if (prepared.retirement_device_rc != 0) {
        cleanup_execution(prepared, true);
        return SIMPLER_NATIVE_RUN_POLL_ERROR;
    }
    emit_device_dep_gen_graph(
        prepared.dfx, prepared.kernel_args.args.dfx_recording_key, true, false, program_dfx_end(prepared)
    );
    print_handshake_results(prepared.kernel_args, prepared.num_aicore);
    cleanup_execution(prepared, true);
    return SIMPLER_NATIVE_RUN_POLL_COMPLETE;
}

DrainOutcome DeviceRunner::drain_execution(ActiveExecution &active) {
    if (active.prepared == nullptr) return DrainOutcome::device_error(PTO_RUNTIME_ERR_INTERNAL);
    PreparedExecution &prepared = *active.prepared;
    const RunProgressState state = prepared.device_progress.state();
    if (state == RunProgressState::DeviceComplete) prepared.physical_complete = true;
    if (prepared.retirement_device_rc != 0)
        return DrainOutcome::device_error(prepared.retirement_device_rc, prepared.physical_complete);
    const auto observe_streams = [&] {
        const int rc = wait_run_fence(prepared);
        if (rc != 0 && owns_core_stream(prepared))
            calendar_faults_.wait_after_stream_error(
                prepared.streams.aicpu, prepared.streams.aicore, rc == ACL_ERROR_RT_AICPU_EXCEPTION
            );
        return rc;
    };
    if (!prepared.resources_owned && prepared.physical_complete) {
        const int rc = observe_streams();
        if (rc != 0) {
            log_run_failure(prepared, rc);
            recover_device_or_mark_unusable(rc);
        }
        return DrainOutcome{rc, prepared.retirement_diagnostics_rc, true};
    }
    if (!prepared.resources_owned || state == RunProgressState::Idle) {
        LOG_ERROR(
            "drain_execution: slot %u has no active execution (owns=%d)", prepared.pipeline_slot,
            static_cast<int>(prepared.resources_owned)
        );
        return DrainOutcome::device_error(PTO_RUNTIME_ERR_INTERNAL);
    }
    auto drain_cleanup = RAIIScopeGuard([this, &prepared]() {
        cleanup_execution(prepared, /*launched=*/true);
    });
    int rc = wait_with_aicpu_fault_watch(prepared);
    if (rc == 0) rc = observe_streams();
    if (const int abort_error = run_stream_abort_error(prepared); abort_error != 0)
        return DrainOutcome::device_error(rc != 0 ? rc : abort_error, prepared.physical_complete);
    if (rc != 0) {
        log_run_failure(prepared, rc);
        // The fence wait surfaces the AICore op-timeout (STARS-reaped op ->
        // 507000/507018/507046 at the boundary or, on the no-fence fallback, at
        // stream sync). The op-timeout leaves the context poisoned, so recovery
        // remains the drain owner's responsibility and its error remains
        // authoritative over cleanup.
        recover_device_or_mark_unusable(rc);
        // Emergency shutdown may already have flushed diagnostics. Runtime
        // extensions require this run's published metadata: a Partial launch
        // can still name the previous run's scheduler records.
        if (prepared.dfx.chip_swimlane_enabled() && prepared.kernel_args.runtime_args_published() &&
            !publish_runtime_chip_swimlane_extensions(prepared.runtime, prepared.kernel_args.args.dfx_recording_key)) {
            LOG_WARN("Runtime chip-swimlane extension publication failed");
        }
        // The device error that brought this path here stays authoritative, so
        // a diagnostics ownership failure only logs on it.
        const int teardown_rc = teardown_collectors_after_run(prepared, false);
        if (teardown_rc != 0) {
            LOG_ERROR("Diagnostics teardown reported %d on the error path; run error %d is kept", teardown_rc, rc);
        }
        emit_device_dep_gen_graph(
            prepared.dfx, prepared.kernel_args.args.dfx_recording_key, /*device_execution_complete=*/false,
            /*device_producers_stopped=*/false
        );
        return DrainOutcome::device_error(rc, prepared.physical_complete);
    }

    read_device_wall_ns(prepared.pipeline_slot, prepared.phase_staging);

    // Both this run's boundaries completed, so every wait queued on one of them
    // is discharged here — before anything this run owns is released, and while
    // a fallible call can still report. Nothing waits on a successor's kernels:
    // a cross-run wait is proved by the event recorded immediately behind it.
    // A reference that cannot be proved consumed is a device fact, so it fails
    // the run rather than being logged past: the events it names belong to this
    // run's slot, and releasing them under a stream that may still hold the wait
    // is what this ordering exists to prevent.
    const int discharge_rc = discharge_boundary_waits(prepared, /*boundaries_complete=*/true);
    if (discharge_rc != 0) {
        // No poison here: on the one branch where a wait may still name an event of
        // this run the discharge has already stopped admission and kept the
        // reference, and a code reported with the references retired is a failure to
        // surface rather than a reason to take the card down.
        const int teardown_rc = teardown_collectors_after_run(prepared, false);
        if (teardown_rc != 0) {
            LOG_ERROR(
                "Diagnostics teardown reported %d on the discharge-error path; run error %d is kept", teardown_rc,
                discharge_rc
            );
        }
        emit_device_dep_gen_graph(
            prepared.dfx, prepared.kernel_args.args.dfx_recording_key, /*device_execution_complete=*/false,
            /*device_producers_stopped=*/false
        );
        return DrainOutcome::device_error(discharge_rc, prepared.physical_complete);
    }

    if (prepared.dfx.chip_swimlane_enabled() && prepared.kernel_args.runtime_args_published() &&
        !publish_runtime_chip_swimlane_extensions(prepared.runtime, prepared.kernel_args.args.dfx_recording_key)) {
        LOG_WARN("Runtime chip-swimlane extension publication failed");
    }
    // A retained diagnostics close that could not prove it owns this run's
    // collected content fails the run: the claim is released here, and a caller
    // told the run succeeded would read files whose completeness nothing
    // established.
    const int teardown_rc = teardown_collectors_after_run(prepared, true);
    if (prepared.retirement_device_rc != 0) return DrainOutcome::device_error(prepared.retirement_device_rc, true);
    emit_device_dep_gen_graph(
        prepared.dfx, prepared.kernel_args.args.dfx_recording_key, /*device_execution_complete=*/true,
        /*device_producers_stopped=*/false, program_dfx_end(prepared)
    );

    // Reads device memory, so it must precede KernelArgs/runtime cleanup. Sized
    // by this run's own core count: the runner-wide one describes whichever run
    // launched last, which at depth two is not necessarily this one.
    print_handshake_results(prepared.kernel_args, prepared.num_aicore);
    return DrainOutcome::device_complete(teardown_rc);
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
    int replay_rc = dep_gen_replay_emit_deps_json(records->data(), records->size(), deps.c_str());
    if (replay_rc != 0) {
        LOG_ERROR("dep_gen replay failed (%d) — deps.json not produced", replay_rc);
    }
}

void DeviceRunner::cleanup_execution(PreparedExecution &prepared, bool launched) noexcept {
    if (!prepared.resources_owned) return;
    (void)retire_calendar_fault(prepared, true);
    if (launched && prepared.retirement_device_rc == 0) (void)close_core_swimlane_run(prepared, false, nullptr);

    // Before anything is released, and before the poison is read: a queued
    // stream wait naming one of this run's boundaries must not outlive the
    // events it names. On the paths that reached the drain's fallible discharge
    // this finds nothing to do; on the paths that did not, no completion proof
    // is available, so the ladder falls through to the bounded synchronize and,
    // failing that, stops admission and keeps the reference retained instead of
    // releasing an event the device may still name.
    //
    // The order matters: this call can be what poisons the runner, so reading
    // `device_unusable_` before it would decide the release path from a snapshot
    // taken while the device was still believed healthy.
    if (can_accept_run()) {
        discharge_boundary_waits_noexcept(prepared, /*boundaries_complete=*/false);
    }

    // A poisoned card cannot retire per-resource frees, and issuing them can
    // block in the driver. Drop host-side ownership instead: the blocks stay
    // quarantined. An owned device's finalize may retire them after a confirmed
    // force reset; a borrowed device's recovery belongs to the caller.
    const bool abandon = !can_accept_run();

    // Collectors stop before device/runtime arguments and register buffers.
    // The collectors' device resources are not per-run, and neither are the
    // slot's KernelArgs / runtime blocks or the device's AICore register table:
    // the slot blocks are released in finalize() and the register table in
    // finalize_common(), both for the worker's lifetime. A run only stops
    // naming them here.
    if (abandon) {
        prepared.kernel_args.abandon_after_device_failure();
        abandon_slot_persistent_args(slot_persistent_args(prepared.pipeline_slot));
    } else {
        prepared.kernel_args.release_run_view();
        slot_persistent_args(prepared.pipeline_slot).staged_launch_metadata.clear();
    }
    prepared.kernel_args.args.regs = 0;
    // The fence's arming, not its events: the slot keeps those for its next
    // run. A poisoned runner retires nothing here, because poison alone does not
    // establish that the device stopped naming these events; the arming stays as
    // it is and finalize's abandon owns that case.
    if (!abandon) retire_run_fence(prepared);
    prepared.resources_owned = false;
    if (launched && !prepared.caller_owns_submission) prepared.device_progress.publish(RunProgressState::Drained);
}

void DeviceRunner::abandon_prepared_execution(PreparedExecution &prepared) noexcept {
    cleanup_execution(prepared, /*launched=*/false);
}

int DeviceRunner::queue_own_boundary_wait(PreparedExecution &prepared, rtStream_t aicpu_stream, void *core_done) {
    if (prepared.caller_owns_submission) return aclrtStreamWaitEvent(static_cast<aclrtStream>(aicpu_stream), core_done);
    const aclError wait_rc = aclrtStreamWaitEvent(static_cast<aclrtStream>(aicpu_stream), core_done);
    // The API documents no guarantee that a failure means the wait was not
    // queued, so the reference is committed either way: a revoked reservation
    // would let this run's own boundary events be destroyed while its stream may
    // still name one.
    const int commit_rc = commit_boundary_wait(QueuedStreamWaits::Shape::Own, prepared);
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
    const int rc = open_cross_run_wait(prepared, &predecessor_boundary);
    // A refusal submits no wait. Any earlier input upload still requires a drain. It is
    // not a licence to retry: the lane reaches an ordinary launch only through
    // the explicit decline the runtime and the claim already express.
    if (rc != 0) return rc;

    const aclError wait_rc = aclrtStreamWaitEvent(static_cast<aclrtStream>(waiter_stream), predecessor_boundary);
    // The wait is an execution-visible submission, and on a non-zero return the
    // API does not say it was refused. Both facts point the same way: the
    // reference is committed and the launch is graded as having reached the
    // device, so a rollback cannot free an event the device may still name.
    sink.mark_submitted();
    const int commit_rc = commit_boundary_wait(QueuedStreamWaits::Shape::CrossRun, prepared);
    if (wait_rc != ACL_SUCCESS) {
        LOG_ERROR("aclrtStreamWaitEvent (predecessor whole-operator boundary) failed: %d", static_cast<int>(wait_rc));
        ACL_LOG_ERROR_DETAIL(wait_rc);
        return static_cast<int>(wait_rc);
    }
    if (commit_rc != 0) return commit_rc;
    // Recorded immediately behind the wait, so it completes when the wait is
    // consumed — not when this run finishes. That is what lets the predecessor
    // retire its boundary without waiting for this run's kernels. Its own
    // failure leaves the wait queued and committed. Stop before publication;
    // the owner's stream pair cannot prove this successor CPU consumed it.
    return record_cross_run_proof(prepared, waiter_stream);
}

void DeviceRunner::mark_device_unusable(int runtime_rc) {
    DeviceRunnerBase::mark_device_unusable(runtime_rc);
    device_unusable_.store(true, std::memory_order_release);
    core_swimlane_runs_.request_stop_for_device_failure();
    if (execution_mode_latch_.is_kernel()) kernel_exec_state_.poison(runtime_rc);
}

int DeviceRunner::quiesce_host_uses() {
    if (execution_mode_latch().latched_mode() != SIMPLER_MODE_PROGRAM) return PTO_RUNTIME_ERR_INVALID_STATE;
    const int context_rc = validate_current_context();
    if (context_rc != 0) return context_rc;
    const int acl_rc = ensure_acl_ready(device_id_);
    if (acl_rc != 0) return acl_rc;
    mark_device_unusable(PTO_RUNTIME_ERR_INVALID_STATE);
    begin_fatal_close();
    stop_shared_collectors_for_device_failure();
    dep_gen_collector_.stop_for_device_failure();
    core_swimlane_runs_.stop_for_device_failure();
    // Admission and native host operations are fenced by ChipWorker. A zero
    // result proves last use, not device health or registration retirement.
    // Keep ACL and all backing alive until explicit Host unregistration.
    return aclrtSynchronizeDeviceWithTimeout(timeout_config_.stream_sync_timeout_ms);
}

void DeviceRunner::recover_device_or_mark_unusable(int aicore_rc) {
    mark_device_unusable(aicore_rc);
    if (skip_next_fatal_drain_.load(std::memory_order_acquire)) return;
    // A borrowed context cannot drain or reset the caller's entire device.
    // Poison stops this runner's admission; recovery belongs to the caller.
    if (execution_mode_latch_.is_kernel()) {
        LOG_ERROR("Execution error %d: borrowed device context marked unusable", aicore_rc);
        return;
    }

    // An AICore launch failure (207001) or an op-timeout reaped by STARS
    // (surfaced as 507000/507018/507046 at stream sync) leaves the device
    // context in a sticky-error state: the streams stay poisoned and the
    // SAME DeviceRunner's next enqueue fails early — observed on a5 as
    // `halResMap failed (rc=62)` in init_aicore_register_addresses, and on
    // a2a3 as `rtMalloc failed: 507899`. Reused across a session (the L2
    // st_worker pool hands one ChipWorker to every test class on a device),
    // that one error poisons every later test in the xdist worker process.
    //
    // Best-effort BOUNDED drain (aclrtSynchronizeDeviceWithTimeout, NOT an
    // unbounded aclrtSynchronizeStream* on the error-state stream — the latter
    // wedges subsequent tests, see DeviceRunnerBase::finalize_common). But DO
    // NOT gate recovery on the drain's rc: the bounded drain can return success
    // on a still-poisoned card — a false-negative that leaves force_reset_device()
    // untriggered (observed cascading into skipped L2 cases on a2a3 CI run
    // 27742754024; the same gate exists here). The op-timeout sticky-error is
    // only cleared by a force reset (a soft reset/drain does not), so always mark
    // the runner unusable here: admission fails fast and finalize() force-resets
    // the card, so the next Worker.init lands clean regardless of the drain result.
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
    clear_aicpu_topology_cache();
}

namespace {

// The force-reset sequence takes its own ACL initialization reference.
class AclInitGuard {
public:
    AclInitGuard() {
        constexpr int kAclRepeatInit = 100002;
        const int rc = aclInit(nullptr);
        ok_ = rc == ACL_SUCCESS || rc == kAclRepeatInit;
        if (!ok_) LOG_ERROR("force_reset_device: aclInit failed: %d", rc);
    }
    ~AclInitGuard() {
        if (ok_) (void)aclFinalizeReference(nullptr);
    }
    AclInitGuard(const AclInitGuard &) = delete;
    AclInitGuard &operator=(const AclInitGuard &) = delete;
    bool ok() const { return ok_; }

private:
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

private:
    int device_id_;
    bool bound_{false};
};

}  // namespace

int DeviceRunner::force_reset_device() {
    clear_aicpu_topology_cache();
    if (device_id_ < 0) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    // aclrtResetDeviceForce would reset the caller's device and ACL context;
    // a kernel-mode context owns neither (see ensure_acl_ready()), so error
    // recovery on that path never resets the device out from under the host
    // process.
    if (execution_mode_latch().is_kernel()) {
        LOG_ERROR("force_reset_device: refused — a kernel-mode context does not own the caller's device");
        return PTO_RUNTIME_ERR_INVALID_STATE;
    }
    // aclrtResetDeviceForce is an ACL API; bring ACL up for the whole sequence,
    // released on scope exit so a repeated poison-then-reset cycle in a
    // long-lived process leaks no ACL state.
    AclInitGuard acl_guard;
    if (!acl_guard.ok()) {
        LOG_ERROR("force_reset_device: ACL init failed; cannot reset device %d", device_id_);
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
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        // An aborted stream can leave cross-stream waits pending until reset.
        // Try the reset directly once when a retry is available.
        const bool skip_drain = skip_next_fatal_drain_.exchange(false, std::memory_order_acq_rel);
        if (!skip_drain || dma_workspace_handle_ != nullptr)
            (void)aclrtSynchronizeDeviceWithTimeout(timeout_config_.stream_sync_timeout_ms);
        aclError rc = aclrtResetDeviceForce(device_id_);
        if (rc != ACL_SUCCESS) {
            LOG_ERROR("force_reset_device: aclrtResetDeviceForce(%d) failed: %d", device_id_, static_cast<int>(rc));
            return static_cast<int>(rc);
        }
    }
    // Post-reset self-check: a 0 rc from aclrtResetDeviceForce does not by itself
    // prove the card is usable. Re-bind (fresh guard, balanced on exit) and
    // exercise both poison surfaces — a trivial stream create/destroy (a5 poison:
    // rtStreamCreate / halResMap during Worker.init) and an HBM alloc/free (a2a3
    // poison: rtMalloc 507899) — checking every rc so any failure (incl. the
    // frees) returns non-zero and finalize() keeps the card flagged for the layer
    // above (st_worker poison-skip + #1110 dispatcher retry). The stream probe is
    // the one that exercises a5's actual failing path; this mirror is unvalidated
    // locally (no a5 silicon) — st-onboard-a5 CI is the a5 channel.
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
        "force_reset_device: aclrtResetDeviceForce(%d) cleared the poisoned card (probe confirmed clean)", device_id_
    );
    // The reset may or may not have cleared the process's exception-callback
    // slot — that is unmeasured — so the registration is remade rather than
    // assumed to have survived into this device generation. The evidence this
    // generation accumulated retires here either way.
    (void)retire_device_generation_after_confirmed_reset();
    return 0;
}

// `print_handshake_results`, `validate_active_callable`, `register_callable`,
// `record_host_orch_callable`, `unregister_callable`, `has_callable`,
// `bind_callable_to_runtime`, and `upload_chip_callable_buffer` live on
// `DeviceRunnerBase`.

int DeviceRunner::finalize_impl() {
    calendar_faults_.stop();
    // Fatal cleanup must not walk poisoned streams, mappings, or allocations.
    // Stop collector threads locally, drain and force-reset the card, then
    // forget the old generation's handles.
    if (!can_accept_run()) {
        if (!device_unusable_.load(std::memory_order_acquire)) mark_device_unusable(PTO_RUNTIME_ERR_INVALID_STATE);
        begin_fatal_close();
        stop_shared_collectors_for_device_failure();
        dep_gen_collector_.stop_for_device_failure();
        core_swimlane_runs_.stop_for_device_failure();

        // force_reset_device() returns 0 only when its post-reset probe confirms
        // the card, so a second pass can recover a poison the first pass could not. A
        // Worker holding CP-process SDMA streams gets a single attempt: there a
        // non-confirming reset already blocks on the driver's remote-event
        // timeout, which a retry only multiplies. Read dma_workspace_handle_
        // before abandon_common_after_device_failure() clears it.
        constexpr int kFatalResetAttempts = 3;
        const bool sdma_provisioned = dma_workspace_handle_ != nullptr;
        // A kernel-mode context owns neither the device nor its ACL state, so
        // force_reset_device() refuses. Asking anyway would log that refusal
        // once per attempt and then report a reset that "did not confirm
        // clean", which reads as a failed reset rather than the designed
        // refusal it is.
        const bool owns_device_reset = execution_mode_latch().latched_mode() == SIMPLER_MODE_PROGRAM;
        int reset_rc = owns_device_reset && !terminal_reset_confirmed() ? attempt_fatal_reset(
                                                                              [this]() {
                                                                                  return force_reset_device();
                                                                              },
                                                                              sdma_provisioned ? 1 : kFatalResetAttempts
                                                                          ) :
                                                                          0;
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
            return owns_device_reset && reset_rc != 0 ? reset_rc : PTO_RUNTIME_ERR_INVALID_STATE;
        }
        abandon_shared_collectors_after_device_reset();
        dep_gen_collector_.abandon_after_device_reset();
        core_swimlane_runs_.abandon_after_device_reset();
        int abandon_rc = abandon_common_after_device_failure();
        owned_context_ = nullptr;
        acl_device_ref_ = false;
        const int acl_rc = finalize_unbound();
        if (abandon_rc == 0) abandon_rc = acl_rc;

        if (abandon_rc == 0) {
            device_sweep_clean_.reset();
            device_id_ = -1;
            calendar_stream_abort_rc_.store(0, std::memory_order_release);
            device_unusable_.store(false, std::memory_order_release);
        }
        LOG_WARN("DeviceRunner finalized after fatal device failure");
        int fatal_rc = abandon_rc != 0 ? abandon_rc : reset_rc;
        return fatal_rc;
    }

    int collector_rc = 0;
    if (!device_sweep_clean_ || acl_device_ref_) {
        if (owned_context_ != nullptr) {
            const int rc = rtCtxSetCurrent(owned_context_);
            if (rc != 0) {
                LOG_ERROR("Failed to attach finalize thread to device %d: %d", device_id_, rc);
                return rc;
            }
        }
        // Core Swimlane rings are sized for the physical core table and survive logical
        // collector shape changes. Drain the writer and release them only here,
        // while their allocator and context are still live.
        const int core_swimlane_rc = core_swimlane_runs_.finish();
        if (core_swimlane_runs_.poisoned()) {
            const int failure = core_swimlane_rc != 0 ? core_swimlane_rc : PTO_RUNTIME_ERR_INVALID_STATE;
            mark_device_unusable(failure);
            const int reset_rc = finalize_impl();
            return reset_rc != 0 ? reset_rc : failure;
        }
        // A failed terminal release still owns memory in this allocator/context.
        // Preserve both for a later close, before any allocator sweep or reset.
        collector_rc = finalize_collectors();
        if (terminal_backing_retained()) return collector_rc;
        if (collector_rc == 0) collector_rc = core_swimlane_rc;

        // Ordinary release failures retain backing for retry. Sticky device errors
        // use the shared owned-reset policy; borrowed contexts never take that path.
        const int rc = finalize_common();
        if (rc != 0) return recover_failed_close(rc);
        // If close later retries only ACL deinitialization, the device is gone.
        // Preserve the actual sweep proof without calling device APIs again.
        device_sweep_clean_ = teardown_proof() == TeardownProof::SweptClean;
    }

    if (acl_device_ref_) {
        const int rc = aclrtResetDevice(device_id_);
        if (rc != 0) {
            LOG_ERROR("aclrtResetDevice(%d) failed during finalize: %d", device_id_, rc);
            return rc;
        }
        acl_device_ref_ = false;
        owned_context_ = nullptr;
    }
    const int rc = finalize_unbound();
    if (rc != 0) return rc;
    if (*device_sweep_clean_) set_teardown_proof(TeardownProof::SweptClean);
    device_sweep_clean_.reset();

    // A poisoned card returned from the fatal branch at the top of finalize(),
    // which owns the force reset, so the card reaching here is not poisoned.
    // Resource cleanup and the device reset have succeeded here.
    clear_aicpu_topology_cache();
    device_id_ = -1;
    device_unusable_.store(false, std::memory_order_release);
    // A diagnostics failure is reported after device teardown has completed.
    return collector_rc;
}

// `launch_aicpu_payload` and `launch_aicore_kernel` live on `DeviceRunnerBase`.

bool DeviceRunner::terminal_backing_retained() const {
    return dump_collector_.terminal_backing_retained() || pmu_collector_.terminal_backing_retained() ||
           dep_gen_collector_.terminal_backing_retained() || scope_stats_collector_.terminal_backing_retained();
}

int DeviceRunner::finalize_collectors(bool abandon_device_resources) {
    // Release the diagnostics collectors' shared memory. Collectors survive an
    // ordinary run, so the callers of this are the paths where their pools must
    // not: drain, enqueue rollback, a run whose core / AICPU-thread counts
    // differ from the pools', and Worker finalize.
    clear_collector_shape();
    auto free_cb = [this, abandon_device_resources](void *dev_ptr) -> int {
        if (abandon_device_resources) return 0;
        return mem_alloc_.free(dev_ptr);
    };
    if (chip_swimlane_collector_.is_initialized()) {
        chip_swimlane_collector_.finalize(/*unregister_cb=*/nullptr, free_cb);
    }
    // The one collector whose finalize can discover a failure of its own:
    // retained ArgsDump does its last host sealing here, which is after the
    // caller's own diagnostic flush has already run and returned. Its result is
    // carried out of this function rather than logged, and the caller keeps its
    // first device error ahead of it.
    int rc = 0;
    if (dump_collector_.is_initialized()) {
        rc = dump_collector_.finalize(/*unregister_cb=*/nullptr, free_cb);
    }
    if (pmu_collector_.is_initialized()) {
        pmu_collector_.finalize(/*unregister_cb=*/nullptr, free_cb);
    }
    if (dep_gen_collector_.is_initialized()) {
        dep_gen_collector_.finalize(/*unregister_cb=*/nullptr, free_cb);
    }
    if (scope_stats_collector_.is_initialized()) {
        scope_stats_collector_.finalize(/*unregister_cb=*/nullptr, free_cb);
    }
    if (terminal_backing_retained() && rc == 0) rc = PTO_RUNTIME_ERR_INTERNAL;
    return rc;
}

// The table folds in whatever register windows the driver maps at query time,
// so a committed table is a snapshot taken at first use. That was already the
// contract when the table was per pipeline slot — a slot's addresses were never
// refreshed once committed — and one table per device context additionally
// halves the per-core halResMap loop and the live driver-side mappings a worker
// holds.
int DeviceRunner::ensure_aicore_reg_table() {
    return simpler::a5::ensure_ctrl_table(
        mem_alloc_, device_id_, aicore_ctrl_reg_table_dev_, aicore_ctrl_reg_table_committed_
    );
}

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
    const int active_aicpu_num = prepared.launch_aicpu_num;
    const int aicpu_thread_num = runtime.get_aicpu_thread_num();

    // Collectors stay initialized across runs, so pools built for an earlier
    // run's core / AICPU-thread counts have to go before this run seeds pools
    // and recycled lanes at different ones. Releasing them frees device memory
    // the collectors hold, which is only safe while no other run is executing
    // against them — so the whole block runs here, where this run holds the
    // execution claim, rather than during its preparation.
    if (collector_shape_is_stale(num_aicore, aicpu_thread_num, active_aicpu_num)) {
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
    latch_collector_shape(num_aicore, aicpu_thread_num, active_aicpu_num);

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
        rc = init_pmu(num_aicore, active_aicpu_num, device_id_, prepared.kernel_args);
        if (rc != 0) {
            LOG_ERROR("init_pmu failed: %d", rc);
            return rc;
        }
    }

    // A host-orch runtime already holds the graph in host memory; standing up
    // the device ring and its collector would allocate shared memory and a
    // drain thread for a stream that never produces a record.
    if (dfx.dep_gen_enabled && !dep_gen_host_graph_active()) {
        rc = init_dep_gen(active_aicpu_num, device_id_, prepared.kernel_args);
        if (rc != 0) {
            LOG_ERROR("init_dep_gen failed: %d", rc);
            return rc;
        }
    }

    if (dfx.scope_stats_enabled) {
        rc = init_scope_stats(active_aicpu_num, device_id_, prepared.kernel_args);
        if (rc != 0) {
            LOG_ERROR("init_scope_stats failed: %d", rc);
            return rc;
        }
    }

    // Built here rather than during preparation because the dep_gen bit depends
    // on the same host-orch check the init above makes, and because a run that
    // degrades a channel must not ship a flag that still advertises it — which
    // is exactly what the PMU path above does.
    // Each enabled owner's bank array, mapped once and skipped afterwards.
    // After the inits above, which is what creates the allocator and the
    // producer counts the arrays are dimensioned by, and before the launch
    // that first needs an address out of one.
    if (int terminal_rc = open_run_terminal_banks_for_enabled_owners(dfx); terminal_rc != 0) return terminal_rc;

    uint32_t enable_profiling_flag = SIMPLER_DFX_FLAG_NONE;
    if (dfx.dump_args_enabled()) SIMPLER_SET_DFX_FLAG(enable_profiling_flag, SIMPLER_DFX_FLAG_DUMP_ARGS);
    if (dfx.chip_swimlane_enabled()) SIMPLER_SET_DFX_FLAG(enable_profiling_flag, SIMPLER_DFX_FLAG_CHIP_SWIMLANE);
    if (dfx.core_swimlane_enabled()) SIMPLER_SET_DFX_FLAG(enable_profiling_flag, SIMPLER_DFX_FLAG_CORE_SWIMLANE);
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
    auto free_cb = [this](void *dev_ptr) -> int {
        return mem_alloc_.free(dev_ptr);
    };
    auto frequency = [this] {
        simpler::dfx::FrequencyCpus cpus{};
        if (auto state = aicpu_launch_state_cache_.cached_launch_state()) {
            for (const auto &cpu : state->topology.os_schedulable_cpus)
                cpus.add(cpu.cpu_id, cpu.phy_cpu_id);
        }
        return frequency_reader(cpus);
    };
    int rc = chip_swimlane_collector_.initialize(
        num_aicore, aicpu_thread_num, device_id, chip_swimlane_level, alloc_cb, /*register_cb=*/nullptr, free_cb,
        nullptr, frequency
    );
    if (rc == 0) {
        kernel_args.args.chip_swimlane_data_base =
            reinterpret_cast<uint64_t>(chip_swimlane_collector_.get_chip_swimlane_setup_device_ptr());
        kernel_args.args.chip_swimlane_aicore_rotation_table =
            reinterpret_cast<uint64_t>(chip_swimlane_collector_.get_aicore_ring_addr_table_device_ptr());
    }
    return rc;
}

int DeviceRunner::init_args_dump(
    const Runtime &runtime, int device_id, KernelArgsHelper &kernel_args, DumpArgsLevel dump_args_level
) {
    int num_dump_threads = runtime.get_aicpu_thread_num();

    auto alloc_cb = [this](size_t size) -> void * {
        return mem_alloc_.alloc(size);
    };
    auto free_cb = [this](void *dev_ptr) -> int {
        return mem_alloc_.free(dev_ptr);
    };
    int rc = dump_collector_.initialize(
        num_dump_threads, device_id, dump_args_level, alloc_cb, /*register_cb=*/nullptr, free_cb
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
    auto free_cb = [this](void *dev_ptr) -> int {
        return mem_alloc_.free(dev_ptr);
    };
    int rc = pmu_collector_.init(num_cores, num_threads, alloc_cb, /*register_cb=*/nullptr, free_cb, device_id);
    if (rc == 0) {
        kernel_args.args.pmu_data_base = reinterpret_cast<uint64_t>(pmu_collector_.get_pmu_shm_device_ptr());
        kernel_args.args.aicore_pmu_ring_addrs =
            reinterpret_cast<uint64_t>(pmu_collector_.get_aicore_ring_addrs_device_ptr());
    }
    return rc;
}

int DeviceRunner::init_scope_stats(int num_threads, int device_id, KernelArgsHelper &kernel_args) {
    // a5: register_cb=nullptr, so the collector allocates a host shadow per
    // device buffer + rtMemcpy's the zeroed shadow to device (see
    // ProfilerBase::alloc_paired_buffer). No halHostRegister on a5.
    auto alloc_cb = [this](size_t size) -> void * {
        return mem_alloc_.alloc(size);
    };
    auto free_cb = [this](void *dev_ptr) -> int {
        return mem_alloc_.free(dev_ptr);
    };
    int rc = scope_stats_collector_.init(num_threads, alloc_cb, /*register_cb=*/nullptr, free_cb, device_id);
    if (rc != 0) {
        return rc;
    }
    kernel_args.args.scope_stats_data_base =
        reinterpret_cast<uint64_t>(scope_stats_collector_.get_scope_stats_shm_device_ptr());
    return 0;
}

int DeviceRunner::init_dep_gen(int num_threads, int device_id, KernelArgsHelper &kernel_args) {
    // a5: register_cb=nullptr, so the collector allocates a host shadow per
    // device buffer + rtMemcpy's the zeroed shadow to device. No
    // halHostRegister on a5 (matches PMU / chip swimlane / dump collectors).
    auto alloc_cb = [this](size_t size) -> void * {
        return mem_alloc_.alloc(size);
    };
    auto free_cb = [this](void *dev_ptr) -> int {
        return mem_alloc_.free(dev_ptr);
    };
    int rc = dep_gen_collector_.init(num_threads, alloc_cb, /*register_cb=*/nullptr, free_cb, device_id);
    if (rc != 0) {
        return rc;
    }
    kernel_args.args.dep_gen_data_base = reinterpret_cast<uint64_t>(dep_gen_collector_.get_dep_gen_shm_device_ptr());
    return 0;
}

// =============================================================================
// #2267's late-read retention fixture (see run_retention_probe.h)
// =============================================================================

int RunRetentionProbePeer::retire_predecessor_ownership(DeviceRunnerBase &, PreparedExecution &) {
    // A successor needs no transfer of stream ownership from its predecessor.
    // A supplied caller stream remains caller-owned.
    return 0;
}

void RunRetentionProbePeer::adopt_drain_ownership(DeviceRunnerBase &, const PreparedExecution &) {
    // The predecessor keeps its own progress through retirement and slot reuse.
}
