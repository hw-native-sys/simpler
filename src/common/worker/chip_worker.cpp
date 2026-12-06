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

#include "chip_worker.h"
#include "call_argument_snapshot.h"
#include "queued_submission.h"
#include "native_submission_state.h"

#include "chip_run_lane.h"
#include "common/host_log_binding.h"
#include "device_fault_monitor_host.h"
#include "device_execution_owners.h"
#include "host_log.h"
#include "pipeline_contract.h"
#include "../platform_comm/comm_context.h"
#include "runtime_module.h"
#include "task_interface/ccu_module_package.h"
#include "host/raii_scope_guard.h"

#include <dlfcn.h>
#include <pthread.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <cassert>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <new>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace simpler::worker {

namespace {

struct ResidentOwners {
    DeviceExecutionOwners *table = nullptr;
    int error = 0;
};

extern const ResidentOwners owner_registry;
void owners_before_fork() { owner_registry.table->before_fork(); }
void owners_after_fork_in_parent() { owner_registry.table->after_fork(); }
void owners_after_fork_in_child() { owner_registry.table->after_fork(); }

// Establish fork coordination while the resident module loads, before its
// entrypoints are usable. A lazy function-static guard can itself be inherited
// mid-initialization. Fork during module loading is outside this contract.
const ResidentOwners owner_registry = []() noexcept {
    ResidentOwners state;
    try {
        auto created = std::make_unique<DeviceExecutionOwners>();
        state.error = pthread_atfork(owners_before_fork, owners_after_fork_in_parent, owners_after_fork_in_child);
        if (state.error == 0) state.table = created.release();
    } catch (...) {
        state.error = ENOMEM;
    }
    // Registered callbacks retain this storage until process exit. Startup
    // failure is reported on lookup, never by throwing from a static initializer.
    return state;
}();

}  // namespace

DeviceExecutionOwners &resident_device_execution_owners() {
    if (owner_registry.error != 0 || owner_registry.table == nullptr) {
        throw std::runtime_error(
            "cannot initialize device-owner fork handlers: " + std::to_string(owner_registry.error)
        );
    }
    return *owner_registry.table;
}

}  // namespace simpler::worker

namespace {

class DlHandleGuard {
public:
    explicit DlHandleGuard(void *handle = nullptr) :
        handle_(handle) {}
    ~DlHandleGuard() {
        if (handle_ != nullptr) dlclose(handle_);
    }
    DlHandleGuard(const DlHandleGuard &) = delete;
    DlHandleGuard &operator=(const DlHandleGuard &) = delete;
    void *release() {
        void *handle = handle_;
        handle_ = nullptr;
        return handle;
    }

private:
    void *handle_;
};

void bind_host_log_state(void *handle, const char *module_name) {
    const char *error = nullptr;
    if (simpler::log::bind_loaded_host_log_state(handle, HostLogger::get_instance().state(), &error) != 0) {
        throw std::runtime_error(
            std::string(module_name) + " failed to bind host-log state: " + (error != nullptr ? error : "unknown error")
        );
    }
}

/**
 * Hand the loaded module the process's device-fault monitor.
 *
 * The monitor and the trampoline the driver retains live in this module, which
 * the interpreter never unloads; a host runtime is opened `RTLD_LOCAL` and
 * `dlclose`d, so it can only hold a pointer. Binding is mandatory rather than
 * best-effort for the same reason the host-log binding is: every module built
 * from this source tree exports the setter, so a missing one means a stale
 * build, and a silently unbound runtime would report no device fault at all.
 */
void bind_device_fault_monitor(void *handle, const char *module_name) {
    const char *error = nullptr;
    if (bind_loaded_device_fault_monitor(handle, &error) != 0) {
        throw std::runtime_error(
            std::string(module_name) +
            " failed to bind the device-fault monitor: " + (error != nullptr ? error : "unknown error")
        );
    }
}

void load_sim_context(const std::string &path) {
    static std::mutex registry_mutex;
    // Raw handles keep simulator globals and pthread keys alive until process
    // exit; the registry container itself owns no dlclose responsibility.
    static std::unordered_map<std::string, void *> registry;

    std::scoped_lock lock(registry_mutex);
    if (registry.find(path) != registry.end()) return;

    dlerror();
    void *handle = dlopen(path.c_str(), RTLD_NOW | RTLD_GLOBAL);
    if (handle == nullptr) {
        const char *error = dlerror();
        throw std::runtime_error(
            std::string("dlopen sim context failed: ") + (error != nullptr ? error : "unknown error")
        );
    }
    DlHandleGuard guard(handle);
    bind_host_log_state(handle, "sim context");
    registry.emplace(path, handle);
    (void)guard.release();
}

uint64_t next_environment_incarnation() {
    static std::atomic<uint64_t> incarnation{0};
    uint64_t current = incarnation.load(std::memory_order_relaxed);
    while (current != std::numeric_limits<uint64_t>::max()) {
        if (incarnation.compare_exchange_weak(current, current + 1, std::memory_order_relaxed)) {
            return current + 1;
        }
    }
    throw std::overflow_error("execution environment identity space is exhausted");
}

void claim_device_owner(const ChipWorker::ExecutionEnvironment &environment) {
    if (!simpler::worker::resident_device_execution_owners().claim(environment)) {
        throw std::runtime_error(
            "device " + std::to_string(environment.device_id) +
            " already has an execution Worker in this process; confirmed cleanup is required before initializing "
            "another"
        );
    }
}

void release_device_owner(const ChipWorker::ExecutionEnvironment &environment) {
    simpler::worker::resident_device_execution_owners().release(environment);
}

uint64_t next_native_run_epoch() {
    static std::atomic<uint64_t> epoch{0};
    uint64_t current = epoch.load(std::memory_order_relaxed);
    while (current != std::numeric_limits<uint64_t>::max()) {
        if (epoch.compare_exchange_weak(current, current + 1, std::memory_order_relaxed)) {
            return current + 1;
        }
    }
    throw std::overflow_error("native-run epoch space is exhausted");
}

std::string format_native_run_identity(const ChipWorkerNativeRun &run) {
    return "(run_id=" + std::to_string(run.run_id) + " slot=" + std::to_string(run.slot_id) +
           " generation=" + std::to_string(run.generation) + " dispatch_id=" + std::to_string(run.dispatch_id) +
           " run_epoch=" + std::to_string(run.run_epoch) + ")";
}

std::string format_device_address(uint64_t addr) {
    std::ostringstream os;
    os << "0x" << std::hex << addr;
    return os.str();
}

std::exception_ptr native_poll_failure(
    const char *operation, int rc, const ChipWorkerNativeRun &run, const SimplerNativeRunState &state = {}
) {
    if (state.verdict_code != 0) rc = state.verdict_code;
    const auto message =
        std::string(operation) + " failed with code " + std::to_string(rc) + " " + format_native_run_identity(run);
    if (state.verdict_code != 0 && state.verdict_origin != SIMPLER_RUN_VERDICT_NONE)
        return std::make_exception_ptr(
            NativeRunVerdictError(rc, static_cast<SimplerRunVerdictOrigin>(state.verdict_origin), message)
        );
    if (rc == SIMPLER_NATIVE_RUN_POLL_ERROR) return std::make_exception_ptr(NativeRunObservationPollError(message));
    return std::make_exception_ptr(std::runtime_error(message));
}

bool run_context_refused(const SimplerNativeRunState &state) noexcept { return state.context_refusal_code != 0; }

void check_run_context(const SimplerNativeRunState &state) {
    if (run_context_refused(state))
        throw ExecutionContextRefused(
            "execution context refused with code " + std::to_string(state.context_refusal_code)
        );
}

std::vector<uint8_t> read_binary_file(const std::string &path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        throw std::runtime_error("Failed to open binary file: " + path);
    }
    auto size = f.tellg();
    if (size < 0) {
        throw std::runtime_error("Failed to determine size of binary file: " + path);
    }
    std::vector<uint8_t> buf(static_cast<size_t>(size));
    f.seekg(0);
    if (size > 0 && !f.read(reinterpret_cast<char *>(buf.data()), size)) {
        throw std::runtime_error("Failed to read binary file: " + path);
    }
    return buf;
}

}  // namespace

ChipWorker::RuntimeStorage::RuntimeStorage(size_t size, size_t alignment, std::shared_ptr<RuntimeModule> module) :
    alignment_(alignment),
    module_(std::move(module)) {
    void *storage = nullptr;
    if (posix_memalign(&storage, alignment, size) != 0) {
        throw std::bad_alloc();
    }
    std::memset(storage, 0, size);
    data_ = storage;
    size_ = size;
}

ChipWorker::RuntimeStorage::~RuntimeStorage() { std::free(data_); }

ChipWorker::RuntimeStorage::RuntimeStorage(RuntimeStorage &&other) noexcept :
    data_(other.data_),
    size_(other.size_),
    alignment_(other.alignment_),
    module_(std::move(other.module_)) {
    other.data_ = nullptr;
}

ChipWorker::RuntimeStorage &ChipWorker::RuntimeStorage::operator=(RuntimeStorage &&other) noexcept {
    if (this == &other) return *this;
    std::free(data_);
    data_ = other.data_;
    size_ = other.size_;
    alignment_ = other.alignment_;
    module_ = std::move(other.module_);
    other.data_ = nullptr;
    return *this;
}

void ChipWorker::RuntimeStorage::abandon() noexcept {
    if (module_ != nullptr) module_->retain_until_process_exit();
    data_ = nullptr;
    size_ = 0;
}

std::shared_ptr<ChipWorker> ChipWorker::for_device_group(std::string directory, std::vector<int32_t> device_ids) {
    auto worker = std::make_shared<ChipWorker>();
    worker->device_group_ = DeviceGroup{std::move(directory), std::move(device_ids)};
    return worker;
}

ChipWorker::~ChipWorker() {
    try {
        finalize();
    } catch (const std::exception &error) {
        std::fprintf(stderr, "ChipWorker::~ChipWorker: teardown failed: %s\n", error.what());
        abandon_after_failed_teardown(std::current_exception());
    } catch (...) {
        std::fprintf(stderr, "ChipWorker::~ChipWorker: teardown failed with an unknown error\n");
        abandon_after_failed_teardown(std::current_exception());
    }
}

void ChipWorker::init(
    const std::string &host_lib_path, const std::string &aicpu_path, const std::string &aicore_path,
    const std::string &dispatcher_path, int device_id, const CallConfig *prewarm_config, bool enable_sdma,
    const std::string &sim_context_path, const std::string &sdma_warmup_path, bool collect_across_runs,
    uint64_t workspace_budget_bytes, bool manage_workspace, uint32_t requested_pipeline_depth,
    std::optional<uint64_t> borrowed_context_generation
) {
    if (finalized_) {
        throw std::runtime_error("ChipWorker already finalized; cannot reinitialize");
    }
    if (initialized_) {
        throw std::runtime_error("ChipWorker already initialized; runtime cannot be changed");
    }
    if (device_id < 0) {
        throw std::runtime_error("ChipWorker::init requires a non-negative device_id");
    }
    if (device_ctx_ != nullptr) {
        throw std::runtime_error("ChipWorker initialization requires finalize after an incomplete rollback");
    }
    if (borrowed_context_generation.has_value()) {
        if (*borrowed_context_generation == 0)
            throw std::invalid_argument("borrowed context generation must be nonzero");
        if (enable_sdma || !sim_context_path.empty() || !sdma_warmup_path.empty()) {
            throw std::invalid_argument("borrowed initialization does not support SDMA or simulator options");
        }
    }
    pipeline_contract_ = {PTO_PIPELINE_CONTRACT_ABI_VERSION, 0, 1, {}};

    if (!sim_context_path.empty()) {
        load_sim_context(sim_context_path);
    }

    auto module = std::make_shared<RuntimeModule>(host_lib_path.c_str());
    void *handle = module->handle();
    // Uncommitted symbols and storage are cleared before the local module owner exits.
    auto rollback_binding = RAIIScopeGuard([&] {
        if (runtime_module_ == nullptr) clear_runtime_binding();
    });
    bind_host_log_state(handle, "host runtime");
    bind_device_fault_monitor(handle, "host runtime");

    GetPipelineContractFn get_pipeline_contract_fn = nullptr;
    KernelSupportedFn kernel_supported_fn = nullptr;
    KernelInitFn kernel_init_fn = nullptr;
    KernelPrepareCallableFn kernel_prepare_callable_fn = nullptr;
    KernelLaunchFn kernel_launch_fn = nullptr;
    decltype(&simpler_get_init_error_ctx) get_init_error = nullptr;
    decltype(&create_device_context) create_context = nullptr;
    decltype(&create_device_context_for_group) create_group_context = nullptr;
    try {
        if (device_group_) {
            create_group_context = module->required<decltype(create_group_context)>("create_device_context_for_group");
        } else {
            create_context = module->required<decltype(create_context)>("create_device_context");
        }
        destroy_device_context_fn_ = module->required<DestroyDeviceContextFn>("destroy_device_context");
        device_malloc_ctx_fn_ = module->required<DeviceMallocCtxFn>("device_malloc_ctx");
        device_free_ctx_fn_ = module->required<DeviceFreeCtxFn>("device_free_ctx");
        device_free_caller_buffer_ctx_fn_ =
            module->required<DeviceFreeCallerBufferCtxFn>("device_free_caller_buffer_ctx");
        device_borrow_caller_buffers_ctx_fn_ =
            module->required<DeviceBorrowCallerBuffersCtxFn>("device_borrow_caller_buffers_ctx");
        device_release_caller_buffers_ctx_fn_ =
            module->required<DeviceReleaseCallerBuffersCtxFn>("device_release_caller_buffers_ctx");
        device_retain_caller_buffers_retryable_ctx_fn_ =
            module->optional<DeviceRetainCallerBuffersRetryableCtxFn>("device_retain_caller_buffers_retryable_ctx");
        device_settle_retained_caller_buffers_ctx_fn_ =
            module->optional<DeviceSettleRetainedCallerBuffersCtxFn>("device_settle_retained_caller_buffers_ctx");
        device_committed_memory_fn_ = module->required<GetCommittedDeviceMemoryFn>("committed_device_memory_ctx");
        device_memory_info_fn_ = module->required<GetDeviceMemoryInfoFn>("device_memory_info_ctx");
        get_fixed_memory_window_fn_ = module->optional<GetFixedMemoryWindowFn>("get_fixed_memory_window_ctx");
        copy_to_device_ctx_fn_ = module->required<CopyToDeviceCtxFn>("copy_to_device_ctx");
        copy_from_device_ctx_fn_ = module->required<CopyFromDeviceCtxFn>("copy_from_device_ctx");
        get_runtime_size_fn_ = module->required<GetRuntimeSizeFn>("get_runtime_size");
        get_runtime_alignment_fn_ = module->required<GetRuntimeAlignmentFn>("get_runtime_alignment");
        simpler_init_fn_ = module->required<SimplerInitFn>("simpler_init");
        get_init_error = module->required<decltype(&simpler_get_init_error_ctx)>("simpler_get_init_error_ctx");
        register_callable_fn_ = module->required<SimplerRegisterCallableFn>("simpler_register_callable");
        // Optional: a runtime built before versioned registration exports
        // nothing, and a null pointer is the refusal.
        register_callable_v2_fn_ = module->optional<SimplerRegisterCallableV2Fn>("simpler_register_callable_v2");
        run_fn_ = module->required<SimplerRunFn>("simpler_run");
        prepare_caller_run_fn_ = module->optional<SimplerPrepareRunFn>("simpler_prepare_caller_run");
        prepare_run_fn_ = module->required<SimplerPrepareRunFn>("simpler_prepare_run");
        launch_run_fn_ = module->required<SimplerNativeRunFn>("simpler_launch_run");
        validate_execution_context_fn_ =
            module->optional<ValidateExecutionContextFn>("simpler_validate_execution_context");
        // Older runtime modules have neither entry; ordinary submissions need neither.
        validate_caller_stream_fn_ = module->optional<ValidateCallerStreamFn>("simpler_validate_caller_stream");
        launch_run_on_stream_fn_ = module->optional<CallerStreamLaunchFn>("simpler_launch_run_on_stream");
        submit_run_on_stream_fn_ = module->optional<CallerStreamSubmitFn>("simpler_submit_run_on_stream");
        launch_run_joined_fn_ = module->required<SimplerJoinedLaunchFn>("simpler_launch_run_joined");
        poll_run_fn_ = module->required<SimplerNativeRunFn>("simpler_poll_run");
        inspect_run_state_fn_ = module->optional<decltype(inspect_run_state_fn_)>("simpler_inspect_run_state");
        query_run_completion_fn_ = module->optional<SimplerNativeRunFn>("simpler_query_run_completion");
        peer_cancel_fn_ = module->optional<decltype(&simpler_bind_peer_cancel)>("simpler_bind_peer_cancel");
        wait_run_fn_ = module->required<SimplerNativeRunFn>("simpler_wait_run");
        wait_run_completion_fn_ = module->required<SimplerNativeRunFn>("simpler_wait_run_completion");
        collect_run_verdict_fn_ = module->optional<decltype(collect_run_verdict_fn_)>("simpler_collect_run_verdict");
        progress_run_observation_fn_ =
            module->required<decltype(progress_run_observation_fn_)>("simpler_progress_run_observation");
        finalize_run_fn_ = module->required<SimplerFinalizeRunFn>("simpler_finalize_run_with_delivery");
        retry_finalize_run_fn_ = module->optional<decltype(retry_finalize_run_fn_)>("simpler_retry_finalize_run");
        // A backend without stream observation cannot accept this private owner
        // transfer. It never falls back to ordinary strong finalization.
        transfer_completed_run_fn_ = module->optional<SimplerNativeRunFn>("simpler_transfer_completed_kernel_run");
        observe_framework_submissions_fn_ =
            module->optional<ObserveFrameworkSubmissionsFn>("simpler_observe_framework_submissions");
        acl_capture_info_fn_ = module->optional<AclCaptureInfoFn>("aclmdlRICaptureGetInfo");
        acl_model_destroy_register_fn_ = module->optional<AclModelDestroyRegisterFn>("aclmdlRIDestroyRegisterCallback");
        // Absent on every simulated and stand-in module by construction, so a
        // null here is a fact about the backend rather than a stale build. The
        // caller reports it.
        probe_run_retention_fn_ = module->optional<SimplerProbeRunRetentionFn>("simpler_probe_run_retention");
        // Optional for the same reason: a module that records no teardown does
        // not export this, and a null is that fact rather than a stale build.
        get_teardown_report_fn_ = module->optional<GetTeardownReportFn>("get_teardown_report");
        // Cross-run collection entry points. Resolved by name rather than added
        // to `simpler_init`'s signature, which every runtime module must match
        // exactly; a module built without them simply cannot retain runs.
        //
        // Two names, because this one is the only symbol here that was renamed
        // after it shipped: the canonical spelling first, then the one it
        // shipped under, so a module from either build is usable.
        set_retain_runs_fn_ = module->optional<SimplerSetRetainRunsFn>("simpler_set_retain_runs_ctx");
        if (set_retain_runs_fn_ == nullptr) {
            set_retain_runs_fn_ = module->optional<SimplerSetRetainRunsFn>("simpler_set_dfx_session_ctx");
        }
        set_workspace_budget_fn_ = module->optional<SimplerSetWorkspaceBudgetFn>("simpler_set_workspace_budget_ctx");
        // Automatic admission, resolved by name for the same reason as the
        // entries above: a module built without them cannot size itself, and a
        // caller that never asks for it never looks for them.
        enable_automatic_admission_fn_ =
            module->optional<SimplerEnableAutomaticAdmissionFn>("simpler_enable_automatic_admission_ctx");
        admissible_run_resource_sets_fn_ =
            module->optional<SimplerAdmissibleRunResourceSetsFn>("simpler_admissible_run_resource_sets_ctx");
        abort_run_plan_fn_ = module->optional<SimplerAbortRunPlanFn>("simpler_abort_run_plan_ctx");
        enable_workspace_management_fn_ =
            module->optional<SimplerEnableWorkspaceManagementFn>("simpler_enable_workspace_management_ctx");
        get_workspace_report_fn_ = module->optional<SimplerGetWorkspaceReportFn>("simpler_get_workspace_report_ctx");
        flush_diagnostics_fn_ = module->optional<SimplerFlushDiagnosticsFn>("simpler_flush_diagnostics_ctx");
        supports_concurrent_native_prepare_fn_ =
            module->required<SupportsConcurrentNativePrepareFn>("supports_concurrent_native_prepare_ctx");
        supports_joined_native_launch_fn_ =
            module->required<SupportsConcurrentNativePrepareFn>("supports_joined_native_launch_ctx");
        // Optional: a runtime built before the diagnostic join exports no
        // such symbol, and a null pointer is the refusal.
        supports_joined_diagnostic_launch_fn_ =
            module->optional<SupportsJoinedDiagnosticLaunchFn>("supports_joined_diagnostic_launch_ctx");
        // Optional on the same terms. A runtime exporting none of the three
        // leaves a blocked admission with nothing to park on, which is the
        // behaviour before this bridge existed: the caller re-asks next pass.
        credit_generation_fn_ = module->optional<CreditGenerationFn>("simpler_diagnostic_credit_generation_ctx");
        credit_wait_fn_ = module->optional<CreditWaitFn>("simpler_wait_diagnostic_credit_ctx");
        credit_cancel_fn_ = module->optional<CreditCancelFn>("simpler_cancel_diagnostic_credit_waits_ctx");
        // Optional for the same reason: a runtime built before the retained
        // capacity grant exports nothing, and a null pointer is the refusal.
        set_retained_epoch_limit_fn_ =
            module->optional<SimplerSetRetainedEpochLimitFn>("simpler_set_retained_epoch_limit_ctx");
        // Optional on the same terms: a module built before per-run resources
        // were sized by the grant exports nothing and keeps its own sizing.
        set_run_resource_grant_fn_ =
            module->optional<SimplerSetRunResourceGrantFn>("simpler_set_run_resource_grant_ctx");
        get_arena_bank_gm_heap_base_fn_ = module->required<GetArenaBankGmHeapBaseFn>("get_arena_bank_gm_heap_base_ctx");
        get_retained_temp_addr_fn_ = module->required<GetRetainedTempAddrFn>("get_retained_temp_addr_ctx");
        get_pipeline_contract_fn = module->required<GetPipelineContractFn>("get_pipeline_contract");
        unregister_callable_fn_ = module->required<SimplerUnregisterCallableFn>("simpler_unregister_callable");
        get_aicpu_dlopen_count_fn_ = module->required<GetAicpuDlopenCountFn>("get_aicpu_dlopen_count");
        get_host_dlopen_count_fn_ = module->required<GetAicpuDlopenCountFn>("get_host_dlopen_count");
        get_run_stream_set_create_count_fn_ =
            module->required<GetAicpuDlopenCountFn>("get_run_stream_set_create_count");
        // Optional: only the a5 host_build_graph module records a scheduler
        // selection, so a null here is a fact about the backend.
        get_last_scheduler_runtime_mode_fn_ =
            module->optional<GetLastSchedulerRuntimeModeFn>("get_last_scheduler_runtime_mode");
        get_scheduler_mode_publish_count_fn_ =
            module->optional<GetAicpuDlopenCountFn>("get_scheduler_mode_publish_count");
        finalize_device_fn_ = module->required<FinalizeDeviceFn>("finalize_device");
        if (sim_context_path.empty()) {
            execution_environment_releasable_fn_ =
                module->required<ExecutionEnvironmentReleasableFn>("simpler_execution_environment_releasable_ctx");
        }
        // ACL lifecycle + comm_* + the required kernel-mode entries are part of
        // the uniform host_runtime.so ABI. Every platform runtime exports all of
        // them — a runtime without a real backend (today: a5 for comm) ships
        // not-supported stubs rather than omitting the symbols, so these groups
        // resolve unconditionally and never half-load. The versioned
        // registration entries below are optional on purpose.
        //
        // simpler_kernel_mode_supported does not answer which runtime has a
        // kernel backend: it answers whether kernel-mode launches are
        // available, and stays zero while simpler_kernel_mode_launch is a
        // rejecting stub — so it is zero on a runtime that can already
        // establish a kernel context. The runtime-capability question is
        // answered by simpler_kernel_mode_init, which refuses with
        // PTO_RUNTIME_ERR_UNSUPPORTED and establishes nothing when its runtime
        // cannot size kernel resources. Neither gates symbol resolution.
        ensure_acl_ready_fn_ = module->required<EnsureAclReadyFn>("ensure_acl_ready_ctx");
        create_comm_stream_fn_ = module->required<CreateCommStreamFn>("create_comm_stream_ctx");
        destroy_comm_stream_fn_ = module->required<DestroyCommStreamFn>("destroy_comm_stream_ctx");
        comm_init_fn_ = module->required<CommInitFn>("comm_init");
        bind_urma_comm_fn_ = module->optional<BindUrmaCommFn>("bind_urma_comm_ctx");
        comm_alloc_windows_fn_ = module->required<CommAllocWindowsFn>("comm_alloc_windows");
        comm_get_local_window_base_fn_ = module->required<CommGetLocalWindowBaseFn>("comm_get_local_window_base");
        comm_get_window_size_fn_ = module->required<CommGetWindowSizeFn>("comm_get_window_size");
        comm_derive_context_fn_ = module->required<CommDeriveContextFn>("comm_derive_context");
        device_register_domain_owner_ctx_fn_ =
            module->optional<DeviceRegisterDomainOwnerCtxFn>("device_register_domain_owner_ctx");
        device_domain_owner_registered_ctx_fn_ =
            module->optional<DeviceDomainOwnerRegisteredCtxFn>("device_domain_owner_registered_ctx");
        device_begin_domain_release_ctx_fn_ =
            module->optional<DeviceBeginDomainReleaseCtxFn>("device_begin_domain_release_ctx");
        device_finish_domain_release_ctx_fn_ =
            module->optional<DeviceFinishDomainReleaseCtxFn>("device_finish_domain_release_ctx");
        device_begin_domain_session_release_ctx_fn_ =
            module->optional<DeviceBeginDomainSessionReleaseCtxFn>("device_begin_domain_session_release_ctx");
        device_finish_domain_session_release_ctx_fn_ =
            module->optional<DeviceFinishDomainSessionReleaseCtxFn>("device_finish_domain_session_release_ctx");
        const unsigned domain_owner_symbols =
            static_cast<unsigned>(device_register_domain_owner_ctx_fn_ != nullptr) +
            static_cast<unsigned>(device_domain_owner_registered_ctx_fn_ != nullptr) +
            static_cast<unsigned>(device_begin_domain_release_ctx_fn_ != nullptr) +
            static_cast<unsigned>(device_finish_domain_release_ctx_fn_ != nullptr) +
            static_cast<unsigned>(device_begin_domain_session_release_ctx_fn_ != nullptr) +
            static_cast<unsigned>(device_finish_domain_session_release_ctx_fn_ != nullptr);
        if (domain_owner_symbols != 0) {
            if (domain_owner_symbols != 6) {
                throw std::runtime_error("runtime exports an incomplete native domain owner capability");
            }
            // The shared communication backend can export this query even when the device has no owner registry.
            comm_query_domain_allocation_fn_ =
                module->required<CommQueryDomainAllocationFn>("comm_query_domain_allocation");
        }
        comm_alloc_domain_windows_fn_ = module->required<CommAllocDomainWindowsFn>("comm_alloc_domain_windows");
        comm_alloc_host_domain_windows_fn_ =
            module->optional<CommAllocHostDomainWindowsFn>("comm_alloc_host_domain_windows");
        comm_release_domain_windows_fn_ = module->required<CommReleaseDomainWindowsFn>("comm_release_domain_windows");
        comm_abort_domain_windows_fn_ = module->required<CommReleaseDomainWindowsFn>("comm_abort_domain_windows");
        comm_defer_domain_release_vote_fn_ =
            module->optional<CommReleaseDomainWindowsFn>("comm_defer_domain_release_vote");
        comm_register_domain_ccu_fn_ = module->optional<CommRegisterDomainCcuFn>("comm_register_domain_ccu");
        comm_prepare_ccu_run_set_fn_ = module->optional<CommPrepareCcuRunSetFn>("comm_prepare_ccu_run_set");
        comm_control_ccu_run_set_fn_ = module->optional<CommControlCcuRunSetFn>("comm_control_ccu_run_set");
        comm_release_ccu_registration_fn_ =
            module->optional<CommReleaseCcuRegistrationFn>("comm_release_ccu_registration");
        comm_register_ccu_callable_fn_ = module->optional<CommRegisterCcuCallableFn>("comm_register_ccu_callable");
        comm_prepare_ccu_run_fn_ = module->optional<CommPrepareCcuRunFn>("comm_prepare_ccu_run");
        comm_control_ccu_run_fn_ = module->optional<CommControlCcuRunFn>("comm_control_ccu_run");
        comm_global_domain_prepare_fn_ = module->required<CommGlobalDomainPrepareFn>("comm_global_domain_prepare");
        comm_global_domain_import_fn_ = module->required<CommGlobalDomainImportFn>("comm_global_domain_import");
        comm_global_domain_release_fn_ = module->required<CommGlobalDomainReleaseFn>("comm_global_domain_release");
        comm_global_domain_unmap_fn_ = module->required<CommGlobalDomainReleaseFn>("comm_global_domain_unmap");
        comm_barrier_fn_ = module->required<CommBarrierFn>("comm_barrier");
        comm_destroy_fn_ = module->required<CommDestroyFn>("comm_destroy");
        comm_defer_destroy_vote_fn_ = module->optional<CommDestroyFn>("comm_defer_destroy_vote");
        comm_publish_cleanup_failure_fn_ =
            module->optional<CommPublishCleanupFailureFn>("comm_publish_cleanup_failure");
        kernel_supported_fn = module->required<KernelSupportedFn>("simpler_kernel_mode_supported");
        kernel_init_fn = module->required<KernelInitFn>("simpler_kernel_mode_init");
        kernel_prepare_callable_fn = module->required<KernelPrepareCallableFn>("simpler_kernel_mode_prepare_callable");
        kernel_launch_fn = module->required<KernelLaunchFn>("simpler_kernel_mode_launch");
    } catch (...) {
        throw;
    }

    if (borrowed_context_generation.has_value() &&
        (validate_execution_context_fn_ == nullptr || validate_caller_stream_fn_ == nullptr ||
         launch_run_on_stream_fn_ == nullptr)) {
        throw std::runtime_error("borrowed initialization requires native caller ordering and context validation");
    }

    const auto requires_aicpu_executor = module->optional<int (*)()>("requires_aicpu_executor");
    const bool requires_aicpu = !requires_aicpu_executor || requires_aicpu_executor() != 0;

    const PipelineContract *contract = get_pipeline_contract_fn();
    if (!is_valid_pipeline_contract(contract) || !has_serviceable_arena_topology(*contract) ||
        !has_serviceable_stream_topology(*contract, requires_aicpu)) {
        throw std::runtime_error("host runtime returned a PipelineContract this build cannot accept");
    }
    PipelineContract resolved_contract = *contract;
    // The runtime publishes what it *supports*; this decides how much of it this
    // context uses. A caller that asked for nothing gets the standing default
    // rather than the maximum, so raising a runtime's published support moves no
    // existing route's capacity or footprint. Granted here, before any per-slot
    // storage is built or prewarmed, because nothing downstream re-derives it and
    // no caller can resize these pools once they exist.
    const uint32_t wanted = requested_pipeline_depth != 0 ? requested_pipeline_depth : kDefaultRunResourceSets;
    if (wanted < resolved_contract.pipeline_depth) {
        resolved_contract.pipeline_depth = wanted;
    }
    // The generation filter is sized by the grant for the same reason the run
    // storage below is: a set exists because a run can hold it.
    pipeline_generations_.resize(resolved_contract.pipeline_depth);

    const uint64_t incarnation = next_environment_incarnation();
    const ExecutionEnvironment environment{
        static_cast<uint64_t>(getpid()), incarnation, borrowed_context_generation.value_or(incarnation), device_id,
        borrowed_context_generation.has_value()
    };
    if (sim_context_path.empty()) {
        claim_device_owner(environment);
        device_owner_reserved_ = true;
    }
    execution_environment_ = environment;
    if (device_group_) {
        device_ctx_ = create_group_context(
            device_group_->directory.c_str(), device_group_->device_ids.data(), device_group_->device_ids.size(),
            device_id
        );
        if (!device_ctx_) throw std::runtime_error("create_device_context_for_group returned null");
    } else {
        device_ctx_ = create_context();
        if (!device_ctx_) throw std::runtime_error("create_device_context returned null");
    }

    try {
        // The grant reaches the runtime before anything can name a set, so every
        // per-run resource behind the ABI is built to the count this context
        // actually uses. A module that exports no such entry keeps its own
        // sizing and is held to it by the slot bound every prepare checks.
        if (set_run_resource_grant_fn_ != nullptr) {
            const int grant_rc = set_run_resource_grant_fn_(device_ctx_, resolved_contract.pipeline_depth);
            if (grant_rc != 0) {
                throw std::runtime_error(
                    "host runtime refused a grant of " + std::to_string(resolved_contract.pipeline_depth) +
                    " run-resource set(s) with code " + std::to_string(grant_rc)
                );
            }
        }
        // One idle carrier per execution slot is cached. A live call owns its
        // carrier through observation/finalize; reuse of its retired execution
        // slot can allocate another carrier using the same opaque size/alignment.
        // RUNTIME_IMAGE classifies device storage, not this host allocation.
        const size_t runtime_size = get_runtime_size_fn_();
        const size_t runtime_alignment = get_runtime_alignment_fn_();
        if (runtime_size < sizeof(uint64_t) || runtime_alignment < sizeof(void *) ||
            (runtime_alignment & (runtime_alignment - 1)) != 0) {
            throw std::runtime_error("host runtime returned unsupported native-run storage size/alignment");
        }
        std::vector<RuntimeStorage> runtime_bufs;
        runtime_bufs.reserve(resolved_contract.pipeline_depth);
        for (uint32_t slot = 0; slot < resolved_contract.pipeline_depth; ++slot) {
            runtime_bufs.emplace_back(runtime_size, runtime_alignment, module);
        }
        runtime_bufs_.swap(runtime_bufs);
    } catch (...) {
        if (device_owner_reserved_ && execution_environment_releasable_fn_(device_ctx_) != 1) {
            runtime_module_ = module;
            device_id_ = device_id;
            try {
                throw;
            } catch (const std::exception &error) {
                throw std::runtime_error(
                    std::string(error.what()) +
                    "; ChipWorker initialization rollback could not prove cleanup; keeping the context and host "
                    "runtime loaded; finalize is required"
                );
            }
        }
        destroy_device_context_fn_(device_ctx_);
        device_ctx_ = nullptr;
        throw;
    }

    // Cold-path init attaches an owned device or adopts the caller's current
    // RTS context. Both paths retain executor binaries on the runner; later
    // operations attach or validate their calling thread against that binding.
    // Only owned init provisions the optional SDMA workspaces and log level.
    //
    // read_binary_file may throw — defer the dlsym/dlclose rollback to the
    // catch block so the buffers and any partially-resolved handle are torn
    // down symmetrically.
    bool borrowed_init_attempted = false;
    bool program_init_attempted = false;
    int init_rc = 0;
    std::string init_error_detail;
    try {
        std::vector<uint8_t> aicpu_bytes;
        if (requires_aicpu) {
            aicpu_bytes = read_binary_file(aicpu_path);
        } else if (!aicpu_path.empty()) {
            throw std::invalid_argument("runtime does not accept an AICPU binary");
        }
        std::vector<uint8_t> aicore_bytes = read_binary_file(aicore_path);
        // dispatcher_path is empty on sim (no dispatcher) and on tests that
        // exercise _ChipWorker.init directly without a RuntimeBinaries.
        // simpler_init treats a null/empty buffer as "no dispatcher" — onboard
        // ensure_aicpu_runtime_registered raises with a clear message if the bootstrap
        // is actually attempted, sim ignores it entirely.
        std::vector<uint8_t> dispatcher_bytes;
        if (!dispatcher_path.empty()) {
            dispatcher_bytes = read_binary_file(dispatcher_path);
        }
        const uint8_t *dispatcher_ptr = dispatcher_bytes.empty() ? nullptr : dispatcher_bytes.data();
        // The warmup ELF rides simpler_init because it warms the workspace that
        // init provisions. Absent on arches that build no such ELF and on tests
        // driving _ChipWorker.init directly; the platform then skips the warmup
        // and the first TPREFETCH_ASYNC pays the cold control path instead. Read
        // only when the Worker opted in, so a stale path on a non-SDMA Worker is
        // never touched.
        std::vector<uint8_t> warmup_bytes;
        if (enable_sdma && !sdma_warmup_path.empty()) {
            warmup_bytes = read_binary_file(sdma_warmup_path);
        }
        const uint8_t *warmup_ptr = warmup_bytes.empty() ? nullptr : warmup_bytes.data();
        // `prewarm_config` (fork-constant, COW-delivered) rides simpler_init: the
        // platform builds + caches the prebuilt runtime-arena for its ring sizing
        // right after the device comes up. Null => no prewarm.
        // Latched before the first run so the collector's lazy initialize()
        // sees it; a module without the symbol reports the refusal rather than
        // silently running without retaining anything.
        if (collect_across_runs) {
            if (set_retain_runs_fn_ == nullptr) {
                throw std::runtime_error("ChipWorker::init: this runtime module cannot retain runs across boundaries");
            }
            if (set_retain_runs_fn_(device_ctx_, 1) != 0) {
                throw std::runtime_error("ChipWorker::init: retaining runs across boundaries could not be enabled");
            }
            // How many runs this Worker could ever have open at once: its own
            // launch budget and the resource sets this context was actually
            // granted, never the request and never a host-build constant --
            // the runtime is loaded, so only it knows its device bound.
            //
            // A depth below two asks for nothing: that is L2's shape, whose
            // launch budget is one, and it keeps the shipped capacity without
            // being asked about separately. Only a success return records the
            // grant; absence or refusal leaves this Worker exactly as a module
            // without the entry leaves it.
            const uint32_t depth =
                launch_depth_ < resolved_contract.pipeline_depth ? launch_depth_ : resolved_contract.pipeline_depth;
            if (depth > simpler::dfx::runs::kMaxOpenEpochs && set_retained_epoch_limit_fn_ != nullptr &&
                set_retained_epoch_limit_fn_(device_ctx_, static_cast<int32_t>(depth)) == 0) {
                retained_epoch_limit_granted_ = depth;
            }
        }
        // Onboard init installs workspace ownership for both owned and borrowed
        // contexts. A finite limit is staged before either init entry runs.
        // Simulator backends manage no device workspace. `manage_workspace` is
        // a compatibility argument and does not select ownership policy.
        const bool simulated = !sim_context_path.empty();
        (void)manage_workspace;
        if (!simulated) {
            if (workspace_budget_bytes != 0) {
                if (set_workspace_budget_fn_ == nullptr) {
                    throw std::runtime_error("ChipWorker::init: this runtime module has no workspace budget support");
                }
                if (set_workspace_budget_fn_(device_ctx_, workspace_budget_bytes) != 0) {
                    throw std::runtime_error("ChipWorker::init: workspace budget could not be enabled");
                }
                workspace_limit_latched_ = true;
            }
            // A module that manages the four regions is one that can report on
            // them, and that accessor is what `workspace_report` needs to tell
            // "not managed" from "managed but unreadable". Its absence is the
            // only way a non-sim module can be unmanaged here.
            workspace_managed_ = get_workspace_report_fn_ != nullptr;
        } else if (workspace_budget_bytes != 0) {
            throw std::runtime_error("ChipWorker::init: a workspace budget is not supported on a simulated backend");
        }
        if (borrowed_context_generation.has_value()) {
            const CallConfig default_config{};
            borrowed_init_attempted = true;
            init_rc = kernel_init_fn(
                device_ctx_, device_id, aicpu_bytes.data(), aicpu_bytes.size(), aicore_bytes.data(),
                aicore_bytes.size(), dispatcher_ptr, dispatcher_bytes.size(),
                prewarm_config != nullptr ? prewarm_config : &default_config, *borrowed_context_generation
            );
            // UNSUPPORTED establishes no resource owner and owes no close.
            if (init_rc == PTO_RUNTIME_ERR_UNSUPPORTED) borrowed_init_attempted = false;
        } else {
            program_init_attempted = !simulated;
            init_rc = simpler_init_fn_(
                device_ctx_, device_id, aicpu_bytes.data(), aicpu_bytes.size(), aicore_bytes.data(),
                aicore_bytes.size(), dispatcher_ptr, dispatcher_bytes.size(), prewarm_config, enable_sdma ? 1 : 0,
                warmup_ptr, warmup_bytes.size()
            );
        }
        if (init_rc != 0) {
            std::string error =
                std::string(borrowed_context_generation.has_value() ? "borrowed init" : "simpler_init") +
                " failed with code " + std::to_string(init_rc);
            if (const char *detail = get_init_error(device_ctx_); detail != nullptr && detail[0] != '\0') {
                init_error_detail = detail;
                error += ": ";
                error += init_error_detail;
            }
            throw std::runtime_error(error);
        }
    } catch (...) {
        // Onboard init can leave device resources behind on failure. Only a
        // successful explicit close proves this device reservation is retired.
        if (borrowed_init_attempted || program_init_attempted) {
            const int close_rc = finalize_device_fn_(device_ctx_);
            if (close_rc != 0 || execution_environment_releasable_fn_(device_ctx_) != 1) {
                runtime_module_ = module;
                device_id_ = device_id;
                std::string error =
                    std::string(borrowed_init_attempted ? "ChipWorker borrowed init" : "ChipWorker init") +
                    " failed with code " + std::to_string(init_rc) + "; rollback failed (" + std::to_string(close_rc) +
                    "); cleanup is unproven; keeping the context and host runtime loaded; finalize is required";
                if (!init_error_detail.empty()) {
                    error += "; ";
                    error += init_error_detail;
                }
                throw std::runtime_error(error);
            }
        }
        // A failed sim attach must not release a sibling's virtual context.
        destroy_device_context_fn_(device_ctx_);
        device_ctx_ = nullptr;
        clear_runtime_binding();
        throw;
    }

    runtime_module_ = module;
    quiesce_host_uses_fn_ = module->optional<decltype(quiesce_host_uses_fn_)>("quiesce_host_uses_ctx");
    kernel_supported_fn_ = kernel_supported_fn;
    kernel_init_fn_ = kernel_init_fn;
    kernel_prepare_callable_fn_ = kernel_prepare_callable_fn;
    kernel_launch_fn_ = kernel_launch_fn;
    device_id_ = device_id;
    // Published only once the runtime is up: the rollback paths above leave the
    // default K=1 contract in place, so a failed init never reports the counts
    // of a runtime this worker is not bound to.
    pipeline_contract_ = resolved_contract;
    native_runs_closing_ = false;
    worker_sdma_enabled_ = enable_sdma;
    initialized_ = true;

    run_lane_ = std::make_unique<ChipRunLane>(*this);
}

void ChipWorker::capture_teardown_report_noexcept() noexcept {
    if (teardown_report_captured_ || get_teardown_report_fn_ == nullptr || device_ctx_ == nullptr) return;
    SimplerTeardownReport report{};
    int rc = PTO_RUNTIME_ERR_INTERNAL;
    try {
        rc = get_teardown_report_fn_(device_ctx_, &report, sizeof(report));
    } catch (...) {
        // Observation must never displace the teardown outcome the caller is
        // about to be told about, so a capture failure stays silent and leaves
        // the record absent.
        return;
    }
    if (rc != 0 || report.schema != TEARDOWN_REPORT_SCHEMA) return;
    teardown_report_ = report;
    teardown_report_captured_ = true;
}

ChipWorker::WorkspaceReportStatus ChipWorker::workspace_report(SimplerWorkspaceReport *out) const noexcept {
    if (!workspace_managed_) return WorkspaceReportStatus::Disabled;
    if (out == nullptr || device_ctx_ == nullptr || get_workspace_report_fn_ == nullptr) {
        return WorkspaceReportStatus::Unavailable;
    }
    SimplerWorkspaceReport report{};
    int rc = PTO_RUNTIME_ERR_INTERNAL;
    try {
        rc = get_workspace_report_fn_(device_ctx_, &report, sizeof(report));
    } catch (...) {
        return WorkspaceReportStatus::Unavailable;
    }
    // An unrecognised schema is the whole record absent, not a partial read.
    if (rc != 0 || report.schema != WORKSPACE_REPORT_SCHEMA) return WorkspaceReportStatus::Unavailable;
    *out = report;
    return WorkspaceReportStatus::Available;
}

bool ChipWorker::teardown_report(SimplerTeardownReport *out) const {
    if (out == nullptr || !teardown_report_captured_) return false;
    *out = teardown_report_;
    return true;
}

std::exception_ptr ChipWorker::stop_and_cleanup_native_runs() {
    if (terminal_reclamation_fenced_)
        throw std::runtime_error("native resources are retained until terminal peer stop is confirmed");
    if (ccu_cleanup_unconfirmed_ || unconfirmed_ccu_run_count_ != 0) require_comm_cleanup_confirmed();
    std::exception_ptr lane_error;
    if (run_lane_ != nullptr) {
        run_lane_->stop_admission_for_close();
        try {
            run_lane_->close();
        } catch (...) {
            lane_error = std::current_exception();
        }
    }
    {
        std::unique_lock<std::mutex> lock(native_run_mu_);
        native_runs_closing_ = true;
        native_run_ops_done_.notify_all();
        native_run_ops_done_.wait(lock, [this] {
            return std::all_of(native_runs_.begin(), native_runs_.end(), [](const auto &item) {
                const NativeRunEntry &entry = *item.second;
                return entry.phase != NativeRunPhase::PREPARING && entry.ops_in_flight == 0 && !entry.finalize_reserved;
            });
        });
    }
    cleanup_native_runs_noexcept();
    if (run_lane_ != nullptr && !ccu_terminal_reclaimed_) {
        comm_reclamation_unconfirmed_ |= run_lane_->poisoned();
    }
    return lane_error;
}

bool ChipWorker::quiesce_host_uses() {
    validate_execution_process();
    if (!unstopped_ccu_runs_.empty()) throw std::runtime_error("CCU runs still require a confirmed stop");
    validate_execution_context();
    if (execution_environment_ && execution_environment_->borrowed)
        throw std::runtime_error("Host use recovery requires an owned execution context");
    if (host_uses_quiesced_) return unproven_native_run_count() != 0;
    const auto lane_error = stop_and_cleanup_native_runs();
    const size_t unproven = unproven_native_run_count();
    if (unproven != 0) {
        // Live communication threads cannot be retired by a device drain.
        comm_reclamation_unconfirmed_ = true;
        if (!comm_sessions_.empty() || !global_domain_ids_.empty() || exported_device_regions_live_)
            retain_unconfirmed_comm_cleanup();
        require_comm_cleanup_confirmed();
        if (device_ctx_ == nullptr || quiesce_host_uses_fn_ == nullptr)
            throw std::runtime_error("Host use recovery has no terminal device drain entry");
        const int rc = quiesce_host_uses_fn_(device_ctx_);
        if (rc != 0)
            throw std::runtime_error(
                "Host use recovery: device last use remains unproven (" + std::to_string(rc) + ")"
            );
        // The device is quiescent, but the C++ carrier lifetime is unknown.
        // Never re-enter it; the owner teardown retires its device resources.
        (void)abandon_unproven_native_run_storage();
    }
    if (run_lane_ != nullptr) {
        run_lane_->detach_after_failed_teardown(lane_error);
        if (unproven != 0) {
            (void)run_lane_.release();
        } else {
            run_lane_.reset();
        }
    }
    host_uses_quiesced_ = true;
    return unproven != 0;
}

void ChipWorker::finalize() {
    validate_execution_process();
    if (!unstopped_ccu_runs_.empty()) throw std::runtime_error("CCU runs still require a confirmed stop");
    validate_execution_context();
    auto lane_error = stop_and_cleanup_native_runs();
    const size_t unproven = unproven_native_run_count();
    if (unproven != 0) {
        // Raw storage and code remain live even if the C++ object lifetime is
        // unknown. Only the common owner close may end its device generation.
        (void)abandon_unproven_native_run_storage();
        comm_reclamation_unconfirmed_ = true;
        if (run_lane_ != nullptr) {
            if (lane_error == nullptr) {
                lane_error = std::make_exception_ptr(std::runtime_error("native close retained an unproved run"));
            }
            run_lane_->detach_after_failed_teardown(lane_error);
            (void)run_lane_.release();  // NOLINT(bugprone-unused-return-value): retain unproven device-use snapshots
        }
        if (device_ctx_ == nullptr || finalize_device_fn_ == nullptr || runtime_module_ == nullptr) {
            throw std::runtime_error("ChipWorker::finalize: native owners retained without an owner-close entry");
        }
    } else {
        if (run_lane_ != nullptr) run_lane_->detach_after_failed_teardown(lane_error);
        run_lane_.reset();
    }
    if (comm_reclamation_unconfirmed_ && (!comm_sessions_.empty() || !global_domain_ids_.empty())) {
        // Forced device reset also tears down the SDK communication context.
        // Live SDK receive threads can still use that context after a failed run.
        if (comm_publish_cleanup_failure_fn_ != nullptr) {
            for (const auto &session : comm_sessions_) {
                if (session.handle != nullptr) comm_publish_cleanup_failure_fn_(session.handle);
            }
        }
        retain_unconfirmed_comm_cleanup();
    }
    if (!global_domain_ids_.empty()) {
        throw std::runtime_error(
            "ChipWorker::finalize: global domains require coordinated peer unmap and owner release"
        );
    }
    require_comm_cleanup_confirmed();
    if (!comm_reclamation_unconfirmed_) {
        // Release windows while the host runtime and device context are alive.
        clear_comm_sessions();
    }

    {
        std::lock_guard<std::mutex> lock(host_ddr_mutex_);
        if (!host_ddr_mappings_.empty())
            throw std::runtime_error("ChipWorker::finalize: Host DDR mappings still retained");
    }

    {
        std::lock_guard<std::mutex> lock(pending_storage_mu_);
        for (auto it = pending_storage_.begin(); it != pending_storage_.end();) {
            if (it->second(it->first, nullptr) != 0) {
                throw std::runtime_error("ChipWorker::finalize: pending storage cleanup failed; retry close");
            }
            it = pending_storage_.erase(it);
        }
    }

    int device_finalize_rc = 0;
    if (device_ctx_ != nullptr && finalize_device_fn_ != nullptr && runtime_module_ != nullptr) {
        device_finalize_rc = finalize_device_fn_(device_ctx_);
        // Immediately after the teardown call and before both the throw below
        // and the context destruction / dlclose a success runs into: that is
        // the only window in which the recording owner is still reachable.
        // `finalize_device` catches everything and returns an rc, so a
        // sequential call here covers the failing teardown too.
        capture_teardown_report_noexcept();
    }
    // A context whose teardown did not complete still owns device resources,
    // and unloading the library that owns their release routines — or
    // destroying the context that holds them — is unrecoverable. Both the
    // context and the handle stay, so an explicit retry can finish the job.
    if (device_finalize_rc != 0) {
        throw std::runtime_error(
            "ChipWorker::finalize: device teardown failed (" + std::to_string(device_finalize_rc) +
            "); keeping the context and host runtime loaded"
        );
    }
    if (unproven != 0) {
        std::lock_guard<std::mutex> lock(native_run_mu_);
        native_runs_.clear();
    }
    const bool release_device_reservation =
        !device_owner_reserved_ || execution_environment_releasable_fn_(device_ctx_) == 1;
    if (device_ctx_ != nullptr && destroy_device_context_fn_ != nullptr) {
        destroy_device_context_fn_(device_ctx_);
        device_ctx_ = nullptr;
    }
    assert(device_ctx_ == nullptr);
    clear_runtime_binding(release_device_reservation);
    finalized_ = true;
}

void ChipWorker::clear_runtime_binding(bool release_device_reservation) {
    quiesce_host_uses_fn_ = nullptr;
    simpler_init_fn_ = nullptr;
    destroy_device_context_fn_ = nullptr;
    device_malloc_ctx_fn_ = nullptr;
    device_free_ctx_fn_ = nullptr;
    device_free_caller_buffer_ctx_fn_ = nullptr;
    device_borrow_caller_buffers_ctx_fn_ = nullptr;
    device_release_caller_buffers_ctx_fn_ = nullptr;
    device_retain_caller_buffers_retryable_ctx_fn_ = nullptr;
    device_settle_retained_caller_buffers_ctx_fn_ = nullptr;
    device_committed_memory_fn_ = nullptr;
    device_memory_info_fn_ = nullptr;
    get_fixed_memory_window_fn_ = nullptr;
    copy_to_device_ctx_fn_ = nullptr;
    copy_from_device_ctx_fn_ = nullptr;
    get_runtime_size_fn_ = nullptr;
    get_runtime_alignment_fn_ = nullptr;
    register_callable_fn_ = nullptr;
    register_callable_v2_fn_ = nullptr;
    run_fn_ = nullptr;
    prepare_run_fn_ = nullptr;
    prepare_caller_run_fn_ = nullptr;
    launch_run_fn_ = nullptr;
    validate_execution_context_fn_ = nullptr;
    validate_caller_stream_fn_ = nullptr;
    acl_capture_info_fn_ = nullptr;
    acl_model_destroy_register_fn_ = nullptr;
    launch_run_on_stream_fn_ = nullptr;
    submit_run_on_stream_fn_ = nullptr;
    launch_run_joined_fn_ = nullptr;
    poll_run_fn_ = nullptr;
    inspect_run_state_fn_ = nullptr;
    query_run_completion_fn_ = nullptr;
    peer_cancel_fn_ = nullptr;
    wait_run_fn_ = nullptr;
    wait_run_completion_fn_ = nullptr;
    collect_run_verdict_fn_ = nullptr;
    progress_run_observation_fn_ = nullptr;
    finalize_run_fn_ = nullptr;
    retry_finalize_run_fn_ = nullptr;
    transfer_completed_run_fn_ = nullptr;
    observe_framework_submissions_fn_ = nullptr;
    probe_run_retention_fn_ = nullptr;
    get_teardown_report_fn_ = nullptr;
    // Reached only past the throw a failed teardown takes, which keeps the
    // latch — and with it a readable report — for the retry. Past it, every
    // block this generation owned has been released or quarantined, so the
    // latch is resolved and must not outlive the generation that set it.
    workspace_managed_ = false;
    workspace_limit_latched_ = false;
    automatic_admission_ = false;
    enable_automatic_admission_fn_ = nullptr;
    admissible_run_resource_sets_fn_ = nullptr;
    abort_run_plan_fn_ = nullptr;
    set_workspace_budget_fn_ = nullptr;
    enable_workspace_management_fn_ = nullptr;
    get_workspace_report_fn_ = nullptr;
    supports_concurrent_native_prepare_fn_ = nullptr;
    supports_joined_native_launch_fn_ = nullptr;
    supports_joined_diagnostic_launch_fn_ = nullptr;
    credit_generation_fn_ = nullptr;
    credit_wait_fn_ = nullptr;
    credit_cancel_fn_ = nullptr;
    set_run_resource_grant_fn_ = nullptr;
    get_arena_bank_gm_heap_base_fn_ = nullptr;
    get_retained_temp_addr_fn_ = nullptr;
    unregister_callable_fn_ = nullptr;
    get_aicpu_dlopen_count_fn_ = nullptr;
    get_host_dlopen_count_fn_ = nullptr;
    get_run_stream_set_create_count_fn_ = nullptr;
    get_last_scheduler_runtime_mode_fn_ = nullptr;
    get_scheduler_mode_publish_count_fn_ = nullptr;
    finalize_device_fn_ = nullptr;
    execution_environment_releasable_fn_ = nullptr;
    ensure_acl_ready_fn_ = nullptr;
    create_comm_stream_fn_ = nullptr;
    destroy_comm_stream_fn_ = nullptr;
    comm_init_fn_ = nullptr;
    bind_urma_comm_fn_ = nullptr;
    comm_alloc_windows_fn_ = nullptr;
    comm_get_local_window_base_fn_ = nullptr;
    comm_get_window_size_fn_ = nullptr;
    comm_derive_context_fn_ = nullptr;
    device_register_domain_owner_ctx_fn_ = nullptr;
    device_domain_owner_registered_ctx_fn_ = nullptr;
    device_begin_domain_release_ctx_fn_ = nullptr;
    device_finish_domain_release_ctx_fn_ = nullptr;
    device_begin_domain_session_release_ctx_fn_ = nullptr;
    device_finish_domain_session_release_ctx_fn_ = nullptr;
    comm_query_domain_allocation_fn_ = nullptr;
    comm_alloc_domain_windows_fn_ = nullptr;
    comm_alloc_host_domain_windows_fn_ = nullptr;
    comm_release_domain_windows_fn_ = nullptr;
    comm_abort_domain_windows_fn_ = nullptr;
    comm_defer_domain_release_vote_fn_ = nullptr;
    comm_register_domain_ccu_fn_ = nullptr;
    comm_prepare_ccu_run_set_fn_ = nullptr;
    comm_control_ccu_run_set_fn_ = nullptr;
    comm_release_ccu_registration_fn_ = nullptr;
    ccu_run_set_dispatches_.clear();
    comm_register_ccu_callable_fn_ = nullptr;
    comm_prepare_ccu_run_fn_ = nullptr;
    comm_control_ccu_run_fn_ = nullptr;
    comm_global_domain_prepare_fn_ = nullptr;
    comm_global_domain_import_fn_ = nullptr;
    comm_global_domain_release_fn_ = nullptr;
    comm_global_domain_unmap_fn_ = nullptr;
    comm_barrier_fn_ = nullptr;
    comm_destroy_fn_ = nullptr;
    comm_defer_destroy_vote_fn_ = nullptr;
    comm_publish_cleanup_failure_fn_ = nullptr;
    set_retain_runs_fn_ = nullptr;
    set_retained_epoch_limit_fn_ = nullptr;
    retained_epoch_limit_granted_ = simpler::dfx::runs::kMaxOpenEpochs;
    flush_diagnostics_fn_ = nullptr;
    kernel_supported_fn_ = nullptr;
    kernel_init_fn_ = nullptr;
    kernel_prepare_callable_fn_ = nullptr;
    kernel_launch_fn_ = nullptr;
    callable_artifacts_.clear();
    runtime_bufs_.clear();
    runtime_module_.reset();
    pipeline_generations_.reset();
    pipeline_contract_ = {PTO_PIPELINE_CONTRACT_ABI_VERSION, 0, 1, {}};
    initialized_ = false;
    device_id_ = -1;
    if (device_owner_reserved_) {
        assert(execution_environment_.has_value());
        // Logical terminal retirement can clear the binding without proving
        // cleanup. Its reservation remains in the registry until process exit.
        if (release_device_reservation) release_device_owner(*execution_environment_);
        device_owner_reserved_ = false;
    }
    execution_environment_.reset();
}

int32_t ChipWorker::register_callable(const void *callable, size_t callable_size) {
    if (!initialized_) throw std::runtime_error("ChipWorker not initialized; call init() first");
    validate_execution_context();
    if (register_callable_v2_fn_ == nullptr)
        throw std::runtime_error("runtime does not support versioned callable registration");
    CcuCallableArtifacts artifacts = CcuCallableArtifacts::capture(callable, callable_size);
    auto registration = [&] {
        int32_t id = -1;
        const int rc = register_callable_v2_fn_(device_ctx_, callable, callable_size, &id);
        if (rc != 0) throw std::runtime_error("callable registration failed with code " + std::to_string(rc));
        const auto inserted = callable_artifacts_.emplace(id, std::move(artifacts)).second;
        if (!inserted) throw std::runtime_error("runtime returned an already registered callable ID");
        return id;
    };
    return run_lane_ ? run_lane_->with_callable_addition(registration) : registration();
}

void ChipWorker::register_callable(int32_t callable_id, const void *callable) {
    if (!initialized_) {
        throw std::runtime_error("ChipWorker not initialized; call init() first");
    }
    if (callable == nullptr) {
        throw std::runtime_error("register_callable: callable must not be null");
    }
    validate_execution_context();
    if (callable_artifacts_.count(callable_id) != 0) {
        throw std::runtime_error(
            "register_callable failed with code " + std::to_string(PTO_RUNTIME_ERR_INVALID_ARGUMENT) +
            ": callable ID is already registered in the host artifact table"
        );
    }
    CcuCallableArtifacts artifacts = CcuCallableArtifacts::capture(*static_cast<const ChipCallable *>(callable));
    auto registration = [&] {
        const int rc = register_callable_fn_(device_ctx_, callable_id, callable);
        if (rc != 0) throw std::runtime_error("register_callable failed with code " + std::to_string(rc));
        callable_artifacts_.emplace(callable_id, std::move(artifacts));
        return int32_t{0};
    };
    if (run_lane_) (void)run_lane_->with_callable_addition(registration);
    else (void)registration();
}

void ChipWorker::run(int32_t callable_id, const ChipStorageTaskArgs *args, const CallConfig &config) {
    run(callable_id, args, config, nullptr, 0);
}

void ChipWorker::run(
    int32_t callable_id, const ChipStorageTaskArgs *args, const CallConfig &config, volatile int32_t *accepted_state,
    int32_t accepted_value
) {
    if (args == nullptr) throw std::runtime_error("run requires task args");
    ChipRun run = submit_chip_run(callable_id, *args, config, accepted_state, accepted_value);
    (void)run.wait_until(ChipRun::Deadline::max());
}

uint32_t ChipWorker::resource_bank_for_slot(uint32_t kind, uint32_t slot_id) const {
    const PipelineResource *resource = find_pipeline_resource(pipeline_contract_, kind);
    if (resource == nullptr) return 0;
    return pipeline_resource_slot(pipeline_contract_, *resource, PipelineSlotLease{slot_id, 0, 0});
}

RegionBanks ChipWorker::region_banks_for_slot(uint32_t slot_id) const {
    return pipeline_resource_banks_for_slot(pipeline_contract_, slot_id);
}

std::vector<uint64_t> ChipWorker::runtime_buffer_addrs() const {
    std::lock_guard<std::mutex> lk(native_run_mu_);
    std::vector<uint64_t> addrs;
    addrs.reserve(runtime_bufs_.size());
    for (const auto &buf : runtime_bufs_)
        addrs.push_back(reinterpret_cast<uint64_t>(buf.data()));
    std::vector<uint64_t> epochs(runtime_bufs_.size(), 0);
    for (const auto &run : native_runs_) {
        const NativeRunEntry &entry = *run.second;
        if (entry.run_epoch > epochs[entry.slot_id]) {
            addrs[entry.slot_id] = reinterpret_cast<uint64_t>(entry.storage.data());
            epochs[entry.slot_id] = entry.run_epoch;
        }
    }
    return addrs;
}

uint64_t ChipWorker::arena_bank_gm_heap_base(uint32_t bank_id) const {
    if (!initialized_) return 0;
    return get_arena_bank_gm_heap_base_fn_(device_ctx_, bank_id);
}

uint64_t ChipWorker::retained_temp_addr(uint32_t slot_id) const {
    if (!initialized_) return 0;
    return get_retained_temp_addr_fn_(device_ctx_, slot_id);
}

void ChipWorker::run_with_lease(
    int32_t callable_id, const ChipStorageTaskArgs *args, const CallConfig &config, const PipelineSlotLease &lease,
    volatile int32_t *accepted_state, int32_t accepted_value, uint64_t run_id, uint64_t dispatch_id,
    NativeRunProvenance provenance
) {
    if (lease.reserved != 0 || lease.generation == 0 || lease.slot_id >= pipeline_contract_.pipeline_depth) {
        throw std::runtime_error("run pipeline lease is outside the runtime PipelineContract");
    }
    if (args == nullptr) throw std::runtime_error("run_with_lease requires task args");
    if (run_lane_ == nullptr) throw std::runtime_error("ChipWorker run lane is not initialized");
    ChipRun run = run_lane_->submit(
        callable_id, *args, config, lease, run_id, dispatch_id, accepted_state, accepted_value, true, provenance
    );
    (void)run.wait_until(ChipRun::Deadline::max());
}

ChipWorkerNativeRun ChipWorker::prepare_native_run(
    int32_t callable_id, const ChipStorageTaskArgs *args, const CallConfig &config, const PipelineSlotLease &lease,
    uint64_t run_id, uint64_t dispatch_id, volatile int32_t *accepted_state, int32_t accepted_value,
    NativeRunProvenance provenance
) {
    if (lease.reserved != 0 || lease.generation == 0 || lease.slot_id >= pipeline_contract_.pipeline_depth) {
        throw std::runtime_error("native-run pipeline lease is outside the runtime PipelineContract");
    }
    return prepare_native_run_on_slot(
        callable_id, args, config, lease.slot_id, lease.generation, run_id, dispatch_id, accepted_state, accepted_value,
        true, provenance, prepare_run_fn_
    );
}

ChipWorkerNativeRun ChipWorker::prepare_native_run_for_lane(
    int32_t callable_id, const ChipStorageTaskArgs *args, const CallConfig &config, const PipelineSlotLease &lease,
    uint64_t run_id, uint64_t dispatch_id, volatile int32_t *accepted_state, int32_t accepted_value,
    bool pipeline_leased, NativeRunProvenance provenance, SimplerPrepareRunFn prepare
) {
    return prepare_native_run_on_slot(
        callable_id, args, config, lease.slot_id, lease.generation, run_id, dispatch_id, accepted_state, accepted_value,
        pipeline_leased, provenance, prepare
    );
}

bool ChipWorker::enable_automatic_admission() {
    if (!initialized_ || device_ctx_ == nullptr) return false;
    if (automatic_admission_) return true;
    if (enable_automatic_admission_fn_ == nullptr) return false;
    automatic_admission_ = enable_automatic_admission_fn_(device_ctx_) == 0;
    return automatic_admission_;
}

uint32_t ChipWorker::admissible_run_resource_sets() const {
    if (!automatic_admission_ || admissible_run_resource_sets_fn_ == nullptr || device_ctx_ == nullptr) {
        return pipeline_contract_.pipeline_depth;
    }
    const uint32_t reported = admissible_run_resource_sets_fn_(device_ctx_);
    // A context always holds the run it is executing, and it can never hold
    // more sets than it was granted: a report outside that is not a capacity
    // this worker can act on.
    if (reported == 0) return 1;
    return reported > pipeline_contract_.pipeline_depth ? pipeline_contract_.pipeline_depth : reported;
}

int ChipWorker::abort_run_plan(uint32_t pipeline_slot, uint64_t run_epoch) {
    if (abort_run_plan_fn_ == nullptr || device_ctx_ == nullptr) return 0;
    return abort_run_plan_fn_(device_ctx_, pipeline_slot, run_epoch);
}

int ChipWorker::native_prepare_mode() const {
    if (!initialized_ || pipeline_contract_.pipeline_depth <= 1) return PTO_NATIVE_PREPARE_UNAVAILABLE;
    return supports_concurrent_native_prepare_fn_(device_ctx_);
}

bool ChipWorker::supports_concurrent_native_prepare() const {
    return native_prepare_mode() > PTO_NATIVE_PREPARE_UNAVAILABLE;
}

bool ChipWorker::supports_joined_native_launch() const {
    return initialized_ && launch_depth_ > 1 && pipeline_contract_.pipeline_depth > 1 &&
           supports_joined_native_launch_fn_(device_ctx_) > 0;
}

bool ChipWorker::supports_joined_diagnostic_launch(
    const ChipWorkerNativeRun &run, const ChipWorkerNativeRun &predecessor
) {
    if (!initialized_) return false;
    // As deep as this collector was actually granted, and no deeper. The
    // backend answers how many runs it can hold open at once; ordering a
    // further one behind them would leave the last with no bucket to be
    // admitted into, and admission has no refusal for that — it waits. A
    // module that exports no capacity entry, or refused the request, leaves
    // this at the shipped two. Ordinary non-diagnostic joins keep the
    // backend's own depth, which this does not touch.
    if (launch_depth_ < 2 || launch_depth_ > retained_epoch_limit_granted_) return false;
    if (pipeline_contract_.pipeline_depth <= 1) return false;
    // An older `libhost_runtime.so` exports no such symbol. Absent means the
    // refusal this call is asking to lift, so the caller keeps today's
    // behaviour.
    if (supports_joined_diagnostic_launch_fn_ == nullptr) return false;
    if (run.slot_id >= runtime_bufs_.size() || predecessor.slot_id >= runtime_bufs_.size()) return false;
    if (run.slot_id == predecessor.slot_id) return false;
    // Both carriers are dereferenced by the backend call, so both are leased — the same protection
    // the joined launch itself takes. A phase check under the bookkeeping mutex is not enough: a
    // finalizer reserves a run and then releases that mutex for the whole runtime destruction,
    // leaving the phase it reserved intact, so a query admitted on the phase alone can enter while
    // a carrier is being destroyed.
    //
    // Immediate, because this answers one scheduling round. A run another operation is inside is a
    // refusal for this round and the question is asked again next round; nothing is remembered and
    // no thread waits here.
    void *storage = nullptr;
    void *predecessor_storage = nullptr;
    NativeRunOpLease held;
    NativeRunOpLease predecessor_held;
    const NativeRunLease lease = acquire_native_run_pair(
        run, predecessor, NativeRunOp::ProbeSuccessor, &storage, &predecessor_storage, &held, &predecessor_held,
        LeaseWait::Immediate
    );
    if (lease != NativeRunLease::Acquired) return false;
    return supports_joined_diagnostic_launch_fn_(device_ctx_, storage, predecessor_storage) > 0;
}

bool ChipWorker::holds_live_comm_resources() const {
    // Unsynchronized: comm sessions, global domains and the exported-region
    // declaration are all written from the same thread that drives the run lane
    // — a child's control commands and its task frames arrive on one loop.
    // Task preparation registers Host mappings outside control handling. Read
    // the native cache, including failed registrations that still own backing.
    std::lock_guard<std::mutex> lock(host_ddr_mutex_);
    return !comm_sessions_.empty() || !global_domain_ids_.empty() || exported_device_regions_live_ ||
           !host_ddr_mappings_.empty();
}

void ChipWorker::configure_launch_depth(unsigned depth) {
    if (initialized_) {
        throw std::runtime_error("ChipWorker::configure_launch_depth after init");
    }
    if (depth == 0) {
        throw std::runtime_error("ChipWorker::configure_launch_depth requires a depth of at least one");
    }
    // Not clamped here: the contract's pipeline depth is unknown until init
    // binds the runtime, and `supports_joined_native_launch` is where the two
    // meet. The slot count bounds active execution; unobserved physically
    // retired calls own separate observation storage.
    launch_depth_ = depth;
}

ChipWorkerNativeRun ChipWorker::prepare_native_run_on_slot(
    int32_t callable_id, const ChipStorageTaskArgs *args, const CallConfig &config, uint32_t slot_id,
    uint64_t generation, uint64_t run_id, uint64_t dispatch_id, volatile int32_t *accepted_state,
    int32_t accepted_value, bool admit_pipeline_generation, NativeRunProvenance provenance, SimplerPrepareRunFn prepare
) {
    validate_execution_process();
    require_ccu_run_admission();
    try {
        config.validate();
    } catch (const std::invalid_argument &e) {
        throw RunPreparationRefused(e.what());
    }
    if (args == nullptr) {
        throw RunPreparationRefused("prepare_native_run requires task args");
    }
    const uint64_t run_epoch = next_native_run_epoch();
    const ChipWorkerNativeRun run_identity{slot_id, generation, run_epoch, run_id, dispatch_id};
    bool allow_prepared_successor = false;
    {
        std::lock_guard<std::mutex> lk(native_run_mu_);
        if (native_runs_closing_ || ccu_admission_closed_) throw RunPreparationRefused("native context is closing");
        if (!initialized_) throw RunPreparationRefused("ChipWorker not initialized; call init() first");
        if (slot_id >= runtime_bufs_.size())
            throw RunPreparationRefused("native-run slot is outside the runtime PipelineContract");
        for (const auto &candidate : native_runs_) {
            const NativeRunEntry &entry = *candidate.second;
            if (entry.slot_id == slot_id && entry.phase != NativeRunPhase::EMPTY &&
                !((entry.phase == NativeRunPhase::REAPED || entry.phase == NativeRunPhase::CALLER_SUBMITTED) &&
                  !entry.destruction_unknown && !entry.finalize_reserved)) {
                throw RunPreparationRefused("prepare_native_run slot already owns an unfinished native run");
            }
        }
        if (admit_pipeline_generation &&
            !pipeline_generations_.is_admissible(PipelineSlotLease{slot_id, 0, generation})) {
            throw RunPreparationRefused(
                "native-run pipeline lease generation is stale " + format_native_run_identity(run_identity)
            );
        }
        (void)count_unobserved_completed_locked();
        try {
            auto entry = std::make_unique<NativeRunEntry>();
            entry->storage =
                runtime_bufs_[slot_id].data() != nullptr ?
                    std::move(runtime_bufs_[slot_id]) :
                    RuntimeStorage(runtime_bufs_[slot_id].size(), runtime_bufs_[slot_id].alignment(), runtime_module_);
            entry->slot_id = slot_id;
            entry->lease_generation = generation;
            entry->run_epoch = run_epoch;
            entry->phase = NativeRunPhase::PREPARING;
            entry->permits_prepared_successor = allow_prepared_successor;
            native_runs_.emplace(run_epoch, std::move(entry));
        } catch (const std::bad_alloc &) {
            throw RunPreparationRefused("native-run host storage allocation failed before preparation");
        }
    }

    auto finish_preparing = RAIIScopeGuard([&] {
        drop_preparing_native_run(run_epoch);
    });
    void *run_storage = nullptr;
    size_t run_storage_bytes = 0;
    {
        std::lock_guard<std::mutex> lk(native_run_mu_);
        auto &entry = *native_runs_.at(run_epoch);
        run_storage = entry.storage.data();
        run_storage_bytes = entry.storage.size();
    }
    int rc = -1;
    try {
        validate_execution_context();
        allow_prepared_successor = supports_concurrent_native_prepare();
        {
            std::lock_guard<std::mutex> lock(native_run_mu_);
            size_t occupied = 0;
            for (const auto &candidate : native_runs_) {
                if (candidate.first == run_epoch) continue;
                const NativeRunEntry &entry = *candidate.second;
                if (entry.phase == NativeRunPhase::EMPTY ||
                    ((entry.phase == NativeRunPhase::REAPED || entry.phase == NativeRunPhase::CALLER_SUBMITTED) &&
                     !entry.destruction_unknown && !entry.finalize_reserved))
                    continue;
                if (entry.slot_id == slot_id) {
                    throw RunPreparationRefused(
                        "prepare_native_run slot already owns an unfinished native run " +
                        format_native_run_identity(run_identity)
                    );
                }
                ++occupied;
                const bool eager_peer =
                    allow_prepared_successor && entry.permits_prepared_successor &&
                    (entry.phase == NativeRunPhase::LAUNCHED || entry.phase == NativeRunPhase::REAPED);
                if (!eager_peer) {
                    throw RunPreparationRefused(
                        "prepare_native_run requires an active predecessor before staging a successor " +
                        format_native_run_identity(run_identity)
                    );
                }
            }
            // Every run already here holds a live claim, checked above, so the only remaining
            // question is whether this context granted a resource set for one more. The granted
            // depth is that number — not a constant — and the run past it is refused rather than
            // handed a set another run owns.
            if (occupied + 1 > pipeline_contract_.pipeline_depth) {
                throw RunPreparationRefused(
                    "prepare_native_run has no free run resource set at its granted depth " +
                    format_native_run_identity(run_identity)
                );
            }
            native_runs_.at(run_epoch)->permits_prepared_successor = allow_prepared_successor;
        }
        uint64_t ccu_workspace = 0;
        {
            std::lock_guard<std::mutex> guard(ccu_preparation_mu_);
            const auto prepared = prepared_ccu_workspaces_.find(dispatch_id);
            if (prepared != prepared_ccu_workspaces_.end()) ccu_workspace = prepared->second;
        }
        const NativeRunDescriptor descriptor{slot_id,
                                             region_banks_for_slot(slot_id).image,
                                             run_id,
                                             generation,
                                             dispatch_id,
                                             run_epoch,
                                             accepted_state,
                                             accepted_value,
                                             launch_depth_ > 1 ? 1u : 0u,
                                             provenance,
                                             ccu_workspace};
        rc = prepare(device_ctx_, run_storage, callable_id, args, &config, &descriptor);
    } catch (...) {
        drop_preparing_native_run(run_epoch);
        throw;
    }
    if (rc != 0) {
        const bool released = consume_released_preparation(run_storage, run_storage_bytes, run_epoch);
        drop_preparing_native_run(run_epoch);
        if (rc == PTO_RUNTIME_ERR_PREPARED_INCOMPATIBLE) {
            throw PreparedRunIncompatible(
                "native prepare requires depth-one fallback " + format_native_run_identity(run_identity)
            );
        }
        if (rc == SIMPLER_RUNTIME_ERR_RESOURCE_WAIT) {
            throw PreparedRunResourceWait(
                "native prepare is waiting for run resources a live consumer still holds " +
                format_native_run_identity(run_identity)
            );
        }
        const std::string message = "prepare_native_run failed with code " + std::to_string(rc) + " " +
                                    format_native_run_identity(run_identity);
        if (released) throw RunPreparationRefused(message);
        throw std::runtime_error(message);
    }

    {
        std::unique_lock<std::mutex> lk(native_run_mu_);
        auto it = native_runs_.find(run_epoch);
        if (it == native_runs_.end() || it->second->phase != NativeRunPhase::PREPARING) {
            lk.unlock();
            (void)finalize_run_fn_(device_ctx_, run_storage, 0);
            drop_preparing_native_run(run_epoch);
            throw std::runtime_error("native-run identity changed while prepare was in progress");
        }
        if (admit_pipeline_generation && !pipeline_generations_.admit(PipelineSlotLease{slot_id, 0, generation})) {
            lk.unlock();
            (void)finalize_run_fn_(device_ctx_, run_storage, 0);
            drop_preparing_native_run(run_epoch);
            throw std::runtime_error(
                "native-run pipeline lease generation became stale while prepare was in progress " +
                format_native_run_identity(run_identity)
            );
        }
        it->second->phase = NativeRunPhase::PREPARED;
        native_run_ops_done_.notify_all();
    }
    return run_identity;
}

ChipRun ChipWorker::submit_chip_run(
    int32_t callable_id, const ChipStorageTaskArgs &args, const CallConfig &config, const PipelineSlotLease &lease,
    uint64_t run_id, uint64_t dispatch_id, volatile int32_t *accepted_state, int32_t accepted_value, bool activated,
    NativeRunProvenance provenance
) {
    if (run_lane_ == nullptr) throw std::runtime_error("ChipWorker run lane is not initialized");
    return run_lane_->submit(
        callable_id, args, config, lease, run_id, dispatch_id, accepted_state, accepted_value, activated, provenance
    );
}

ChipRun ChipWorker::submit_chip_run(
    int32_t callable_id, const ChipStorageTaskArgs &args, const CallConfig &config, volatile int32_t *accepted_state,
    int32_t accepted_value, void *caller_stream, ChipRun *prepared_out, bool framework_owned,
    std::shared_ptr<ChipRunCancelFlag> peer_cancel
) {
    if (run_lane_ == nullptr) throw std::runtime_error("ChipWorker run lane is not initialized");
    return run_lane_->submit(
        callable_id, args, config, accepted_state, accepted_value, caller_stream, prepared_out,
        framework_owned ? ChipRunOwner::FrameworkObserver : ChipRunOwner::Lane, std::move(peer_cancel)
    );
}

void ChipWorker::submit_caller_owned_run(
    int32_t callable_id, const ChipStorageTaskArgs &args, const CallConfig &config, void *caller_stream, ChipRun &out
) {
    if (out.run_) throw std::logic_error("caller-owned submission requires an empty output handle");
    if (!run_lane_ || !prepare_caller_run_fn_ || !submit_run_on_stream_fn_ || !execution_environment_ ||
        !execution_environment_->borrowed)
        throw UnsupportedRuntimeOperation("caller-owned submissions require a borrowed Kernel runtime");
    (void)run_lane_->submit(callable_id, args, config, nullptr, 0, caller_stream, &out, ChipRunOwner::Caller);
}

void ChipWorker::submit_native_run_to_caller(const ChipWorkerNativeRun &run, void *caller_stream) {
    void *storage = nullptr;
    NativeRunOpLease held;
    const auto lease = acquire_native_run_op(run, NativeRunOp::Launch, &storage, nullptr, &held);
    if (lease != NativeRunLease::Acquired) throw_native_run_lease_error(run, lease, "submit_native_run_to_caller");
    validate_execution_context();
    const int rc = submit_run_on_stream_fn_(device_ctx_, storage, caller_stream);
    if (rc != 0) throw std::runtime_error("caller-stream submission failed with code " + std::to_string(rc));
    std::lock_guard<std::mutex> lock(native_run_mu_);
    native_runs_.at(run.run_epoch)->phase = NativeRunPhase::CALLER_SUBMITTED;
}

std::shared_ptr<NativeSubmissionState> ChipWorker::prepare_chip_submission(
    int32_t callable_id, const CallArgumentSnapshot &values, const CallConfig &config, void *caller_stream
) {
    validate_execution_context();
    if (caller_stream == nullptr) throw RunPreparationRefused("native submission requires a caller stream");
    config.validate();
    const auto &args = values.args();
    bool framework_eligible = execution_environment_ && execution_environment_->borrowed && !config.diagnostics_any() &&
                              transfer_completed_run_fn_ != nullptr && observe_framework_submissions_fn_ != nullptr;
    for (int i = 0; framework_eligible && i < args.tensor_count(); ++i)
        framework_eligible =
            args.tensor(i).address_space == AddressSpace::DEVICE && args.tensor(i).transfer == TensorTransfer::NONE;
    return std::make_shared<NativeSubmissionState>(
        *this, weak_from_this().lock(), callable_id, values, config, caller_stream, framework_eligible
    );
}

void ChipWorker::stop_chip_run_lane_admission() noexcept {
    if (run_lane_ != nullptr) run_lane_->stop_admission();
}

void ChipWorker::fence_chip_run_lane() noexcept {
    if (ccu_terminal_finished_) return;
    fence_chip_run_lane_impl(true);
}

void ChipWorker::fence_chip_run_lane_impl(bool require_peer_barrier) noexcept {
    ccu_terminal_peer_barrier_required_ |= require_peer_barrier;
    ccu_admission_closed_ = true;
    terminal_reclamation_fenced_ = true;
    if (run_lane_ != nullptr) run_lane_->fence_admission();
}

void ChipWorker::release_standalone_ccu_fence() noexcept {
    if (ccu_terminal_peer_barrier_required_ || !communication_cleanup_confirmed() || !unstopped_ccu_runs_.empty() ||
        !unconfirmed_ccu_runs_.empty())
        return;
    terminal_reclamation_fenced_ = false;
    if (run_lane_ != nullptr) run_lane_->release_terminal_fence();
}

std::pair<int, bool> ChipWorker::observe_framework_submissions() {
    if (!run_lane_ || observe_framework_submissions_fn_ == nullptr)
        throw UnsupportedRuntimeOperation("runtime has no framework observation owner");
    return run_lane_->observe_framework_submissions();
}

bool ChipWorker::transfer_native_run(const ChipWorkerNativeRun &run, bool *context_destroyed) {
    if (context_destroyed != nullptr) *context_destroyed = false;
    validate_execution_process();
    if (transfer_completed_run_fn_ == nullptr)
        throw UnsupportedRuntimeOperation("runtime has no framework transfer operation");
    const auto outcome = finalize_native_run_epoch(run.run_epoch, &run, FinalizeMode::FrameworkTransfer, false);
    if (context_destroyed != nullptr) *context_destroyed = outcome.context_destroyed;
    if (outcome.fault == FinalizeFault::Reserved) return false;
    if (outcome.captured) std::rethrow_exception(outcome.captured);
    if (outcome.fault != FinalizeFault::None)
        throw std::runtime_error("framework native transfer failed with code " + std::to_string(outcome.rc));
    return true;
}

void ChipWorker::close_chip_run_lane(bool report_run_error) {
    if (run_lane_ != nullptr) run_lane_->close(report_run_error);
}

void ChipWorker::validate_execution_process() const {
    // Foreign-process bindings are rejected before entry to the runtime or its mutexes.
    if (execution_environment_ && execution_environment_->process_id != static_cast<uint64_t>(getpid())) {
        throw ExecutionContextRefused("execution environment belongs to another process");
    }
}

void ChipWorker::validate_execution_context() const {
    validate_execution_process();
    if (device_ctx_ == nullptr || validate_execution_context_fn_ == nullptr) return;
    const int rc = validate_execution_context_fn_(device_ctx_);
    if (rc != 0) throw ExecutionContextRefused("execution context validation failed with code " + std::to_string(rc));
}

void ChipWorker::abandon_after_failed_teardown(std::exception_ptr error) noexcept {
    if (run_lane_ != nullptr) {
        run_lane_->detach_after_failed_teardown(std::move(error));
        // The retained lane keeps any run-side host snapshots alive as well.
        (void)run_lane_.release();  // NOLINT(bugprone-unused-return-value): retain unproven device-use snapshots
    }
    for (auto &storage : runtime_bufs_)
        storage.abandon();
    (void)abandon_unproven_native_run_storage();
    if (runtime_module_ != nullptr) runtime_module_->retain_until_process_exit();
    // The device context and its runtime code remain live for the process lifetime.
}

void ChipWorker::validate_caller_stream(void *caller_stream) {
    if (!initialized_ || validate_caller_stream_fn_ == nullptr || launch_run_on_stream_fn_ == nullptr) {
        throw std::runtime_error("caller-stream submission requires an initialized runtime with caller ordering");
    }
    const int rc = validate_caller_stream_fn_(device_ctx_, caller_stream);
    if (rc != 0) throw std::runtime_error("caller-stream validation failed with code " + std::to_string(rc));
}

void ChipWorker::drop_preparing_native_run(uint64_t run_epoch) noexcept {
    std::lock_guard<std::mutex> lk(native_run_mu_);
    const auto it = native_runs_.find(run_epoch);
    if (it != native_runs_.end() && it->second->phase == NativeRunPhase::PREPARING) {
        if (read_run_storage_tag(it->second->storage.data()) == RunStorageTag::Destroyed) {
            auto &cache = runtime_bufs_[it->second->slot_id];
            if (cache.data() == nullptr) cache = std::move(it->second->storage);
            native_runs_.erase(it);
        } else {
            it->second->destruction_unknown = true;
            it->second->phase = NativeRunPhase::FINALIZING;
        }
    }
    native_run_ops_done_.notify_all();
}

ChipWorker::RunStorageTag ChipWorker::read_run_storage_tag(const void *storage) const noexcept {
    // A byte read of storage this worker owns, never a use of the object the runtime placed in
    // it: after `destroy_native_run_context` that object's lifetime has ended, and only the raw
    // bytes remain. Zero is the tag that call leaves behind; the canonical value means it never
    // ran; anything else is a partially torn-down or corrupted tag and is never treated as either.
    if (storage == nullptr) return RunStorageTag::Noncanonical;
    uint64_t tag = 0;
    std::memcpy(&tag, storage, sizeof(tag));
    if (tag == 0) return RunStorageTag::Destroyed;
    if (tag == kNativeRunContextMagic) return RunStorageTag::Canonical;
    return RunStorageTag::Noncanonical;
}

bool ChipWorker::native_run_op_admits_phase(NativeRunOp op, NativeRunPhase phase) {
    switch (op) {
    case NativeRunOp::BindPeerCancel:
    case NativeRunOp::Launch:
        return phase == NativeRunPhase::PREPARED;
    case NativeRunOp::Poll:
    case NativeRunOp::WaitCompletion:
    case NativeRunOp::Wait:
        return phase == NativeRunPhase::LAUNCHED || phase == NativeRunPhase::REAPED;
    case NativeRunOp::Finalize:
    case NativeRunOp::QueryCompletion:
    case NativeRunOp::DetachPeerCancel:
        return phase == NativeRunPhase::PREPARED || phase == NativeRunPhase::LAUNCHED ||
               phase == NativeRunPhase::REAPED || phase == NativeRunPhase::CALLER_SUBMITTED;
    case NativeRunOp::Probe:
        return phase == NativeRunPhase::LAUNCHED;
    case NativeRunOp::Predecessor:
        // Only a run still executing is something to be ordered behind. A reaped one is already
        // over, so the ordinary launch is both correct and cheaper.
        return phase == NativeRunPhase::LAUNCHED;
    case NativeRunOp::ProbeSuccessor:
        // The retention probe launches and drains this one itself, so it takes it unlaunched.
        return phase == NativeRunPhase::PREPARED;
    }
    return false;
}

ChipWorker::NativeRunLease
ChipWorker::inspect_native_run_locked(const ChipWorkerNativeRun &run, NativeRunOp op, NativeRunEntry **entry_out) {
    if (((native_runs_closing_ || terminal_reclamation_fenced_) && op != NativeRunOp::QueryCompletion &&
         op != NativeRunOp::DetachPeerCancel) ||
        (ccu_admission_closed_ && (op == NativeRunOp::Launch || op == NativeRunOp::ProbeSuccessor)))
        return NativeRunLease::Reserved;
    const auto it = native_runs_.find(run.run_epoch);
    if (it == native_runs_.end()) return NativeRunLease::Absent;
    NativeRunEntry &entry = *it->second;
    if (entry.destruction_unknown) return NativeRunLease::Stale;
    if (entry.lease_generation != run.generation || entry.slot_id != run.slot_id) return NativeRunLease::Stale;
    if (entry_out != nullptr) *entry_out = &entry;
    if (entry.finalize_reserved) return NativeRunLease::Reserved;
    if (entry.ops_in_flight != 0) return NativeRunLease::Busy;
    // Physical completion satisfies poll; wait also requires its stream verdict.
    if (entry.phase == NativeRunPhase::REAPED && (op == NativeRunOp::Poll || op == NativeRunOp::WaitCompletion)) {
        return NativeRunLease::AlreadyComplete;
    }
    if (op == NativeRunOp::Wait && inspect_run_state_fn_ == nullptr && entry.fallback_wait_observed)
        return NativeRunLease::AlreadyComplete;
    if (!native_run_op_admits_phase(op, entry.phase)) return NativeRunLease::Stale;
    return NativeRunLease::Acquired;
}

ChipWorker::NativeRunLease ChipWorker::acquire_native_run_op(
    const ChipWorkerNativeRun &run, NativeRunOp op, void **storage_out, NativeRunPhase *phase_out,
    NativeRunOpLease *lease_out, std::optional<std::chrono::steady_clock::time_point> deadline
) {
    std::unique_lock<std::mutex> lk(native_run_mu_);
    for (;;) {
        // Revalidated from scratch here and after every wake: the wait releases this mutex, so a
        // finalizer may reserve the run and the operation ahead may remove it. Nothing but the
        // epoch is carried across the release.
        NativeRunEntry *entry = nullptr;
        const NativeRunLease result = inspect_native_run_locked(run, op, &entry);
        const bool wait_for_finalize_release = result == NativeRunLease::Reserved &&
                                               op == NativeRunOp::DetachPeerCancel && entry != nullptr &&
                                               entry->finalize_reserved;
        if ((result == NativeRunLease::Busy && op != NativeRunOp::Poll) || wait_for_finalize_release) {
            if (auto hook = std::exchange(before_native_run_op_wait_for_test_, {})) hook();
            if (deadline.has_value()) {
                if (*deadline == std::chrono::steady_clock::time_point::min() ||
                    std::chrono::steady_clock::now() >= *deadline) {
                    return NativeRunLease::Busy;
                }
                if (native_run_ops_done_.wait_until(lk, *deadline) == std::cv_status::timeout) {
                    return NativeRunLease::Busy;
                }
                continue;
            }
            native_run_ops_done_.wait(lk);
            continue;
        }
        if (result != NativeRunLease::Acquired && result != NativeRunLease::AlreadyComplete) return result;
        entry->ops_in_flight = 1;
        if (phase_out != nullptr) *phase_out = entry->phase;
        if (storage_out != nullptr) *storage_out = entry->storage.data();
        if (lease_out != nullptr) *lease_out = NativeRunOpLease(this, run.run_epoch);
        return result;
    }
}

ChipWorker::NativeRunLease ChipWorker::acquire_native_run_pair(
    const ChipWorkerNativeRun &run, const ChipWorkerNativeRun &predecessor, NativeRunOp op, void **storage_out,
    void **predecessor_storage_out, NativeRunOpLease *lease_out, NativeRunOpLease *predecessor_lease_out, LeaseWait wait
) {
    if (run.run_epoch == predecessor.run_epoch) return NativeRunLease::Stale;
    std::unique_lock<std::mutex> lk(native_run_mu_);
    for (;;) {
        NativeRunEntry *entry = nullptr;
        NativeRunEntry *ahead = nullptr;
        // Both are decided under one hold of the mutex, so neither can change between them, and
        // both leases are taken together or not at all.
        const NativeRunLease own = inspect_native_run_locked(run, op, &entry);
        const NativeRunLease other = inspect_native_run_locked(
            predecessor, op == NativeRunOp::ProbeSuccessor ? NativeRunOp::Probe : NativeRunOp::Predecessor, &ahead
        );
        if (own == NativeRunLease::Busy || other == NativeRunLease::Busy) {
            if (wait == LeaseWait::Immediate) return NativeRunLease::Busy;
            native_run_ops_done_.wait(lk);
            continue;
        }
        if (own != NativeRunLease::Acquired) return own;
        if (other != NativeRunLease::Acquired) return other;
        entry->ops_in_flight = 1;
        ahead->ops_in_flight = 1;
        *lease_out = NativeRunOpLease(this, run.run_epoch);
        *predecessor_lease_out = NativeRunOpLease(this, predecessor.run_epoch);
        if (storage_out != nullptr) *storage_out = entry->storage.data();
        if (predecessor_storage_out != nullptr) *predecessor_storage_out = ahead->storage.data();
        return NativeRunLease::Acquired;
    }
}

void ChipWorker::release_native_run_op(uint64_t run_epoch) noexcept {
    std::lock_guard<std::mutex> lk(native_run_mu_);
    const auto it = native_runs_.find(run_epoch);
    if (it != native_runs_.end()) it->second->ops_in_flight = 0;
    native_run_ops_done_.notify_all();
}

[[noreturn]] void
ChipWorker::throw_native_run_lease_error(const ChipWorkerNativeRun &run, NativeRunLease lease, const char *operation) {
    if (lease == NativeRunLease::Reserved) {
        throw std::runtime_error(
            std::string(operation) + ": another finalization is in progress " + format_native_run_identity(run)
        );
    }
    throw std::runtime_error(
        std::string(operation) + ": native-run token is stale or used in the wrong phase " +
        format_native_run_identity(run)
    );
}

void ChipWorker::note_native_run_launched(uint64_t run_epoch) noexcept {
    std::lock_guard<std::mutex> lk(native_run_mu_);
    const auto it = native_runs_.find(run_epoch);
    if (it != native_runs_.end()) it->second->phase = NativeRunPhase::LAUNCHED;
}

void ChipWorker::note_native_run_completion(uint64_t run_epoch, int rc, bool result_observed) noexcept {
    // The execution fact, written whether or not a finalizer has reserved this run: completion
    // and the error it carries are what the run established, not a phase a reservation may hold.
    // A reservation that froze them would make a later finalize repeat a wait that already ran.
    std::lock_guard<std::mutex> lk(native_run_mu_);
    const auto it = native_runs_.find(run_epoch);
    if (it == native_runs_.end()) return;
    NativeRunEntry &entry = *it->second;
    entry.phase = NativeRunPhase::REAPED;
    if (inspect_run_state_fn_ != nullptr) return;
    entry.fallback_wait_observed |= result_observed;
    if (entry.fallback_first_error == 0) entry.fallback_first_error = rc;
}

void ChipWorker::note_native_run_result(uint64_t run_epoch, int rc) noexcept {
    if (inspect_run_state_fn_ != nullptr) return;
    std::lock_guard<std::mutex> lk(native_run_mu_);
    const auto it = native_runs_.find(run_epoch);
    if (it == native_runs_.end()) return;
    NativeRunEntry &entry = *it->second;
    entry.fallback_wait_observed = true;
    if (entry.fallback_first_error == 0) entry.fallback_first_error = rc;
}

void ChipWorker::note_native_run_wait(uint64_t run_epoch, void *storage, int rc) noexcept {
    note_native_run_result(run_epoch, rc);
    // An error verdict does not establish last use. A nonblocking backend poll
    // supplies the separate physical fact, including after a failed observer.
    int physical = SIMPLER_NATIVE_RUN_POLL_NOT_READY;
    try {
        physical = poll_run_fn_(device_ctx_, storage);
    } catch (...) {
        return;
    }
    if (physical == SIMPLER_NATIVE_RUN_POLL_COMPLETE) note_native_run_completion(run_epoch, 0, false);
}

ChipWorker::NativeLaunch ChipWorker::launch_native_run(const ChipWorkerNativeRun &run, void *caller_stream) {
    validate_execution_process();
    require_ccu_run_admission();
    void *storage = nullptr;
    NativeRunOpLease held;
    const NativeRunLease lease = acquire_native_run_op(run, NativeRunOp::Launch, &storage, nullptr, &held);
    if (lease != NativeRunLease::Acquired) throw_native_run_lease_error(run, lease, "launch_native_run");
    validate_execution_context();

    bool prior_launch_attempted;
    {
        std::lock_guard<std::mutex> lock(native_run_mu_);
        auto &entry = *native_runs_.at(run.run_epoch);
        prior_launch_attempted = entry.launch_attempted;
        entry.launch_attempted = true;
    }
    int rc = 0;
    std::exception_ptr failure;
    try {
        // Both entries take the storage the lease handed out, which is what keeps
        // the carrier alive for the duration of the call — a caller-stream launch
        // dereferences it exactly as the ordinary one does.
        rc = caller_stream != nullptr ? launch_run_on_stream_fn_(device_ctx_, storage, caller_stream, nullptr) :
                                        launch_run_fn_(device_ctx_, storage);
    } catch (...) {
        failure = std::current_exception();
    }
    if (rc == SIMPLER_RUNTIME_ERR_DIAGNOSTIC_CAPACITY_FULL && failure == nullptr) {
        // Not a failure and not a device event: the backend admitted nothing
        // and submitted nothing, so there is no probe to take and no launch to
        // note. The run keeps its phase and is offered again when credit moves.
        {
            std::lock_guard<std::mutex> lock(native_run_mu_);
            native_runs_.at(run.run_epoch)->launch_attempted = prior_launch_attempted;
        }
        return NativeLaunch::DiagnosticCreditFull;
    }
    if (failure == nullptr && rc != 0) {
        // A launch that failed may still have reached the device. The probe decides which, and
        // the answer is an execution fact: a completed one carries this launch's own error into
        // the record a later finalize reports, and an uncompleted one leaves the run preparable.
        int poll_rc = 0;
        try {
            poll_rc = poll_run_fn_(device_ctx_, storage);
        } catch (...) {
            poll_rc = SIMPLER_NATIVE_RUN_POLL_ERROR;
        }
        if (poll_rc == SIMPLER_NATIVE_RUN_POLL_COMPLETE) {
            note_native_run_completion(run.run_epoch, rc, false);
        }
        failure = std::make_exception_ptr(
            std::runtime_error(
                "launch_native_run failed with code " + std::to_string(rc) + " " + format_native_run_identity(run)
            )
        );
    } else if (failure == nullptr) {
        note_native_run_launched(run.run_epoch);
    }
    if (failure != nullptr) std::rethrow_exception(failure);
    return NativeLaunch::Launched;
}

bool ChipWorker::launch_native_run_joined(
    const ChipWorkerNativeRun &run, const ChipWorkerNativeRun &predecessor, void *caller_stream
) {
    validate_execution_process();
    require_ccu_run_admission();
    if (run.slot_id == predecessor.slot_id) {
        throw std::runtime_error("a native run cannot be ordered behind its own pipeline slot");
    }
    // Both carriers are dereferenced by the call below, so both are leased. Holding only the
    // successor's would leave the predecessor free to be finalized and its object destroyed while
    // the joined entry is still reading it.
    void *storage = nullptr;
    void *predecessor_storage = nullptr;
    NativeRunOpLease held;
    NativeRunOpLease predecessor_held;
    const NativeRunLease lease = acquire_native_run_pair(
        run, predecessor, NativeRunOp::Launch, &storage, &predecessor_storage, &held, &predecessor_held,
        LeaseWait::Block
    );
    // A predecessor that is no longer there, or no longer executing, is not an error: this run
    // launches ordinarily once it reaches the front, which is what the backend's own refusal does.
    if (lease == NativeRunLease::Absent || lease == NativeRunLease::Stale) return false;
    if (lease != NativeRunLease::Acquired) throw_native_run_lease_error(run, lease, "launch_native_run_joined");
    validate_execution_context();
    if (!supports_joined_native_launch()) return false;

    bool prior_launch_attempted;
    {
        std::lock_guard<std::mutex> lock(native_run_mu_);
        auto &entry = *native_runs_.at(run.run_epoch);
        prior_launch_attempted = entry.launch_attempted;
        entry.launch_attempted = true;
    }
    int rc = 0;
    bool declined = false;
    std::exception_ptr failure;
    try {
        // Both carriers come from the pair lease, so a concurrent finalization of
        // either cannot destroy one under this call — which the caller-stream
        // entry needs as much as the joined one, since it reads both.
        rc = caller_stream != nullptr ?
                 launch_run_on_stream_fn_(device_ctx_, storage, caller_stream, predecessor_storage) :
                 launch_run_joined_fn_(device_ctx_, storage, predecessor_storage);
    } catch (...) {
        failure = std::current_exception();
    }
    // The backend refuses this way when it cannot order the two right now, and it changes nothing
    // when it does: the run is still prepared, and the caller launches it ordinarily once it
    // reaches the front.
    if (failure == nullptr &&
        (rc == PTO_RUNTIME_ERR_UNSUPPORTED || rc == SIMPLER_RUNTIME_ERR_DIAGNOSTIC_CAPACITY_FULL)) {
        // Two refusals of the same shape: the backend admitted nothing and
        // submitted nothing, either because it cannot order the two at all or
        // because an owner's capacity is held by a run ahead. Both leave the
        // run prepared, and the caller re-offers it rather than failing it.
        {
            std::lock_guard<std::mutex> lock(native_run_mu_);
            native_runs_.at(run.run_epoch)->launch_attempted = prior_launch_attempted;
        }
        declined = true;
    } else if (failure == nullptr && rc != 0) {
        int poll_rc = 0;
        try {
            poll_rc = poll_run_fn_(device_ctx_, storage);
        } catch (...) {
            poll_rc = SIMPLER_NATIVE_RUN_POLL_ERROR;
        }
        if (poll_rc == SIMPLER_NATIVE_RUN_POLL_COMPLETE) {
            note_native_run_completion(run.run_epoch, rc, false);
        }
        failure = std::make_exception_ptr(
            std::runtime_error(
                "launch_native_run_joined failed with code " + std::to_string(rc) + " " +
                format_native_run_identity(run)
            )
        );
    } else if (failure == nullptr) {
        note_native_run_launched(run.run_epoch);
    }
    if (failure != nullptr) std::rethrow_exception(failure);
    return !declined;
}

void ChipWorker::bind_peer_cancel(const ChipWorkerNativeRun &run, const int32_t *request) {
    validate_execution_process();
    void *storage = nullptr;
    NativeRunOpLease held;
    const NativeRunLease lease = acquire_native_run_op(run, NativeRunOp::BindPeerCancel, &storage, nullptr, &held);
    if (lease != NativeRunLease::Acquired) throw_native_run_lease_error(run, lease, "bind_peer_cancel");
    validate_execution_context();
    const int rc =
        peer_cancel_fn_ == nullptr ? PTO_RUNTIME_ERR_UNSUPPORTED : peer_cancel_fn_(device_ctx_, storage, request);
    if (rc != 0 && rc != PTO_RUNTIME_ERR_UNSUPPORTED)
        throw std::runtime_error("bind_peer_cancel failed with code " + std::to_string(rc));
}

void ChipWorker::detach_peer_cancel(const ChipWorkerNativeRun &run) noexcept {
    if (peer_cancel_fn_ == nullptr || run.run_epoch == 0) return;
    try {
        validate_execution_process();
        void *storage = nullptr;
        NativeRunOpLease held;
        const NativeRunLease lease =
            acquire_native_run_op(run, NativeRunOp::DetachPeerCancel, &storage, nullptr, &held);
        if (lease != NativeRunLease::Acquired) return;
        if (read_run_storage_tag(storage) != RunStorageTag::Canonical) return;
        (void)peer_cancel_fn_(device_ctx_, storage, nullptr);
    } catch (...) {}
}

bool ChipWorker::poll_native_run(const ChipWorkerNativeRun &run) { return poll_native_run_impl(run, false); }

SimplerNativeRunState ChipWorker::inspect_native_run_state(void *storage) const {
    SimplerNativeRunState state{};
    if (inspect_run_state_fn_ != nullptr) {
        const int rc = inspect_run_state_fn_(device_ctx_, storage, &state);
        if (rc != 0) throw std::runtime_error("inspect_run_state failed with code " + std::to_string(rc));
    }
    return state;
}

bool ChipWorker::poll_native_run_impl(
    const ChipWorkerNativeRun &run, bool observation_requested, SimplerNativeRunState *observed
) {
    validate_execution_process();
    void *storage = nullptr;
    NativeRunOpLease held;
    const NativeRunLease lease = acquire_native_run_op(run, NativeRunOp::Poll, &storage, nullptr, &held);
    // Completion already established answers the question without a device call. A run another
    // operation is inside reads as "not yet": a poll reports progress and never holds a thread.
    if (lease == NativeRunLease::Acquired || lease == NativeRunLease::AlreadyComplete) validate_execution_context();
    if (lease == NativeRunLease::AlreadyComplete) {
        if (observed != nullptr) *observed = inspect_native_run_state(storage);
        return true;
    }
    if (lease == NativeRunLease::Busy) return false;
    if (lease != NativeRunLease::Acquired) throw_native_run_lease_error(run, lease, "poll_native_run");

    const bool cooperative = observation_requested && progress_run_observation_fn_ != nullptr;
    int complete = 0;
    int rc = 0;
    if (cooperative) rc = progress_run_observation_fn_(device_ctx_, storage, &complete);
    else {
        const int poll = poll_run_fn_(device_ctx_, storage);
        if (poll == SIMPLER_NATIVE_RUN_POLL_COMPLETE) complete = 1;
        else if (poll != SIMPLER_NATIVE_RUN_POLL_NOT_READY) rc = poll;
    }
    const auto state = inspect_native_run_state(storage);
    if (observed != nullptr) *observed = state;
    check_run_context(state);
    if (complete == 1) note_native_run_completion(run.run_epoch, 0, false);
    // A pure physical poll still reports a completed retirement without consuming its semantic result.
    if ((cooperative || observed != nullptr || rc != 0) && state.verdict_code != 0 &&
        !native_run_diagnostics_await_stream(state))
        std::rethrow_exception(
            native_poll_failure(cooperative ? "progress_run_observation" : "poll_native_run", rc, run, state)
        );
    if (rc == SIMPLER_NATIVE_RUN_URMA_DRAIN_PENDING)
        throw NativeRunWaitIncomplete("native run completion wait incomplete; retry wait or finalize", true);
    if (rc != 0)
        std::rethrow_exception(
            native_poll_failure(cooperative ? "progress_run_observation" : "poll_native_run", rc, run)
        );
    if (complete != 0 && complete != 1) throw std::runtime_error("invalid native completion observation result");
    return complete != 0;
}

void ChipWorker::wait_native_run_completion(const ChipWorkerNativeRun &run) {
    validate_execution_process();
    void *storage = nullptr;
    NativeRunOpLease held;
    const NativeRunLease lease = acquire_native_run_op(run, NativeRunOp::WaitCompletion, &storage, nullptr, &held);
    if (lease == NativeRunLease::Acquired || lease == NativeRunLease::AlreadyComplete) validate_execution_context();
    if (lease == NativeRunLease::AlreadyComplete) return;
    if (lease != NativeRunLease::Acquired) throw_native_run_lease_error(run, lease, "wait_native_run_completion");
    const int rc = wait_run_completion_fn_(device_ctx_, storage);
    const auto state = inspect_native_run_state(storage);
    check_run_context(state);
    if (rc != 0 && state.verdict_code != 0 && !native_run_diagnostics_await_stream(state))
        std::rethrow_exception(native_poll_failure("wait_native_run_completion", rc, run, state));
    if (rc == SIMPLER_NATIVE_RUN_URMA_DRAIN_PENDING || rc == SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE) {
        throw NativeRunWaitIncomplete(
            "native run completion wait incomplete; retry wait or finalize", rc == SIMPLER_NATIVE_RUN_URMA_DRAIN_PENDING
        );
    }
    if (rc != 0) std::rethrow_exception(native_poll_failure("wait_native_run_completion", rc, run));
    note_native_run_completion(run.run_epoch, 0, false);
}

NativeRunVerdictProbe ChipWorker::collect_native_run_verdict(
    const ChipWorkerNativeRun &run, std::optional<std::chrono::steady_clock::time_point> deadline
) {
    validate_execution_process();
    if (collect_run_verdict_fn_ == nullptr) return NativeRunVerdictProbe::Incomplete;
    void *storage = nullptr;
    NativeRunOpLease held;
    const NativeRunLease lease = acquire_native_run_op(run, NativeRunOp::Wait, &storage, nullptr, &held, deadline);
    if (lease == NativeRunLease::Acquired || lease == NativeRunLease::AlreadyComplete) validate_execution_context();
    if (lease == NativeRunLease::AlreadyComplete) return NativeRunVerdictProbe::Complete;
    if (deadline.has_value() && (lease == NativeRunLease::Busy || lease == NativeRunLease::Reserved))
        return NativeRunVerdictProbe::Incomplete;
    if (lease != NativeRunLease::Acquired) throw_native_run_lease_error(run, lease, "collect_native_run_verdict");
    int timeout_ms = -1;
    if (deadline.has_value()) {
        if (*deadline == std::chrono::steady_clock::time_point::min()) {
            timeout_ms = 0;
        } else {
            const auto now = std::chrono::steady_clock::now();
            if (now >= *deadline) return NativeRunVerdictProbe::Incomplete;
            const auto left = std::chrono::ceil<std::chrono::milliseconds>(*deadline - now).count();
            timeout_ms = left <= 0 ? 0 : static_cast<int>(std::min<int64_t>(left, std::numeric_limits<int>::max()));
        }
    }
    return collect_native_run_verdict_held(run, storage, timeout_ms);
}

NativeRunVerdictProbe
ChipWorker::collect_native_run_verdict_held(const ChipWorkerNativeRun &run, void *storage, int timeout_ms) {
    const int rc = collect_run_verdict_fn_(device_ctx_, storage, timeout_ms);
    const auto state = inspect_native_run_state(storage);
    check_run_context(state);
    if (state.verdict_code != 0 && (rc == state.verdict_code || !native_run_diagnostics_await_stream(state)))
        std::rethrow_exception(native_poll_failure("collect_native_run_verdict", rc, run, state));
    if (inspect_run_state_fn_ != nullptr &&
        (rc == 0 || rc == SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE || rc == SIMPLER_NATIVE_RUN_URMA_DRAIN_PENDING)) {
        if (!state.stream_settled) return NativeRunVerdictProbe::Incomplete;
        return rc == 0 ? NativeRunVerdictProbe::Complete : NativeRunVerdictProbe::DrainPending;
    }
    if (rc == SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE) return NativeRunVerdictProbe::Incomplete;
    if (rc == SIMPLER_NATIVE_RUN_URMA_DRAIN_PENDING) return NativeRunVerdictProbe::DrainPending;
    if (rc == SIMPLER_NATIVE_RUN_POLL_ERROR || rc == SIMPLER_NATIVE_RUN_URMA_DRAIN_FAILED) {
        std::rethrow_exception(native_poll_failure("collect_native_run_verdict", rc, run));
    }
    if (rc != 0) {
        note_native_run_result(run.run_epoch, rc);
        throw std::runtime_error("collect_native_run_verdict failed with code " + std::to_string(rc));
    }
    note_native_run_result(run.run_epoch, 0);
    return NativeRunVerdictProbe::Complete;
}

void ChipWorker::observe_ended_native_run(const ChipWorkerNativeRun &run) {
    wait_native_run_impl(run, true);
    if (inspect_run_state_fn_ != nullptr) return;
    int pending_rc = 0;
    {
        std::lock_guard<std::mutex> lk(native_run_mu_);
        const auto it = native_runs_.find(run.run_epoch);
        if (it != native_runs_.end()) pending_rc = it->second->fallback_first_error;
    }
    if (pending_rc != 0) {
        throw std::runtime_error(
            "finalize_native_run failed with code " + std::to_string(pending_rc) + " " + format_native_run_identity(run)
        );
    }
}

bool ChipWorker::attach_native_run_borrow(uint64_t run_epoch, uint64_t borrow_id) noexcept {
    if (run_epoch == 0 || borrow_id == 0) return false;
    try {
        std::lock_guard<std::mutex> lk(native_run_mu_);
        const auto it = native_runs_.find(run_epoch);
        if (it == native_runs_.end() || it->second->destruction_unknown) return false;
        it->second->attached_borrow_id = borrow_id;
        return true;
    } catch (...) {
        return false;
    }
}

void ChipWorker::wait_native_run(const ChipWorkerNativeRun &run) { wait_native_run_impl(run, false); }

void ChipWorker::wait_native_run_impl(const ChipWorkerNativeRun &run, bool report_error) {
    validate_execution_process();
    void *storage = nullptr;
    NativeRunOpLease held;
    const NativeRunLease lease = acquire_native_run_op(run, NativeRunOp::Wait, &storage, nullptr, &held);
    if (lease == NativeRunLease::Acquired || lease == NativeRunLease::AlreadyComplete) validate_execution_context();
    if (lease == NativeRunLease::AlreadyComplete) return;
    if (lease != NativeRunLease::Acquired) throw_native_run_lease_error(run, lease, "wait_native_run");

    int wait_rc = 0;
    std::exception_ptr failure;
    try {
        if (report_error && collect_run_verdict_fn_ != nullptr && inspect_run_state_fn_ != nullptr &&
            native_run_diagnostics_await_stream(inspect_native_run_state(storage)) &&
            collect_native_run_verdict_held(run, storage, -1) == NativeRunVerdictProbe::Incomplete) {
            throw NativeRunWaitIncomplete("retired run is waiting for its stream verdict", true);
        }
        wait_rc = wait_run_fn_(device_ctx_, storage);
        const auto state = inspect_native_run_state(storage);
        check_run_context(state);
        if (report_error && inspect_run_state_fn_ != nullptr && state.verdict_code != 0 &&
            (wait_rc == state.verdict_code || !native_run_diagnostics_await_stream(state)))
            std::rethrow_exception(native_poll_failure("finalize_native_run", wait_rc, run, state));
        if (wait_rc == SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE) {
            throw NativeRunWaitIncomplete("native run wait incomplete; retry wait or finalize", true);
        }
        if (report_error && inspect_run_state_fn_ != nullptr && wait_rc != 0)
            std::rethrow_exception(native_poll_failure("finalize_native_run", wait_rc, run));
    } catch (...) {
        failure = std::current_exception();
    }
    // Cache the observer once, independently of whether device last use is proved.
    // An exception or incomplete wait leaves the observation retryable.
    if (failure == nullptr) note_native_run_wait(run.run_epoch, storage, wait_rc);
    if (failure != nullptr) std::rethrow_exception(failure);
}

void ChipWorker::finalize_native_run(const ChipWorkerNativeRun &run) { finalize_native_run_impl(run, nullptr); }

void ChipWorker::finalize_native_run_impl(
    const ChipWorkerNativeRun &run, bool *no_submission_released, bool deliver_outputs, bool *context_destroyed,
    bool *last_use_proved, std::optional<std::chrono::steady_clock::time_point> deadline, bool retry_cleanup,
    bool *deadline_expired
) {
    if (no_submission_released != nullptr) *no_submission_released = false;
    if (context_destroyed != nullptr) *context_destroyed = false;
    if (last_use_proved != nullptr) *last_use_proved = false;
    if (deadline_expired != nullptr) *deadline_expired = false;
    validate_execution_process();
    const NativeRunFinalizeOutcome outcome =
        finalize_native_run_epoch(run.run_epoch, &run, FinalizeMode::Caller, deliver_outputs, deadline, retry_cleanup);
    if (context_destroyed != nullptr) *context_destroyed = outcome.context_destroyed;
    if (deadline_expired != nullptr) *deadline_expired = outcome.deadline_expired;
    if (no_submission_released != nullptr && outcome.captured == nullptr &&
        (outcome.fault == FinalizeFault::None || outcome.fault == FinalizeFault::Failed)) {
        *no_submission_released = outcome.no_submission_released;
    }
    if (last_use_proved != nullptr && outcome.captured == nullptr && outcome.context_destroyed &&
        (outcome.fault == FinalizeFault::None || outcome.fault == FinalizeFault::Failed)) {
        *last_use_proved = outcome.last_use_proved;
    }
    // The original exception outranks any reason this call could name for it: it is what actually
    // happened, and replacing it would discard the runtime's own account of the failure.
    if (outcome.captured != nullptr) std::rethrow_exception(outcome.captured);
    switch (outcome.fault) {
    case FinalizeFault::None:
        return;
    case FinalizeFault::Stale:
        throw std::runtime_error(
            "finalize_native_run: native-run token is stale or already finalized " + format_native_run_identity(run)
        );
    case FinalizeFault::Reserved:
        throw std::runtime_error(
            "finalize_native_run: another finalization is in progress " + format_native_run_identity(run)
        );
    case FinalizeFault::NonDestroying:
        throw std::runtime_error(
            "finalize_native_run returned success without destroying the run context " + format_native_run_identity(run)
        );
    case FinalizeFault::UnknownDestruction:
        throw std::runtime_error(
            "finalize_native_run left the run context in an unknown state " + format_native_run_identity(run)
        );
    case FinalizeFault::Failed: {
        if (outcome.rc == SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE || outcome.rc == SIMPLER_NATIVE_RUN_URMA_DRAIN_PENDING) {
            throw NativeRunWaitIncomplete(
                "finalize_native_run incomplete with code " + std::to_string(outcome.rc) + " " +
                    format_native_run_identity(run),
                true
            );
        }
        const auto message = "finalize_native_run failed with code " + std::to_string(outcome.rc) + " " +
                             format_native_run_identity(run);
        if (outcome.verdict_origin != SIMPLER_RUN_VERDICT_NONE)
            throw NativeRunVerdictError(outcome.rc, outcome.verdict_origin, message);
        throw std::runtime_error(message);
    }
    }
}

void ChipWorker::clear_finalize_reservation_noexcept(uint64_t run_epoch) noexcept {
    try {
        std::lock_guard<std::mutex> lk(native_run_mu_);
        const auto it = native_runs_.find(run_epoch);
        if (it != native_runs_.end()) it->second->finalize_reserved = false;
        native_run_ops_done_.notify_all();
    } catch (...) {
        // The reservation stands and the run stays unreachable to every other operation, which is
        // the isolated state this would otherwise have to reach by a path that can also fail.
    }
}

/**
 * The one finalization protocol, shared by the caller's finalize and by teardown.
 *
 * Nothing in here allocates: every reason it can report is an enumerator and a code, every
 * exception it can meet is either the runtime's own — captured, which `std::current_exception` does
 * without allocating — or the bookkeeping mutex's, which is caught and leaves the reservation
 * disposed of either way. Teardown differs in exactly two ways, both stated below: it identifies
 * the run by epoch alone, and it never leaves a run eligible for another attempt.
 */
ChipWorker::NativeRunFinalizeOutcome ChipWorker::finalize_native_run_epoch(
    uint64_t run_epoch, const ChipWorkerNativeRun *token, FinalizeMode mode, bool deliver_outputs,
    std::optional<std::chrono::steady_clock::time_point> deadline, bool retry_cleanup
) noexcept {
    const bool teardown = mode == FinalizeMode::Teardown;
    const bool transfer = mode == FinalizeMode::FrameworkTransfer;
    NativeRunFinalizeOutcome outcome;
    void *storage = nullptr;
    size_t storage_bytes = 0;
    bool reserved = false;
    try {
        std::unique_lock<std::mutex> lk(native_run_mu_);
        const auto found = native_runs_.find(run_epoch);
        if (terminal_reclamation_fenced_) {
            outcome.fault = FinalizeFault::Reserved;
            return outcome;
        }
        if ((!teardown && native_runs_closing_) || found == native_runs_.end() || found->second->destruction_unknown ||
            (token != nullptr &&
             (found->second->lease_generation != token->generation || found->second->slot_id != token->slot_id)) ||
            !native_run_op_admits_phase(NativeRunOp::Finalize, found->second->phase)) {
            if (!teardown) outcome.fault = FinalizeFault::Stale;
            return outcome;
        }
        // Exactly one finalizer, decided here and independently of the run's execution phase. The
        // phase itself is left alone: an operation finishing during the drain below still has to
        // be able to advance it, and overwriting it is what would make this call repeat a wait
        // that already ran and discard its error.
        if (found->second->finalize_reserved) {
            if (deadline) {
                outcome.deadline_expired = true;
                outcome.fault = FinalizeFault::Failed;
                outcome.rc = SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE;
            } else if (!teardown) {
                outcome.fault = FinalizeFault::Reserved;
            }
            return outcome;
        }
        if (transfer && found->second->ops_in_flight != 0) {
            outcome.fault = FinalizeFault::Reserved;
            return outcome;
        }
        found->second->finalize_reserved = true;
        reserved = true;

        // Drain whatever operation is already inside the runtime for this run. The wait releases
        // this mutex so that operation can reach its own tail, and the reservation above stops a
        // new one starting. Re-looked-up after every wake, never carried.
        for (;;) {
            const auto current = native_runs_.find(run_epoch);
            if (current == native_runs_.end()) return outcome;
            if (current->second->ops_in_flight == 0) {
                storage = current->second->storage.data();
                storage_bytes = current->second->storage.size();
                break;
            }
            if (!deadline) {
                native_run_ops_done_.wait(lk);
            } else if (native_run_ops_done_.wait_until(lk, *deadline) == std::cv_status::timeout) {
                const auto expired = native_runs_.find(run_epoch);
                if (expired != native_runs_.end()) expired->second->finalize_reserved = false;
                native_run_ops_done_.notify_all();
                outcome.deadline_expired = true;
                outcome.fault = FinalizeFault::Failed;
                outcome.rc = SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE;
                return outcome;
            }
        }
    } catch (...) {
        // The bookkeeping mutex or the drain wait failed. The run never reached the runtime, so it
        // is certainly intact; the reservation this call took is given back so another finalization
        // can still close it.
        outcome.captured = std::current_exception();
        if (reserved) clear_finalize_reservation_noexcept(run_epoch);
        return outcome;
    }

    try {
        validate_execution_context();
    } catch (...) {
        outcome.captured = std::current_exception();
        clear_finalize_reservation_noexcept(run_epoch);
        return outcome;
    }

    // Read after the drain, not before it: an operation that completed while this call was
    // waiting established completion and may have recorded the error this call has to report.
    NativeRunPhase phase = NativeRunPhase::PREPARED;
    int persisted_rc = 0;
    bool persisted = false;
    bool result_observed = false;
    SimplerNativeRunState native_state{};
    try {
        if (read_run_storage_tag(storage) == RunStorageTag::Canonical) native_state = inspect_native_run_state(storage);
        std::lock_guard<std::mutex> lk(native_run_mu_);
        const auto it = native_runs_.find(run_epoch);
        if (it == native_runs_.end()) return outcome;
        phase = it->second->phase;
        if (inspect_run_state_fn_ != nullptr) {
            persisted_rc = native_state.verdict_code;
            persisted = persisted_rc != 0;
            result_observed = native_state.stream_settled;
        } else {
            persisted_rc = it->second->fallback_first_error;
            persisted = persisted_rc != 0;
            result_observed = it->second->fallback_wait_observed;
        }
    } catch (...) {
        outcome.captured = std::current_exception();
        clear_finalize_reservation_noexcept(run_epoch);
        return outcome;
    }
    using Clock = std::chrono::steady_clock;
    constexpr auto stopped_run_close_budget = std::chrono::milliseconds(50);
    const auto recover_stopped_failure = [&](const SimplerNativeRunState &state) {
        return teardown && retry_finalize_run_fn_ != nullptr && state.chip_stopped && !state.last_use_proved &&
               state.verdict_code != 0 && state.context_refusal_code == 0;
    };
    const bool close_retries_failure = recover_stopped_failure(native_state);
    const auto retry_finalize = [&](Clock::time_point end) {
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end.time_since_epoch());
        return retry_finalize_run_fn_(device_ctx_, storage, ns.count());
    };
    const bool needs_wait = !transfer && !result_observed &&
                            (phase == NativeRunPhase::LAUNCHED || phase == NativeRunPhase::REAPED) &&
                            wait_run_fn_ != nullptr;

    bool entered_finalize = false;
    int finalize_rc = 0;

    // This call's own wait records its outcome where every other operation records one, and before
    // the teardown below can run. A later call on a retained handle then reads completion and this
    // error instead of waiting again and replacing it.
    const bool use_retry_finalize = retry_cleanup && deadline.has_value();
    if (use_retry_finalize && (std::chrono::steady_clock::now() >= *deadline || retry_finalize_run_fn_ == nullptr)) {
        clear_finalize_reservation_noexcept(run_epoch);
        outcome.deadline_expired = true;
        outcome.fault = FinalizeFault::Failed;
        outcome.rc = SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE;
        return outcome;
    }
    if (needs_wait && !use_retry_finalize && !close_retries_failure) {
        int wait_rc = 0;
        try {
            wait_rc = wait_run_fn_(device_ctx_, storage);
            const auto wait_state = inspect_native_run_state(storage);
            check_run_context(wait_state);
            if (wait_rc == SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE) {
                throw NativeRunWaitIncomplete("native run wait incomplete; retry wait or finalize", true);
            }
        } catch (...) {
            outcome.captured = std::current_exception();
        }
        if (outcome.captured == nullptr) {
            note_native_run_wait(run_epoch, storage, wait_rc);
            if (wait_rc != 0 && !persisted) {
                persisted_rc = wait_rc;
                persisted = true;
            }
        }
    }

    if (outcome.captured == nullptr) {
        entered_finalize = true;
        try {
            const int deliver = deliver_outputs && (!persisted || persisted_rc == 0) ? 1 : 0;
            if (transfer) {
                finalize_rc = transfer_completed_run_fn_(device_ctx_, storage);
            } else if (use_retry_finalize) {
                finalize_rc = retry_finalize(*deadline);
            } else if (close_retries_failure) {
                finalize_rc = retry_finalize(Clock::now() + stopped_run_close_budget);
            } else {
                finalize_rc = finalize_run_fn_(device_ctx_, storage, deliver);
                // Ordinary close can itself observe the first error. Give the
                // now-stopped Run one bounded reconciliation before isolation.
                if (teardown && finalize_rc != 0 && read_run_storage_tag(storage) == RunStorageTag::Canonical &&
                    recover_stopped_failure(inspect_native_run_state(storage))) {
                    finalize_rc = retry_finalize(Clock::now() + stopped_run_close_budget);
                }
            }
        } catch (...) {
            outcome.captured = std::current_exception();
        }
    }

    // The tag is only meaningful for a call that returned. A throw out of the teardown says
    // nothing about how far it got — it may already have released resources while the tag still
    // reads as a live context — so that case is isolated rather than offered for a retry.
    if (entered_finalize && outcome.captured == nullptr) {
        native_state = {};
        outcome.no_submission_released = consume_released_preparation(storage, storage_bytes, run_epoch);
        if (!outcome.no_submission_released) {
            outcome.last_use_proved = consume_proved_last_use(
                storage, storage_bytes, run_epoch, inspect_run_state_fn_ ? &native_state : nullptr
            );
        }
    }
    const RunStorageTag tag = entered_finalize ? read_run_storage_tag(storage) : RunStorageTag::Canonical;
    if (entered_finalize && outcome.captured == nullptr && tag == RunStorageTag::Canonical) {
        try {
            native_state = inspect_native_run_state(storage);
        } catch (...) {
            outcome.captured = std::current_exception();
        }
    }
    const bool threw = outcome.captured != nullptr;
    uint64_t borrow_to_release = 0;
    bool borrow_safe_release = false;
    try {
        std::lock_guard<std::mutex> lk(native_run_mu_);
        const auto it = native_runs_.find(run_epoch);
        if (it != native_runs_.end()) {
            NativeRunEntry &entry = *it->second;
            if (tag == RunStorageTag::Destroyed && !threw) {
                borrow_to_release = entry.attached_borrow_id;
                entry.attached_borrow_id = 0;
                borrow_safe_release =
                    (finalize_rc == 0 && !persisted) || outcome.no_submission_released || outcome.last_use_proved;
                auto &cache = runtime_bufs_[entry.slot_id];
                if (cache.data() == nullptr) cache = std::move(entry.storage);
                native_runs_.erase(it);
                outcome.context_destroyed = true;
            } else if (!entered_finalize && !teardown) {
                // The wait threw: the teardown was never reached, so the run is certainly intact
                // and may be finalized again. Its phase is left as it stands rather than restored
                // from the pre-wait capture — anything recorded since is an established fact.
                entry.finalize_reserved = false;
            } else if (tag == RunStorageTag::Canonical && !threw && finalize_rc != 0 && !teardown) {
                // The context refusal: the run is intact and this caller may try again on a valid
                // context. The phase keeps what the wait recorded, so that retry reads completion
                // and the persisted error instead of waiting a second time.
                entry.finalize_reserved = false;
            } else {
                // Everything else leaves teardown progress unknown, and teardown mode treats every
                // non-destroyed outcome this way so a refused run cannot be attempted forever.
                // Nothing further reaches this run and nothing it holds is recycled.
                borrow_to_release = entry.attached_borrow_id;
                entry.attached_borrow_id = 0;
                borrow_safe_release = false;
                entry.destruction_unknown = true;
                entry.finalize_reserved = false;
                if (!threw && finalize_rc == 0 && !persisted) {
                    outcome.fault = tag == RunStorageTag::Canonical ? FinalizeFault::NonDestroying :
                                                                      FinalizeFault::UnknownDestruction;
                }
            }
        }
        native_run_ops_done_.notify_all();
    } catch (...) {
        // The outcome above is what the runtime established and is reported unchanged; only this
        // call's own bookkeeping failed, and a reservation left behind isolates the run rather
        // than offering it to a second teardown.
        if (!threw) outcome.captured = std::current_exception();
        return outcome;
    }
    if (borrow_to_release != 0) {
        try {
            if (device_settle_retained_caller_buffers_ctx_fn_ != nullptr) {
                (void)device_settle_retained_caller_buffers_ctx_fn_(
                    device_ctx_, borrow_to_release, run_epoch, borrow_safe_release ? 1 : 0
                );
            } else if (device_release_caller_buffers_ctx_fn_ != nullptr) {
                (void)device_release_caller_buffers_ctx_fn_(
                    device_ctx_, borrow_to_release, borrow_safe_release ? 0 : 1
                );
            }
        } catch (...) {}
    }

    if (threw || outcome.fault != FinalizeFault::None) return outcome;
    if (tag == RunStorageTag::Canonical && run_context_refused(native_state)) {
        try {
            check_run_context(native_state);
        } catch (...) {
            outcome.captured = std::current_exception();
        }
        return outcome;
    }
    if (use_retry_finalize && tag == RunStorageTag::Canonical &&
        (finalize_rc == SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE || finalize_rc == SIMPLER_NATIVE_RUN_URMA_DRAIN_PENDING)) {
        outcome.deadline_expired = true;
        outcome.fault = FinalizeFault::Failed;
        outcome.rc = finalize_rc;
        return outcome;
    }
    const int rc = finalize_rc != 0 ? finalize_rc : (persisted ? persisted_rc : 0);
    if (rc != 0 || native_state.verdict_code != 0) {
        outcome.fault = FinalizeFault::Failed;
        outcome.verdict_origin = static_cast<SimplerRunVerdictOrigin>(native_state.verdict_origin);
        outcome.rc = native_state.verdict_code != 0 ? native_state.verdict_code : rc;
    }
    return outcome;
}

RunRetentionProbeReport ChipWorker::probe_run_retention(
    const ChipWorkerNativeRun &run, const ChipWorkerNativeRun &successor, const RunRetentionProbeConfig &config
) {
    if (probe_run_retention_fn_ == nullptr) {
        throw std::runtime_error(
            "this runtime module exports no run-retention fixture; it measures a stream-level property and only "
            "onboard modules carry it"
        );
    }
    const bool want_successor = config.launch_successor != 0;
    if (run.slot_id >= runtime_bufs_.size()) {
        throw std::runtime_error("native-run token slot is outside the runtime PipelineContract");
    }
    if (want_successor && (successor.slot_id >= runtime_bufs_.size() || successor.slot_id == run.slot_id)) {
        throw std::runtime_error("probe_run_retention needs the successor on a different pipeline slot");
    }

    // Leased like any other operation, and both runs when the fixture drives both: the call
    // dereferences each carrier it is handed, so neither may be finalized underneath it. The lease
    // also checks each token's generation, which this path did not.
    void *storage = nullptr;
    void *successor_storage = nullptr;
    NativeRunOpLease held;
    NativeRunOpLease successor_held;
    const NativeRunLease lease = want_successor ?
                                     acquire_native_run_pair(
                                         successor, run, NativeRunOp::ProbeSuccessor, &successor_storage, &storage,
                                         &successor_held, &held, LeaseWait::Block
                                     ) :
                                     acquire_native_run_op(run, NativeRunOp::Probe, &storage, nullptr, &held);
    if (lease != NativeRunLease::Acquired) {
        throw std::runtime_error(
            "probe_run_retention needs a launched, undrained predecessor and a prepared successor " +
            format_native_run_identity(run)
        );
    }

    RunRetentionProbeReport report{};
    if (want_successor) {
        std::lock_guard<std::mutex> lock(native_run_mu_);
        native_runs_.at(successor.run_epoch)->launch_attempted = true;
    }
    const int rc =
        probe_run_retention_fn_(device_ctx_, storage, want_successor ? successor_storage : nullptr, &config, &report);
    if (rc != 0) {
        throw std::runtime_error(
            "probe_run_retention refused its arguments with code " + std::to_string(rc) + " " +
            format_native_run_identity(run)
        );
    }
    if (want_successor) {
        const int successor_rc =
            report.successor_launch_rc != 0 ? report.successor_launch_rc : report.successor_drain_rc;
        if (successor_rc == 0) {
            note_native_run_completion(successor.run_epoch, 0);
        } else {
            // The probe delivered a verdict, but a partial launch or failed drain
            // still requires separate evidence of physical completion.
            note_native_run_launched(successor.run_epoch);
            note_native_run_result(successor.run_epoch, successor_rc);
        }
    }
    return report;
}

void ChipWorker::cleanup_native_runs_noexcept() noexcept {
    if (terminal_reclamation_fenced_) return;
    if (device_ctx_ == nullptr || finalize_run_fn_ == nullptr) {
        return;
    }
    // One eligible run at a time, re-found under the lock each round: no container is built, so
    // this path allocates nothing, and the finalization below is the same protocol a caller's
    // finalize runs. Progress is guaranteed because teardown mode leaves every run it touches
    // either gone or isolated, so no run can be selected twice.
    for (;;) {
        uint64_t run_epoch = 0;
        bool found = false;
        {
            std::lock_guard<std::mutex> lk(native_run_mu_);
            for (const auto &candidate : native_runs_) {
                const NativeRunEntry &entry = *candidate.second;
                if (entry.destruction_unknown || entry.finalize_reserved) continue;
                if (!native_run_op_admits_phase(NativeRunOp::Finalize, entry.phase)) continue;
                run_epoch = candidate.first;
                found = true;
                break;
            }
        }
        if (!found) break;
        // The outcome is dropped: there is no caller left to report it to, and it is already
        // recorded against the run it belongs to.
        (void)finalize_native_run_epoch(run_epoch, nullptr, FinalizeMode::Teardown);
    }
}

size_t ChipWorker::abandon_unproven_native_run_storage() noexcept {
    // Settle retained caller-buffer borrows one by one without heap allocation so low-memory
    // teardown never throws from a noexcept abandonment path.
    for (;;) {
        uint64_t run_epoch = 0;
        uint64_t borrow_id = 0;
        {
            std::lock_guard<std::mutex> lk(native_run_mu_);
            for (const auto &entry : native_runs_) {
                if (entry.second->attached_borrow_id != 0) {
                    run_epoch = entry.first;
                    borrow_id = entry.second->attached_borrow_id;
                    entry.second->attached_borrow_id = 0;
                    break;
                }
            }
        }
        if (borrow_id == 0) break;
        try {
            if (device_settle_retained_caller_buffers_ctx_fn_ != nullptr) {
                (void)device_settle_retained_caller_buffers_ctx_fn_(device_ctx_, borrow_id, run_epoch, 0);
            } else if (device_release_caller_buffers_ctx_fn_ != nullptr) {
                (void)device_release_caller_buffers_ctx_fn_(device_ctx_, borrow_id, 1);
            }
        } catch (...) {}
    }
    size_t abandoned = 0;
    std::lock_guard<std::mutex> lk(native_run_mu_);
    for (const auto &entry : native_runs_) {
        const uint32_t slot = entry.second->slot_id;
        if (slot >= runtime_bufs_.size()) continue;
        if (entry.second->storage.data() == nullptr) continue;
        entry.second->storage.abandon();
        ++abandoned;
        std::fprintf(
            stderr,
            "ChipWorker: abandoning the run storage of set %u; its carrier could not be proved destroyed, so the "
            "block is not returned to the allocator\n",
            slot
        );
    }
    return abandoned;
}

size_t ChipWorker::unproven_native_run_count() const noexcept {
    // Entries remain until destruction is proved, including live preparation/launched runs,
    // isolated runs and runs reserved by an active finalization. Any tracked entry blocks
    // communication-resource release, even when no teardown sweep has run.
    std::lock_guard<std::mutex> lk(native_run_mu_);
    return native_runs_.size();
}

size_t ChipWorker::count_unobserved_completed_locked() const noexcept {
    // Every entry whose completion is recorded and whose teardown is not in
    // doubt, including one a finalization already owns: that finalization has
    // not returned the carrier yet, so the footprint is still this run's.
    size_t backlog = 0;
    for (const auto &item : native_runs_) {
        const NativeRunEntry &entry = *item.second;
        if (entry.phase == NativeRunPhase::REAPED && !entry.destruction_unknown) ++backlog;
    }
    if (backlog > unobserved_completed_high_water_) unobserved_completed_high_water_ = backlog;
    return backlog;
}

size_t ChipWorker::unobserved_completed_run_count() const noexcept {
    std::lock_guard<std::mutex> lk(native_run_mu_);
    return count_unobserved_completed_locked();
}

size_t ChipWorker::unobserved_completed_run_high_water() const noexcept {
    std::lock_guard<std::mutex> lk(native_run_mu_);
    (void)count_unobserved_completed_locked();
    return unobserved_completed_high_water_;
}

void ChipWorker::unregister_callable(int32_t callable_id) {
    if (!initialized_) {
        throw std::runtime_error("ChipWorker not initialized; call init() first");
    }
    validate_execution_context();
    int rc = unregister_callable_fn_(device_ctx_, callable_id);
    if (rc != 0) {
        throw std::runtime_error("unregister_callable failed with code " + std::to_string(rc));
    }
    callable_artifacts_.erase(callable_id);
}

size_t ChipWorker::aicpu_dlopen_count() const {
    if (!initialized_) {
        return 0;
    }
    return get_aicpu_dlopen_count_fn_(device_ctx_);
}

void ChipWorker::flush_diagnostics(int timeout_ms) {
    if (!initialized_) {
        throw std::runtime_error("ChipWorker not initialized; call init() first");
    }
    validate_execution_context();
    if (flush_diagnostics_fn_ == nullptr) return;  // this module retains no run: nothing is deferred
    char error[512] = {};
    const int rc = flush_diagnostics_fn_(device_ctx_, timeout_ms, error, sizeof(error));
    if (rc != 0) {
        throw std::runtime_error(std::string("ChipWorker::flush_diagnostics failed: ") + error);
    }
}

size_t ChipWorker::committed_device_memory() const {
    if (!initialized_) {
        return 0;
    }
    return device_committed_memory_fn_(device_ctx_);
}

DeviceMemoryInfo ChipWorker::device_memory_info() const {
    if (!initialized_) {
        throw std::runtime_error("ChipWorker not initialized; call init() first");
    }
    validate_execution_context();
    DeviceMemoryInfo info{};
    int rc = device_memory_info_fn_(device_ctx_, &info);
    if (rc == PTO_RUNTIME_ERR_UNSUPPORTED) {
        throw UnsupportedRuntimeOperation("device_memory_info is not supported by this runtime");
    }
    if (rc != 0) {
        throw std::runtime_error("device_memory_info failed with code " + std::to_string(rc));
    }
    return info;
}

std::pair<uint64_t, uint64_t> ChipWorker::get_fixed_memory_window(int32_t core_id) const {
    if (!initialized_) throw std::runtime_error("ChipWorker not initialized; call init() first");
    validate_execution_context();
    if (!has_fixed_memory_windows()) throw UnsupportedRuntimeOperation("platform has no fixed memory windows");
    uint64_t base = 0, bytes = 0;
    const int rc = get_fixed_memory_window_fn_(device_ctx_, core_id, &base, &bytes);
    if (rc == PTO_RUNTIME_ERR_UNSUPPORTED) throw UnsupportedRuntimeOperation("device has no global memory window");
    if (rc == PTO_RUNTIME_ERR_INVALID_ARGUMENT) throw std::invalid_argument("invalid memory window core ID");
    if (rc != 0 || bytes == 0)
        throw std::runtime_error("get_fixed_memory_window failed with code " + std::to_string(rc));
    return {base, bytes};
}

size_t ChipWorker::host_dlopen_count() const {
    if (!initialized_) {
        return 0;
    }
    return get_host_dlopen_count_fn_(device_ctx_);
}

size_t ChipWorker::run_stream_set_create_count() const {
    if (!initialized_) {
        return 0;
    }
    return get_run_stream_set_create_count_fn_(device_ctx_);
}

uint32_t ChipWorker::last_scheduler_runtime_mode() const {
    if (!initialized_ || get_last_scheduler_runtime_mode_fn_ == nullptr) {
        return 0;
    }
    return get_last_scheduler_runtime_mode_fn_(device_ctx_);
}

size_t ChipWorker::scheduler_mode_publish_count() const {
    if (!initialized_ || get_scheduler_mode_publish_count_fn_ == nullptr) {
        return 0;
    }
    return get_scheduler_mode_publish_count_fn_(device_ctx_);
}

void *ChipWorker::create_comm_stream_checked(const char *op_name) {
    int rc = ensure_acl_ready_fn_(device_ctx_, device_id_);
    if (rc != 0) {
        std::string msg = op_name;
        msg += ": ensure_acl_ready failed with code ";
        msg += std::to_string(rc);
        throw std::runtime_error(msg);
    }
    return create_comm_stream_fn_(device_ctx_);
}

int ChipWorker::destroy_comm_stream_best_effort(void *stream, int *rc) {
    if (stream == nullptr || device_ctx_ == nullptr || destroy_comm_stream_fn_ == nullptr) {
        return 0;
    }
    int srv = destroy_comm_stream_fn_(device_ctx_, stream);
    if (srv != 0 && rc != nullptr && *rc == 0) {
        *rc = srv;
    }
    return srv;
}

ChipWorker::CommSession *ChipWorker::find_comm_session(uint64_t comm_handle) {
    auto it = comm_session_index_.find(comm_handle);
    if (it == comm_session_index_.end() || it->second >= comm_sessions_.size()) {
        return nullptr;
    }
    CommSession &session = comm_sessions_[it->second];
    if (reinterpret_cast<uint64_t>(session.handle) != comm_handle) {
        return nullptr;
    }
    return &session;
}

ChipWorker::CommSession *ChipWorker::create_comm_session(void *handle, void *stream, bool is_base) {
    if (handle == nullptr) {
        return nullptr;
    }
    uint64_t key = reinterpret_cast<uint64_t>(handle);
    if (comm_session_index_.find(key) != comm_session_index_.end()) {
        return nullptr;
    }
    CommSession session{};
    session.handle = handle;
    session.stream = stream;
    session.is_base = is_base;
    comm_sessions_.push_back(session);
    size_t index = comm_sessions_.size() - 1;
    comm_session_index_[key] = index;
    return &comm_sessions_[index];
}

template <typename Begin, typename Vote, typename Release, typename Finish>
int ChipWorker::run_comm_release(
    void *handle, bool has_owner, bool can_vote, const char *invalid_owner, Begin begin, Vote vote, Release release,
    Finish finish
) {
    bool deferred = has_retryable_comm_deferral();
    if (deferred && !can_vote) {
        if (handle != nullptr && comm_publish_cleanup_failure_fn_ != nullptr) {
            comm_publish_cleanup_failure_fn_(handle);
        }
        throw std::runtime_error("communication resource reclamation is unconfirmed");
    }
    bool guarded = false;
    if (has_owner) {
        const int rc = begin();
        if (rc == 0) {
            guarded = true;
        } else if (rc == PTO_RUNTIME_ERR_INVALID_STATE && can_vote) {
            deferred = true;
        } else {
            if (handle != nullptr && comm_publish_cleanup_failure_fn_ != nullptr) {
                comm_publish_cleanup_failure_fn_(handle);
            }
            throw std::runtime_error(invalid_owner);
        }
    }

    int rc;
    try {
        rc = deferred ? vote() : release();
    } catch (...) {
        if (guarded) (void)finish(SIMPLER_DOMAIN_RELEASE_UNCONFIRMED);
        comm_reclamation_unconfirmed_ = true;
        retain_unconfirmed_comm_cleanup();
        throw;
    }
    const bool retry = rc == COMM_DOMAIN_ADMISSION_STOPPED;
    const int status = retry                ? SIMPLER_DOMAIN_RELEASE_DEFERRED :
                       rc == 0 && !deferred ? SIMPLER_DOMAIN_RELEASE_CONFIRMED :
                                              SIMPLER_DOMAIN_RELEASE_UNCONFIRMED;
    const int settled = guarded ? finish(status) : 0;
    if (settled != 0 || rc == COMM_RECLAMATION_UNCONFIRMED ||
        (guarded && status == SIMPLER_DOMAIN_RELEASE_UNCONFIRMED)) {
        comm_reclamation_unconfirmed_ = true;
        retain_unconfirmed_comm_cleanup();
        return COMM_RECLAMATION_UNCONFIRMED;
    }
    return rc;
}

int ChipWorker::destroy_comm_session(CommSession &session) {
    if (has_irrecoverable_comm_failure()) {
        if (session.handle != nullptr && comm_publish_cleanup_failure_fn_ != nullptr) {
            comm_publish_cleanup_failure_fn_(session.handle);
        }
        return COMM_RECLAMATION_UNCONFIRMED;
    }
    const uint64_t session_id = reinterpret_cast<uint64_t>(session.handle);
    bool consumed = false;
    bool release_stream = false;
    int rc = run_comm_release(
        session.handle, session.handle != nullptr && device_begin_domain_session_release_ctx_fn_ != nullptr,
        comm_defer_destroy_vote_fn_ != nullptr, "communication session is revoked or still in use",
        [&] {
            return device_begin_domain_session_release_ctx_fn_(device_ctx_, session_id);
        },
        [&]() -> int {
            return session.handle == nullptr ? static_cast<int>(COMM_DOMAIN_ADMISSION_STOPPED) :
                                               comm_defer_destroy_vote_fn_(session.handle);
        },
        [&] {
            release_stream = true;
            if (session.handle == nullptr || comm_destroy_fn_ == nullptr) return 0;
            const int backend_rc = comm_destroy_fn_(session.handle);
            consumed = backend_rc != COMM_DOMAIN_ADMISSION_STOPPED && backend_rc != COMM_RECLAMATION_UNCONFIRMED;
            return backend_rc;
        },
        [&](int outcome) {
            return device_finish_domain_session_release_ctx_fn_(device_ctx_, session_id, outcome);
        }
    );
    if (consumed) {
        if (session_id == base_comm_handle_) base_comm_handle_ = 0;
        comm_session_index_.erase(session_id);
        session.handle = nullptr;
        session.device_ctx = 0;
        session.local_window_base = 0;
        session.window_size = 0;
    }
    if (!release_stream || rc == COMM_DOMAIN_ADMISSION_STOPPED || rc == COMM_RECLAMATION_UNCONFIRMED) return rc;
    if (destroy_comm_stream_best_effort(session.stream, &rc) != 0) {
        retain_unconfirmed_comm_cleanup();
        return COMM_RECLAMATION_UNCONFIRMED;
    }
    session.stream = nullptr;
    return rc;
}

uint64_t ChipWorker::create_base_comm(int rank, int nranks, const std::string &rootinfo_path) {
    void *stream = create_comm_stream_checked("comm_init");
    void *handle = comm_init_fn_(rank, nranks, stream, rootinfo_path.c_str());
    if (handle == nullptr) {
        int rc = 0;
        if (destroy_comm_stream_best_effort(stream, &rc) != 0) retain_unconfirmed_comm_stream(stream);
        throw std::runtime_error("comm_init failed");
    }
    CommSession *session = create_comm_session(handle, stream, true);
    if (session == nullptr) {
        int rc = comm_destroy_fn_(handle);
        if (rc == COMM_RECLAMATION_UNCONFIRMED) {
            retain_unconfirmed_comm_stream(stream);
            throw std::runtime_error("comm_init: duplicate handle cleanup is unconfirmed");
        }
        if (destroy_comm_stream_best_effort(stream, &rc) != 0) retain_unconfirmed_comm_stream(stream);
        throw std::runtime_error("comm_init: duplicate comm handle");
    }
    if (bind_urma_comm_fn_) bind_urma_comm_fn_(device_ctx_, handle);
    base_comm_handle_ = reinterpret_cast<uint64_t>(handle);
    return base_comm_handle_;
}

void ChipWorker::clear_comm_sessions() {
    require_comm_cleanup_confirmed();
    if (comm_defer_destroy_vote_fn_ == nullptr && has_retryable_comm_deferral()) {
        throw std::runtime_error("communication resource reclamation is unconfirmed");
    }
    for (auto it = comm_sessions_.rbegin(); it != comm_sessions_.rend(); ++it) {
        if (it->handle == nullptr && it->stream == nullptr) {
            continue;
        }
        const int rc = destroy_comm_session(*it);
        if (rc == COMM_DOMAIN_ADMISSION_STOPPED)
            throw CommTeardownDeferred("comm_destroy deferred while local use or peer activity remains active");
        if (rc == COMM_RECLAMATION_UNCONFIRMED)
            throw std::runtime_error("comm_destroy: communication cleanup is unconfirmed");
        require_comm_cleanup_confirmed();
    }
    comm_sessions_.clear();
    comm_session_index_.clear();
    base_comm_handle_ = 0;
    std::lock_guard<std::mutex> guard(ccu_preparation_mu_);
    prepared_ccu_workspaces_.clear();
    ccu_preparation_keys_.clear();
}

void ChipWorker::retain_unconfirmed_ccu_cleanup() noexcept {
    ccu_cleanup_unconfirmed_ = true;
    fence_chip_run_lane_impl(false);
}

void ChipWorker::retain_unconfirmed_comm_cleanup() noexcept {
    comm_cleanup_unconfirmed_ = true;
    stop_chip_run_lane_admission();
    if (runtime_module_ != nullptr) runtime_module_->retain_until_process_exit();
}

void ChipWorker::retain_unconfirmed_comm_stream(void *stream) {
    retain_unconfirmed_comm_cleanup();
    CommSession retained{};
    retained.stream = stream;
    comm_sessions_.push_back(retained);
}

void ChipWorker::require_comm_cleanup_confirmed() const {
    if (!communication_cleanup_confirmed()) {
        throw std::runtime_error(
            "communication cleanup is unconfirmed; keeping communication owners, streams, device context and host "
            "runtime"
        );
    }
}

void ChipWorker::require_ccu_run_admission() const {
    if (ccu_admission_closed_) throw std::runtime_error("CCU failure permanently closed run admission");
    require_comm_cleanup_confirmed();
}

void ChipWorker::require_native_ccu_producers_stopped() const {
    std::lock_guard<std::mutex> lock(native_run_mu_);
    for (const auto &item : native_runs_) {
        const auto &entry = *item.second;
        const bool never_launched = entry.phase == NativeRunPhase::PREPARED && !entry.launch_attempted;
        if (entry.ops_in_flight != 0 || entry.finalize_reserved || entry.destruction_unknown ||
            (!entry.producer_stop_confirmed && entry.phase != NativeRunPhase::REAPED && !never_launched)) {
            throw std::runtime_error("CCU terminal stop requires confirmed native producer completion");
        }
    }
}

void ChipWorker::observe_native_ccu_producers() {
    std::vector<ChipWorkerNativeRun> pending;
    {
        std::lock_guard<std::mutex> lock(native_run_mu_);
        for (const auto &item : native_runs_) {
            const auto &entry = *item.second;
            if (entry.producer_stop_confirmed || entry.phase == NativeRunPhase::REAPED ||
                (entry.phase == NativeRunPhase::PREPARED && !entry.launch_attempted))
                continue;
            // An unknown destructor outcome can never be made safe by reading
            // through the old carrier again, even after device completion.
            if (entry.destruction_unknown) continue;
            pending.push_back({entry.slot_id, entry.lease_generation, item.first, 0, 0});
        }
    }
    if (query_run_completion_fn_ == nullptr) return;
    for (const auto &run : pending) {
        void *storage = nullptr;
        NativeRunOpLease held;
        const auto lease = acquire_native_run_op(run, NativeRunOp::QueryCompletion, &storage, nullptr, &held);
        if (lease != NativeRunLease::Acquired) continue;
        int rc = SIMPLER_NATIVE_RUN_POLL_ERROR;
        try {
            rc = query_run_completion_fn_(device_ctx_, storage);
        } catch (...) {
            // A query failure supplies no evidence and must not displace the
            // original run error. Every other producer is still observed.
        }
        if (rc != SIMPLER_NATIVE_RUN_POLL_COMPLETE) continue;
        std::lock_guard<std::mutex> lock(native_run_mu_);
        native_runs_.at(run.run_epoch)->producer_stop_confirmed = true;
    }
}

bool ChipWorker::has_irrecoverable_comm_failure() const noexcept {
    if (comm_cleanup_unconfirmed_ || ccu_cleanup_unconfirmed_ || comm_reclamation_unconfirmed_) return true;
    {
        std::lock_guard<std::mutex> lock(native_run_mu_);
        if (std::any_of(native_runs_.begin(), native_runs_.end(), [](const auto &item) {
                return item.second->destruction_unknown;
            })) {
            return true;
        }
    }
    // CCU mission stop does not establish destruction of retained native carriers.
    if (terminal_reclamation_fenced_ || ccu_terminal_reclaimed_) return false;
    // Local last use does not settle the collective transport after a non-CCU lane failure.
    return run_lane_ != nullptr && run_lane_->poisoned();
}

bool ChipWorker::has_retryable_comm_deferral() const noexcept {
    if (unconfirmed_ccu_run_count_ != 0 || terminal_reclamation_fenced_) return true;
    std::lock_guard<std::mutex> lock(native_run_mu_);
    // An intact carrier can still acquire last-use proof. A backend that
    // lost a carrier's destruction state cannot participate in a retry vote.
    return !native_runs_.empty() && std::none_of(native_runs_.begin(), native_runs_.end(), [](const auto &item) {
        return item.second->destruction_unknown;
    });
}

void ChipWorker::require_comm_reclamation_permanently_safe() const {
    if (has_irrecoverable_comm_failure() || terminal_reclamation_fenced_ || unconfirmed_ccu_run_count_ != 0) {
        throw std::runtime_error("communication resource reclamation is unconfirmed");
    }
}

void ChipWorker::require_comm_reclamation_safe() const {
    require_comm_reclamation_permanently_safe();
    if (unproven_native_run_count() != 0) {
        throw std::runtime_error("communication resource reclamation is unconfirmed");
    }
}

bool ChipWorker::host_ddr_mapping_supported() const noexcept {
    return runtime_module_ != nullptr && runtime_module_->optional<void *>("host_ddr_map_ctx") != nullptr &&
           runtime_module_->optional<void *>("host_ddr_unmap_ctx") != nullptr;
}

uint64_t ChipWorker::map_host_ddr(uint64_t host, uint64_t bytes) {
    if (!initialized_ || !host_ddr_mapping_supported())
        throw std::runtime_error("Host mapping requires an initialized onboard runtime with Host mapping support");
    if (!host || !bytes || host > UINT64_MAX - bytes)
        throw std::invalid_argument("Host mapping requires a nonempty address range");
    validate_execution_context();
    std::lock_guard<std::mutex> lock(host_ddr_mutex_);
    auto [it, inserted] = host_ddr_mappings_.try_emplace(host, HostDdrMapping{bytes});
    if (!inserted) {
        if (!it->second.closing && it->second.bytes == bytes && it->second.mapped) return it->second.mapped;
        throw std::runtime_error("Host mapping already exists or awaits failed-initialization cleanup");
    }
    using Map = int (*)(DeviceContextHandle, int, uint64_t, uint64_t, uint64_t *, unsigned *);
    auto map = runtime_module_->required<Map>("host_ddr_map_ctx");
    const int rc = map(device_ctx_, device_id_, host, bytes, &it->second.mapped, &it->second.registered);
    if (rc != 0) {
        it->second.closing = true;
        if (!it->second.registered) host_ddr_mappings_.erase(it);
        if (rc == SIMPLER_HOST_DDR_CONTEXT_RESTORE_FAILED)
            throw std::runtime_error("Host DDR registered but restoring the caller context failed");
        throw std::runtime_error("Host DDR mapping failed: " + std::to_string(rc));
    }
    return it->second.mapped;
}

void ChipWorker::unmap_host_ddr(uint64_t host) {
    std::lock_guard<std::mutex> lock(host_ddr_mutex_);
    auto it = host_ddr_mappings_.find(host);
    if (it == host_ddr_mappings_.end()) return;
    validate_execution_context();
    it->second.closing = true;
    using Unmap = int (*)(DeviceContextHandle, int, uint64_t);
    const int rc = runtime_module_->required<Unmap>("host_ddr_unmap_ctx")(device_ctx_, device_id_, host);
    if (rc == SIMPLER_HOST_DDR_CONTEXT_RESTORE_FAILED) {
        host_ddr_mappings_.erase(it);
        throw std::runtime_error("Host DDR unregistered but restoring the caller context failed");
    }
    if (rc != 0) throw std::runtime_error("Host DDR unmapping failed: " + std::to_string(rc));
    host_ddr_mappings_.erase(it);
}

uint64_t ChipWorker::malloc(size_t size) {
    if (!initialized_) {
        throw std::runtime_error("ChipWorker not initialized; call init() first");
    }
    validate_execution_context();
    if (has_fixed_memory_windows())
        throw UnsupportedRuntimeOperation("fixed-memory platform: use get_base_addr() instead of malloc()");
    void *ptr = device_malloc_ctx_fn_(device_ctx_, size);
    if (ptr == nullptr) {
        throw std::runtime_error("malloc failed");
    }
    return reinterpret_cast<uint64_t>(ptr);
}

void ChipWorker::adopt_shared_buffer(
    uint64_t base, size_t logical_bytes, size_t physical_bytes, CallerStorageReleaseFn release_storage, void *storage
) {
    if (!supports_shareable_storage()) {
        throw std::runtime_error("shared allocation adoption requires an initialized onboard program owner");
    }
    validate_execution_context();
    std::lock_guard<std::mutex> lock(pending_storage_mu_);
    auto adopt = runtime_module_->required<decltype(&device_adopt_caller_buffer_ctx)>("device_adopt_caller_buffer_ctx");
    const int status =
        adopt(device_ctx_, reinterpret_cast<void *>(base), logical_bytes, physical_bytes, release_storage, storage);
    if (status != 0) {
        throw std::runtime_error("shared allocation adoption failed with status " + std::to_string(status));
    }
    pending_storage_.erase(storage);
}

void ChipWorker::retain_pending_storage(CallerStorageReleaseFn release_storage, void *storage) {
    std::lock_guard<std::mutex> lock(pending_storage_mu_);
    pending_storage_.emplace(storage, release_storage);
}

void ChipWorker::release_pending_storage(void *storage) {
    std::lock_guard<std::mutex> lock(pending_storage_mu_);
    auto found = pending_storage_.find(storage);
    if (found == pending_storage_.end()) return;
    const int rc = found->second(storage, nullptr);
    if (rc != 0) {
        throw std::runtime_error("pending storage cleanup failed with status " + std::to_string(rc));
    }
    pending_storage_.erase(found);
}

void ChipWorker::free(uint64_t ptr) {
    if (!initialized_) {
        throw std::runtime_error("ChipWorker not initialized; call init() first");
    }
    validate_execution_context();
    // Through the guarded entry when the runtime has one: a caller allocation a run may still be
    // reading or writing is not releasable yet, and the refusal has to reach the caller rather than
    // be swallowed by the void-returning free. The check and the release are one step inside the
    // device context, so a borrow taken in between cannot be missed.
    if (device_free_caller_buffer_ctx_fn_ != nullptr) {
        int rc = device_free_caller_buffer_ctx_fn_(device_ctx_, reinterpret_cast<void *>(ptr));
        if (rc == PTO_RUNTIME_ERR_INVALID_STATE) {
            throw std::runtime_error(
                "free: device address " + format_device_address(ptr) +
                " is still in use by a submitted run and cannot be released yet"
            );
        }
        if (rc != 0) {
            // Any other code is a failure of the release itself, not a refusal, and must not be
            // reported as one: the address may be gone, or the context may be unusable.
            throw std::runtime_error(
                "free: releasing device address " + format_device_address(ptr) + " failed with code " +
                std::to_string(rc)
            );
        }
        return;
    }
    device_free_ctx_fn_(device_ctx_, reinterpret_cast<void *>(ptr));
}

bool ChipWorker::borrow_caller_device_spans(uint64_t borrow_id, const CallerDeviceSpan *spans, size_t count) {
    if (!initialized_ || device_borrow_caller_buffers_ctx_fn_ == nullptr) return false;
    std::vector<CallerBufferSpan> wire(count);
    for (size_t i = 0; i < count; ++i) {
        wire[i] = CallerBufferSpan{spans[i].addr, spans[i].bytes};
    }
    const int rc =
        device_borrow_caller_buffers_ctx_fn_(device_ctx_, wire.data(), static_cast<uint32_t>(wire.size()), borrow_id);
    if (rc == 0) return true;
    if (rc == PTO_RUNTIME_ERR_INVALID_STATE) return false;
    throw std::runtime_error("borrow_caller_device_spans failed with code " + std::to_string(rc));
}

void ChipWorker::release_caller_device_borrow(uint64_t borrow_id, bool keep) noexcept {
    if (device_release_caller_buffers_ctx_fn_ == nullptr) return;
    device_release_caller_buffers_ctx_fn_(device_ctx_, borrow_id, keep ? 1 : 0);
}

void ChipWorker::retain_retryable_caller_device_borrow(uint64_t borrow_id, uint64_t run_epoch) noexcept {
    if (device_retain_caller_buffers_retryable_ctx_fn_ == nullptr) return;
    device_retain_caller_buffers_retryable_ctx_fn_(device_ctx_, borrow_id, run_epoch);
}

void ChipWorker::copy_to(uint64_t dst, uint64_t src, size_t size) {
    if (!initialized_) {
        throw std::runtime_error("ChipWorker not initialized; call init() first");
    }
    validate_execution_context();
    int rc =
        copy_to_device_ctx_fn_(device_ctx_, reinterpret_cast<void *>(dst), reinterpret_cast<const void *>(src), size);
    if (rc != 0) {
        throw std::runtime_error("copy_to failed with code " + std::to_string(rc));
    }
}

void ChipWorker::copy_from(uint64_t dst, uint64_t src, size_t size) {
    if (!initialized_) {
        throw std::runtime_error("ChipWorker not initialized; call init() first");
    }
    validate_execution_context();
    int rc =
        copy_from_device_ctx_fn_(device_ctx_, reinterpret_cast<void *>(dst), reinterpret_cast<const void *>(src), size);
    if (rc != 0) {
        throw std::runtime_error("copy_from failed with code " + std::to_string(rc));
    }
}

uint64_t ChipWorker::comm_init(int rank, int nranks, const std::string &rootinfo_path) {
    require_comm_cleanup_confirmed();
    if (!initialized_) {
        throw std::runtime_error("ChipWorker not initialized; call init() first");
    }
    if (base_comm_handle_ != 0) {
        return base_comm_handle_;
    }

    return create_base_comm(rank, nranks, rootinfo_path);
}

uint64_t ChipWorker::comm_alloc_windows(uint64_t comm_handle, size_t win_size) {
    require_comm_cleanup_confirmed();
    uint64_t device_ctx = 0;
    int rc = comm_alloc_windows_fn_(reinterpret_cast<void *>(comm_handle), win_size, &device_ctx);
    if (rc != 0) {
        throw std::runtime_error("comm_alloc_windows failed with code " + std::to_string(rc));
    }
    CommSession *session = find_comm_session(comm_handle);
    if (session != nullptr) {
        session->device_ctx = device_ctx;
    }
    return device_ctx;
}

uint64_t ChipWorker::comm_get_local_window_base(uint64_t comm_handle) {
    require_comm_cleanup_confirmed();
    uint64_t base = 0;
    int rc = comm_get_local_window_base_fn_(reinterpret_cast<void *>(comm_handle), &base);
    if (rc != 0) {
        throw std::runtime_error("comm_get_local_window_base failed with code " + std::to_string(rc));
    }
    CommSession *session = find_comm_session(comm_handle);
    if (session != nullptr) {
        session->local_window_base = base;
    }
    return base;
}

size_t ChipWorker::comm_get_window_size(uint64_t comm_handle) {
    require_comm_cleanup_confirmed();
    size_t win_size = 0;
    int rc = comm_get_window_size_fn_(reinterpret_cast<void *>(comm_handle), &win_size);
    if (rc != 0) {
        throw std::runtime_error("comm_get_window_size failed with code " + std::to_string(rc));
    }
    CommSession *session = find_comm_session(comm_handle);
    if (session != nullptr) {
        session->window_size = win_size;
    }
    return win_size;
}

uint64_t ChipWorker::comm_derive_context(
    uint64_t comm_handle, const std::vector<uint32_t> &rank_ids, uint32_t domain_rank, size_t window_offset,
    size_t window_size
) {
    require_comm_cleanup_confirmed();
    if (comm_derive_context_fn_ == nullptr) {
        throw std::runtime_error("comm_derive_context is not supported by this runtime");
    }
    if (rank_ids.empty()) {
        throw std::runtime_error("comm_derive_context: rank_ids must not be empty");
    }
    uint64_t device_ctx = 0;
    int rc = comm_derive_context_fn_(
        reinterpret_cast<void *>(comm_handle), rank_ids.data(), rank_ids.size(), domain_rank, window_offset,
        window_size, &device_ctx
    );
    if (rc != 0) {
        throw std::runtime_error("comm_derive_context failed with code " + std::to_string(rc));
    }
    if (device_ctx == 0) {
        throw std::runtime_error("comm_derive_context returned null device_ctx");
    }
    return device_ctx;
}

std::tuple<uint64_t, uint64_t, size_t> ChipWorker::comm_alloc_domain_windows(
    uint64_t comm_handle, uint64_t allocation_id, const std::vector<uint32_t> &rank_ids, uint32_t domain_rank,
    size_t window_size, uint32_t workspace_mask, uint64_t *ownership_flag, const std::string &host_shm_name,
    const CommWorkspaceConfig *workspace_config
) {
    require_comm_cleanup_confirmed();
    if (comm_alloc_domain_windows_fn_ == nullptr) {
        throw std::runtime_error("comm_alloc_domain_windows is not supported by this runtime");
    }
    if (rank_ids.empty()) {
        throw std::runtime_error("comm_alloc_domain_windows: rank_ids must not be empty");
    }
    if (domain_rank >= rank_ids.size()) {
        throw std::runtime_error("comm_alloc_domain_windows: domain_rank out of range");
    }
    if (window_size == 0) {
        throw std::runtime_error("comm_alloc_domain_windows: window_size must be positive");
    }
    uint64_t device_ctx = 0;
    uint64_t local_window_base = 0;
    size_t actual_window_size = 0;
    if (!host_shm_name.empty() && comm_alloc_host_domain_windows_fn_ == nullptr) {
        throw std::runtime_error("Host-source communication domains are not supported by this runtime");
    }
    constexpr uint32_t kSdmaWorkspace = comm_workspace_bit(CommWorkspaceKind::SDMA);
    if (!host_shm_name.empty() && (workspace_mask & kSdmaWorkspace) != 0 && !worker_sdma_enabled_) {
        throw std::runtime_error("Host-domain SDMA requires an SDMA-enabled Worker");
    }
    const int rc =
        host_shm_name.empty() ?
            comm_alloc_domain_windows_fn_(
                reinterpret_cast<void *>(comm_handle), allocation_id, rank_ids.data(), rank_ids.size(), domain_rank,
                window_size, workspace_mask, &device_ctx, &local_window_base, &actual_window_size, workspace_config
            ) :
            comm_alloc_host_domain_windows_fn_(
                reinterpret_cast<void *>(comm_handle), allocation_id, rank_ids.data(), rank_ids.size(), domain_rank,
                window_size, workspace_mask, host_shm_name.c_str(), &device_ctx, &local_window_base,
                &actual_window_size, workspace_config
            );
    if (ownership_flag != nullptr) {
        const uint64_t ownership =
            rc == 0 || rc == COMM_INITIALIZATION_ABORT_REQUIRED || rc == COMM_RECLAMATION_UNCONFIRMED ?
                COMM_DOMAIN_OWNED :
                COMM_DOMAIN_REJECTED;
        __atomic_store_n(ownership_flag, ownership, __ATOMIC_RELEASE);
    }
    if (rc == COMM_RECLAMATION_UNCONFIRMED) retain_unconfirmed_comm_cleanup();
    if (rc != 0) {
        const char *reason = "domain allocation failed";
        switch (rc) {
        case COMM_DOMAIN_ADMISSION_STOPPED:
            reason = "communication domain admission stopped after an earlier failure";
            break;
        case COMM_INITIALIZATION_ABORT_REQUIRED:
            reason = "initialization failed with retained resources; join all allocation requests before local abort; "
                     "check host logs";
            break;
        case COMM_RECLAMATION_UNCONFIRMED:
            reason = "communication reclamation is unconfirmed; resources and device environment are retained";
            break;
        case COMM_DOMAIN_WORKSPACE_UNSUPPORTED:
            reason = "requested communication workspace combination is unsupported by this runtime";
            break;
        case COMM_DOMAIN_URMA_CONFIG_INVALID:
            reason = "invalid URMA domain rank mapping or communication window; check host logs";
            break;
        case COMM_DOMAIN_URMA_INIT_FAILED:
            reason = "URMA workspace initialization failed; check device/HCCL resources and host logs";
            break;
        case COMM_DOMAIN_URMA_WORKSPACE_INVALID:
            reason = "URMA manager returned a null workspace address or zero workspace size";
            break;
        default:
            break;
        }
        throw std::runtime_error(
            "comm_alloc_domain_windows: " + std::string(reason) + " (code " + std::to_string(rc) + ")"
        );
    }
    if (device_ctx == 0 || local_window_base == 0) {
        throw std::runtime_error("comm_alloc_domain_windows returned null device_ctx / local_window_base");
    }

    if (comm_query_domain_allocation_fn_ != nullptr) {
        // Query the backend's allocation record, never mutable device CommContext contents.
        size_t count = 0;
        const auto handle = reinterpret_cast<CommHandle>(comm_handle);
        int query_rc = comm_query_domain_allocation_fn_(handle, allocation_id, nullptr, 0, &count);
        if (query_rc != 0 || count == 0 || count > std::numeric_limits<uint32_t>::max()) {
            throw std::runtime_error("comm allocation owner query failed");
        }
        std::vector<CommAllocationSpan> views(count);
        const size_t capacity = count;
        query_rc = comm_query_domain_allocation_fn_(handle, allocation_id, views.data(), capacity, &count);
        if (query_rc != 0 || count != capacity) {
            throw std::runtime_error("comm allocation owner changed during query");
        }
        std::vector<CallerBufferSpan> wire;
        wire.reserve(count);
        for (const auto &view : views)
            wire.push_back({view.addr, view.bytes});
        query_rc = device_register_domain_owner_ctx_fn_(
            device_ctx_, comm_handle, allocation_id, wire.data(), static_cast<uint32_t>(wire.size())
        );
        if (query_rc != 0) {
            // Do not introduce an unmatched collective rollback on one rank.
            // The backend still owns this allocation and session close will reclaim it.
            throw std::runtime_error("comm allocation owner registration failed with code " + std::to_string(query_rc));
        }
    }
    return {device_ctx, local_window_base, actual_window_size};
}

uint64_t ChipWorker::register_ccu_callable(
    uint64_t comm_handle, uint64_t collective_id, int32_t callable_id, const std::vector<uint32_t> &rank_ids,
    uint32_t domain_rank, const simpler::ccu::ExpectedBuildIdentity &expected_identity, uint32_t workspace_mask,
    uint64_t allocation_id, uint32_t ccu_id
) {
    require_ccu_run_admission();
    validate_execution_context();
    if (comm_register_ccu_callable_fn_ == nullptr)
        throw std::runtime_error("this runtime does not support native CCU registration");
    const auto found = callable_artifacts_.find(callable_id);
    if (found == callable_artifacts_.end()) throw std::runtime_error("CCU callable ID is not registered");
    if (found->second.ccu_modules.empty()) throw std::runtime_error("callable has no native CCU modules");
    const auto package = pack_ccu_modules(found->second.ccu_modules);
    uint64_t registration_id = 0;
    if (ccu_id != UINT32_MAX && !comm_register_domain_ccu_fn_)
        throw std::runtime_error("runtime has no domain CCU registration backend");
    const int rc =
        ccu_id != UINT32_MAX ?
            comm_register_domain_ccu_fn_(
                reinterpret_cast<void *>(comm_handle), allocation_id, collective_id, ccu_id, package.data(),
                package.size(), expected_identity.sdk.data(), expected_identity.pto_isa.data(), &registration_id
            ) :
            comm_register_ccu_callable_fn_(
                reinterpret_cast<void *>(comm_handle), workspace_mask, collective_id, rank_ids.data(), rank_ids.size(),
                domain_rank, package.data(), package.size(), expected_identity.sdk.data(),
                expected_identity.pto_isa.data(), &registration_id
            );
    if (rc == COMM_RECLAMATION_UNCONFIRMED) retain_unconfirmed_ccu_cleanup();
    if (rc != 0 || registration_id == 0)
        throw std::runtime_error("native CCU registration failed with code " + std::to_string(rc));
    return registration_id;
}

uint64_t ChipWorker::prepare_ccu_run_set(
    uint64_t comm_handle, const std::vector<uint64_t> &registrations, uint64_t generation, uint64_t dispatch_id
) {
    require_ccu_run_admission();
    validate_execution_context();
    if (!comm_prepare_ccu_run_set_fn_) throw std::runtime_error("runtime has no CCU run-set backend");
    uint64_t id{}, workspace{};
    const int rc = comm_prepare_ccu_run_set_fn_(
        reinterpret_cast<void *>(comm_handle), registrations.data(), registrations.size(), generation, &id, &workspace
    );
    if (rc == COMM_RECLAMATION_UNCONFIRMED) retain_unconfirmed_ccu_cleanup();
    if (rc != 0 || id == 0 || workspace == 0)
        throw std::runtime_error("CCU run-set preparation failed: " + std::to_string(rc));
    std::lock_guard<std::mutex> guard(ccu_preparation_mu_);
    prepared_ccu_workspaces_[dispatch_id] = workspace;
    ccu_run_set_dispatches_[{comm_handle, id}] = dispatch_id;
    return id;
}

int ChipWorker::control_ccu_run_set(uint64_t comm_handle, uint64_t id, uint32_t operation) {
    validate_execution_process();
    const auto identity = std::make_tuple(comm_handle, id, UINT64_MAX);
    if (operation == 4) {
        fence_chip_run_lane_impl(false);
        unconfirmed_ccu_runs_.insert(identity);
        unconfirmed_ccu_run_count_ = unconfirmed_ccu_runs_.size();
        observe_native_ccu_producers();
        require_native_ccu_producers_stopped();
    }
    validate_execution_context();
    if (!comm_control_ccu_run_set_fn_) throw std::runtime_error("runtime has no CCU run-set backend");
    if (operation == 1) require_ccu_run_admission();
    const int rc = comm_control_ccu_run_set_fn_(reinterpret_cast<void *>(comm_handle), id, operation);
    if (operation == 1 && (rc == 0 || rc == COMM_RECLAMATION_UNCONFIRMED)) unstopped_ccu_runs_.insert(identity);
    if ((operation == 3 || operation == 4 || operation == 9) && rc == 0) unstopped_ccu_runs_.erase(identity);
    if (operation == 4 && rc == 0) {
        unconfirmed_ccu_runs_.erase(identity);
        unconfirmed_ccu_run_count_ = unconfirmed_ccu_runs_.size();
        release_standalone_ccu_fence();
    }
    if (operation == 7 && rc == 0) {
        std::lock_guard<std::mutex> guard(ccu_preparation_mu_);
        const auto found = ccu_run_set_dispatches_.find({comm_handle, id});
        if (found != ccu_run_set_dispatches_.end()) {
            prepared_ccu_workspaces_.erase(found->second);
            ccu_run_set_dispatches_.erase(found);
        }
    }
    if (rc == COMM_RECLAMATION_UNCONFIRMED) {
        fence_chip_run_lane_impl(false);
        if (operation == 4 || operation == 7) retain_unconfirmed_ccu_cleanup();
        else {
            unconfirmed_ccu_runs_.insert(identity);
            unconfirmed_ccu_run_count_ = unconfirmed_ccu_runs_.size();
        }
    }
    if (rc < 0) throw std::runtime_error("CCU run-set control failed: " + std::to_string(rc));
    return rc;
}

void ChipWorker::release_ccu_registration(uint64_t comm_handle, uint64_t id) {
    require_comm_cleanup_confirmed();
    validate_execution_context();
    if (!comm_release_ccu_registration_fn_) throw std::runtime_error("runtime has no CCU release backend");
    const int rc = comm_release_ccu_registration_fn_(reinterpret_cast<void *>(comm_handle), id);
    if (rc == COMM_RECLAMATION_UNCONFIRMED) retain_unconfirmed_ccu_cleanup();
    if (rc != 0) throw std::runtime_error("CCU registration release failed: " + std::to_string(rc));
}

uint64_t ChipWorker::prepare_ccu_run(
    uint64_t comm_handle, uint64_t registration_id, uint64_t generation, uint64_t dispatch_id, uint64_t allocation_id
) {
    require_ccu_run_admission();
    validate_execution_context();
    if (!comm_prepare_ccu_run_fn_) throw std::runtime_error("runtime has no CCU preparation backend");
    uint64_t workspace{};
    const int rc = comm_prepare_ccu_run_fn_(
        reinterpret_cast<void *>(comm_handle), registration_id, generation, allocation_id, &workspace
    );
    if (rc == COMM_RECLAMATION_UNCONFIRMED) retain_unconfirmed_ccu_cleanup();
    if (rc != 0 || workspace == 0)
        throw std::runtime_error("CCU run preparation failed with code " + std::to_string(rc));
    std::lock_guard<std::mutex> guard(ccu_preparation_mu_);
    prepared_ccu_workspaces_[dispatch_id] = workspace;
    ccu_preparation_keys_[std::make_tuple(comm_handle, registration_id, generation)] = dispatch_id;
    return workspace;
}

int ChipWorker::control_ccu_run(uint64_t comm_handle, uint64_t allocation_id, uint32_t operation, uint64_t generation) {
    validate_execution_process();
    const auto identity = std::make_tuple(comm_handle, allocation_id, generation);
    if (operation == 4) {
        fence_chip_run_lane_impl(false);
        unconfirmed_ccu_runs_.insert(identity);
        unconfirmed_ccu_run_count_ = unconfirmed_ccu_runs_.size();
        observe_native_ccu_producers();
        require_native_ccu_producers_stopped();
    }
    validate_execution_context();
    if (!comm_control_ccu_run_fn_) throw std::runtime_error("runtime has no CCU run backend");
    if (operation == 1) {
        require_ccu_run_admission();
        // Begin may partially launch before returning an error.
    }
    const int result =
        comm_control_ccu_run_fn_(reinterpret_cast<void *>(comm_handle), allocation_id, operation, generation);
    if (operation == 1 && (result == 0 || result == COMM_RECLAMATION_UNCONFIRMED)) unstopped_ccu_runs_.insert(identity);
    if ((operation == 3 || operation == 4 || operation == 9) && result == 0) unstopped_ccu_runs_.erase(identity);
    if (operation == 4 && result == 0) {
        unconfirmed_ccu_runs_.erase(identity);
        unconfirmed_ccu_run_count_ = unconfirmed_ccu_runs_.size();
        release_standalone_ccu_fence();
    }
    if (operation == 7 && result == 0) {
        std::lock_guard<std::mutex> guard(ccu_preparation_mu_);
        const auto found = ccu_preparation_keys_.find(identity);
        if (found != ccu_preparation_keys_.end()) {
            prepared_ccu_workspaces_.erase(found->second);
            ccu_preparation_keys_.erase(found);
        }
    }
    if (result == COMM_RECLAMATION_UNCONFIRMED) {
        fence_chip_run_lane_impl(false);
        if (operation == 4 || operation == 7) retain_unconfirmed_ccu_cleanup();
        else {
            unconfirmed_ccu_runs_.insert(identity);
            unconfirmed_ccu_run_count_ = unconfirmed_ccu_runs_.size();
        }
    }
    if (result < 0) throw std::runtime_error("CCU run control failed with code " + std::to_string(result));
    return result;
}

void ChipWorker::control_ccu_terminal(uint32_t operation) {
    validate_execution_process();
    if (operation != kCcuConfirmProducersStopped && operation != kCcuStopMissions)
        throw std::invalid_argument("invalid CCU terminal phase");
    if (ccu_terminal_finished_) return;
    if (operation == kCcuStopMissions && ccu_missions_stopped_) return;
    fence_chip_run_lane();
    if (operation == kCcuConfirmProducersStopped) {
        {
            std::unique_lock<std::mutex> lock(native_run_mu_);
            native_run_ops_done_.wait(lock, [this] {
                return std::all_of(native_runs_.begin(), native_runs_.end(), [](const auto &item) {
                    const auto &entry = *item.second;
                    return entry.phase != NativeRunPhase::PREPARING && entry.ops_in_flight == 0 &&
                           !entry.finalize_reserved;
                });
            });
        }
        // The dedicated query observes later completion without the retirement
        // side effects of ordinary poll/wait/finalize.
        observe_native_ccu_producers();
        require_native_ccu_producers_stopped();
        ccu_producers_stopped_ = true;
        return;
    }
    if (!ccu_producers_stopped_) throw std::runtime_error("CCU terminal native preflight is incomplete");
    control_tracked_ccu_runs(4);
    ccu_missions_stopped_ = true;
}

void ChipWorker::reclaim_stopped_ccu_owners() {
    validate_execution_process();
    if (ccu_terminal_finished_) return;
    if (!ccu_missions_stopped_) throw std::runtime_error("CCU terminal stop is incomplete");
    control_tracked_ccu_runs(7);
    ccu_terminal_reclaimed_ = true;
    terminal_reclamation_fenced_ = false;
    if (run_lane_ != nullptr) run_lane_->release_terminal_fence();
    (void)stop_and_cleanup_native_runs();
    if (unproven_native_run_count() != 0)
        throw std::runtime_error("CCU terminal cleanup retained native owners with unknown destruction");
    ccu_terminal_finished_ = true;
}

void ChipWorker::control_tracked_ccu_runs(uint32_t control) {
    auto identities = unstopped_ccu_runs_;
    identities.insert(unconfirmed_ccu_runs_.begin(), unconfirmed_ccu_runs_.end());
    {
        std::lock_guard<std::mutex> lock(ccu_preparation_mu_);
        for (const auto &item : ccu_preparation_keys_)
            identities.insert(item.first);
        for (const auto &item : ccu_run_set_dispatches_)
            identities.emplace(item.first.first, item.first.second, UINT64_MAX);
    }
    std::exception_ptr failure;
    for (const auto &identity : identities) {
        try {
            const auto [comm, id, generation] = identity;
            const int rc = generation == UINT64_MAX ? control_ccu_run_set(comm, id, control) :
                                                      control_ccu_run(comm, id, control, generation);
            if (rc != 0) throw std::runtime_error("CCU terminal control remains unconfirmed");
        } catch (...) {
            if (failure == nullptr) failure = std::current_exception();
        }
    }
    if (failure != nullptr) std::rethrow_exception(failure);
    require_comm_cleanup_confirmed();
}

void ChipWorker::comm_release_domain_windows(
    uint64_t comm_handle, uint64_t allocation_id, size_t rank_count, uint32_t domain_rank
) {
    release_domain_windows(comm_handle, allocation_id, rank_count, domain_rank, false);
}

void ChipWorker::comm_abort_domain_windows(
    uint64_t comm_handle, uint64_t allocation_id, size_t rank_count, uint32_t domain_rank
) {
    release_domain_windows(comm_handle, allocation_id, rank_count, domain_rank, true);
}

void ChipWorker::release_domain_windows(
    uint64_t comm_handle, uint64_t allocation_id, size_t rank_count, uint32_t domain_rank, bool abort_initialization
) {
    if (has_irrecoverable_comm_failure()) {
        if (comm_handle != 0 && comm_publish_cleanup_failure_fn_ != nullptr) {
            comm_publish_cleanup_failure_fn_(reinterpret_cast<void *>(comm_handle));
        }
        throw std::runtime_error("communication resource reclamation is unconfirmed");
    }
    if ((abort_initialization || comm_defer_domain_release_vote_fn_ == nullptr) && has_retryable_comm_deferral()) {
        if (comm_handle != 0 && comm_publish_cleanup_failure_fn_ != nullptr) {
            comm_publish_cleanup_failure_fn_(reinterpret_cast<void *>(comm_handle));
        }
        throw std::runtime_error("communication resource reclamation is unconfirmed");
    }
    const auto release = abort_initialization ? comm_abort_domain_windows_fn_ : comm_release_domain_windows_fn_;
    const char *operation = abort_initialization ? "comm_abort_domain_windows" : "comm_release_domain_windows";
    if (release == nullptr) {
        throw std::runtime_error(std::string(operation) + " is not supported by this runtime");
    }
    auto *handle = reinterpret_cast<void *>(comm_handle);
    bool enrolled = false;
    if (device_domain_owner_registered_ctx_fn_ != nullptr) {
        const int registered = device_domain_owner_registered_ctx_fn_(device_ctx_, comm_handle, allocation_id);
        if (registered != 0 && registered != 1) throw std::runtime_error("comm allocation owner lookup failed");
        enrolled = registered == 1;
    }
    const int rc = run_comm_release(
        handle, enrolled, !abort_initialization && comm_defer_domain_release_vote_fn_ != nullptr,
        "comm allocation is revoked or still in use",
        [&] {
            return device_begin_domain_release_ctx_fn_(device_ctx_, comm_handle, allocation_id);
        },
        [&] {
            return comm_defer_domain_release_vote_fn_(handle, allocation_id, rank_count, domain_rank);
        },
        [&] {
            return release(handle, allocation_id, rank_count, domain_rank);
        },
        [&](int outcome) {
            return device_finish_domain_release_ctx_fn_(device_ctx_, comm_handle, allocation_id, outcome);
        }
    );
    if (rc == COMM_DOMAIN_ADMISSION_STOPPED) {
        throw CommTeardownDeferred(
            std::string(operation) + " deferred while local use or peer activity remains active"
        );
    }
    if (rc != 0) {
        throw std::runtime_error(std::string(operation) + " failed with code " + std::to_string(rc));
    }
}

std::tuple<std::vector<uint8_t>, uint64_t, size_t> ChipWorker::comm_global_domain_prepare(
    uint64_t domain_id, uint32_t domain_rank, uint32_t rank_count, size_t window_size, uint32_t profile
) {
    require_comm_cleanup_confirmed();
    if (comm_global_domain_prepare_fn_ == nullptr) {
        throw std::runtime_error("comm_global_domain_prepare is not supported by this runtime");
    }
    const bool inserted = global_domain_ids_.insert(domain_id).second;
    if (!inserted) {
        throw std::runtime_error("comm_global_domain_prepare received a duplicate domain_id");
    }
    CommGlobalDomainDescriptor descriptor{};
    uint64_t local_window_base = 0;
    int rc = comm_global_domain_prepare_fn_(
        domain_id, domain_rank, rank_count, window_size, profile, &descriptor, &local_window_base
    );
    if (rc != 0) {
        throw std::runtime_error("comm_global_domain_prepare failed with code " + std::to_string(rc));
    }
    if (local_window_base == 0 || descriptor.mapping_size == 0) {
        comm_global_domain_unmap(domain_id);
        comm_global_domain_release(domain_id);
        throw std::runtime_error("comm_global_domain_prepare returned an invalid window");
    }
    const auto *begin = reinterpret_cast<const uint8_t *>(&descriptor);
    std::vector<uint8_t> descriptor_bytes(begin, begin + sizeof(descriptor));
    return {std::move(descriptor_bytes), local_window_base, static_cast<size_t>(descriptor.mapping_size)};
}

uint64_t ChipWorker::comm_global_domain_import(uint64_t domain_id, const std::vector<uint8_t> &descriptors) {
    require_comm_cleanup_confirmed();
    if (unmapped_global_domain_ids_.count(domain_id) != 0)
        throw std::runtime_error("cannot import a closing Global CommDomain");
    if (comm_global_domain_import_fn_ == nullptr) {
        throw std::runtime_error("comm_global_domain_import is not supported by this runtime");
    }
    if (descriptors.empty() || descriptors.size() % sizeof(CommGlobalDomainDescriptor) != 0) {
        throw std::runtime_error("comm_global_domain_import descriptor table size is invalid");
    }
    uint64_t device_ctx = 0;
    int rc = comm_global_domain_import_fn_(
        domain_id, reinterpret_cast<const CommGlobalDomainDescriptor *>(descriptors.data()),
        descriptors.size() / sizeof(CommGlobalDomainDescriptor), &device_ctx
    );
    if (rc != 0) {
        throw std::runtime_error("comm_global_domain_import failed with code " + std::to_string(rc));
    }
    if (device_ctx == 0) {
        throw std::runtime_error("comm_global_domain_import returned a null device context");
    }
    return device_ctx;
}

void ChipWorker::comm_global_domain_release(uint64_t domain_id) {
    require_comm_reclamation_safe();
    if (global_domain_ids_.count(domain_id) != 0 && unmapped_global_domain_ids_.count(domain_id) == 0)
        throw std::runtime_error("Global CommDomain owner release requires peer unmap confirmation");
    if (comm_global_domain_release_fn_ == nullptr) {
        throw std::runtime_error("comm_global_domain_release is not supported by this runtime");
    }
    int rc = comm_global_domain_release_fn_(domain_id);
    if (rc != 0) {
        throw std::runtime_error("comm_global_domain_release failed with code " + std::to_string(rc));
    }
    global_domain_ids_.erase(domain_id);
    unmapped_global_domain_ids_.erase(domain_id);
}

void ChipWorker::comm_global_domain_unmap(uint64_t domain_id) {
    require_comm_reclamation_safe();
    if (comm_global_domain_unmap_fn_ == nullptr)
        throw std::runtime_error("comm_global_domain_unmap is not supported by this runtime");
    const int rc = comm_global_domain_unmap_fn_(domain_id);
    if (rc != 0) throw std::runtime_error("comm_global_domain_unmap failed with code " + std::to_string(rc));
    if (global_domain_ids_.count(domain_id) != 0) unmapped_global_domain_ids_.insert(domain_id);
}

void ChipWorker::comm_barrier(uint64_t comm_handle) {
    require_comm_cleanup_confirmed();
    int rc = comm_barrier_fn_(reinterpret_cast<void *>(comm_handle));
    if (rc != 0) {
        throw std::runtime_error("comm_barrier failed with code " + std::to_string(rc));
    }
}

void ChipWorker::comm_destroy(uint64_t comm_handle) {
    if (has_irrecoverable_comm_failure()) {
        if (CommSession *live = find_comm_session(comm_handle);
            live != nullptr && live->handle != nullptr && comm_publish_cleanup_failure_fn_ != nullptr) {
            comm_publish_cleanup_failure_fn_(live->handle);
        }
        throw std::runtime_error("communication resource reclamation is unconfirmed");
    }
    if (comm_defer_destroy_vote_fn_ == nullptr && has_retryable_comm_deferral()) {
        if (CommSession *live = find_comm_session(comm_handle);
            live != nullptr && live->handle != nullptr && comm_publish_cleanup_failure_fn_ != nullptr) {
            comm_publish_cleanup_failure_fn_(live->handle);
        }
        throw std::runtime_error("communication resource reclamation is unconfirmed");
    }
    CommSession *session = find_comm_session(comm_handle);
    if (session == nullptr) {
        CommSession untracked;
        untracked.handle = reinterpret_cast<void *>(comm_handle);
        const int rc = destroy_comm_session(untracked);
        if (rc == COMM_DOMAIN_ADMISSION_STOPPED) {
            throw CommTeardownDeferred("comm_destroy deferred while local use or peer activity remains active");
        }
        if (rc == COMM_RECLAMATION_UNCONFIRMED && (untracked.handle != nullptr || untracked.stream != nullptr)) {
            create_comm_session(untracked.handle, untracked.stream, false);
        }
        if (rc != 0) {
            throw std::runtime_error("comm_destroy failed with code " + std::to_string(rc));
        }
        return;
    }
    if (session->is_base) {
        comm_destroy_all();
        return;
    }

    int rc = destroy_comm_session(*session);
    if (rc == COMM_DOMAIN_ADMISSION_STOPPED) {
        throw CommTeardownDeferred("comm_destroy deferred while local use or peer activity remains active");
    }
    while (!comm_sessions_.empty() && comm_sessions_.back().handle == nullptr &&
           comm_sessions_.back().stream == nullptr) {
        comm_sessions_.pop_back();
    }

    if (rc != 0) {
        throw std::runtime_error("comm_destroy failed with code " + std::to_string(rc));
    }
}

void ChipWorker::comm_destroy_all() {
    if (has_irrecoverable_comm_failure()) {
        if (comm_publish_cleanup_failure_fn_ != nullptr) {
            for (const auto &session : comm_sessions_) {
                if (session.handle != nullptr) comm_publish_cleanup_failure_fn_(session.handle);
            }
        }
        throw std::runtime_error("communication resource reclamation is unconfirmed");
    }
    if (comm_defer_destroy_vote_fn_ == nullptr && has_retryable_comm_deferral()) {
        if (comm_publish_cleanup_failure_fn_ != nullptr) {
            for (const auto &session : comm_sessions_) {
                if (session.handle != nullptr) comm_publish_cleanup_failure_fn_(session.handle);
            }
        }
        throw std::runtime_error("communication resource reclamation is unconfirmed");
    }
    int first_rc = 0;
    for (auto it = comm_sessions_.rbegin(); it != comm_sessions_.rend(); ++it) {
        if (it->handle == nullptr && it->stream == nullptr) {
            continue;
        }
        int rc = destroy_comm_session(*it);
        if (rc == COMM_DOMAIN_ADMISSION_STOPPED)
            throw CommTeardownDeferred("comm_destroy_all deferred while local use or peer activity remains active");
        if (rc == COMM_RECLAMATION_UNCONFIRMED) {
            throw std::runtime_error("comm_destroy_all: communication cleanup is unconfirmed");
        }
        if (rc != 0 && first_rc == 0) {
            first_rc = rc;
        }
    }
    comm_sessions_.clear();
    comm_session_index_.clear();
    base_comm_handle_ = 0;
    if (first_rc != 0) {
        throw std::runtime_error("comm_destroy_all failed with code " + std::to_string(first_rc));
    }
}
