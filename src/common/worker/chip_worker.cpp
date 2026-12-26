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
#include "common/execution_gate.h"
#include "comm_teardown_error.h"
#include "native_call_arguments.h"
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
#include "../../wse/platform/include/wse/chip_arg_limits.h"
#include "task_interface/ccu_module_package.h"
#include "host/raii_scope_guard.h"

#include <dlfcn.h>
#include <pthread.h>
#include <unistd.h>

#include <algorithm>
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

std::string format_native_run_identity(const ChipWorkerNativeRun &run) {
    return "(run_id=" + std::to_string(run.run_id()) + " slot=" + std::to_string(run.slot_id()) +
           " generation=" + std::to_string(run.generation()) + " dispatch_id=" + std::to_string(run.dispatch_id()) +
           ")";
}

std::string format_device_address(uint64_t addr) {
    std::ostringstream os;
    os << "0x" << std::hex << addr;
    return os.str();
}

// Joined runs can name any peer through a scalar context. Registration verifies
// that the views are distinct, but a backend may map only the local Host window.
bool covers_domain_windows(
    const std::vector<CommAllocationSpan> &views, size_t ranks, uint64_t context, uint64_t local_base,
    size_t window_size
) {
    if (views.size() != ranks + 1) return false;
    bool has_context = false;
    bool has_local = false;
    for (const auto &view : views) {
        if (view.addr == context) {
            has_context = view.bytes >= sizeof(CommContext);
        } else {
            if (view.bytes < window_size) return false;
            if (view.addr == local_base) has_local = true;
        }
    }
    return has_context && has_local;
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

void ChipWorker::configure_runtime_storage(uint32_t slots, size_t size, size_t alignment) {
    if (size < kNativeRunPrepareReleaseBytes || alignment < sizeof(void *) || (alignment & (alignment - 1)) != 0) {
        throw std::runtime_error("host runtime returned unsupported native-run storage size/alignment");
    }
    runtime_bufs_ = std::vector<RuntimeStorage>(slots);
    runtime_storage_size_ = size;
    runtime_storage_alignment_ = alignment;
}

ChipWorker::RuntimeStorage::RuntimeStorage(size_t size, size_t alignment, std::shared_ptr<RuntimeModule> module) :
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
    module_(std::move(other.module_)) {
    other.data_ = nullptr;
}

ChipWorker::RuntimeStorage &ChipWorker::RuntimeStorage::operator=(RuntimeStorage &&other) noexcept {
    if (this == &other) return *this;
    std::free(data_);
    data_ = other.data_;
    size_ = other.size_;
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
        if (!finalized_) abandon_after_failed_teardown(std::current_exception());
    } catch (...) {
        std::fprintf(stderr, "ChipWorker::~ChipWorker: teardown failed with an unknown error\n");
        if (!finalized_) abandon_after_failed_teardown(std::current_exception());
    }
}

void ChipWorker::init(
    const std::string &host_lib_path, const std::string &aicpu_path, const std::string &aicore_path,
    const std::string &dispatcher_path, int device_id, const RuntimeEnv *runtime_env,
    const std::string &sim_context_path, const std::string &sdma_warmup_path, bool collect_across_runs,
    uint64_t workspace_budget_bytes, bool manage_workspace, uint32_t slot_directory_size,
    std::optional<uint64_t> borrowed_context_generation, bool disable_pgo, uint32_t required_a5_calendar_host_contract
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
        if (!sim_context_path.empty() || !sdma_warmup_path.empty()) {
            throw std::invalid_argument("borrowed initialization does not support SDMA or simulator options");
        }
    }
    pipeline_contract_ = {0, 1, {}};

    if (!sim_context_path.empty()) {
        load_sim_context(sim_context_path);
    }

    auto module = std::make_shared<RuntimeModule>(host_lib_path.c_str());
    if (required_a5_calendar_host_contract != 0) {
        auto calendar_contract_fn =
            module->optional<GetA5CalendarHostContractVersionFn>("simpler_a5_calendar_host_contract_version");
        const uint32_t loaded_contract = calendar_contract_fn != nullptr ? calendar_contract_fn() : 0u;
        if (loaded_contract != required_a5_calendar_host_contract) {
            throw std::runtime_error(
                "ChipWorker::init: loaded host runtime does not match A5 Calendar host contract v" +
                std::to_string(required_a5_calendar_host_contract) + " (loaded=" + std::to_string(loaded_contract) +
                "); unload older runtime modules or restart the process after upgrading in place"
            );
        }
    }
    void *handle = module->handle();
    // Uncommitted symbols and storage are cleared before the local module owner exits.
    auto rollback_binding = RAIIScopeGuard([&] {
        if (runtime_module_ == nullptr) clear_runtime_binding();
    });
    bind_host_log_state(handle, "host runtime");
    bind_device_fault_monitor(handle, "host runtime");

    GetPipelineContractFn get_pipeline_contract_fn = nullptr;
    decltype(&simpler_enable_automatic_admission_ctx) enable_admission = nullptr;
    decltype(&simpler_kernel_mode_init) kernel_init_fn = nullptr;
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
        device_borrow_kernel_buffers_ctx_fn_ =
            module->optional<decltype(device_borrow_kernel_buffers_ctx_fn_)>("device_borrow_kernel_buffers_ctx");
        device_release_caller_buffers_ctx_fn_ =
            module->required<DeviceReleaseCallerBuffersCtxFn>("device_release_caller_buffers_ctx");
        device_committed_memory_fn_ = module->required<GetCommittedDeviceMemoryFn>("committed_device_memory_ctx");
        device_memory_info_fn_ = module->required<GetDeviceMemoryInfoFn>("device_memory_info_ctx");
        get_fixed_memory_window_fn_ = module->optional<GetFixedMemoryWindowFn>("get_fixed_memory_window_ctx");
        get_domain_memory_window_fn_ = module->optional<GetDomainMemoryWindowFn>("get_domain_memory_window_ctx");
        import_gm_range_fn_ = module->optional<ImportGmRangeFn>("import_gm_range_ctx");
        release_gm_range_fn_ = module->optional<ReleaseGmRangeFn>("release_gm_range_ctx");
        copy_to_device_ctx_fn_ = module->required<CopyToDeviceCtxFn>("copy_to_device_ctx");
        copy_from_device_ctx_fn_ = module->required<CopyFromDeviceCtxFn>("copy_from_device_ctx");
        allocate_program_input_ = module->optional<decltype(allocate_program_input_)>("simpler_allocate_program_input");
        get_runtime_size_fn_ = module->required<GetRuntimeSizeFn>("get_runtime_size");
        get_runtime_alignment_fn_ = module->required<GetRuntimeAlignmentFn>("get_runtime_alignment");
        simpler_init_fn_ = module->required<SimplerInitFn>("simpler_init");
        get_init_error = module->required<decltype(&simpler_get_init_error_ctx)>("simpler_get_init_error_ctx");
        const auto platform = module->optional<const char *(*)()>("get_platform");
        wse_runtime_ = platform && std::strcmp(platform(), "wsesim") == 0;
        if (wse_runtime_) {
            const auto args_size = module->required<decltype(&get_chip_args_size)>("get_chip_args_size");
            if (args_size() != sizeof(wse::ChipArgs))
                throw std::runtime_error("WSE chip argument layout mismatch; rebuild the runtime and host bindings");
        }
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
        enqueue_run_held_fn_ = module->optional<decltype(enqueue_run_held_fn_)>("simpler_enqueue_run_held");
        release_execution_gate_fn_ =
            module->optional<decltype(release_execution_gate_fn_)>("simpler_release_execution_gate");
        supports_execution_gate_fn_ =
            module->optional<decltype(supports_execution_gate_fn_)>("supports_execution_gate_ctx");
        poll_run_fn_ = module->required<SimplerNativeRunFn>("simpler_poll_run");
        query_run_completion_fn_ = module->optional<SimplerNativeRunFn>("simpler_query_run_completion");
        observes_shared_streams_fn_ = module->optional<SimplerNativeRunFn>("simpler_run_observes_shared_streams");
        peer_cancel_fn_ = module->optional<decltype(&simpler_bind_peer_cancel)>("simpler_bind_peer_cancel");
        wait_run_fn_ = module->required<SimplerNativeRunFn>("simpler_wait_run");
        wait_run_completion_fn_ = module->required<SimplerNativeRunFn>("simpler_wait_run_completion");
        progress_run_observation_fn_ =
            module->required<decltype(progress_run_observation_fn_)>("simpler_progress_run_observation");
        finalize_run_fn_ = module->required<SimplerFinalizeRunFn>("simpler_finalize_run_with_detail");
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
        enable_admission = module->optional<decltype(enable_admission)>("simpler_enable_automatic_admission_ctx");
        admissible_run_resource_sets_fn_ =
            module->optional<SimplerAdmissibleRunResourceSetsFn>("simpler_admissible_run_resource_sets_ctx");
        abort_run_plan_fn_ = module->optional<SimplerAbortRunPlanFn>("simpler_abort_run_plan_ctx");
        enable_workspace_management_fn_ =
            module->optional<SimplerEnableWorkspaceManagementFn>("simpler_enable_workspace_management_ctx");
        get_workspace_report_fn_ = module->optional<SimplerGetWorkspaceReportFn>("simpler_get_workspace_report_ctx");
        heap_sizing_supported_fn_ = module->optional<SimplerHeapSizingSupportedFn>("simpler_heap_sizing_supported");
        probe_heap_bytes_fn_ = module->optional<SimplerProbeHeapBytesFn>("simpler_probe_heap_bytes_ctx");
        set_heap_capacity_fn_ = module->optional<SimplerSetHeapCapacityFn>("simpler_set_heap_capacity_ctx");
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
        // Every runtime exports the required lifecycle entries. A runtime
        // without caller streams reports UNSUPPORTED at kernel initialization.
        ensure_acl_ready_fn_ = module->required<EnsureAclReadyFn>("ensure_acl_ready_ctx");
        create_comm_stream_fn_ = module->required<CreateCommStreamFn>("create_comm_stream_ctx");
        destroy_comm_stream_fn_ = module->required<DestroyCommStreamFn>("destroy_comm_stream_ctx");
        comm_init_fn_ = module->required<CommInitFn>("comm_init");
        bind_worker_comm_fn_ = module->optional<BindWorkerCommFn>("bind_worker_comm_ctx");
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
            comm_query_global_domain_allocation_fn_ =
                module->optional<decltype(comm_query_global_domain_allocation_fn_)>(
                    "comm_query_global_domain_allocation"
                );
        }
        comm_alloc_domain_windows_fn_ = module->required<CommAllocDomainWindowsFn>("comm_alloc_domain_windows");
        comm_alloc_host_domain_windows_fn_ =
            module->optional<CommAllocHostDomainWindowsFn>("comm_alloc_host_domain_windows");
        comm_release_domain_windows_fn_ = module->required<CommReleaseDomainWindowsFn>("comm_release_domain_windows");
        comm_query_domain_fabric_handle_fn_ =
            module->optional<CommQueryDomainFabricHandleFn>("comm_query_domain_fabric_handle");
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
        comm_notify_cleanup_failed_fn_ = module->optional<CommNotifyCleanupFailedFn>("comm_notify_cleanup_failed");
        comm_destroy_fn_ = module->required<CommDestroyFn>("comm_destroy");
        comm_defer_destroy_vote_fn_ = module->optional<CommDestroyFn>("comm_defer_destroy_vote");
        // Validate the complete Kernel API before creating a context. After init,
        // both modes use the common callable registration and launch paths.
        kernel_init_fn = module->required<decltype(kernel_init_fn)>("simpler_kernel_mode_init");
        module->required<decltype(&simpler_kernel_mode_prepare_callable)>("simpler_kernel_mode_prepare_callable");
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
    // A directory is a ceiling on slot identities. Only a module that can
    // install the grant, report affordable sets and cancel a waiting plan
    // can use it. Other endpoints keep their bounded bootstrap grant.
    const bool automatic = slot_directory_size != 0 && sim_context_path.empty() &&
                           set_run_resource_grant_fn_ != nullptr && enable_admission != nullptr &&
                           admissible_run_resource_sets_fn_ != nullptr && abort_run_plan_fn_ != nullptr;
    const uint32_t directory_limit = slot_directory_size != 0 ? slot_directory_size : kDefaultRunResourceSets;
    const uint32_t grant = automatic ? directory_limit : std::min(directory_limit, kDefaultRunResourceSets);
    resolved_contract.pipeline_depth = std::min(resolved_contract.pipeline_depth, grant);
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
    execution_process_id_.store(environment.process_id, std::memory_order_release);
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
        if (disable_pgo) {
            const auto disable_calendar_pgo =
                module->optional<decltype(&simpler_disable_calendar_pgo_ctx)>("simpler_disable_calendar_pgo_ctx");
            if (disable_calendar_pgo == nullptr || disable_calendar_pgo(device_ctx_) != 0)
                throw std::runtime_error("ChipWorker::init: this runtime module cannot disable Calendar PGO");
        }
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
        configure_runtime_storage(
            resolved_contract.pipeline_depth, get_runtime_size_fn_(), get_runtime_alignment_fn_()
        );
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
    // Only owned init provisions the platform DMA workspaces and log level.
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
        // and the first TPREFETCH_ASYNC pays the cold control path instead.
        std::vector<uint8_t> warmup_bytes;
        if (!sdma_warmup_path.empty()) {
            warmup_bytes = read_binary_file(sdma_warmup_path);
        }
        const uint8_t *warmup_ptr = warmup_bytes.empty() ? nullptr : warmup_bytes.data();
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
            // A large slot directory must not ask the collector for more
            // recording buckets than it owns. The runtime also checks the
            // available device banks before granting additional epochs.
            const auto epochs =
                std::min<size_t>(resolved_contract.pipeline_depth, simpler::dfx::runs::kMaxSwimlaneOpenEpochs);
            if (epochs > simpler::dfx::runs::kMaxOpenEpochs && set_retained_epoch_limit_fn_ != nullptr &&
                set_retained_epoch_limit_fn_(device_ctx_, static_cast<int32_t>(epochs)) == 0) {
                retained_epoch_limit_granted_ = epochs;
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
            const RuntimeEnv defaults{};
            borrowed_init_attempted = true;
            init_rc = kernel_init_fn(
                device_ctx_, device_id, aicpu_bytes.data(), aicpu_bytes.size(), aicore_bytes.data(),
                aicore_bytes.size(), dispatcher_ptr, dispatcher_bytes.size(),
                runtime_env != nullptr ? runtime_env : &defaults, *borrowed_context_generation
            );
            // UNSUPPORTED establishes no resource owner and owes no close.
            if (init_rc == PTO_RUNTIME_ERR_UNSUPPORTED) borrowed_init_attempted = false;
        } else {
            program_init_attempted = !simulated;
            init_rc = simpler_init_fn_(
                device_ctx_, device_id, aicpu_bytes.data(), aicpu_bytes.size(), aicore_bytes.data(),
                aicore_bytes.size(), dispatcher_ptr, dispatcher_bytes.size(), runtime_env, warmup_ptr,
                warmup_bytes.size()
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
        // Both owned and borrowed init install the workspace. A large grant
        // cannot become visible without the capacity report that bounds it.
        if (automatic) {
            init_rc = enable_admission(device_ctx_);
            if (init_rc != 0) {
                throw std::runtime_error(
                    "ChipWorker::init: enabling automatic admission failed with code " + std::to_string(init_rc)
                );
            }
            automatic_admission_ = true;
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
    device_id_ = device_id;
    // Published only once the runtime is up: the rollback paths above leave the
    // default K=1 contract in place, so a failed init never reports the counts
    // of a runtime this worker is not bound to.
    pipeline_contract_ = resolved_contract;
    heap_sizing_supported_ = probe_heap_bytes_fn_ != nullptr && set_heap_capacity_fn_ != nullptr &&
                             (heap_sizing_supported_fn_ == nullptr || heap_sizing_supported_fn_() != 0);
    run_lane_ = std::make_unique<ChipRunLane>(*this);
    {
        std::lock_guard<std::mutex> lock(native_run_mu_);
        native_runs_closing_ = false;
        initialized_ = true;
    }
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
        comm_reclamation_unconfirmed_ |= run_lane_->poisoned() && !ccu_terminal_reclaimed_;
    }
    {
        std::unique_lock<std::mutex> lock(native_run_mu_);
        native_runs_closing_ = true;
        native_run_ops_done_.notify_all();
        native_run_ops_done_.wait(lock, [this] {
            return active_heap_controls_ == 0 &&
                   std::all_of(native_runs_.begin(), native_runs_.end(), [](const auto &item) {
                       return item->idle_for_teardown();
                   });
        });
    }
    if (auto error = cleanup_native_runs_noexcept()) std::rethrow_exception(error);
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
        if (!comm_sessions_.empty() || !global_domains_.empty() || exported_device_regions_live_)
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
    if ((comm_reclamation_unconfirmed_ || comm_cleanup_unconfirmed_ || ccu_cleanup_unconfirmed_) &&
        (!comm_sessions_.empty() || !global_domains_.empty())) {
        // Forced device reset also tears down the SDK communication context.
        // Live SDK receive threads can still use that context after a failed run.
        retain_unconfirmed_comm_cleanup();
    }
    if (!global_domains_.empty()) {
        throw std::runtime_error(
            "ChipWorker::finalize: global domains require coordinated peer unmap and owner release"
        );
    }
    require_comm_cleanup_confirmed();
    int comm_cleanup_rc = 0;
    if (!comm_reclamation_unconfirmed_) {
        // Release windows while the host runtime and device context are alive.
        comm_cleanup_rc = clear_comm_sessions();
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
        std::string message = "ChipWorker::finalize: device teardown failed (" + std::to_string(device_finalize_rc) +
                              "); keeping the context and host runtime loaded";
        if (comm_cleanup_rc != 0) {
            message += " (after comm marker cleanup error " + std::to_string(comm_cleanup_rc) + ")";
        }
        throw std::runtime_error(message);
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
    if (comm_cleanup_rc != 0) {
        throw std::runtime_error(
            "ChipWorker::finalize: communication marker cleanup failed with code " + std::to_string(comm_cleanup_rc)
        );
    }
}

void ChipWorker::clear_runtime_binding(bool release_device_reservation) {
    allocate_program_input_ = nullptr;
    quiesce_host_uses_fn_ = nullptr;
    simpler_init_fn_ = nullptr;
    destroy_device_context_fn_ = nullptr;
    device_malloc_ctx_fn_ = nullptr;
    device_free_ctx_fn_ = nullptr;
    device_free_caller_buffer_ctx_fn_ = nullptr;
    device_borrow_caller_buffers_ctx_fn_ = nullptr;
    device_borrow_kernel_buffers_ctx_fn_ = nullptr;
    device_release_caller_buffers_ctx_fn_ = nullptr;
    device_committed_memory_fn_ = nullptr;
    device_memory_info_fn_ = nullptr;
    get_fixed_memory_window_fn_ = nullptr;
    get_domain_memory_window_fn_ = nullptr;
    import_gm_range_fn_ = nullptr;
    release_gm_range_fn_ = nullptr;
    copy_to_device_ctx_fn_ = nullptr;
    copy_from_device_ctx_fn_ = nullptr;
    get_runtime_size_fn_ = nullptr;
    get_runtime_alignment_fn_ = nullptr;
    register_callable_fn_ = nullptr;
    wse_runtime_ = false;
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
    enqueue_run_held_fn_ = nullptr;
    release_execution_gate_fn_ = nullptr;
    supports_execution_gate_fn_ = nullptr;
    poll_run_fn_ = nullptr;
    query_run_completion_fn_ = nullptr;
    observes_shared_streams_fn_ = nullptr;
    peer_cancel_fn_ = nullptr;
    wait_run_fn_ = nullptr;
    wait_run_completion_fn_ = nullptr;
    progress_run_observation_fn_ = nullptr;
    finalize_run_fn_ = nullptr;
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
    admissible_run_resource_sets_fn_ = nullptr;
    abort_run_plan_fn_ = nullptr;
    set_workspace_budget_fn_ = nullptr;
    enable_workspace_management_fn_ = nullptr;
    get_workspace_report_fn_ = nullptr;
    heap_sizing_supported_fn_ = nullptr;
    probe_heap_bytes_fn_ = nullptr;
    set_heap_capacity_fn_ = nullptr;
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
    bind_worker_comm_fn_ = nullptr;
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
    comm_query_global_domain_allocation_fn_ = nullptr;
    comm_alloc_domain_windows_fn_ = nullptr;
    comm_alloc_host_domain_windows_fn_ = nullptr;
    comm_release_domain_windows_fn_ = nullptr;
    comm_query_domain_fabric_handle_fn_ = nullptr;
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
    comm_notify_cleanup_failed_fn_ = nullptr;
    comm_destroy_fn_ = nullptr;
    comm_defer_destroy_vote_fn_ = nullptr;
    pending_session_marker_error_ = false;
    consumed_comm_handles_.clear();
    joined_domain_spans_.clear();
    comm_join_generation_ = 1;
    comm_join_unsupported_ = false;
    set_retain_runs_fn_ = nullptr;
    set_retained_epoch_limit_fn_ = nullptr;
    retained_epoch_limit_granted_ = simpler::dfx::runs::kMaxOpenEpochs;
    flush_diagnostics_fn_ = nullptr;
    callable_artifacts_.clear();
    runtime_bufs_.clear();
    runtime_storage_size_ = 0;
    runtime_storage_alignment_ = 0;
    runtime_module_.reset();
    pipeline_generations_.reset();
    pipeline_contract_ = {0, 1, {}};
    {
        std::lock_guard<std::mutex> lock(native_run_mu_);
        heap_sizing_supported_ = false;
        initialized_ = false;
    }
    device_id_ = -1;
    if (device_owner_reserved_) {
        assert(execution_environment_.has_value());
        // Logical terminal retirement can clear the binding without proving
        // cleanup. Its reservation remains in the registry until process exit.
        if (release_device_reservation) release_device_owner(*execution_environment_);
        device_owner_reserved_ = false;
    }
    execution_process_id_.store(0, std::memory_order_release);
    execution_environment_.reset();
}

void ChipWorker::require_callable_calendar_pgo_support(const ChipCallable &callable) const {
    if (!callable.calendar_pgo_disabled()) return;
    const auto supported = runtime_module_->optional<decltype(&simpler_callable_calendar_pgo_opt_out_supported)>(
        "simpler_callable_calendar_pgo_opt_out_supported"
    );
    if (supported == nullptr || supported() == 0)
        throw std::runtime_error(
            "runtime does not support callable-level Calendar PGO opt-out. "
            "Rebuild the runtime binaries with pip install --no-build-isolation -e ."
        );
}

int32_t ChipWorker::register_callable(const void *callable, size_t callable_size) {
    if (!initialized_) throw std::runtime_error("ChipWorker not initialized; call init() first");
    validate_execution_context();
    if (register_callable_v2_fn_ == nullptr)
        throw std::runtime_error("runtime does not support versioned callable registration");
    RegisteredCallableArtifacts artifacts =
        RegisteredCallableArtifacts::capture(callable, callable_size, signature_capacity());
    require_callable_calendar_pgo_support(*static_cast<const ChipCallable *>(callable));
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
    RegisteredCallableArtifacts artifacts =
        RegisteredCallableArtifacts::capture_unsized(callable, signature_capacity());
    require_callable_calendar_pgo_support(*static_cast<const ChipCallable *>(callable));
    auto registration = [&] {
        const int rc = register_callable_fn_(device_ctx_, callable_id, callable);
        if (rc != 0) throw std::runtime_error("register_callable failed with code " + std::to_string(rc));
        callable_artifacts_.emplace(callable_id, std::move(artifacts));
        return int32_t{0};
    };
    if (run_lane_) (void)run_lane_->with_callable_addition(registration);
    else (void)registration();
}

void ChipWorker::run(
    int32_t callable_id, ChipArgsView args, const CallConfig &config, volatile int32_t *accepted_state,
    int32_t accepted_value
) {
    ChipRun run = submit_chip_run(callable_id, args, config, accepted_state, accepted_value);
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

uint64_t ChipWorker::runtime_buffer_addr(const ChipWorkerNativeRun &run) const {
    validate_execution_process();
    std::lock_guard<std::mutex> lk(native_run_mu_);
    const auto *entry = run.entry_.get();
    if (inspect_native_run_locked(entry, NativeRunOp::InspectStorage) != LeaseStatus::Acquired) return 0;
    return reinterpret_cast<uint64_t>(entry->storage.data());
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
    int32_t callable_id, ChipArgsView args, const CallConfig &config, const PipelineSlotLease &lease,
    volatile int32_t *accepted_state, int32_t accepted_value, uint64_t run_id, uint64_t dispatch_id,
    NativeRunProvenance provenance
) {
    if (lease.reserved != 0 || lease.generation == 0 || lease.slot_id >= pipeline_contract_.pipeline_depth) {
        throw std::runtime_error("run pipeline lease is outside the runtime PipelineContract");
    }
    if (run_lane_ == nullptr) throw std::runtime_error("ChipWorker run lane is not initialized");
    ChipRun run = run_lane_->submit(
        callable_id, args, config, lease, run_id, dispatch_id, accepted_state, accepted_value, true, provenance
    );
    (void)run.wait_until(ChipRun::Deadline::max());
}

ChipWorkerNativeRun ChipWorker::prepare_native_run(
    int32_t callable_id, ChipArgsView args, const CallConfig &config, const PipelineSlotLease &lease, uint64_t run_id,
    uint64_t dispatch_id, volatile int32_t *accepted_state, int32_t accepted_value, NativeRunProvenance provenance
) {
    if (lease.reserved != 0 || lease.generation == 0 || lease.slot_id >= pipeline_contract_.pipeline_depth) {
        throw std::runtime_error("native-run pipeline lease is outside the runtime PipelineContract");
    }
    std::shared_ptr<const NativeCallArguments> snapshot;
    try {
        snapshot = std::make_shared<const NativeCallArguments>(snapshot_args(args));
    } catch (const std::bad_alloc &) {
        throw RunPreparationRefused("native-run argument allocation failed before preparation");
    }
    return prepare_native_run_on_slot(
        callable_id, std::move(snapshot), config, lease, run_id, dispatch_id, accepted_state, accepted_value, true,
        provenance, prepare_run_fn_
    );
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

int ChipWorker::abort_run_plan(const ChipWorkerNativeRun &attempt) {
    if (abort_run_plan_fn_ == nullptr || device_ctx_ == nullptr) return PTO_RUNTIME_ERR_INVALID_STATE;
    if (!attempt || attempt.entry_->owner != this) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    return abort_run_plan_fn_(device_ctx_, attempt.slot_id(), attempt.entry_.get());
}

int ChipWorker::native_prepare_mode() const {
    if (!initialized_ || pipeline_contract_.pipeline_depth <= 1) return PTO_NATIVE_PREPARE_UNAVAILABLE;
    return supports_concurrent_native_prepare_fn_(device_ctx_);
}

bool ChipWorker::supports_concurrent_native_prepare() const {
    return native_prepare_mode() > PTO_NATIVE_PREPARE_UNAVAILABLE;
}

bool ChipWorker::supports_execution_gate() const {
    return initialized_ && enqueue_run_held_fn_ && release_execution_gate_fn_ && supports_execution_gate_fn_ &&
           supports_execution_gate_fn_(device_ctx_) > 0;
}

bool ChipWorker::supports_joined_native_launch() const {
    return initialized_ && pipeline_depth() > 1 && supports_joined_native_launch_fn_(device_ctx_) > 0;
}

bool ChipWorker::supports_joined_diagnostic_launch(
    const ChipWorkerNativeRun &run, const ChipWorkerNativeRun &predecessor
) {
    if (!initialized_ || pipeline_depth() <= 1 || retained_epoch_limit_granted_ < 2) return false;
    if (supports_joined_diagnostic_launch_fn_ == nullptr) return false;
    if (run.slot_id() >= runtime_bufs_.size() || predecessor.slot_id() >= runtime_bufs_.size()) return false;
    if (run.slot_id() == predecessor.slot_id()) return false;
    const auto lease = acquire_native_run_op(run, NativeRunOp::ProbeSuccessor, &predecessor, LeaseWait::Immediate);
    if (lease.status != LeaseStatus::Acquired) return false;
    return supports_joined_diagnostic_launch_fn_(
               device_ctx_, lease.entry->storage.data(), lease.predecessor->storage.data()
           ) > 0;
}

bool ChipWorker::holds_live_comm_resources() const {
    // Unsynchronized: comm sessions, global domains and the exported-region
    // declaration are all written from the same thread that drives the run lane
    // — a child's control commands and its task frames arrive on one loop.
    // Task preparation registers Host mappings outside control handling. Read
    // the native cache, including failed registrations that still own backing.
    std::lock_guard<std::mutex> lock(host_ddr_mutex_);
    return !comm_sessions_.empty() || !global_domains_.empty() || exported_device_regions_live_ ||
           !host_ddr_mappings_.empty();
}

void ChipWorker::advance_comm_join_generation() {
    if (comm_join_generation_ == std::numeric_limits<uint64_t>::max())
        throw std::overflow_error("communication resource generation exhausted");
    ++comm_join_generation_;
}

uint64_t ChipWorker::joined_comm_generation() const {
    if (comm_join_unsupported_ || !communication_cleanup_confirmed() || terminal_reclamation_fenced_ ||
        comm_reclamation_unconfirmed_ || exported_device_regions_live_)
        return 0;
    {
        std::lock_guard<std::mutex> lock(host_ddr_mutex_);
        if (!host_ddr_mappings_.empty()) return 0;
    }
    if (!comm_sessions_.empty() &&
        (device_begin_domain_session_release_ctx_fn_ == nullptr || device_borrow_caller_buffers_ctx_fn_ == nullptr))
        return 0;
    for (const auto &session : comm_sessions_) {
        if (session.handle == nullptr || !session.is_base || session.device_ctx != 0) return 0;
    }
    for (const auto &[identity, allocation] : joined_domain_spans_) {
        if (allocation.spans.empty() || comm_session_index_.find(identity.first) == comm_session_index_.end()) return 0;
    }
    for (const auto &[id, domain] : global_domains_) {
        if (domain.phase != GlobalDomain::Phase::Imported || domain.spans.empty() ||
            device_borrow_caller_buffers_ctx_fn_ == nullptr)
            return 0;
    }
    return comm_join_generation_;
}

uint64_t ChipWorker::append_joined_comm_spans(std::vector<CallerDeviceSpan> &spans) const {
    const auto generation = joined_comm_generation();
    if (generation == 0) return 0;
    // Contexts may arrive as scalar arguments. Each admitted run retains every
    // eligible domain, including contexts absent from its tensor operands.
    for (const auto &item : joined_domain_spans_)
        spans.insert(spans.end(), item.second.spans.begin(), item.second.spans.end());
    for (const auto &[id, domain] : global_domains_)
        spans.insert(spans.end(), domain.spans.begin(), domain.spans.end());
    return generation;
}

ChipWorkerNativeRun ChipWorker::prepare_native_run_on_slot(
    int32_t callable_id, std::shared_ptr<const NativeCallArguments> call, const CallConfig &config,
    PipelineSlotLease lease, uint64_t run_id, uint64_t dispatch_id, volatile int32_t *accepted_state,
    int32_t accepted_value, bool admit_pipeline_generation, NativeRunProvenance provenance, SimplerPrepareRunFn prepare,
    ChipWorkerNativeRun *waiting_attempt
) {
    validate_execution_process();
    require_ccu_run_admission();
    try {
        config.validate();
    } catch (const std::invalid_argument &e) {
        throw RunPreparationRefused(e.what());
    }
    const uint32_t slot_id = lease.slot_id;
    ChipWorkerNativeRun run;
    {
        std::lock_guard<std::mutex> lk(native_run_mu_);
        if (native_runs_closing_ || ccu_admission_closed_) throw RunPreparationRefused("native context is closing");
        if (!initialized_) throw RunPreparationRefused("ChipWorker not initialized; call init() first");
        if (slot_id >= runtime_bufs_.size())
            throw RunPreparationRefused("native-run slot is outside the runtime PipelineContract");
        for (const auto &candidate : native_runs_) {
            const NativeRunEntry &entry = *candidate;
            if (entry.slot_id == slot_id && entry.blocks_slot_reuse()) {
                throw RunPreparationRefused("prepare_native_run slot already owns an unfinished native run");
            }
        }
        (void)count_unobserved_completed_locked();
        try {
            run.entry_ = std::make_shared<NativeRunEntry>(*this, slot_id, lease.generation, run_id, dispatch_id);
            if (admit_pipeline_generation && !pipeline_generations_.is_admissible(lease)) {
                throw RunPreparationRefused(
                    "native-run pipeline lease generation is stale " + format_native_run_identity(run)
                );
            }
            const auto &entry = run.entry_;
            entry->call = std::move(call);
            auto &cache = runtime_bufs_[slot_id];
            entry->storage = cache.data() != nullptr ?
                                 std::move(cache) :
                                 RuntimeStorage(runtime_storage_size_, runtime_storage_alignment_, runtime_module_);
            native_runs_.insert(entry);
        } catch (const std::bad_alloc &) {
            throw RunPreparationRefused("native-run host storage allocation failed before preparation");
        }
    }

    const auto &prepared = run.entry_;
    auto finish_preparing = RAIIScopeGuard([&] {
        drop_preparing_native_run(prepared);
    });
    void *const run_storage = prepared->storage.data();
    validate_execution_context();
    const bool allow_prepared_successor = supports_concurrent_native_prepare();
    {
        std::lock_guard<std::mutex> lock(native_run_mu_);
        size_t occupied = 0;
        for (const auto &candidate : native_runs_) {
            if (candidate == prepared) continue;
            const NativeRunEntry &entry = *candidate;
            if (!entry.blocks_slot_reuse()) continue;
            if (entry.slot_id == slot_id) {
                throw RunPreparationRefused(
                    "prepare_native_run slot already owns an unfinished native run " + format_native_run_identity(run)
                );
            }
            ++occupied;
            const bool eager_peer =
                allow_prepared_successor && entry.permits_prepared_successor &&
                (entry.phase == NativeRunPhase::LAUNCHED || entry.phase == NativeRunPhase::ENQUEUED_HELD ||
                 entry.phase == NativeRunPhase::REAPED);
            if (!eager_peer) {
                throw RunPreparationRefused(
                    "prepare_native_run requires an active predecessor before staging a successor " +
                    format_native_run_identity(run)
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
                format_native_run_identity(run)
            );
        }
        prepared->permits_prepared_successor = allow_prepared_successor;
    }
    uint64_t ccu_workspace = 0;
    {
        std::lock_guard<std::mutex> guard(ccu_preparation_mu_);
        const auto prepared = prepared_ccu_workspaces_.find(dispatch_id);
        if (prepared != prepared_ccu_workspaces_.end()) ccu_workspace = prepared->second;
    }
    const NativeRunDescriptor descriptor{
        slot_id,
        region_banks_for_slot(slot_id).image,
        run_id,
        lease.generation,
        dispatch_id,
        accepted_state,
        accepted_value,
        pipeline_depth() > 1 ? 1u : 0u,
        provenance,
        prepared->call->args.storage_bytes,
        ccu_workspace,
        waiting_attempt ? prepared.get() : nullptr,
        prepared->call->program_inputs()
    };
    if (!reset_native_run_storage(run_storage, prepared->storage.size())) {
        throw std::runtime_error("native prepare requires reusable storage " + format_native_run_identity(run));
    }
    const int rc =
        prepare(device_ctx_, run_storage, callable_id, prepared->call->args.storage.get(), &config, &descriptor);
    if (rc != 0) {
        const bool released = consume_released_preparation(run_storage, prepared->storage.size(), device_ctx_);
        if (rc == PTO_RUNTIME_ERR_PREPARED_INCOMPATIBLE) {
            throw PreparedRunIncompatible(
                "native prepare requires depth-one fallback " + format_native_run_identity(run)
            );
        }
        if (rc == SIMPLER_RUNTIME_ERR_RESOURCE_WAIT) {
            // The carrier returns to the cache. Keep the attempt itself alive
            // until the next prepare adopts the plan or the lane cancels it.
            if (waiting_attempt) *waiting_attempt = run;
            throw PreparedRunResourceWait(
                "native prepare is waiting for run resources a live consumer still holds " +
                format_native_run_identity(run)
            );
        }
        const std::string message =
            "prepare_native_run failed with code " + std::to_string(rc) + " " + format_native_run_identity(run);
        if (released) throw RunPreparationRefused(message);
        throw std::runtime_error(message);
    }

    {
        std::unique_lock<std::mutex> lk(native_run_mu_);
        if (admit_pipeline_generation && !pipeline_generations_.admit(lease)) {
            lk.unlock();
            (void)finalize_run_fn_(device_ctx_, run_storage, nullptr, 0);
            throw std::runtime_error(
                "native-run pipeline lease generation became stale while prepare was in progress " +
                format_native_run_identity(run)
            );
        }
        prepared->phase = NativeRunPhase::PREPARED;
        finish_preparing.dismiss();
        native_run_ops_done_.notify_all();
    }
    return run;
}

ChipRun ChipWorker::submit_chip_run(
    int32_t callable_id, ChipArgsView args, const CallConfig &config, const PipelineSlotLease &lease, uint64_t run_id,
    uint64_t dispatch_id, volatile int32_t *accepted_state, int32_t accepted_value, bool activated,
    NativeRunProvenance provenance
) {
    if (run_lane_ == nullptr) throw std::runtime_error("ChipWorker run lane is not initialized");
    return run_lane_->submit(
        callable_id, args, config, lease, run_id, dispatch_id, accepted_state, accepted_value, activated, provenance
    );
}

ChipRun ChipWorker::submit_chip_run(
    int32_t callable_id, ChipArgsView args, const CallConfig &config, volatile int32_t *accepted_state,
    int32_t accepted_value, void *caller_stream, ChipRun *prepared_out, bool framework_owned,
    std::shared_ptr<ChipRunCancelFlag> peer_cancel, bool defer_launch
) {
    if (run_lane_ == nullptr) throw std::runtime_error("ChipWorker run lane is not initialized");
    return run_lane_->submit(
        callable_id, args, config, accepted_state, accepted_value, caller_stream, prepared_out,
        framework_owned ? ChipRunOwner::FrameworkObserver : ChipRunOwner::Lane, std::move(peer_cancel), defer_launch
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
    const auto lease = acquire_native_run_op(run, NativeRunOp::Launch);
    if (lease.status != LeaseStatus::Acquired)
        throw_native_run_lease_error(run, lease.status, "submit_native_run_to_caller");
    validate_execution_context();
    const int rc = submit_run_on_stream_fn_(device_ctx_, lease.entry->storage.data(), caller_stream);
    if (rc != 0) throw std::runtime_error("caller-stream submission failed with code " + std::to_string(rc));
    std::lock_guard<std::mutex> lock(native_run_mu_);
    lease.entry->phase = NativeRunPhase::CALLER_SUBMITTED;
}

void ChipWorker::capture_program_inputs(int32_t callable_id, NativeCallArguments &call) const {
    if (execution_environment_ && execution_environment_->borrowed) return;
    const auto found = callable_artifacts_.find(callable_id);
    if (found == callable_artifacts_.end()) return;
    try {
        call.capture_inputs(found->second.signature, [this, &call](size_t bytes) -> std::shared_ptr<void> {
            if (!allocate_program_input_) return {std::malloc(bytes), &std::free};
            call.module = runtime_module_;
            std::shared_ptr<void> lease;
            const int rc = allocate_program_input_(device_ctx_, bytes, RetainedTempBump::kAlignment, &lease);
            if (rc != 0) throw RunPreparationRefused("Program input allocation failed with code " + std::to_string(rc));
            return lease;
        });
    } catch (const std::bad_alloc &) {
        throw RunPreparationRefused("Program input snapshot allocation failed");
    } catch (const std::invalid_argument &e) {
        throw RunPreparationRefused(e.what());
    }
}

int ChipWorker::signature_capacity() const {
    return wse_runtime_ ? wse::ChipArgLimits::kMaxSignatureArgs : CHIP_MAX_SIGNATURE_ARGS;
}

ChipRunArgs ChipWorker::snapshot_args(ChipArgsView args) const {
    return wse_runtime_ ? ChipRunArgs::capture<wse::ChipArgs>(args) : ChipRunArgs::capture<ChipStorageTaskArgs>(args);
}

bool ChipWorker::is_device_kernel(ChipArgsView args, const CallConfig &config) const {
    if (!execution_environment_ || !execution_environment_->borrowed || config.diagnostics_any()) return false;
    for (int i = 0; i < args.nt; ++i) {
        const auto tensor = args.tensors[i];
        if (tensor.address_space != AddressSpace::DEVICE || tensor.transfer != TensorTransfer::NONE) return false;
    }
    return true;
}

std::shared_ptr<NativeSubmissionState> ChipWorker::prepare_chip_submission(
    int32_t callable_id, const CallArgumentSnapshot &values, const CallConfig &config, void *caller_stream
) {
    validate_execution_context();
    if (caller_stream == nullptr) throw RunPreparationRefused("native submission requires a caller stream");
    config.validate();
    const bool framework_eligible = is_device_kernel(values.args(), config) && transfer_completed_run_fn_ != nullptr &&
                                    observe_framework_submissions_fn_ != nullptr;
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
    if (ccu_terminal_peer_barrier_required_ || !communication_cleanup_confirmed() || !unstopped_ccu_runs_.empty())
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
    const auto outcome = finalize_native_run_entry(run.entry_, FinalizeMode::FrameworkTransfer);
    if (context_destroyed != nullptr) *context_destroyed = outcome.context_destroyed;
    if (outcome.fault == FinalizeFault::Reserved) return false;
    if (outcome.captured) std::rethrow_exception(outcome.captured);
    if (outcome.fault != FinalizeFault::None)
        throw std::runtime_error("framework native transfer failed with code " + std::to_string(outcome.rc));
    return true;
}

void ChipWorker::close_chip_run_lane(bool report_run_error) {
    if (run_lane_ != nullptr) {
        try {
            run_lane_->close(report_run_error);
        } catch (...) {
            if (!terminal_reclamation_fenced_ && run_lane_->poisoned() && !ccu_terminal_reclaimed_ &&
                !has_recoverable_ccu_runs()) {
                notify_comm_cleanup_failed();
            }
            throw;
        }
        if (!terminal_reclamation_fenced_ && run_lane_->poisoned() && !ccu_terminal_reclaimed_ &&
            !has_recoverable_ccu_runs()) {
            notify_comm_cleanup_failed();
        }
    }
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
    notify_comm_cleanup_failed();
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

void ChipWorker::retire_native_run_locked(const std::shared_ptr<NativeRunEntry> &entry) noexcept {
    // Copies of the handle may outlive this worker. Return or free the
    // carrier on the cleanup thread, leaving only immutable diagnostics.
    entry->phase = NativeRunPhase::RETIRED;
    entry->call.reset();
    auto &cache = runtime_bufs_[entry->slot_id];
    if (cache.data() == nullptr) cache = std::move(entry->storage);
    else entry->storage = RuntimeStorage{};
    native_runs_.erase(entry);
}

void ChipWorker::drop_preparing_native_run(const std::shared_ptr<NativeRunEntry> &entry) noexcept {
    std::lock_guard<std::mutex> lk(native_run_mu_);
    if (read_run_storage_tag(entry->storage.data()) == RunStorageTag::Destroyed) {
        retire_native_run_locked(entry);
    } else {
        entry->phase = NativeRunPhase::ISOLATED;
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
    if (tag == kNativeRunContextRetainedMagic) return RunStorageTag::Retained;
    return RunStorageTag::Noncanonical;
}

bool ChipWorker::native_run_op_admits_phase(NativeRunOp op, NativeRunPhase phase) {
    switch (op) {
    case NativeRunOp::HeldClaimPredecessor:
        return phase == NativeRunPhase::LAUNCHED || phase == NativeRunPhase::ENQUEUED_HELD;
    case NativeRunOp::ReleaseGate:
        return phase == NativeRunPhase::ENQUEUED_HELD;
    case NativeRunOp::HeldEnqueue:
    case NativeRunOp::BindPeerCancel:
    case NativeRunOp::Launch:
        return phase == NativeRunPhase::PREPARED;
    case NativeRunOp::Poll:
    case NativeRunOp::WaitCompletion:
    case NativeRunOp::Wait:
        return phase == NativeRunPhase::LAUNCHED || phase == NativeRunPhase::REAPED;
    case NativeRunOp::Finalize:
        if (phase == NativeRunPhase::ENQUEUED_HELD) return true;
        [[fallthrough]];
    case NativeRunOp::QueryCompletion:
    case NativeRunOp::InspectStorage:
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

ChipWorker::LeaseStatus ChipWorker::inspect_native_run_locked(const NativeRunEntry *entry, NativeRunOp op) const {
    if (((native_runs_closing_ || terminal_reclamation_fenced_) && op != NativeRunOp::QueryCompletion) ||
        (ccu_admission_closed_ && (op == NativeRunOp::Launch || op == NativeRunOp::ProbeSuccessor ||
                                   op == NativeRunOp::HeldEnqueue || op == NativeRunOp::ReleaseGate)))
        return LeaseStatus::Reserved;
    if (!entry || entry->owner != this || entry->phase == NativeRunPhase::RETIRED ||
        entry->phase == NativeRunPhase::ISOLATED)
        return LeaseStatus::Stale;
    if (entry->finalize_reserved) return LeaseStatus::Reserved;
    if (entry->op_in_flight) return LeaseStatus::Busy;
    // Poll observes physical completion. Wait also needs the stream verdict.
    if (entry->phase == NativeRunPhase::REAPED && (op == NativeRunOp::Poll || op == NativeRunOp::WaitCompletion))
        return LeaseStatus::AlreadyComplete;
    if (op == NativeRunOp::Wait && entry->result_observed) return LeaseStatus::AlreadyComplete;
    return native_run_op_admits_phase(op, entry->phase) ? LeaseStatus::Acquired : LeaseStatus::Stale;
}

ChipWorker::NativeRunOpLease::NativeRunOpLease(LeaseStatus result, NativeRunEntry *run, NativeRunEntry *ahead) noexcept
    :
    status(result),
    entry(run),
    predecessor(ahead) {
    if (entry) entry->op_in_flight = true;
    if (predecessor) predecessor->op_in_flight = true;
}

ChipWorker::NativeRunOpLease::~NativeRunOpLease() {
    if (!entry) return;
    ChipWorker &owner = *entry->owner;
    std::lock_guard<std::mutex> lock(owner.native_run_mu_);
    entry->op_in_flight = false;
    if (predecessor) predecessor->op_in_flight = false;
    owner.native_run_ops_done_.notify_all();
}

ChipWorker::NativeRunOpLease ChipWorker::acquire_native_run_op(
    const ChipWorkerNativeRun &run, NativeRunOp op, const ChipWorkerNativeRun *predecessor, LeaseWait wait
) {
    auto *entry = run.entry_.get();
    auto *ahead = predecessor ? predecessor->entry_.get() : nullptr;
    if (predecessor && (!ahead || ahead == entry)) return NativeRunOpLease(LeaseStatus::Stale);
    std::unique_lock<std::mutex> lock(native_run_mu_);
    for (;;) {
        // A waiter retains its handles, but either carrier can be finalized
        // while the lock is released. Revalidate both before reserving either.
        const auto own = inspect_native_run_locked(entry, op);
        const auto predecessor_op = op == NativeRunOp::ProbeSuccessor ? NativeRunOp::Probe :
                                    op == NativeRunOp::HeldEnqueue    ? NativeRunOp::HeldClaimPredecessor :
                                                                        NativeRunOp::Predecessor;
        const auto other = ahead ? inspect_native_run_locked(ahead, predecessor_op) : LeaseStatus::Acquired;
        if (own == LeaseStatus::Busy || other == LeaseStatus::Busy) {
            if (wait == LeaseWait::Immediate || op == NativeRunOp::Poll) return NativeRunOpLease(LeaseStatus::Busy);
            native_run_ops_done_.wait(lock);
            continue;
        }
        if (own != LeaseStatus::Acquired && own != LeaseStatus::AlreadyComplete) return NativeRunOpLease(own);
        if (other != LeaseStatus::Acquired) return NativeRunOpLease(other);
        return NativeRunOpLease(own, entry, ahead);
    }
}

[[noreturn]] void
ChipWorker::throw_native_run_lease_error(const ChipWorkerNativeRun &run, LeaseStatus lease, const char *operation) {
    if (lease == LeaseStatus::Reserved) {
        throw std::runtime_error(
            std::string(operation) + ": another finalization is in progress " + format_native_run_identity(run)
        );
    }
    throw std::runtime_error(
        std::string(operation) + ": native-run handle is stale or used in the wrong phase " +
        format_native_run_identity(run)
    );
}

void ChipWorker::note_native_run_launched(NativeRunEntry &entry) noexcept {
    std::lock_guard<std::mutex> lk(native_run_mu_);
    entry.phase = NativeRunPhase::LAUNCHED;
}

void ChipWorker::note_native_run_completion(NativeRunEntry &entry, int rc, bool result_observed) noexcept {
    std::lock_guard<std::mutex> lk(native_run_mu_);
    entry.phase = NativeRunPhase::REAPED;
    entry.result_observed = entry.result_observed || result_observed;
    if (rc != 0 && !entry.pending_rc_set) {
        entry.pending_rc = rc;
        entry.pending_rc_set = true;
    }
}

void ChipWorker::note_native_run_result(NativeRunEntry &entry, int rc) noexcept {
    std::lock_guard<std::mutex> lk(native_run_mu_);
    entry.result_observed = true;
    if (rc != 0 && !entry.pending_rc_set) {
        entry.pending_rc = rc;
        entry.pending_rc_set = true;
    }
}

void ChipWorker::note_native_run_wait(NativeRunEntry &entry, int rc) noexcept {
    note_native_run_result(entry, rc);
    // An error verdict does not establish last use. A backend poll
    // supplies the separate physical fact, including after a failed observer.
    int physical = SIMPLER_NATIVE_RUN_POLL_NOT_READY;
    try {
        physical = poll_run_fn_(device_ctx_, entry.storage.data());
    } catch (...) {
        return;
    }
    if (physical == SIMPLER_NATIVE_RUN_POLL_COMPLETE) note_native_run_completion(entry, 0, false);
}

ChipWorker::NativeLaunch
ChipWorker::launch_native_run(const ChipWorkerNativeRun &run, void *caller_stream, bool *observes_shared_streams) {
    validate_execution_process();
    require_ccu_run_admission();
    const auto lease = acquire_native_run_op(run, NativeRunOp::Launch);
    if (lease.status != LeaseStatus::Acquired) throw_native_run_lease_error(run, lease.status, "launch_native_run");
    validate_execution_context();
    return launch_leased_run(run, lease, caller_stream, observes_shared_streams) ? NativeLaunch::Launched :
                                                                                   NativeLaunch::DiagnosticCreditFull;
}

bool ChipWorker::launch_native_run_joined(
    const ChipWorkerNativeRun &run, const ChipWorkerNativeRun &predecessor, void *caller_stream,
    bool *observes_shared_streams
) {
    validate_execution_process();
    require_ccu_run_admission();
    if (run.slot_id() == predecessor.slot_id()) {
        throw std::runtime_error("a native run cannot be ordered behind its own pipeline slot");
    }
    const auto lease = acquire_native_run_op(run, NativeRunOp::Launch, &predecessor);
    // A retired predecessor no longer needs a dependency. The caller can launch at the front.
    if (lease.status == LeaseStatus::Stale) return false;
    if (lease.status != LeaseStatus::Acquired)
        throw_native_run_lease_error(run, lease.status, "launch_native_run_joined");
    validate_execution_context();
    if (!supports_joined_native_launch()) return false;
    return launch_leased_run(run, lease, caller_stream, observes_shared_streams);
}

bool ChipWorker::launch_leased_run(
    const ChipWorkerNativeRun &run, const NativeRunOpLease &lease, void *caller_stream, bool *observes_shared_streams
) {
    auto &entry = *lease.entry;
    bool prior_launch_attempted;
    {
        std::lock_guard<std::mutex> lock(native_run_mu_);
        prior_launch_attempted = std::exchange(entry.launch_attempted, true);
    }
    void *storage = entry.storage.data();
    void *predecessor = lease.predecessor ? lease.predecessor->storage.data() : nullptr;
    int rc;
    if (caller_stream) rc = launch_run_on_stream_fn_(device_ctx_, storage, caller_stream, predecessor);
    else if (predecessor) rc = launch_run_joined_fn_(device_ctx_, storage, predecessor);
    else rc = launch_run_fn_(device_ctx_, storage);

    // Only these refusals prove that the backend submitted nothing.
    if (rc == SIMPLER_RUNTIME_ERR_DIAGNOSTIC_CAPACITY_FULL || (predecessor && rc == PTO_RUNTIME_ERR_UNSUPPORTED)) {
        std::lock_guard<std::mutex> lock(native_run_mu_);
        entry.launch_attempted = prior_launch_attempted;
        return false;
    }
    if (rc != 0) {
        // A failed launch can still have reached the device. A failed poll
        // supplies no completion proof and must preserve the launch error.
        int poll_rc = SIMPLER_NATIVE_RUN_POLL_ERROR;
        try {
            poll_rc = poll_run_fn_(device_ctx_, storage);
        } catch (...) {}
        if (poll_rc == SIMPLER_NATIVE_RUN_POLL_COMPLETE) note_native_run_completion(entry, rc, false);
        const char *operation = predecessor ? "launch_native_run_joined" : "launch_native_run";
        throw std::runtime_error(
            std::string(operation) + " failed with code " + std::to_string(rc) + " " + format_native_run_identity(run)
        );
    }
    note_native_run_launched(entry);
    if (observes_shared_streams)
        *observes_shared_streams =
            observes_shared_streams_fn_ && observes_shared_streams_fn_(device_ctx_, storage) == 1;
    return true;
}

bool ChipWorker::enqueue_native_run_held(
    const ChipWorkerNativeRun &run, const ChipWorkerNativeRun *predecessor, bool &credit_full
) {
    validate_execution_process();
    require_ccu_run_admission();
    const auto lease = acquire_native_run_op(run, NativeRunOp::HeldEnqueue, predecessor);
    if (lease.status == LeaseStatus::Stale) return false;
    if (lease.status != LeaseStatus::Acquired)
        throw_native_run_lease_error(run, lease.status, "enqueue_native_run_held");
    validate_execution_context();
    auto &entry = *lease.entry;
    bool prior_launch_attempted;
    {
        std::lock_guard<std::mutex> lock(native_run_mu_);
        prior_launch_attempted = std::exchange(entry.launch_attempted, true);
    }
    // An exception may follow partial submission. Only a clean refusal permits an ordinary launch.
    const int rc = enqueue_run_held_fn_(
        device_ctx_, entry.storage.data(), lease.predecessor ? lease.predecessor->storage.data() : nullptr
    );
    credit_full = rc == SIMPLER_RUNTIME_ERR_DIAGNOSTIC_CAPACITY_FULL;
    if (credit_full || rc == PTO_RUNTIME_ERR_UNSUPPORTED) {
        std::lock_guard<std::mutex> lock(native_run_mu_);
        entry.launch_attempted = prior_launch_attempted;
        return false;
    }
    if (rc != 0) {
        note_native_run_result(entry, rc);
        throw std::runtime_error(
            "enqueue_native_run_held failed with code " + std::to_string(rc) + " " + format_native_run_identity(run)
        );
    }
    std::lock_guard<std::mutex> lock(native_run_mu_);
    entry.phase = NativeRunPhase::ENQUEUED_HELD;
    return true;
}

void ChipWorker::release_native_run_held(const ChipWorkerNativeRun &run) {
    validate_execution_process();
    require_ccu_run_admission();
    const auto lease = acquire_native_run_op(run, NativeRunOp::ReleaseGate);
    if (lease.status != LeaseStatus::Acquired)
        throw_native_run_lease_error(run, lease.status, "release_native_run_held");
    validate_execution_context();
    const int rc = release_execution_gate_fn_(
        device_ctx_, lease.entry->storage.data(), static_cast<uint32_t>(ExecutionGateDecision::Go)
    );
    if (rc != 0) throw std::runtime_error("release_native_run_held failed with code " + std::to_string(rc));
    note_native_run_launched(*lease.entry);
}

void ChipWorker::bind_peer_cancel(const ChipWorkerNativeRun &run, const int32_t *request) {
    validate_execution_process();
    const auto lease = acquire_native_run_op(run, NativeRunOp::BindPeerCancel);
    if (lease.status != LeaseStatus::Acquired) throw_native_run_lease_error(run, lease.status, "bind_peer_cancel");
    validate_execution_context();
    const int rc = peer_cancel_fn_ == nullptr ? PTO_RUNTIME_ERR_UNSUPPORTED :
                                                peer_cancel_fn_(device_ctx_, lease.entry->storage.data(), request);
    if (rc != 0 && rc != PTO_RUNTIME_ERR_UNSUPPORTED)
        throw std::runtime_error("bind_peer_cancel failed with code " + std::to_string(rc));
}

bool ChipWorker::poll_native_run(const ChipWorkerNativeRun &run) { return poll_native_run_impl(run, false); }

bool ChipWorker::progress_native_run_observation(const ChipWorkerNativeRun &run) {
    return poll_native_run_impl(run, true);
}

bool ChipWorker::poll_native_run_impl(const ChipWorkerNativeRun &run, bool observation_requested) {
    validate_execution_process();
    const auto lease = acquire_native_run_op(run, NativeRunOp::Poll);
    // A completed run needs no device call. If another operation holds the
    // lease, return immediately. Retiring a ready run can copy Host outputs.
    if (lease.status == LeaseStatus::Acquired || lease.status == LeaseStatus::AlreadyComplete)
        validate_execution_context();
    if (lease.status == LeaseStatus::AlreadyComplete) return true;
    if (lease.status == LeaseStatus::Busy) return false;
    if (lease.status != LeaseStatus::Acquired) throw_native_run_lease_error(run, lease.status, "poll_native_run");

    int rc;
    void *storage = lease.entry->storage.data();
    if (observation_requested) {
        int complete = 0;
        const int observation_rc = progress_run_observation_fn_(device_ctx_, storage, &complete);
        if (observation_rc != 0) {
            throw std::runtime_error(
                "progress_run_observation failed with code " + std::to_string(observation_rc) + " " +
                format_native_run_identity(run)
            );
        }
        if (complete != 0 && complete != 1) throw std::runtime_error("invalid native completion observation result");
        rc = complete ? SIMPLER_NATIVE_RUN_POLL_COMPLETE : SIMPLER_NATIVE_RUN_POLL_NOT_READY;
    } else {
        rc = poll_run_fn_(device_ctx_, storage);
    }
    // A completed poll proves last use, without observing the stream's execution status.
    if (rc == SIMPLER_NATIVE_RUN_POLL_COMPLETE) {
        note_native_run_completion(*lease.entry, 0, false);
    } else if (rc != SIMPLER_NATIVE_RUN_POLL_NOT_READY) {
        throw std::runtime_error(
            "poll_native_run failed with code " + std::to_string(rc) + " " + format_native_run_identity(run)
        );
    }
    return rc == SIMPLER_NATIVE_RUN_POLL_COMPLETE;
}

void ChipWorker::wait_native_run_completion(const ChipWorkerNativeRun &run) {
    validate_execution_process();
    const auto lease = acquire_native_run_op(run, NativeRunOp::WaitCompletion);
    if (lease.status == LeaseStatus::Acquired || lease.status == LeaseStatus::AlreadyComplete)
        validate_execution_context();
    if (lease.status == LeaseStatus::AlreadyComplete) return;
    if (lease.status != LeaseStatus::Acquired)
        throw_native_run_lease_error(run, lease.status, "wait_native_run_completion");
    const int rc = wait_run_completion_fn_(device_ctx_, lease.entry->storage.data());
    if (rc != 0) {
        throw std::runtime_error(
            "wait_native_run_completion failed with code " + std::to_string(rc) + " " + format_native_run_identity(run)
        );
    }
    note_native_run_completion(*lease.entry, 0, false);
}

void ChipWorker::wait_native_run(const ChipWorkerNativeRun &run) {
    validate_execution_process();
    const auto lease = acquire_native_run_op(run, NativeRunOp::Wait);
    if (lease.status == LeaseStatus::Acquired || lease.status == LeaseStatus::AlreadyComplete)
        validate_execution_context();
    if (lease.status == LeaseStatus::AlreadyComplete) return;
    if (lease.status != LeaseStatus::Acquired) throw_native_run_lease_error(run, lease.status, "wait_native_run");

    const int rc = wait_run_fn_(device_ctx_, lease.entry->storage.data());
    if (rc == SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE)
        throw std::runtime_error("native run wait incomplete; retry wait or finalize");
    note_native_run_wait(*lease.entry, rc);
}

void ChipWorker::finalize_native_run(const ChipWorkerNativeRun &run) { finalize_native_run_impl(run, nullptr); }

void ChipWorker::finalize_native_run_impl(
    const ChipWorkerNativeRun &run, bool *no_submission_released, bool *context_destroyed
) {
    if (no_submission_released != nullptr) *no_submission_released = false;
    if (context_destroyed != nullptr) *context_destroyed = false;
    validate_execution_process();
    const NativeRunFinalizeOutcome outcome = finalize_native_run_entry(run.entry_, FinalizeMode::Caller);
    if (context_destroyed != nullptr) *context_destroyed = outcome.context_destroyed;
    if (no_submission_released != nullptr && outcome.captured == nullptr &&
        (outcome.fault == FinalizeFault::None || outcome.fault == FinalizeFault::Failed)) {
        *no_submission_released = outcome.no_submission_released;
    }
    // The original exception outranks any reason this call could name for it: it is what actually
    // happened, and replacing it would discard the runtime's own account of the failure.
    if (outcome.captured != nullptr) std::rethrow_exception(outcome.captured);
    switch (outcome.fault) {
    case FinalizeFault::None:
        return;
    case FinalizeFault::Stale:
        throw std::runtime_error(
            "finalize_native_run: native-run handle is stale or already finalized " + format_native_run_identity(run)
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
    case FinalizeFault::Failed:
        if (is_core_swimlane_capture_error(outcome.rc) && outcome.context_destroyed) {
            const char *message = outcome.rc == SIMPLER_RUNTIME_ERR_CORE_SWIMLANE_INITIALIZATION ?
                                      "Core Swimlane capture initialization failed " :
                                      "Core Swimlane capture publication failed ";
            throw CoreSwimlaneCaptureFailed(message + format_native_run_identity(run));
        }
        throw std::runtime_error(
            "finalize_native_run failed with code " + std::to_string(outcome.rc) + " " +
            format_native_run_identity(run) + (outcome.detail[0] ? std::string(" ") + outcome.detail : "")
        );
    }
}

void ChipWorker::clear_finalize_reservation_noexcept(NativeRunEntry &entry) noexcept {
    try {
        std::lock_guard<std::mutex> lk(native_run_mu_);
        entry.finalize_reserved = false;
        native_run_ops_done_.notify_all();
    } catch (...) {
        // Keep the reservation if the bookkeeping lock itself failed.
    }
}

ChipWorker::NativeRunFinalizeOutcome
ChipWorker::finalize_native_run_entry(const std::shared_ptr<NativeRunEntry> &run, FinalizeMode mode) noexcept {
    const bool teardown = mode == FinalizeMode::Teardown;
    const bool transfer = mode == FinalizeMode::FrameworkTransfer;
    NativeRunFinalizeOutcome outcome;
    bool reserved = false;
    try {
        std::unique_lock<std::mutex> lk(native_run_mu_);
        if (terminal_reclamation_fenced_) {
            outcome.fault = FinalizeFault::Reserved;
            return outcome;
        }
        if ((!teardown && native_runs_closing_) || !run || run->owner != this ||
            !native_run_op_admits_phase(NativeRunOp::Finalize, run->phase)) {
            if (!teardown) outcome.fault = FinalizeFault::Stale;
            return outcome;
        }
        if (run->finalize_reserved || (transfer && run->op_in_flight)) {
            if (!teardown) outcome.fault = FinalizeFault::Reserved;
            return outcome;
        }
        // Reservation excludes new operations but leaves the active operation
        // free to publish its result and phase before the drain completes.
        run->finalize_reserved = true;
        reserved = true;
        native_run_ops_done_.wait(lk, [&] {
            return !run->op_in_flight;
        });
        lk.unlock();
        validate_execution_context();
    } catch (...) {
        outcome.captured = std::current_exception();
        if (reserved) clear_finalize_reservation_noexcept(*run);
        return outcome;
    }

    // The reserved finalizer is the only remaining writer to this entry.
    auto &entry = *run;
    void *storage = entry.storage.data();
    const NativeRunPhase phase = entry.phase;
    // The backend cancels and drains a pending gate during finalization, before releasing its carrier.
    const bool held = phase == NativeRunPhase::ENQUEUED_HELD;
    int persisted_rc = entry.pending_rc;
    bool persisted = entry.pending_rc_set;
    const bool result_observed = entry.result_observed;
    const bool needs_wait = !transfer && !result_observed &&
                            (phase == NativeRunPhase::LAUNCHED || phase == NativeRunPhase::REAPED) &&
                            wait_run_fn_ != nullptr;

    bool entered_finalize = false;
    int finalize_rc = 0;

    // This call's own wait records its outcome where every other operation records one, and before
    // the teardown below can run. A later call on a retained handle then reads completion and this
    // error instead of waiting again and replacing it.
    if (needs_wait) {
        int wait_rc = 0;
        try {
            wait_rc = wait_run_fn_(device_ctx_, storage);
            if (wait_rc == SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE) {
                throw std::runtime_error("native run wait incomplete during finalization");
            }
        } catch (...) {
            outcome.captured = std::current_exception();
        }
        if (outcome.captured == nullptr) {
            note_native_run_wait(entry, wait_rc);
            if (wait_rc != 0 && !persisted) {
                persisted_rc = wait_rc;
                persisted = true;
            }
        }
    }

    if (outcome.captured == nullptr) {
        entered_finalize = true;
        const auto before = read_run_storage_tag(storage);
        try {
            finalize_rc = transfer ? transfer_completed_run_fn_(device_ctx_, storage) :
                                     finalize_run_fn_(device_ctx_, storage, outcome.detail, sizeof(outcome.detail));
            // A release marker already present at entry is noncanonical for a live run.
            if (before != RunStorageTag::Noncanonical) {
                outcome.no_submission_released =
                    consume_released_preparation(storage, entry.storage.size(), device_ctx_);
            }
        } catch (...) {
            outcome.captured = std::current_exception();
        }
    }

    // The tag is only meaningful for a call that returned. A throw out of the teardown says
    // nothing about how far it got — it may already have released resources while the tag still
    // reads as a live context — so that case is isolated rather than offered for a retry.
    const RunStorageTag tag = entered_finalize ? read_run_storage_tag(storage) : RunStorageTag::Canonical;
    const bool threw = outcome.captured != nullptr;
    try {
        std::lock_guard<std::mutex> lk(native_run_mu_);
        if (tag == RunStorageTag::Destroyed && !threw) {
            retire_native_run_locked(run);
            outcome.context_destroyed = true;
        } else {
            entry.finalize_reserved = false;
            // A failed observer never touched teardown. A context refusal
            // also leaves the carrier intact and its recorded verdict reusable.
            const bool intact = !entered_finalize || (tag == RunStorageTag::Canonical && !threw && finalize_rc != 0 &&
                                                      finalize_rc != SIMPLER_NATIVE_RUN_URMA_DRAIN_FAILED);
            if (teardown || !intact) {
                entry.phase = NativeRunPhase::ISOLATED;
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

    if (threw || outcome.fault != FinalizeFault::None) return outcome;
    if (held && outcome.context_destroyed && finalize_rc == SIMPLER_NATIVE_RUN_CANCELLED) finalize_rc = 0;
    const int rc = finalize_rc != 0 ? finalize_rc : (persisted ? persisted_rc : 0);
    if (rc != 0) {
        outcome.fault = FinalizeFault::Failed;
        outcome.rc = rc;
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
    if (run.slot_id() >= runtime_bufs_.size()) {
        throw std::runtime_error("native-run handle slot is outside the runtime PipelineContract");
    }
    if (want_successor && (successor.slot_id() >= runtime_bufs_.size() || successor.slot_id() == run.slot_id())) {
        throw std::runtime_error("probe_run_retention needs the successor on a different pipeline slot");
    }

    const auto lease = want_successor ? acquire_native_run_op(successor, NativeRunOp::ProbeSuccessor, &run) :
                                        acquire_native_run_op(run, NativeRunOp::Probe);
    if (lease.status != LeaseStatus::Acquired) {
        throw std::runtime_error(
            "probe_run_retention needs a launched, undrained predecessor and a prepared successor " +
            format_native_run_identity(run)
        );
    }

    RunRetentionProbeReport report{};
    if (want_successor) {
        std::lock_guard<std::mutex> lock(native_run_mu_);
        lease.entry->launch_attempted = true;
    }
    void *storage = (want_successor ? lease.predecessor : lease.entry)->storage.data();
    void *successor_storage = want_successor ? lease.entry->storage.data() : nullptr;
    const int rc = probe_run_retention_fn_(device_ctx_, storage, successor_storage, &config, &report);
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
            note_native_run_completion(*lease.entry, 0);
        } else {
            // The probe delivered a verdict, but a partial launch or failed drain
            // still requires separate evidence of physical completion.
            note_native_run_launched(*lease.entry);
            note_native_run_result(*lease.entry, successor_rc);
        }
    }
    return report;
}

std::exception_ptr ChipWorker::cleanup_native_runs_noexcept() noexcept {
    if (terminal_reclamation_fenced_ || device_ctx_ == nullptr || finalize_run_fn_ == nullptr) return {};
    // Drain one entry at a time without allocating a snapshot during teardown.
    for (;;) {
        std::shared_ptr<NativeRunEntry> next;
        {
            std::lock_guard<std::mutex> lk(native_run_mu_);
            for (const auto &entry : native_runs_) {
                if (entry->finalize_reserved) continue;
                if (!native_run_op_admits_phase(NativeRunOp::Finalize, entry->phase)) continue;
                next = entry;
                break;
            }
        }
        if (!next) break;
        const auto outcome = finalize_native_run_entry(next, FinalizeMode::Teardown);
        if (outcome.fault == FinalizeFault::Reserved) break;
        if (outcome.captured) {
            // A refused preflight leaves an intact run for the caller to retry.
            // Continuing would select it forever. Isolated runs cannot be retried.
            std::lock_guard<std::mutex> lock(native_run_mu_);
            if (next->phase != NativeRunPhase::ISOLATED) return outcome.captured;
        }
    }
    return {};
}

size_t ChipWorker::abandon_unproven_native_run_storage() noexcept {
    std::lock_guard<std::mutex> lk(native_run_mu_);
    size_t abandoned = 0;
    for (const auto &entry : native_runs_) {
        entry->phase = NativeRunPhase::ISOLATED;
        const uint32_t slot = entry->slot_id;
        if (entry->storage.data() == nullptr) continue;
        entry->storage.abandon();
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

bool ChipWorker::has_isolated_native_run() const noexcept {
    std::lock_guard<std::mutex> lk(native_run_mu_);
    return std::any_of(native_runs_.begin(), native_runs_.end(), [](const auto &item) {
        return item->phase == NativeRunPhase::ISOLATED;
    });
}

size_t ChipWorker::count_unobserved_completed_locked() const noexcept {
    // Every entry whose completion is recorded and whose teardown is not in
    // doubt, including one a finalization already owns: that finalization has
    // not returned the carrier yet, so the footprint is still this run's.
    size_t backlog = 0;
    for (const auto &item : native_runs_) {
        const NativeRunEntry &entry = *item;
        if (entry.phase == NativeRunPhase::REAPED) ++backlog;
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

bool ChipWorker::supports_heap_sizing() const noexcept {
    const uint64_t owner_pid = execution_process_id_.load(std::memory_order_acquire);
    if (owner_pid != 0 && owner_pid != static_cast<uint64_t>(getpid())) return false;
    std::lock_guard<std::mutex> lock(native_run_mu_);
    if (native_runs_closing_ || !initialized_) return false;
    if (execution_environment_ && execution_environment_->process_id != static_cast<uint64_t>(getpid())) {
        return false;
    }
    return heap_sizing_supported_;
}

ChipWorker::HeapControlLease::~HeapControlLease() noexcept {
    if (worker_ == nullptr) return;
    std::lock_guard<std::mutex> lock(worker_->native_run_mu_);
    if (worker_->active_heap_controls_ > 0 && --worker_->active_heap_controls_ == 0) {
        worker_->native_run_ops_done_.notify_all();
    }
}

ChipWorker::HeapControlLease ChipWorker::acquire_idle_heap_control_lease(const char *op) const {
    const uint64_t owner_pid = execution_process_id_.load(std::memory_order_acquire);
    if (owner_pid != 0 && owner_pid != static_cast<uint64_t>(getpid())) {
        throw ExecutionContextRefused("execution environment belongs to another process");
    }
    ChipRunLane *lane = nullptr;
    {
        std::lock_guard<std::mutex> lock(native_run_mu_);
        if (native_runs_closing_) {
            throw std::runtime_error(std::string(op) + ": ChipWorker context is closing or detached");
        }
        if (!initialized_) {
            throw std::runtime_error("ChipWorker not initialized; call init() first");
        }
        if (execution_environment_ && execution_environment_->process_id != static_cast<uint64_t>(getpid())) {
            throw ExecutionContextRefused("execution environment belongs to another process");
        }
        if (!run_lane_) {
            throw std::runtime_error(std::string(op) + ": ChipWorker context is closing or detached");
        }
        lane = run_lane_.get();
        ++active_heap_controls_;
    }
    HeapControlLease lease(this, lane);
    validate_execution_context();
    return lease;
}

void ChipWorker::require_heap_sizing_supported(const char *op) const {
    const HeapControlLease lease = acquire_idle_heap_control_lease(op);
    if (!heap_sizing_supported_ || !probe_heap_bytes_fn_ || !set_heap_capacity_fn_) {
        throw UnsupportedRuntimeOperation(std::string(op) + " is not supported by this runtime");
    }
}

SimplerHeapProbeReport ChipWorker::probe_heap(int32_t callable_id, const ChipStorageTaskArgs *args) const {
    const HeapControlLease lease = acquire_idle_heap_control_lease("probe_heap");
    if (!heap_sizing_supported_ || !probe_heap_bytes_fn_) {
        throw UnsupportedRuntimeOperation("probe_heap is not supported by this runtime");
    }
    if (args == nullptr) {
        throw std::invalid_argument("probe_heap requires non-null task arguments");
    }
    SimplerHeapProbeReport report{};
    int rc = 0;
    lease.lane()->with_idle_control([&]() {
        rc = probe_heap_bytes_fn_(device_ctx_, callable_id, args, &report, sizeof(report));
    });
    if (rc == PTO_RUNTIME_ERR_UNSUPPORTED) {
        throw UnsupportedRuntimeOperation("probe_heap is not supported by this runtime");
    }
    if (rc == PTO_RUNTIME_ERR_INVALID_ARGUMENT) {
        throw std::invalid_argument(
            "probe_heap rejected arguments or unregistered callable_id=" + std::to_string(callable_id)
        );
    }
    if (rc == PTO_RUNTIME_ERR_INVALID_STATE) {
        throw std::runtime_error(
            "probe_heap requires an idle initialized worker context (callable_id=" + std::to_string(callable_id) + ")"
        );
    }
    if (rc != 0) {
        throw std::runtime_error(
            "probe_heap failed for callable_id=" + std::to_string(callable_id) + " with code " + std::to_string(rc)
        );
    }
    if (report.schema != HEAP_PROBE_REPORT_SCHEMA) {
        throw std::runtime_error("probe_heap returned an unrecognised report schema");
    }
    return report;
}

void ChipWorker::set_heap_capacity(uint64_t heap_bytes) {
    const HeapControlLease lease = acquire_idle_heap_control_lease("set_heap_capacity");
    if (!heap_sizing_supported_ || !set_heap_capacity_fn_) {
        throw UnsupportedRuntimeOperation("set_heap_capacity is not supported by this runtime");
    }
    int rc = 0;
    lease.lane()->with_idle_control([&]() {
        rc = set_heap_capacity_fn_(device_ctx_, heap_bytes);
    });
    if (rc == PTO_RUNTIME_ERR_UNSUPPORTED) {
        throw UnsupportedRuntimeOperation("set_heap_capacity is not supported by this runtime");
    }
    if (rc == PTO_RUNTIME_ERR_INVALID_ARGUMENT) {
        throw std::invalid_argument(
            "set_heap_capacity: heap_bytes=" + std::to_string(heap_bytes) + " must be in [" +
            std::to_string(SIMPLER_HBG_MIN_HEAP_BYTES) + ", " + std::to_string(SIMPLER_HBG_MAX_HEAP_BYTES) + "] bytes"
        );
    }
    if (rc == PTO_RUNTIME_ERR_INVALID_STATE) {
        throw std::runtime_error(
            "set_heap_capacity(" + std::to_string(heap_bytes) +
            "): HBG heap capacity is already locked or a run is active; call before the first run"
        );
    }
    if (rc != 0) {
        throw std::runtime_error(
            "set_heap_capacity(" + std::to_string(heap_bytes) + ") failed with code " + std::to_string(rc)
        );
    }
}

std::pair<uint64_t, uint64_t> ChipWorker::get_fixed_memory_window(int32_t core_id, int32_t device_id) const {
    if (!initialized_) throw std::runtime_error("ChipWorker not initialized; call init() first");
    validate_execution_context();
    if (!has_fixed_memory_windows()) throw UnsupportedRuntimeOperation("platform has no fixed memory windows");
    uint64_t base = 0, bytes = 0;
    if (device_id != -1 && !get_domain_memory_window_fn_)
        throw UnsupportedRuntimeOperation("platform has no domain memory windows");
    const int rc = device_id == -1 ? get_fixed_memory_window_fn_(device_ctx_, core_id, &base, &bytes) :
                                     get_domain_memory_window_fn_(device_ctx_, device_id, core_id, &base, &bytes);
    if (rc == PTO_RUNTIME_ERR_UNSUPPORTED) throw UnsupportedRuntimeOperation("device has no global memory window");
    if (rc == PTO_RUNTIME_ERR_INVALID_ARGUMENT) throw std::invalid_argument("invalid memory window core ID");
    if (rc != 0 || bytes == 0)
        throw std::runtime_error("get_fixed_memory_window failed with code " + std::to_string(rc));
    return {base, bytes};
}

std::pair<uint64_t, uint64_t>
ChipWorker::import_gm_range(uint64_t token, uint32_t source_device, uint64_t offset, uint64_t bytes) {
    if (!initialized_) throw std::runtime_error("ChipWorker is not initialized");
    validate_execution_context();
    if (!import_gm_range_fn_) throw UnsupportedRuntimeOperation("platform has no existing-GM grants");
    uint64_t base = 0;
    const int rc = import_gm_range_fn_(device_ctx_, token, source_device, offset, bytes, &base);
    if (rc == PTO_RUNTIME_ERR_INVALID_ARGUMENT) throw std::invalid_argument("invalid GM grant range or source Device");
    if (rc || !base) throw std::runtime_error("native GM grant failed: " + std::to_string(rc));
    return {base, bytes};
}
void ChipWorker::release_gm_range(uint64_t token) {
    if (!initialized_) throw std::runtime_error("ChipWorker is not initialized");
    validate_execution_context();
    if (!release_gm_range_fn_) throw UnsupportedRuntimeOperation("platform has no existing-GM grants");
    const int rc = release_gm_range_fn_(device_ctx_, token);
    if (rc) throw std::runtime_error("native GM grant release failed: " + std::to_string(rc));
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

ChipWorker::CommSession *ChipWorker::create_comm_session(void *handle, void *stream, bool is_base, int nranks) {
    if (handle == nullptr) {
        return nullptr;
    }
    uint64_t key = reinterpret_cast<uint64_t>(handle);
    if (comm_session_index_.find(key) != comm_session_index_.end()) {
        return nullptr;
    }
    advance_comm_join_generation();
    CommSession session{};
    session.handle = handle;
    session.stream = stream;
    session.is_base = is_base;
    session.nranks = nranks;
    session.owner_pid = static_cast<uint64_t>(getpid());
    comm_sessions_.push_back(session);
    size_t index = comm_sessions_.size() - 1;
    comm_session_index_[key] = index;
    return &comm_sessions_[index];
}

template <typename Begin, typename Vote, typename Release, typename Finish>
int ChipWorker::run_comm_release(
    void *handle, bool has_owner, CommReleaseMode mode, const char *invalid_owner, Begin begin, Vote vote,
    Release release, Finish finish
) {
    const bool collective = mode != CommReleaseMode::LocalAbort;
    const bool can_vote = mode == CommReleaseMode::CollectiveWithVote;
    bool deferred = has_retryable_comm_deferral();
    if (deferred && !can_vote) {
        if (!collective) return COMM_DOMAIN_ADMISSION_STOPPED;
        // Reserve CommTeardownDeferred for coordinated collective votes; keep non-notifying refusal without a vote.
        throw std::runtime_error("communication resource reclamation is unconfirmed");
    }
    bool guarded = false;
    if (has_owner) {
        const int rc = begin();
        if (rc == 0) {
            guarded = true;
        } else if (rc == SIMPLER_RUNTIME_ERR_RESOURCE_WAIT && can_vote) {
            deferred = true;
        } else {
            if (!collective && rc == SIMPLER_RUNTIME_ERR_RESOURCE_WAIT) return COMM_DOMAIN_ADMISSION_STOPPED;
            if (collective) {
                comm_reclamation_unconfirmed_ = true;
                retain_unconfirmed_comm_cleanup();
                notify_untracked_comm_handle_cleanup_failed(handle);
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
    const bool retry = rc == COMM_DOMAIN_ADMISSION_STOPPED || rc == COMM_INITIALIZATION_ABORT_REQUIRED;
    const bool reclaimed = !deferred && (rc == 0 || rc == COMM_RECLAMATION_MARKER_CLEANUP_FAILED);
    const int status = retry     ? SIMPLER_DOMAIN_RELEASE_DEFERRED :
                       reclaimed ? SIMPLER_DOMAIN_RELEASE_CONFIRMED :
                                   SIMPLER_DOMAIN_RELEASE_UNCONFIRMED;
    const int settled = guarded ? finish(status) : 0;
    if (settled != 0 || rc == COMM_RECLAMATION_UNCONFIRMED ||
        ((guarded || deferred) && status == SIMPLER_DOMAIN_RELEASE_UNCONFIRMED)) {
        comm_reclamation_unconfirmed_ = true;
        retain_unconfirmed_comm_cleanup();
        return COMM_RECLAMATION_UNCONFIRMED;
    }
    return rc;
}

int ChipWorker::destroy_comm_session(CommSession &session) {
    if (has_irrecoverable_comm_failure()) {
        notify_comm_cleanup_failed();
        notify_untracked_comm_handle_cleanup_failed(session.handle);
        return COMM_RECLAMATION_UNCONFIRMED;
    }
    advance_comm_join_generation();
    const uint64_t session_id = reinterpret_cast<uint64_t>(session.handle);
    bool release_stream = false;
    const auto mode = comm_defer_destroy_vote_fn_ ?
                          CommReleaseMode::CollectiveWithVote :
                          (session.nranks == 1 ? CommReleaseMode::LocalAbort : CommReleaseMode::Collective);
    int rc = run_comm_release(
        session.handle, session.handle != nullptr && device_begin_domain_session_release_ctx_fn_ != nullptr, mode,
        "communication session is revoked or still in use",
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
            bool reserved_consumed_handle = false;
            if (session_id != 0) reserved_consumed_handle = consumed_comm_handles_.insert(session_id).second;
            session.handle_consumed = true;  // destroy may consume the handle before throwing
            const int backend_rc = comm_destroy_fn_(session.handle);
            session.handle_consumed =
                backend_rc != COMM_DOMAIN_ADMISSION_STOPPED && backend_rc != COMM_RECLAMATION_UNCONFIRMED;
            if (!session.handle_consumed && reserved_consumed_handle) {
                consumed_comm_handles_.erase(session_id);
            }
            return backend_rc;
        },
        [&](int outcome) {
            return device_finish_domain_session_release_ctx_fn_(device_ctx_, session_id, outcome);
        }
    );
    if (session.handle_consumed) {
        auto it = joined_domain_spans_.lower_bound({session_id, 0});
        while (it != joined_domain_spans_.end() && it->first.first == session_id)
            it = joined_domain_spans_.erase(it);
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
    CommSession *session = create_comm_session(handle, stream, true, nranks);
    if (session == nullptr) {
        int rc = comm_destroy_fn_(handle);
        if (rc == COMM_RECLAMATION_UNCONFIRMED) {
            retain_unconfirmed_comm_stream(stream);
            throw std::runtime_error("comm_init: duplicate handle cleanup is unconfirmed");
        }
        if (destroy_comm_stream_best_effort(stream, &rc) != 0) retain_unconfirmed_comm_stream(stream);
        throw std::runtime_error("comm_init: duplicate comm handle");
    }
    if (bind_worker_comm_fn_) bind_worker_comm_fn_(device_ctx_, handle);
    base_comm_handle_ = reinterpret_cast<uint64_t>(handle);
    return base_comm_handle_;
}

int ChipWorker::clear_comm_sessions() {
    require_comm_cleanup_confirmed();
    const int rc = destroy_comm_sessions();
    std::lock_guard<std::mutex> guard(ccu_preparation_mu_);
    prepared_ccu_workspaces_.clear();
    ccu_preparation_keys_.clear();
    return rc;
}

bool ChipWorker::has_recoverable_ccu_runs() const noexcept {
    if (ccu_terminal_reclaimed_ || ccu_terminal_finished_ || ccu_cleanup_unconfirmed_) return false;
    if (!unstopped_ccu_runs_.empty() || unconfirmed_ccu_run_count_.load() != 0) return true;
    std::lock_guard<std::mutex> lock(ccu_preparation_mu_);
    return !ccu_preparation_keys_.empty() || !ccu_run_set_dispatches_.empty();
}

void ChipWorker::notify_comm_session_cleanup_failed(const CommSession &session) const noexcept {
    if (comm_notify_cleanup_failed_fn_ == nullptr) return;
    const uint64_t current_pid = static_cast<uint64_t>(getpid());
    if (execution_environment_ && execution_environment_->process_id != current_pid) return;
    if (session.handle == nullptr || session.handle_consumed) return;
    if (session.owner_pid != 0 && session.owner_pid != current_pid) return;
    try {
        comm_notify_cleanup_failed_fn_(session.handle);
    } catch (...) {}
}

void ChipWorker::notify_comm_cleanup_failed() const noexcept {
    for (const auto &session : comm_sessions_) {
        notify_comm_session_cleanup_failed(session);
    }
}

void ChipWorker::notify_untracked_comm_handle_cleanup_failed(void *handle) const noexcept {
    if (handle == nullptr) return;
    const uint64_t session_id = reinterpret_cast<uint64_t>(handle);
    if (comm_session_index_.find(session_id) != comm_session_index_.end()) return;
    if (consumed_comm_handles_.find(session_id) != consumed_comm_handles_.end()) return;
    CommSession untracked{};
    untracked.handle = handle;
    notify_comm_session_cleanup_failed(untracked);
}

void ChipWorker::retain_unconfirmed_ccu_cleanup() noexcept {
    ccu_cleanup_unconfirmed_ = true;
    fence_chip_run_lane_impl(false);
    notify_comm_cleanup_failed();
}

void ChipWorker::retain_unconfirmed_comm_cleanup() noexcept {
    comm_cleanup_unconfirmed_ = true;
    stop_chip_run_lane_admission();
    notify_comm_cleanup_failed();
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
        if (comm_cleanup_unconfirmed_ || ccu_cleanup_unconfirmed_) {
            notify_comm_cleanup_failed();
        }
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
        const auto &entry = *item;
        const bool never_launched = entry.phase == NativeRunPhase::PREPARED && !entry.launch_attempted;
        if (entry.op_in_flight || entry.finalize_reserved || entry.phase == NativeRunPhase::ISOLATED ||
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
            const auto &entry = *item;
            if (entry.producer_stop_confirmed || entry.phase == NativeRunPhase::REAPED ||
                (entry.phase == NativeRunPhase::PREPARED && !entry.launch_attempted))
                continue;
            // An unknown destructor outcome can never be made safe by reading
            // through the old carrier again, even after device completion.
            if (entry.phase == NativeRunPhase::ISOLATED) continue;
            pending.push_back(ChipWorkerNativeRun(item));
        }
    }
    if (query_run_completion_fn_ == nullptr) return;
    for (const auto &run : pending) {
        const auto lease = acquire_native_run_op(run, NativeRunOp::QueryCompletion);
        if (lease.status != LeaseStatus::Acquired) continue;
        int rc = SIMPLER_NATIVE_RUN_POLL_ERROR;
        try {
            rc = query_run_completion_fn_(device_ctx_, lease.entry->storage.data());
        } catch (...) {
            // A query failure supplies no evidence and must not displace the
            // original run error. Every other producer is still observed.
        }
        if (rc != SIMPLER_NATIVE_RUN_POLL_COMPLETE) continue;
        std::lock_guard<std::mutex> lock(native_run_mu_);
        lease.entry->producer_stop_confirmed = true;
    }
}

bool ChipWorker::has_irrecoverable_comm_failure() const noexcept {
    if (comm_cleanup_unconfirmed_ || ccu_cleanup_unconfirmed_ || comm_reclamation_unconfirmed_) return true;
    if (has_isolated_native_run()) return true;
    // CCU mission stop does not establish destruction of retained native carriers.
    if (terminal_reclamation_fenced_ || ccu_terminal_reclaimed_) return false;
    // Local last use does not settle the collective transport after a non-CCU lane failure.
    return run_lane_ != nullptr && run_lane_->poisoned() && !has_recoverable_ccu_runs();
}

bool ChipWorker::has_retryable_comm_deferral() const noexcept {
    if (unconfirmed_ccu_run_count_ != 0 || terminal_reclamation_fenced_) return true;
    if (run_lane_ && run_lane_->poisoned() && has_recoverable_ccu_runs()) return true;
    std::lock_guard<std::mutex> lock(native_run_mu_);
    // An intact carrier can still acquire last-use proof. A backend that
    // lost a carrier's destruction state cannot participate in a retry vote.
    return !native_runs_.empty() && std::none_of(native_runs_.begin(), native_runs_.end(), [](const auto &item) {
        return item->phase == NativeRunPhase::ISOLATED;
    });
}

void ChipWorker::require_comm_reclamation_permanently_safe() const {
    if (has_irrecoverable_comm_failure()) {
        notify_comm_cleanup_failed();
        throw std::runtime_error("communication resource reclamation is unconfirmed");
    }
    if (terminal_reclamation_fenced_ || unconfirmed_ccu_run_count_ != 0 ||
        (run_lane_ && run_lane_->poisoned() && !ccu_terminal_reclaimed_)) {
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

void ChipWorker::validate_new_memory_request() const {
    if (!initialized_) throw std::runtime_error("ChipWorker not initialized; call init() first");
    // A caller may still hold a window address. Keep cleanup and in-flight completion paths available.
    if (comm_cleanup_unconfirmed_) require_comm_cleanup_confirmed();
    validate_execution_context();
}

uint64_t ChipWorker::map_host_ddr(uint64_t host, uint64_t bytes) {
    if (!initialized_ || !host_ddr_mapping_supported())
        throw std::runtime_error("Host mapping requires an initialized onboard runtime with Host mapping support");
    if (!host || !bytes || host > UINT64_MAX - bytes)
        throw std::invalid_argument("Host mapping requires a nonempty address range");
    validate_new_memory_request();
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
    validate_new_memory_request();
    if (has_fixed_memory_windows())
        throw UnsupportedRuntimeOperation("fixed-memory platform: use get_base_addr() instead of malloc()");
    void *ptr = device_malloc_ctx_fn_(device_ctx_, size);
    if (ptr == nullptr) {
        throw std::runtime_error("malloc failed");
    }
    return reinterpret_cast<uint64_t>(ptr);
}

bool ChipWorker::supports_shareable_storage() const noexcept {
    return initialized_ && device_owner_reserved_ && runtime_module_ != nullptr &&
           runtime_module_->optional<void *>("device_adopt_caller_buffer_ctx") != nullptr;
}

void ChipWorker::adopt_shared_buffer(
    uint64_t base, size_t logical_bytes, size_t physical_bytes, CallerStorageReleaseFn release_storage, void *storage
) {
    if (!supports_shareable_storage()) {
        throw std::runtime_error("shared allocation adoption requires an initialized onboard program owner");
    }
    validate_new_memory_request();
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
            throw DeviceBufferInUse(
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

bool ChipWorker::borrow_caller_device_spans(
    uint64_t borrow_id, const CallerDeviceSpan *spans, size_t count, std::optional<size_t> kernel_application_count
) {
    if (!initialized_ || device_borrow_caller_buffers_ctx_fn_ == nullptr) return false;
    if (count > UINT32_MAX || (kernel_application_count && *kernel_application_count > count))
        throw RunPreparationRefused("invalid caller buffer count");
    std::vector<CallerBufferSpan> wire(count);
    for (size_t i = 0; i < count; ++i) {
        wire[i] = CallerBufferSpan{spans[i].addr, spans[i].bytes};
    }
    if (kernel_application_count && device_borrow_kernel_buffers_ctx_fn_) {
        const int rc = device_borrow_kernel_buffers_ctx_fn_(
            device_ctx_, wire.data(), static_cast<uint32_t>(count), static_cast<uint32_t>(*kernel_application_count),
            borrow_id
        );
        if (rc != 0)
            throw RunPreparationRefused("eager Kernel buffer admission failed with code " + std::to_string(rc));
        return true;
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

void ChipWorker::copy_to(uint64_t dst, uint64_t src, size_t size) {
    validate_new_memory_request();
    int rc =
        copy_to_device_ctx_fn_(device_ctx_, reinterpret_cast<void *>(dst), reinterpret_cast<const void *>(src), size);
    if (rc != 0) {
        throw std::runtime_error("copy_to failed with code " + std::to_string(rc));
    }
}

void ChipWorker::copy_from(uint64_t dst, uint64_t src, size_t size) {
    validate_new_memory_request();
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
    comm_join_unsupported_ = true;
    advance_comm_join_generation();
    int rc = comm_alloc_windows_fn_(reinterpret_cast<void *>(comm_handle), win_size, &device_ctx);
    if (rc == COMM_RECLAMATION_UNCONFIRMED) retain_unconfirmed_comm_cleanup();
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
    comm_join_unsupported_ = true;
    advance_comm_join_generation();
    int rc = comm_derive_context_fn_(
        reinterpret_cast<void *>(comm_handle), rank_ids.data(), rank_ids.size(), domain_rank, window_offset,
        window_size, &device_ctx
    );
    if (rc == COMM_RECLAMATION_UNCONFIRMED) retain_unconfirmed_comm_cleanup();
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
    const CommWorkspaceConfig *workspace_config, bool retain_after_run
) {
    require_comm_cleanup_confirmed();
    if (comm_alloc_domain_windows_fn_ == nullptr) {
        throw std::runtime_error("comm_alloc_domain_windows is not supported by this runtime");
    }
    const bool owner_backed = device_register_domain_owner_ctx_fn_ != nullptr;
    if (owner_backed && comm_query_domain_allocation_fn_ == nullptr) {
        throw UnsupportedRuntimeOperation("runtime has incomplete communication domain ownership support");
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
    advance_comm_join_generation();
    // Keep a live serial-only allocation visible to joined admission even
    // when the backend has no owner-registration API.
    const auto identity = std::make_pair(comm_handle, allocation_id);
    auto [tracked, inserted] =
        joined_domain_spans_.try_emplace(identity, JoinedDomainAllocation{rank_ids.size(), domain_rank, {}});
    if (!inserted) throw std::runtime_error("communication allocation already tracked");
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
    const bool owns_allocation =
        rc == 0 || rc == COMM_INITIALIZATION_ABORT_REQUIRED || rc == COMM_RECLAMATION_UNCONFIRMED;
    if (ownership_flag != nullptr) {
        const uint64_t ownership = owns_allocation ? COMM_DOMAIN_OWNED : COMM_DOMAIN_REJECTED;
        __atomic_store_n(ownership_flag, ownership, __ATOMIC_RELEASE);
    }
    if (rc == COMM_RECLAMATION_UNCONFIRMED) retain_unconfirmed_comm_cleanup();
    if (rc != 0) {
        if (!owns_allocation) joined_domain_spans_.erase(tracked);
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

    if (owner_backed) {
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
        register_domain_owner(comm_handle, allocation_id, views);
        const bool joinable =
            host_shm_name.empty() ||
            (retain_after_run && actual_window_size >= window_size &&
             covers_domain_windows(views, rank_ids.size(), device_ctx, local_window_base, actual_window_size));
        if (workspace_mask == 0 && joinable) {
            std::vector<CallerDeviceSpan> spans;
            spans.reserve(count);
            for (const auto &view : views)
                spans.push_back({view.addr, view.bytes});
            tracked->second.spans = std::move(spans);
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
    comm_join_unsupported_ = true;
    advance_comm_join_generation();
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
                    return item->idle_for_teardown();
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

std::vector<uint8_t> ChipWorker::comm_query_domain_fabric_handle(uint64_t comm_handle, uint64_t allocation_id) {
    require_comm_cleanup_confirmed();
    if (comm_query_domain_fabric_handle_fn_ == nullptr) return {};
    std::vector<uint8_t> handle(COMM_FABRIC_HANDLE_BYTES);
    const int rc = comm_query_domain_fabric_handle_fn_(
        reinterpret_cast<void *>(comm_handle), allocation_id, handle.data(), handle.size()
    );
    if (rc == 0) return {};
    if (rc != 1) throw std::runtime_error("comm_query_domain_fabric_handle failed");
    return handle;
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
    auto *handle = reinterpret_cast<void *>(comm_handle);
    if (has_irrecoverable_comm_failure()) {
        if (!abort_initialization) {
            notify_comm_cleanup_failed();
            notify_untracked_comm_handle_cleanup_failed(handle);
        }
        throw std::runtime_error("communication resource reclamation is unconfirmed");
    }
    const auto release = abort_initialization ? comm_abort_domain_windows_fn_ : comm_release_domain_windows_fn_;
    const char *operation = abort_initialization ? "comm_abort_domain_windows" : "comm_release_domain_windows";
    if (release == nullptr) {
        throw std::runtime_error(std::string(operation) + " is not supported by this runtime");
    }
    const auto tracked = joined_domain_spans_.find({comm_handle, allocation_id});
    if (tracked != joined_domain_spans_.end() &&
        (rank_count != tracked->second.rank_count || domain_rank != tracked->second.domain_rank)) {
        throw std::invalid_argument(std::string(operation) + ": rank metadata does not match allocation");
    }
    advance_comm_join_generation();
    bool enrolled = false;
    if (device_domain_owner_registered_ctx_fn_ != nullptr) {
        const int registered = device_domain_owner_registered_ctx_fn_(device_ctx_, comm_handle, allocation_id);
        if (registered != 0 && registered != 1) throw std::runtime_error("comm allocation owner lookup failed");
        enrolled = registered == 1;
    }
    const auto mode = abort_initialization ?
                          CommReleaseMode::LocalAbort :
                          (comm_defer_domain_release_vote_fn_ ?
                               CommReleaseMode::CollectiveWithVote :
                               (rank_count <= 1 ? CommReleaseMode::LocalAbort : CommReleaseMode::Collective));
    const int rc = run_comm_release(
        handle, enrolled, mode, "comm allocation is revoked or still in use",
        [&] {
            return device_begin_domain_release_ctx_fn_(device_ctx_, comm_handle, allocation_id);
        },
        [&] {
            return comm_defer_domain_release_vote_fn_(handle, allocation_id, rank_count, domain_rank);
        },
        [&] {
            const int backend_rc = release(handle, allocation_id, rank_count, domain_rank);
            if (backend_rc == COMM_RECLAMATION_UNCONFIRMED && enrolled) retain_unconfirmed_comm_cleanup();
            return backend_rc;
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
    if (rc == 0 || rc == COMM_RECLAMATION_MARKER_CLEANUP_FAILED)
        joined_domain_spans_.erase({comm_handle, allocation_id});
    if (rc == COMM_RECLAMATION_MARKER_CLEANUP_FAILED) {
        throw CommMarkerCleanupError(std::string(operation) + " marker cleanup failed with code " + std::to_string(rc));
    }
    if (rc == COMM_RECLAMATION_UNCONFIRMED) throw std::runtime_error("comm allocation release is unconfirmed");
    if (rc != 0) {
        throw std::runtime_error(std::string(operation) + " failed with code " + std::to_string(rc));
    }
}

void ChipWorker::register_domain_owner(uint64_t session, uint64_t id, const std::vector<CommAllocationSpan> &views) {
    std::vector<CallerBufferSpan> wire;
    wire.reserve(views.size());
    for (const auto &view : views)
        wire.push_back({view.addr, view.bytes});
    const int rc =
        device_register_domain_owner_ctx_fn_(device_ctx_, session, id, wire.data(), static_cast<uint32_t>(wire.size()));
    // The coordinator owns rollback. Never start an unmatched collective on the failing rank.
    if (rc != 0) throw std::runtime_error("comm allocation owner registration failed with code " + std::to_string(rc));
}

std::tuple<std::vector<uint8_t>, uint64_t, size_t> ChipWorker::comm_global_domain_prepare(
    uint64_t domain_id, uint32_t domain_rank, uint32_t rank_count, size_t window_size, uint32_t profile
) {
    require_comm_cleanup_confirmed();
    if (comm_global_domain_prepare_fn_ == nullptr) {
        throw std::runtime_error("comm_global_domain_prepare is not supported by this runtime");
    }
    advance_comm_join_generation();
    auto [entry, inserted] = global_domains_.try_emplace(domain_id);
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
    auto &domain = entry->second;
    domain.ranks = rank_count;
    domain.local_base = local_window_base;
    domain.mapping_size = descriptor.mapping_size;
    domain.phase = GlobalDomain::Phase::Prepared;
    const auto *begin = reinterpret_cast<const uint8_t *>(&descriptor);
    std::vector<uint8_t> descriptor_bytes(begin, begin + sizeof(descriptor));
    return {std::move(descriptor_bytes), local_window_base, static_cast<size_t>(descriptor.mapping_size)};
}

uint64_t ChipWorker::comm_global_domain_import(uint64_t domain_id, const std::vector<uint8_t> &descriptors) {
    require_comm_cleanup_confirmed();
    auto found = global_domains_.find(domain_id);
    if (found == global_domains_.end() || found->second.phase != GlobalDomain::Phase::Prepared)
        throw std::runtime_error("Global CommDomain import requires a prepared domain");
    auto &domain = found->second;
    if (comm_global_domain_import_fn_ == nullptr) {
        throw std::runtime_error("comm_global_domain_import is not supported by this runtime");
    }
    if (descriptors.empty() || descriptors.size() != domain.ranks * sizeof(CommGlobalDomainDescriptor)) {
        throw std::runtime_error("comm_global_domain_import descriptor table size is invalid");
    }
    uint64_t device_ctx = 0;
    advance_comm_join_generation();
    domain.phase = GlobalDomain::Phase::Incomplete;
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
    if (comm_query_global_domain_allocation_fn_) {
        std::vector<CommAllocationSpan> views(domain.ranks + 1);
        size_t count = 0;
        if (comm_query_global_domain_allocation_fn_(domain_id, views.data(), views.size(), &count) != 0 ||
            count != views.size() ||
            !covers_domain_windows(views, domain.ranks, device_ctx, domain.local_base, domain.mapping_size))
            throw std::runtime_error("incomplete Global CommDomain allocation views");
        std::vector<CallerDeviceSpan> spans;
        spans.reserve(count);
        for (const auto &view : views)
            spans.push_back({view.addr, view.bytes});
        register_domain_owner(global_domain_session(), domain_id, views);
        domain.spans = std::move(spans);
    }
    domain.phase = GlobalDomain::Phase::Imported;
    return device_ctx;
}

void ChipWorker::reclaim_global_domain(uint64_t id, const GlobalDomain &domain, bool unmap) {
    const auto release = unmap ? comm_global_domain_unmap_fn_ : comm_global_domain_release_fn_;
    int rc = -1;
    try {
        rc = release(id);
    } catch (...) {
        // A platform exception cannot establish whether the device resources were consumed.
    }
    if (unmap && rc == 0) return;  // Keep the reservation until every peer confirms unmap.
    const int outcome = rc == 0 ? SIMPLER_DOMAIN_RELEASE_CONFIRMED : SIMPLER_DOMAIN_RELEASE_UNCONFIRMED;
    if (!domain.spans.empty()) {
        const int finish = device_finish_domain_release_ctx_fn_(device_ctx_, global_domain_session(), id, outcome);
        if (rc == 0) rc = finish;
    }
    if (rc != 0) {
        comm_reclamation_unconfirmed_ = true;
        retain_unconfirmed_comm_cleanup();
        throw std::runtime_error(
            std::string(unmap ? "comm_global_domain_unmap" : "comm_global_domain_release") + " unconfirmed, code " +
            std::to_string(rc)
        );
    }
}

void ChipWorker::comm_global_domain_release(uint64_t domain_id) {
    require_comm_reclamation_safe();
    const auto found = global_domains_.find(domain_id);
    if (found == global_domains_.end()) return;
    if (found->second.phase != GlobalDomain::Phase::Unmapped)
        throw std::runtime_error("Global CommDomain owner release requires peer unmap confirmation");
    if (comm_global_domain_release_fn_ == nullptr)
        throw std::runtime_error("comm_global_domain_release is not supported by this runtime");
    advance_comm_join_generation();
    reclaim_global_domain(domain_id, found->second, false);
    global_domains_.erase(found);
}

void ChipWorker::comm_global_domain_unmap(uint64_t domain_id) {
    require_comm_reclamation_safe();
    const auto found = global_domains_.find(domain_id);
    if (found == global_domains_.end() || found->second.phase == GlobalDomain::Phase::Unmapped) return;
    if (comm_global_domain_unmap_fn_ == nullptr)
        throw std::runtime_error("comm_global_domain_unmap is not supported by this runtime");
    advance_comm_join_generation();
    auto &domain = found->second;
    domain.phase = GlobalDomain::Phase::Closing;
    if (!domain.spans.empty()) {
        // Reserve once across both phases. No new loans may appear while other ranks unmap.
        const int rc = device_begin_domain_release_ctx_fn_(device_ctx_, global_domain_session(), domain_id);
        if (rc == SIMPLER_RUNTIME_ERR_RESOURCE_WAIT) throw CommTeardownDeferred("Global CommDomain has live borrowers");
        if (rc != 0) {
            retain_unconfirmed_comm_cleanup();
            throw std::runtime_error("Global CommDomain owner reservation failed");
        }
    }
    reclaim_global_domain(domain_id, domain, true);
    domain.phase = GlobalDomain::Phase::Unmapped;
}

void ChipWorker::comm_barrier(uint64_t comm_handle) {
    require_comm_cleanup_confirmed();
    int rc = comm_barrier_fn_(reinterpret_cast<void *>(comm_handle));
    if (rc == COMM_RECLAMATION_UNCONFIRMED) retain_unconfirmed_comm_cleanup();
    if (rc != 0) {
        throw std::runtime_error("comm_barrier failed with code " + std::to_string(rc));
    }
}

void ChipWorker::comm_destroy(uint64_t comm_handle) {
    if (has_irrecoverable_comm_failure()) {
        notify_comm_cleanup_failed();
        notify_untracked_comm_handle_cleanup_failed(reinterpret_cast<void *>(comm_handle));
        throw std::runtime_error("communication resource reclamation is unconfirmed");
    }
    if (comm_defer_destroy_vote_fn_ == nullptr && has_retryable_comm_deferral()) {
        throw std::runtime_error("communication resource reclamation is unconfirmed");
    }
    CommSession *session = find_comm_session(comm_handle);
    if (session == nullptr) {
        CommSession untracked;
        untracked.handle = reinterpret_cast<void *>(comm_handle);
        untracked.owner_pid = static_cast<uint64_t>(getpid());
        const int rc = destroy_comm_session(untracked);
        if (rc == COMM_DOMAIN_ADMISSION_STOPPED) {
            throw CommTeardownDeferred("comm_destroy deferred while local use or peer activity remains active");
        }
        if (rc == COMM_RECLAMATION_UNCONFIRMED) {
            if (CommSession *retained = create_comm_session(
                    untracked.handle_consumed ? nullptr : reinterpret_cast<void *>(comm_handle), untracked.stream, false
                )) {
                retained->handle_consumed = untracked.handle_consumed;
                if (!retained->handle_consumed) {
                    notify_comm_session_cleanup_failed(*retained);
                }
            }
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

int ChipWorker::destroy_comm_sessions() {
    if (has_irrecoverable_comm_failure()) {
        notify_comm_cleanup_failed();
        throw std::runtime_error("communication resource reclamation is unconfirmed");
    }
    if (comm_defer_destroy_vote_fn_ == nullptr && has_retryable_comm_deferral()) {
        throw std::runtime_error("communication resource reclamation is unconfirmed");
    }
    int first_rc = 0;
    for (auto it = comm_sessions_.rbegin(); it != comm_sessions_.rend(); ++it) {
        if (it->handle == nullptr && it->stream == nullptr) {
            continue;
        }
        int rc = destroy_comm_session(*it);
        if (rc == COMM_DOMAIN_ADMISSION_STOPPED) {
            if (first_rc == 0) {
                throw CommTeardownDeferred("comm_destroy_all deferred while local use or peer activity remains active");
            }
            comm_reclamation_unconfirmed_ = true;
            retain_unconfirmed_comm_cleanup();
            throw std::runtime_error("comm_destroy_all failed with code " + std::to_string(first_rc));
        }
        if (rc == COMM_RECLAMATION_UNCONFIRMED) {
            throw std::runtime_error("comm_destroy_all: communication cleanup is unconfirmed");
        }
        if (rc == COMM_RECLAMATION_MARKER_CLEANUP_FAILED) {
            // This handle was consumed. Keep its marker error if another session defers the sweep.
            pending_session_marker_error_ = true;
        } else if (rc != 0 && first_rc == 0) {
            first_rc = rc;
        }
    }
    comm_sessions_.clear();
    comm_session_index_.clear();
    base_comm_handle_ = 0;
    if (pending_session_marker_error_ && first_rc == 0) first_rc = COMM_RECLAMATION_MARKER_CLEANUP_FAILED;
    pending_session_marker_error_ = false;
    return first_rc;
}

void ChipWorker::comm_destroy_all() {
    const int rc = destroy_comm_sessions();
    if (rc != 0) {
        throw std::runtime_error("comm_destroy_all failed with code " + std::to_string(rc));
    }
}
