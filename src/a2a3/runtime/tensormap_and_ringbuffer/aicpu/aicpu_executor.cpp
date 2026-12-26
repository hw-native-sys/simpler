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
#include "kernel_error.h"
#include <dlfcn.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#ifdef __linux__
#include <sys/mman.h>
#endif

#include "aicpu/cache_maintenance.h"
#include "aicpu/device_time.h"
#include "aicpu/device_log.h"
#include "aicpu/device_phase_aicpu.h"
#include "aicpu/device_run_result_aicpu.h"
#include "aicpu/device_run_result_base_aicpu.h"
#include "aicpu/orch_so_file.h"
#include "aicpu/platform_entry_args.h"
#include "callable_protocol.h"
#include "common/kernel_args.h"
#include "dispatch_payload.h"
#include "runtime.h"
#include "tensormap_and_ringbuffer/launch_entry_admission.h"
#include "spin_hint.h"

// Runtime headers for instance access and SIMPLER_SCOPE
#include "runtime_core.h"
#include "runtime_types.h"
#include "shared_memory.h"

// Performance profiling headers
#include "aicpu/chip_swimlane_collector_aicpu.h"
#include "aicpu/scope_stats_collector_aicpu.h"
#include "aicpu/args_dump_aicpu.h"
#include "aicpu/dep_gen_collector_aicpu.h"
#if SIMPLER_DFX
#include "aicpu/pmu_collector_aicpu.h"
#endif
#include "common/chip_swimlane_profiling.h"
#include "common/run_terminal_accumulator.h"
#include "common/unified_log.h"
#include "utils/thread_completion_gate.h"

// Register-based communication
#include "aicpu/aicpu_device_config.h"
#include "aicpu/platform_aicpu_affinity.h"
#include "aicpu/platform_regs.h"
#include "common/platform_config.h"

// Core type definitions
#include "common/core_type.h"

// CoreCallable for resolved dispatch address
#include "callable.h"

// Scheduler data structures (CoreExecState, CoreTracker, etc.)
#include "scheduler/scheduler_types.h"

// Scheduler context class
#include "scheduler/scheduler_context.h"

// Device orchestration function signature (loaded via dlopen).
// The executor binds the current thread's RuntimeContext into orchestration TLS
// before calling the user entry.
typedef void (*DeviceOrchestrationFunc)(const ChipTaskArgs &orch_args);
typedef void (*DeviceOrchestrationBindRuntimeFunc)(RuntimeContext *rt);

// Config function exported by orchestration .so
typedef OrchestrationConfig (*DeviceOrchestrationConfigFunc)(const ChipTaskArgs &orch_args);

// From orchestration/common.cpp linked into this DSO — updates g_current_runtime here (distinct from
// framework_bind_runtime in the dlopen'd libdevice_orch_*.so).
extern "C" void framework_bind_runtime(RuntimeContext *rt);

constexpr const char *DEFAULT_ORCH_ENTRY_SYMBOL = "aicpu_orchestration_entry";
constexpr const char *DEFAULT_ORCH_CONFIG_SYMBOL = "aicpu_orchestration_config";

// The shared allocation can still carry another run's errors until reset succeeds.
static SharedMemoryHeader *active_run_header(RuntimeContext *context) {
    return context != nullptr ? context->orchestrator.sm_header : nullptr;
}

// The diagnostic scene this run attaches to a failure, sized by the header's
// own layout so a new field joins it without a change here.
static_assert(
    SHARED_MEMORY_ERROR_TAIL_BYTES <= DEVICE_RUN_RESULT_PAYLOAD_BYTES,
    "the shared-memory error tail no longer fits one run's result region"
);

static RuntimeContext *rt{nullptr};

// Per-callable_id orchestration SO table. The executor dispatches
// `orch_so_table_[active_callable_id_]` (created on first sighting of
// that callable_id, kept warm across runs).
// MAX_REGISTERED_CALLABLE_IDS is the protocol hard cap on callable_id values
// (mailbox uint32 callable_id, register() returns small ints) and is shared
// with the host bounds check in DeviceRunner::register_callable —
// see src/common/task_interface/callable_protocol.h.

struct OrchSoEntry {
    simpler::tmr::EntryCallableIdentity entry_identity{};
    bool in_use{false};
    void *handle{nullptr};
    char path[256]{};
    DeviceOrchestrationFunc func{nullptr};
    DeviceOrchestrationBindRuntimeFunc bind{nullptr};
    DeviceOrchestrationConfigFunc config_func{nullptr};
};

struct __attribute__((visibility("hidden"))) AicpuExecutor {
    int32_t sched_thread_num_;
    bool serial_orch_sched_{false};

    // ===== Thread management state =====
    std::atomic<int32_t> thread_idx_{0};
    std::atomic<bool> init_done_{false};
    std::atomic<bool> setup_failed_{false};
    std::atomic<bool> init_failed_{false};
    std::atomic<int32_t> init_error_code_{0};

    // Parallel-handshake coordination (see AicpuExecutor::init). hs_setup_done_
    // is published by the leader once the shared pre-handshake setup is visible;
    // hs_arrived_ is the barrier counting threads that finished their core slice.
    // hs_thread_seq_ hands out a distinct [0, nthreads) index when the platform
    // exposes no affinity idx (sim, where platform_aicpu_affinity_thread_idx()
    // is -1 during init) so the threads don't all collapse to leader 0.
    std::atomic<bool> hs_setup_done_{false};
    std::atomic<int32_t> hs_arrived_{0};
    std::atomic<int32_t> hs_thread_seq_{0};

    int32_t aicpu_thread_num_{0};

    // ===== Task queue state (managed by scheduler ready queues) =====

    simpler::ThreadCompletionGate completion_gate_;
    std::atomic<bool> runtime_init_ready_{false};

    // This run's terminal record. `terminal_` collects each participant's own
    // failure as it retires; `normal_path_claims_` counts the participants that
    // positively reached the end of their audited path, so a run is a success
    // only when every one of them did rather than when none of them complained;
    // `terminal_publisher_` carries the finalizer's decision across teardown to
    // the sole cleanup owner that publishes it.
    RunTerminalAccumulator terminal_;
    std::atomic<int32_t> normal_path_claims_{0};
    RunTerminalPublisher terminal_publisher_;

    // Entry-arg ChipTaskArgs built (via create_from_entry_storage) from get_orch_args()
    // before scheduler init; consumed by the (*p_func)(orch_args_cached_) below.
    ChipTaskArgs orch_args_cached_;
    simpler::tmr::EntryArgsStorage launch_entry_storage_{};

    // Per-callable_id table. Single orch thread today, so first-write/read
    // race is not possible; if multiple orch threads are ever introduced,
    // guard the in_use=false→true transition with a mutex.
    OrchSoEntry orch_so_table_[MAX_REGISTERED_CALLABLE_IDS];

    // ===== Scheduler context (owns all dispatch/completion/drain state) =====
    SchedulerContext sched_ctx_;

    // ===== Methods =====
    int32_t init(Runtime *runtime, bool *participates_in_gate = nullptr);
    __attribute__((noinline, cold)) void abort_handshake(Runtime *runtime, int32_t thread_idx);
    __attribute__((noinline, cold)) int32_t finish_failed_init_participant(Runtime *runtime);
    int32_t finalize_participant(
        Runtime *runtime, int32_t expected_threads, int32_t run_rc, int32_t shutdown_rc, bool normal_path
    );
    void cleanup_if_last(Runtime *runtime) {
        if (completion_gate_.claim_cleanup()) {
            {
                AicpuPhaseScope post_orch(AicpuPhase::PostOrch);
                LOG_INFO("aicpu_execute: Last thread finished, cleaning up");
                deinit(runtime);
            }
            handoff_run_terminal();
        }
    }
    // (Re)load a callable's orchestration SO into orch_so_table_[callable_id].
    // Register-only: the register_callable entry calls this to dlopen and
    // populate the slot. The run path never loads — it consumes an already
    // registered slot (see run()), so loading is solely a registration step.
    int32_t load_orch_so(
        int32_t callable_id, uint64_t dev_orch_so_addr, uint64_t dev_orch_so_size, const char *entry_symbol,
        const char *config_symbol, int32_t thread_idx
    );
    int32_t run(Runtime *runtime);
    // Graph-build on the orchestrator thread. Returns its status to run()
    // instead of leaving it, so the common teardown still runs. See the
    // definition for what depends on that.
    int32_t run_orchestration(Runtime *runtime, int32_t thread_idx);
    void deinit(Runtime *runtime);
    void reset_entry_state();
    // Decide this run's terminal record while the state it reads is still
    // valid. Runs inside the completion gate's finalizer, on the last
    // participant out.
    void snapshot_run_terminal(RuntimeContext *active, int32_t participant_count = -1);
    // Commit the decided record. Runs on the thread that claims cleanup, after
    // teardown and before it returns from the kernel.
    void handoff_run_terminal();

    static int32_t release_callable(OrchSoEntry &entry, int (*close_so)(void *) = dlclose) {
        if (entry.handle != nullptr) {
            if (close_so(entry.handle) != 0) return -1;
            entry.handle = nullptr;
            entry.func = nullptr;
            entry.bind = nullptr;
            entry.config_func = nullptr;
        }
        if (entry.path[0] != '\0' && unlink(entry.path) != 0 && errno != ENOENT) return -1;
        entry = OrchSoEntry{};
        return 0;
    }

    int32_t release_callables(int (*close_so)(void *) = dlclose) {
        // Per-run deinit owns scheduler/runtime teardown. Never retire a
        // callable while a run still has its entry or bound runtime in use.
        if (rt != nullptr || init_done_.load(std::memory_order_acquire) ||
            runtime_init_ready_.load(std::memory_order_acquire))
            return -1;
        int32_t result = 0;
        for (auto &entry : orch_so_table_) {
            if (release_callable(entry, close_so) != 0) result = -1;
        }
        return result;
    }

    ~AicpuExecutor() { (void)release_callables(); }
};

static AicpuExecutor g_aicpu_executor;

extern "C" __attribute__((visibility("default"))) void aicpu_reset_execution_entry() {
    g_aicpu_executor.reset_entry_state();
}

extern "C" int32_t aicpu_release_callables() { return g_aicpu_executor.release_callables(); }

// The register_callable payload mirrors the runtime's orch symbol-name
// capacity; keep the two in lockstep so a name that fits in Runtime also fits
// in RegisterCallableArgs.
static_assert(
    INIT_ARGS_MAX_ORCH_SYMBOL_NAME == RUNTIME_MAX_ORCH_SYMBOL_NAME,
    "RegisterCallableArgs orch-symbol capacity must match RUNTIME_MAX_ORCH_SYMBOL_NAME"
);

// ===== AicpuExecutor Method Implementations =====

int32_t AicpuExecutor::init(Runtime *runtime, bool *participates_in_gate) {
    if (participates_in_gate != nullptr) *participates_in_gate = false;
    if (runtime == nullptr) {
        LOG_ERROR("runtime is nullptr");
        init_failed_.store(true, std::memory_order_release);
        return -1;
    }

    // All AICPU threads enter init. The per-core AICore handshake is the
    // dominant preamble cost (serial MMIO, ~217 µs of ~283 µs for 72 cores), so
    // it is parallelized: the leader (tidx 0) does shared setup; decoupled
    // schedulers handshake their owned clusters barrier-free when no runtime
    // DFX init or flush serialization requires synchronization, while
    // serial/unbound/DFX paths handshake then wait on init_done_.
    int32_t nthreads = runtime->dev.aicpu_thread_num;
    if (nthreads == 0) nthreads = 1;
    if (nthreads < 1 || nthreads > MAX_AICPU_THREADS) {
        LOG_ERROR("Invalid aicpu_thread_num: %d", nthreads);
        init_failed_.store(true, std::memory_order_release);
        return -1;
    }
    // Each thread needs a distinct index in [0, nthreads) to pick the leader and
    // partition the cores. Onboard the gate filter assigns it (exec_idx); sim's
    // gate does not, so platform_aicpu_affinity_thread_idx() is -1 here for every
    // thread — hand those a distinct index from a counter (mirrors run()'s
    // thread_idx_++ fallback) instead of collapsing them all to leader 0, which
    // would run pre_/post_handshake_init on every thread and race the shared
    // scheduler state. Exactly nthreads threads reach init (the gate drops the
    // rest), so the counter yields a gap-free [0, nthreads).
    const int32_t affinity_exec_idx = platform_aicpu_affinity_thread_idx();
    int32_t tidx = affinity_exec_idx;
    if (tidx < 0) tidx = hs_thread_seq_.fetch_add(1, std::memory_order_acq_rel);
    // A thread whose index still falls outside [0, nthreads) owns no core slice:
    // handshake_partition would compute lo/hi past cores_total_num_ and index
    // all_handshakes[]/core_exec_states_ out of bounds. Reject it here (mirrors
    // the bounds guard already in run()). Fail only this thread and do NOT set
    // init_failed_ — that would make the valid peers abort before their
    // hs_arrived_ increment and hang the leader at the barrier below.
    if (tidx >= nthreads) {
        LOG_ERROR("AICPU affinity thread idx %d out of range [0,%d) in init", tidx, nthreads);
        return -1;
    }
    if (participates_in_gate != nullptr) *participates_in_gate = true;
    const bool is_leader = (tidx == 0);
    const bool serial_orch_sched = runtime->dev.serial_orch_sched;
    const bool decouple_orch = (nthreads > 1) && !serial_orch_sched;
    const bool is_orchestrator = (tidx == nthreads - 1);

    // On the decoupled path with persisted thread affinity, let the
    // orchestrator enter run_orchestration() (BeforeConfig + ConfigValidate)
    // immediately in parallel with leader pre_handshake_init(), synchronizing on
    // hs_setup_done_ lazily before resetting SM / binding the runtime.
    // Scope Stats requires scope_stats_aicpu_begin_run() before config runs.
    if (
        decouple_orch && is_orchestrator && affinity_exec_idx >= 0
#if SIMPLER_DFX
        && !is_scope_stats_enabled()
#endif
    ) {
        return 0;  // do NOT touch the handshake or hs_arrived_ barrier
    }

    if (is_leader) {
        LOG_INFO("AicpuExecutor: Initializing");
        // The 0 -> 1 fixup already applied above; derive scheduler count from it.
        aicpu_thread_num_ = nthreads;
        sched_thread_num_ = nthreads - 1;
        serial_orch_sched_ = serial_orch_sched;

        hs_arrived_.store(0, std::memory_order_relaxed);
#if SIMPLER_DFX
        // One leader initializes accounting before handshake/configuration can
        // fail. The completed predecessor owns no producer writes here.
        scope_stats_aicpu_begin_run();
#endif
        if (sched_ctx_.pre_handshake_init(runtime, aicpu_thread_num_, sched_thread_num_, get_platform_regs()) != 0) {
            setup_failed_.store(true, std::memory_order_release);
            init_failed_.store(true, std::memory_order_release);
            hs_setup_done_.store(true, std::memory_order_release);
            return -1;
        }
        hs_setup_done_.store(true, std::memory_order_release);
    } else {
        while (!hs_setup_done_.load(std::memory_order_acquire)) {
            if (setup_failed_.load(std::memory_order_acquire)) return -1;
            SPIN_WAIT_HINT();
        }
        if (setup_failed_.load(std::memory_order_acquire)) return -1;
    }

    // The orchestrator (top thread, tidx == nthreads-1) does not dispatch to
    // cores, so unbound threads return immediately once hs_setup_done_ lands.
    if (decouple_orch && is_orchestrator) {
        return 0;  // do NOT touch the handshake or hs_arrived_ barrier
    }
    const int32_t hs_nthreads = decouple_orch ? (nthreads - 1) : nthreads;

    // Barrier-free scheduler init on the decoupled path. Each scheduler thread
    // handshakes and self-assigns its owned clusters immediately. Take the
    // all-scheduler barrier only when unbound simulator threads remap in run()
    // or when runtime DFX (dump_args / PMU / chip_swimlane) is enabled so
    // leader init runs cleanly and a late handshake failure cannot abort peers
    // into flushing in-flight AICore swimlane buffers before core retirement.
    if (decouple_orch) {
        bool need_hs_barrier = (affinity_exec_idx < 0);
#if SIMPLER_DFX
        need_hs_barrier = need_hs_barrier || is_dump_args_enabled() || is_pmu_enabled() || is_chip_swimlane_enabled();
#endif
        struct AbortCtx {
            AicpuExecutor *self;
            Runtime *runtime;
            int32_t tidx;
        } abort_ctx{this, runtime, tidx};
        void (*notify_abort)(void *) = [](void *raw) {
            auto *ctx = static_cast<AbortCtx *>(raw);
            ctx->self->abort_handshake(ctx->runtime, ctx->tidx);
        };
        sched_ctx_.handshake_owned_clusters(
            runtime, tidx, hs_nthreads, need_hs_barrier ? nullptr : notify_abort, need_hs_barrier ? nullptr : &abort_ctx
        );
        sched_ctx_.assign_own_clusters(runtime, tidx);
        if (need_hs_barrier) {
            hs_arrived_.fetch_add(1, std::memory_order_acq_rel);
            if (is_leader) {
                while (hs_arrived_.load(std::memory_order_acquire) < hs_nthreads) {
                    SPIN_WAIT_HINT();
                }
                if (sched_ctx_.handshake_failed()) {
                    abort_handshake(runtime, tidx);
                    init_done_.store(true, std::memory_order_release);
                    return -1;
                }
                sched_ctx_.post_handshake_profiling_init(runtime);
                init_done_.store(true, std::memory_order_release);
            } else {
                // Wait for init_done_ so leader finishes abort_handshake() (setting
                // fatal_shutdown_started_) before a follower enters shutdown()/PMU finalize.
                while (!init_done_.load(std::memory_order_acquire)) {
                    SPIN_WAIT_HINT();
                }
                if (init_failed_.load(std::memory_order_acquire)) return -1;
            }
        } else if (sched_ctx_.handshake_failed() || init_failed_.load(std::memory_order_acquire)) {
            if (sched_ctx_.handshake_failed()) {
                abort_handshake(runtime, tidx);
            }
            return -1;
        }
        return 0;
    }

    // Serial / single-thread fallback: contiguous handshake + all-thread barrier +
    // leader post_handshake_init (the orchestrator participates as a handshaker,
    // and hs_nthreads != active_sched_threads_ makes per-thread self-assignment
    // unsafe here).
    sched_ctx_.handshake_partition(runtime, tidx, hs_nthreads);
    hs_arrived_.fetch_add(1, std::memory_order_acq_rel);
    if (is_leader) {
        while (hs_arrived_.load(std::memory_order_acquire) < hs_nthreads) {}
        completion_gate_.reset();
        // Same belt-and-braces as the gate: these are per-run inputs whose
        // authoritative reset is deinit(), and a run that never reached
        // teardown would otherwise hand its own failure to this one.
        terminal_.reset();
        normal_path_claims_.store(0, std::memory_order_release);
        if (sched_ctx_.post_handshake_init(runtime) != 0) {
            if (sched_ctx_.handshake_failed()) {
                int32_t expected_init = 0;
                init_error_code_.compare_exchange_strong(
                    expected_init, -SIMPLER_ERROR_TMR_AICORE_HANDSHAKE_FAILED, std::memory_order_acq_rel
                );
            }
            init_failed_.store(true, std::memory_order_release);
            init_done_.store(true, std::memory_order_release);
            return -1;
        }
        init_done_.store(true, std::memory_order_release);
        LOG_INFO("AicpuExecutor: Init complete");
    } else {
        while (!init_done_.load(std::memory_order_acquire)) {
            if (init_failed_.load(std::memory_order_acquire)) return -1;
        }
        if (init_failed_.load(std::memory_order_acquire)) return -1;
    }
    return 0;
}

int32_t AicpuExecutor::load_orch_so(
    int32_t callable_id, uint64_t dev_orch_so_addr, uint64_t dev_orch_so_size, const char *entry_symbol_in,
    const char *config_symbol_in, int32_t thread_idx
) {
    if (callable_id < 0 || callable_id >= MAX_REGISTERED_CALLABLE_IDS) {
        LOG_ERROR("Thread %d: invalid callable_id %d (limit=%d)", thread_idx, callable_id, MAX_REGISTERED_CALLABLE_IDS);
        return -1;
    }

    OrchSoEntry &entry = orch_so_table_[callable_id];

    // Registration always (re)loads: the slot may have been reused after an
    // unregister, so dlclose any stale handle before dlopen'ing the new SO.
    // No AicpuPhase::SoLoad stamp here: that phase times the dlopen within a
    // simpler_run launch, but loading now happens in the separate
    // register_callable launch which has no phase buffer (the run-path SoLoad
    // slot is simply 0 now that run never loads).
    LOG_INFO("Thread %d: New orch SO detected (callable_id=%d), (re)loading", thread_idx, callable_id);
    if (release_callable(entry) != 0) return -1;

    const void *so_data = reinterpret_cast<const void *>(dev_orch_so_addr);
    size_t so_size = dev_orch_so_size;
    if (so_data == nullptr || so_size == 0) {
        LOG_ERROR("Thread %d: Device orchestration SO not set", thread_idx);
        return -1;
    }

    char so_path[256];
    bool file_created = false;
    const char *candidate_dirs[] = {
        "/usr/lib64/aicpu_kernels/0/aicpu_kernels_device", "/usr/lib64", "/lib64", "/var/tmp", "/tmp"
    };
    const int32_t num_candidates = sizeof(candidate_dirs) / sizeof(candidate_dirs[0]);

    for (int32_t i = 0; i < num_candidates && !file_created; i++) {
        int32_t fd =
            create_orch_so_file(candidate_dirs[i], callable_id, get_orch_device_id(), so_path, sizeof(so_path));
        if (fd < 0) {
            LOG_INFO("Thread %d: Cannot create SO at %s (errno=%d), trying next path", thread_idx, so_path, errno);
            continue;
        }
        ssize_t written = write(fd, so_data, so_size);
        close(fd);
        if (written != static_cast<ssize_t>(so_size)) {
            LOG_INFO("Thread %d: Cannot write SO to %s (errno=%d), trying next path", thread_idx, so_path, errno);
            unlink(so_path);
            continue;
        }
        file_created = true;
        LOG_DEBUG("Thread %d: Created SO file at %s (%zu bytes)", thread_idx, so_path, so_size);
    }

    if (!file_created) {
        LOG_ERROR("Thread %d: Failed to create SO file in any candidate path", thread_idx);
        return -1;
    }

    dlerror();
    void *handle = dlopen(so_path, RTLD_LAZY | RTLD_LOCAL);
    const char *dlopen_err = dlerror();
    if (handle == nullptr) {
        LOG_ERROR("Thread %d: dlopen failed: %s", thread_idx, dlopen_err ? dlopen_err : "unknown");
        unlink(so_path);
        return -1;
    }
    LOG_DEBUG("Thread %d: dlopen succeeded, handle=%p", thread_idx, handle);
    entry.handle = handle;
    snprintf(entry.path, sizeof(entry.path), "%s", so_path);

    const char *bind_log_error = nullptr;
    if (bind_orchestration_host_log_state(handle, &bind_log_error) != 0) {
        LOG_ERROR(
            "Thread %d: failed to bind orchestration host-log state: %s", thread_idx,
            bind_log_error ? bind_log_error : "invalid shared state"
        );
        (void)release_callable(entry);
        return -1;
    }

    // The image is mmap'd after dlopen; keeping only the handle avoids stale
    // libdevice_orch_<pid>_<cid>.so files when worker children exit via os._exit.
    unlink(so_path);

    const char *entry_symbol = entry_symbol_in;
    if (entry_symbol == nullptr || entry_symbol[0] == '\0') {
        entry_symbol = DEFAULT_ORCH_ENTRY_SYMBOL;
    }
    const char *config_symbol = config_symbol_in;
    if (config_symbol == nullptr || config_symbol[0] == '\0') {
        config_symbol = DEFAULT_ORCH_CONFIG_SYMBOL;
    }

    dlerror();
    DeviceOrchestrationFunc orch_func = reinterpret_cast<DeviceOrchestrationFunc>(dlsym(handle, entry_symbol));
    const char *entry_dlsym_error = dlerror();
    if (entry_dlsym_error != nullptr) {
        LOG_ERROR("Thread %d: dlsym failed for entry symbol '%s': %s", thread_idx, entry_symbol, entry_dlsym_error);
        (void)release_callable(entry);
        return -1;
    }
    if (orch_func == nullptr) {
        LOG_ERROR("Thread %d: dlsym returned NULL for entry symbol '%s'", thread_idx, entry_symbol);
        (void)release_callable(entry);
        return -1;
    }

    dlerror();
    auto config_func = reinterpret_cast<DeviceOrchestrationConfigFunc>(dlsym(handle, config_symbol));
    const char *config_dlsym_error = dlerror();
    if (config_dlsym_error != nullptr || config_func == nullptr) {
        LOG_ERROR(
            "Thread %d: dlsym failed for config symbol '%s': %s", thread_idx, config_symbol,
            config_dlsym_error ? config_dlsym_error : "NULL function pointer"
        );
        config_func = nullptr;
    }

    dlerror();
    auto bind_runtime_func =
        reinterpret_cast<DeviceOrchestrationBindRuntimeFunc>(dlsym(handle, "framework_bind_runtime"));
    const char *bind_runtime_error = dlerror();
    if (bind_runtime_error != nullptr) {
        LOG_ERROR("Thread %d: dlsym failed for framework_bind_runtime: %s", thread_idx, bind_runtime_error);
        bind_runtime_func = nullptr;
    }

    entry.handle = handle;
    entry.func = orch_func;
    entry.bind = bind_runtime_func;
    entry.config_func = config_func;
    snprintf(entry.path, sizeof(entry.path), "%s", so_path);
    entry.in_use = true;
    return 0;
}

#if SIMPLER_DFX
static __attribute__((noinline, cold)) void register_scope_stats_capacities(RuntimeContext *rt) {
    const auto &sizing = rt->prebuilt_layout.sizing;
    for (int r = 0; r < CHIP_MAX_RING_DEPTH; r++) {
        scope_stats_set_ring_capacity(
            r, static_cast<int32_t>(sizing.task_window_sizes[r]), sizing.heap_sizes[r], sizing.dep_pool_capacities[r]
        );
    }
    scope_stats_set_tensormap_capacity(rt->orchestrator.tensor_map.pool_capacity());
}
#endif

/**
 * Build this run's graph on the orchestrator thread: resolve the registered
 * orchestration SO for the active callable, reset shared memory and execution
 * state in the selected instance, call the entry, and hand the
 * submitted task count to the scheduler.
 *
 * Returns 0 on success. On failure before runtime bind, rt is null; on a
 * post-bind abort, rt remains bound until the final participant tears it down.
 * In both cases run() releases the peers waiting for initialization so they can
 * skip dispatch and retire their cores.
 *
 * A failure returns to run() rather than out of it. The caller's teardown tail
 * is what retires this thread's cores and arrives at the completion gate, and
 * the gate expects every participant: a thread that left run() early would keep
 * it one arrival short forever, so no thread would snapshot the terminal record,
 * release bindings or run deinit(), and on the serial and single-thread
 * partitions — the ones where this thread owns a core slice — its workers would
 * stay blocked on return gates no one opens until the op-execute timeout reaped
 * them, reporting 507018 in place of the failure.
 */
int32_t AicpuExecutor::run_orchestration(Runtime *runtime, int32_t thread_idx) {
#if SIMPLER_DFX
    uint64_t orch_cycle_start = 0;
#endif
#if SIMPLER_ORCH_PROFILING
    int32_t submitted_tasks = -1;
#endif
    // Orchestrator thread: load + run the device orchestration SO. The braces
    // scope the per-callable dlopen / SO-table locals to this block.
    {
        // Per-callable_id dispatch: the orch SO state lives in
        // `orch_so_table_[callable_id]`, loaded once by the
        // register_callable entry. The run path only consumes it — it never
        // loads. A missing handle means run was reached without a prior
        // successful registration, which is a caller/scheduling bug.
        const int32_t callable_id = runtime->get_active_callable_id();
        if (callable_id < 0 || callable_id >= MAX_REGISTERED_CALLABLE_IDS) {
            LOG_ERROR(
                "Thread %d: invalid callable_id %d (limit=%d)", thread_idx, callable_id, MAX_REGISTERED_CALLABLE_IDS
            );
            return -1;
        }
        if (orch_so_table_[callable_id].handle == nullptr || orch_so_table_[callable_id].func == nullptr) {
            LOG_ERROR(
                "Thread %d: callable_id=%d not registered (no orch SO loaded); register before run", thread_idx,
                callable_id
            );
            return -1;
        }
        // graph_build front-matter phases (orch thread only); the scheduler
        // threads spin-wait on runtime_init_ready_ across this whole region.
        // Each sub-phase gets its own `{}` scope so the boundaries are
        // visible and an early `return` still records the end via the guard
        // dtor. The few values used past their phase (p_func / p_bind for the
        // orch call below; rt / sm_ptr across phases) are declared out here.
        DeviceOrchestrationFunc *p_func = nullptr;
        DeviceOrchestrationBindRuntimeFunc *p_bind = nullptr;
        void *sm_ptr = nullptr;
        {
            AicpuPhaseScope config_validate(AicpuPhase::ConfigValidate);
            OrchSoEntry &entry = orch_so_table_[callable_id];
            p_func = &entry.func;
            p_bind = &entry.bind;
            DeviceOrchestrationConfigFunc *p_config_func = &entry.config_func;

            // Onboard entry values are decoded from this thread's RTS packet.
            // Simulation uses the resident descriptor. Admission precedes
            // construction of the argument references and uses the existing
            // error path while scheduler threads wait for runtime_init_ready_.
            const auto entry_view = get_platform_entry_args(thread_idx);
            const bool launch_entry = entry_view.source == static_cast<uint32_t>(EntryArgsSource::RuntimeLaunch);
            const bool args_admitted = launch_entry ?
                                           simpler::tmr::admit_launch_entry(
                                               *runtime, entry_view, entry.entry_identity, &launch_entry_storage_
                                           ) :
                                           entry_view.source == static_cast<uint32_t>(EntryArgsSource::Descriptor) &&
                                               runtime->get_entry_args_source() == EntryArgsSource::Descriptor;
            if (!args_admitted) return -1;

            // Build the entry-arg once per run; both the config call below and
            // the orchestration entry (consumed at orch_args_cached_) use it.
            const auto &invocation_args = launch_entry ? launch_entry_storage_ : runtime->get_orch_args();
            orch_args_cached_.create_from_entry_storage(invocation_args);

            // Validate arg count on every run against the registered SO.
            if (*p_config_func != nullptr) {
                OrchestrationConfig cfg = (*p_config_func)(orch_args_cached_);
                LOG_DEBUG("Thread %d: Config: expected_args=%d", thread_idx, cfg.expected_arg_count);
                if (cfg.expected_arg_count > 0) {
                    const simpler::tmr::EntryArgsStorage &args_validate = invocation_args;
                    int32_t actual_arg_count = args_validate.tensor_count() + args_validate.scalar_count();
                    if (actual_arg_count < cfg.expected_arg_count) {
                        LOG_ERROR(
                            "Thread %d: arg_count %d < expected %d", thread_idx, actual_arg_count,
                            cfg.expected_arg_count
                        );
                        return -1;
                    }
                }
            }

            sm_ptr = runtime->get_gm_sm_ptr();
        }

        // Wait for the leader's pre_handshake_init() publication before touching
        // the arena, reading core counts/swimlane level, or binding runtime.
        bool setup_ok = false;
        while (!(setup_ok = hs_setup_done_.load(std::memory_order_acquire)) &&
               !init_failed_.load(std::memory_order_acquire)) {
            SPIN_WAIT_HINT();
        }
        if (!setup_ok || init_failed_.load(std::memory_order_acquire)) {
            const int32_t err = init_error_code_.load(std::memory_order_acquire);
            return (err != 0) ? err : -1;
        }

        {
            AicpuPhaseScope sm_reset(AicpuPhase::SmReset);
            void *const base = runtime->get_prebuilt_arena_base();
            const size_t offset = runtime->get_prebuilt_runtime_offset();
            if (const int rc = runtime_reset_instance(base, offset, sm_ptr, rt); rc != 0) {
                LOG_ERROR("Thread %d: TMR instance reset failed with rc=%d", thread_idx, rc);
                return rc;
            }

            // Fill ops / core counts (host can't resolve s_runtime_ops's
            // device address nor know the SchedulerContext's core fan-out).
            // aic_count()/aiv_count() carry the handshake-derived cluster
            // count: cores_total_num_/3 on the fixed 1:2 blocked layout, or
            // the core-type-classified count post_handshake_init produces on
            // the serial path.
            runtime_bind_execution(rt, sched_ctx_.aic_count(), sched_ctx_.aiv_count());
#if SIMPLER_DFX
            rt->orchestrator.chip_swimlane_level = get_chip_swimlane_level();
            if (is_scope_stats_enabled()) {
                register_scope_stats_capacities(rt);
            }
#endif

            if (init_failed_.load(std::memory_order_acquire) || sched_ctx_.is_completed()) {
                LOG_INFO("Thread %d: abort observed before runtime bind, skipping orchestration", thread_idx);
                rt = nullptr;
                // Pair seq_cst publication with the post-bind init_failed_ seq_cst load
                // against abort_handshake() so a late scheduler handshake failure
                // either stops the orchestrator before entering (*p_func) or observes
                // runtime_init_ready_ and wakes an active wait via orch_error_code.
                runtime_init_ready_.store(true, std::memory_order_seq_cst);
                const int32_t err = init_error_code_.load(std::memory_order_acquire);
                return (err != 0) ? err : -1;
            }

            // Bind the scheduler to this instance before
            // releasing scheduler threads from runtime_init_ready_.
            sched_ctx_.bind_runtime(rt);
        }

        // Pair seq_cst publication with the post-bind init_failed_ seq_cst load
        // against abort_handshake() so a late scheduler handshake failure
        // either stops the orchestrator before entering (*p_func) or observes
        // runtime_init_ready_ and wakes an active wait via orch_error_code.
        runtime_init_ready_.store(true, std::memory_order_seq_cst);

#if SIMPLER_DFX
        if (get_chip_swimlane_level() >= ChipSwimlaneLevel::ORCH_PHASES) {
            chip_swimlane_aicpu_set_orch_thread_idx(thread_idx);
        }
#endif

#if SIMPLER_DFX
        // dep_gen plugs into the orchestrator thread (single-instance subsystem):
        // resolve its buffer state and record the per-thread ready_queue index
        // before any submit_task fires inside orch_func_. The init belongs to
        // this thread, not to the scheduler cold path: dep_gen needs nothing
        // from the AICore handshake, while the orchestrator skips that
        // handshake entirely on the decoupled path and starts submitting
        // immediately. Initialising it behind the handshake makes the first
        // submits race a barrier they never joined — and the wider the device,
        // the longer that handshake, so the orchestrator wins more of the race
        // the more clusters there are.
        //
        // The free_queue is SPSC: this must remain the only site that pops
        // from it on the device side.
        if (is_dep_gen_enabled()) {
            dep_gen_aicpu_init();
            dep_gen_aicpu_set_orch_thread_idx(thread_idx);
        }

        // scope_stats streams scope_end records off the orchestrator thread:
        // record the per-thread ready_queue index. No-op (writer shared
        // state null) when scope_stats is disabled; the current buffer is
        // popped lazily on the first scope_end append.
        scope_stats_aicpu_set_orch_thread_idx(thread_idx);
#endif

#if SIMPLER_DFX
        orch_cycle_start = get_sys_cnt_aicpu();
#endif
        framework_bind_runtime(rt);
        if (*p_bind != nullptr) {
            (*p_bind)(rt);
        }
        bool run_orch_body = true;
        if (init_failed_.load(std::memory_order_seq_cst) || sched_ctx_.is_completed()) {
            LOG_INFO("Thread %d: abort observed before user orchestration callback, skipping callback", thread_idx);
            if (!sched_ctx_.is_completed()) {
                sched_ctx_.abort_and_shutdown(runtime);
            }
            run_orch_body = false;
        } else {
            rt_scope_begin(rt);
            (*p_func)(orch_args_cached_);
            rt_scope_end(rt);
        }
#if SIMPLER_DFX
        // Flush partially-filled buffers and close per-run DFX identities
        // before orchestrator exit or host-visible teardown.
        if (is_dep_gen_enabled()) {
            dep_gen_aicpu_flush();
        }
        scope_stats_aicpu_flush_buffers();
        if (is_dep_gen_enabled()) {
            dep_gen_aicpu_close_run();
        }
        scope_stats_aicpu_close_run();
        if (!run_orch_body && get_chip_swimlane_level() >= ChipSwimlaneLevel::ORCH_PHASES) {
            chip_swimlane_aicpu_flush_orch_phase_buffer(thread_idx);
        }
#endif
        if (!run_orch_body) {
            const int32_t err = init_error_code_.load(std::memory_order_acquire);
            return (err != 0) ? err : -1;
        }
#if SIMPLER_DFX
        uint64_t orch_cycle_end = get_sys_cnt_aicpu();
        (void)orch_cycle_end;
#endif

        // Print orchestrator profiling data
#if SIMPLER_ORCH_PROFILING
        OrchProfilingData p = orchestrator_get_profiling();
        uint64_t total = p.sync_cycle + p.alloc_cycle + p.args_cycle + p.lookup_cycle + p.insert_cycle + p.fanin_cycle;
        if (total == 0) total = 1;  // avoid div-by-zero
        LOG_INFO(
            "Thread %d: === Orchestrator Profiling: %" PRId64 " tasks, total=%.3fus ===", thread_idx,
            static_cast<int64_t>(p.submit_count), cycles_to_us(total)
        );
        LOG_INFO(
            "Thread %d:   task+heap_alloc: %.3fus (%.1f%%)  work=%.3fus wait=%.3fus  atomics=%" PRIu64 "", thread_idx,
            cycles_to_us(p.alloc_cycle), p.alloc_cycle * 100.0 / total,
            cycles_to_us(p.alloc_cycle - p.alloc_wait_cycle), cycles_to_us(p.alloc_wait_cycle),
            static_cast<uint64_t>(p.alloc_atomic_count)
        );
        LOG_INFO(
            "Thread %d:   sync_tensormap : %.3fus (%.1f%%)", thread_idx, cycles_to_us(p.sync_cycle),
            p.sync_cycle * 100.0 / total
        );
        LOG_INFO(
            "Thread %d:   lookup+dep     : %.3fus (%.1f%%)", thread_idx, cycles_to_us(p.lookup_cycle),
            p.lookup_cycle * 100.0 / total
        );
        LOG_INFO(
            "Thread %d:   tensormap_ins  : %.3fus (%.1f%%)", thread_idx, cycles_to_us(p.insert_cycle),
            p.insert_cycle * 100.0 / total
        );
        LOG_INFO(
            "Thread %d:   param_copy     : %.3fus (%.1f%%)  atomics=%" PRIu64 "", thread_idx,
            cycles_to_us(p.args_cycle), p.args_cycle * 100.0 / total, static_cast<uint64_t>(p.args_atomic_count)
        );
        LOG_INFO(
            "Thread %d:   fanin+ready    : %.3fus (%.1f%%)  work=%.3fus wait=%.3fus", thread_idx,
            cycles_to_us(p.fanin_cycle), p.fanin_cycle * 100.0 / total,
            cycles_to_us(p.fanin_cycle - p.fanin_wait_cycle), cycles_to_us(p.fanin_wait_cycle)
        );
        LOG_INFO(
            "Thread %d:   avg/task       : %.3fus", thread_idx,
            p.submit_count > 0 ? cycles_to_us(total) / p.submit_count : 0.0
        );

#if SIMPLER_TENSORMAP_PROFILING
        ChipTensorMapProfilingData tp = chip_tensormap_get_profiling();
        LOG_INFO("Thread %d: === TensorMap Lookup Stats ===", thread_idx);
        LOG_INFO(
            "Thread %d:   lookups        : %" PRIu64 ", inserts: %" PRIu64 "", thread_idx,
            static_cast<uint64_t>(tp.lookup_count), static_cast<uint64_t>(tp.insert_count)
        );
        LOG_INFO(
            "Thread %d:   chain walked   : total=%" PRIu64 ", avg=%.1f, max=%d", thread_idx,
            static_cast<uint64_t>(tp.lookup_chain_total),
            tp.lookup_count > 0 ? static_cast<double>(tp.lookup_chain_total) / tp.lookup_count : 0.0,
            tp.lookup_chain_max
        );
        LOG_INFO(
            "Thread %d:   overlap checks : %" PRIu64 ", hits=%" PRIu64 " (%.1f%%)", thread_idx,
            static_cast<uint64_t>(tp.overlap_checks), static_cast<uint64_t>(tp.overlap_hits),
            tp.overlap_checks > 0 ? tp.overlap_hits * 100.0 / tp.overlap_checks : 0.0
        );
#endif
#endif  // SIMPLER_ORCH_PROFILING

        // Latch task count from shared memory to hand off to the
        // scheduler. The orchestrator's run window (start_time / end_time /
        // submit_count) is no longer published to shared memory — the
        // device LOG_INFO "orch_start=… orch_end=… orch_cost=…" line
        // below carries the same envelope info for debugging, and
        // host-side swimlane derives per-phase timing from the per-event
        // ChipSwimlaneAicpuSchedPhaseRecord[] + ChipSwimlaneAicpuOrchPhaseRecord[]
        // streams that already cover everything inside submit_task().
        int32_t total_tasks = 0;
        if (rt->orchestrator.sm_header) {
            for (int r = 0; r < CHIP_MAX_RING_DEPTH; r++) {
                total_tasks +=
                    rt->orchestrator.sm_header->rings[r].fc.current_task_index.load(std::memory_order_acquire);
            }
        }

#if SIMPLER_ORCH_PROFILING
        submitted_tasks = total_tasks;
#endif

        // Signal completion to the orchestrator state machine
        rt_orchestration_done(rt);

        sched_ctx_.on_orchestration_done(runtime, rt, thread_idx, total_tasks);
    }
#if SIMPLER_DFX
    uint64_t orch_end_ts = get_sys_cnt_aicpu();
    // Ride the orch window home to the host phase buffer so the host emits
    // it as an `Orch` [STRACE] marker (the everyday path). The verbose
    // per-thread device-log line below is now opt-in deep-dive.
    aicpu_phase_set_window(AicpuPhase::OrchWindow, static_cast<uint64_t>(orch_cycle_start), orch_end_ts);
#if SIMPLER_ORCH_PROFILING
    LOG_INFO(
        "Thread %d: orch_start=%" PRIu64 " orch_end=%" PRIu64 " orch_cost=%.3fus", thread_idx,
        static_cast<uint64_t>(orch_cycle_start), static_cast<uint64_t>(orch_end_ts),
        cycles_to_us(orch_end_ts - orch_cycle_start)
    );
    if (submitted_tasks >= 0) {
        LOG_INFO(
            "total submitted tasks = %d, already executed %d tasks", submitted_tasks, sched_ctx_.completed_tasks_count()
        );
    }
#endif  // SIMPLER_ORCH_PROFILING
#endif  // SIMPLER_DFX
    LOG_INFO("Thread %d: Orchestrator completed", thread_idx);
    return 0;
}

/**
 * One AICPU thread's whole run: orchestrate or dispatch according to its thread
 * index, then retire the cores it owns, contribute its outcome to this run's
 * terminal record, and arrive at the completion gate.
 *
 * Returns this thread's status. Every thread with a valid index reaches that
 * teardown tail — see `run_orchestration` for what depends on it.
 */
int32_t AicpuExecutor::run(Runtime *runtime) {
    int32_t expected_threads = runtime->dev.aicpu_thread_num;
    if (expected_threads == 0) expected_threads = 1;
    const int32_t sched_threads = expected_threads - 1;
    int32_t affinity_exec_idx = platform_aicpu_affinity_thread_idx();
    int32_t thread_idx = (affinity_exec_idx >= 0) ? affinity_exec_idx : (thread_idx_++);
    if (thread_idx < 0 || thread_idx >= expected_threads || thread_idx >= MAX_AICPU_THREADS) {
        LOG_ERROR(
            "Thread index %d out of bounds (active=%d max=%d exec_idx=%d)", thread_idx, expected_threads,
            MAX_AICPU_THREADS, affinity_exec_idx
        );
        // Reachable before the orchestrator split: this thread may be the
        // would-be orchestrator, so release the scheduler threads waiting on
        // runtime_init_ready_.
        sched_ctx_.handle_failure(runtime, thread_idx, simpler::tmr::OrchestrationSetupFailure{runtime_init_ready_});
        return -1;
    }
    int32_t run_rc = 0;
    bool normal_path = true;
    // Publish the resolved index so per-thread readers in this `.so` (notably
    // the AICPU phase-record slot) agree with the executor. On sim the basic
    // affinity gate leaves the index unset (-1); without this the sub-phase
    // stamps below would have no valid slot and silently drop. Idempotent
    // onboard, where the filter gate already set this same value.
    platform_aicpu_affinity_set_thread_idx(thread_idx);

    // Orchestrator check
    if (thread_idx >= sched_threads) {
        run_rc = run_orchestration(runtime, thread_idx);
        if (run_rc != 0) {
            // A decoupled affinity orchestrator may fail before reaching
            // run_orchestration()'s hs_setup_done_ wait. Acquire it before
            // shutdown() reads leader-initialized SchedulerContext state.
            while (!hs_setup_done_.load(std::memory_order_acquire)) {
                SPIN_WAIT_HINT();
            }
            sched_ctx_.handle_failure(
                runtime, thread_idx, simpler::tmr::OrchestrationSetupFailure{runtime_init_ready_}
            );
            normal_path = false;
        }
    }

    // Scheduler thread (orchestrator thread skips dispatch and joins teardown via shutdown()).
    // Even if completed_ already flipped (zero-task peer or early abort), acquire
    // runtime_init_ready_: if Orch published a valid rt before exiting, enter
    // resolve_and_dispatch() so its exit path closes per-thread DFX streams cleanly.
    if (thread_idx < sched_threads) {
        bool rt_ready = false;
        while (!(rt_ready = runtime_init_ready_.load(std::memory_order_acquire))) {
            if (sched_ctx_.is_completed()) {
                rt_ready = runtime_init_ready_.load(std::memory_order_acquire);
                break;
            }
            SPIN_WAIT_HINT();
        }
        if (!rt_ready || rt == nullptr) {
            LOG_ERROR("Thread %d: rt unavailable after orchestrator exit, skipping dispatch", thread_idx);
            // This thread retires its cores below but never dispatched, so it
            // has no outcome to contribute and cannot vouch for a normal path.
            // Its own return stays 0: the orchestrator or init failure owns the error.
            normal_path = false;
        } else {
            if (serial_orch_sched_) {
                sched_ctx_.wait_for_orchestration_done_before_dispatch(runtime, thread_idx);
            }
            int32_t completed = sched_ctx_.resolve_and_dispatch(runtime, thread_idx);
            if (completed < 0) {
                LOG_ERROR("Thread %d: Scheduler failed with rc=%d", thread_idx, completed);
                run_rc = completed;
            } else {
                LOG_INFO("Thread %d: Executed %d tasks from runtime", thread_idx, completed);
            }
        }
    }

    // Each scheduler can start retirement when it stops dispatching. The
    // orchestrator may wait for handoffs in shutdown(). A concurrent emergency
    // sweep competes for the same per-core claims. Every participant reports
    // its shutdown outcome before arriving at the completion gate.
    int32_t shutdown_rc = sched_ctx_.shutdown(thread_idx, runtime);
    LOG_INFO("Thread %d: Completed", thread_idx);
    return finalize_participant(runtime, expected_threads, run_rc, shutdown_rc, normal_path);
}

void AicpuExecutor::abort_handshake(Runtime *runtime, int32_t thread_idx) {
    int32_t expected_init = 0;
    init_error_code_.compare_exchange_strong(
        expected_init, -SIMPLER_ERROR_TMR_AICORE_HANDSHAKE_FAILED, std::memory_order_acq_rel
    );
    const int32_t first_err = (expected_init != 0) ? expected_init : -SIMPLER_ERROR_TMR_AICORE_HANDSHAKE_FAILED;
    terminal_.record(first_err, DeviceRunCodeSource::ThreadRc);
    init_failed_.store(true, std::memory_order_seq_cst);
    // Latch scheduler/orchestrator errors before abort_and_shutdown() publishes
    // completed_ so peers exiting dispatch observe the failure in finalize_participant().
    if (runtime_init_ready_.load(std::memory_order_seq_cst)) {
        if (auto *header = active_run_header(rt)) {
            latch_scheduler_error(header, thread_idx, SIMPLER_ERROR_TMR_AICORE_HANDSHAKE_FAILED);
            const int32_t prior = header->sched_error_code.load(std::memory_order_acquire);
            const int32_t code = (prior != SIMPLER_ERROR_NONE) ? prior : SIMPLER_ERROR_TMR_AICORE_HANDSHAKE_FAILED;
            int32_t expected = SIMPLER_ERROR_NONE;
            header->orch_error_code.compare_exchange_strong(expected, code, std::memory_order_acq_rel);
        }
    }
    sched_ctx_.abort_and_shutdown(runtime);
}

int32_t AicpuExecutor::finalize_participant(
    Runtime *runtime, int32_t expected_threads, int32_t run_rc, int32_t shutdown_rc, bool normal_path
) {
    // Both outcomes reach the terminal record before this thread's arrival, and
    // with the state that produced each: folding shutdown_rc into run_rc first
    // would publish a teardown failure as an execution one.
    terminal_.record_participant(run_rc, shutdown_rc);
    if (normal_path) {
        normal_path_claims_.fetch_add(1, std::memory_order_acq_rel);
    }
    if (shutdown_rc != 0 && run_rc == 0) {
        run_rc = shutdown_rc;
    }

    // The last arrival unbinds rt. Retain this invocation's validated header across the gate.
    auto *header = runtime_init_ready_.load(std::memory_order_acquire) ? active_run_header(rt) : nullptr;
    completion_gate_.arrive_and_finalize_if_last(expected_threads, [&] {
        // Every other participant's writes are visible here — the gate's
        // arrival is acq_rel and this is the thread that closed it — and
        // nothing has torn the runtime down yet, so this is the one point where
        // the run's final state can be read. Deciding the record here and
        // committing it after teardown is what keeps a teardown fault from
        // landing behind an already-published success.
        snapshot_run_terminal(rt, expected_threads);
        aicpu_publish_task_timing_tail_usage(expected_threads);
        // Release execution-local bindings. The instance lives with its arena.
        if (rt != nullptr) {
            const int32_t callable_id = runtime->get_active_callable_id();
            framework_bind_runtime(nullptr);
            if (callable_id >= 0 && callable_id < MAX_REGISTERED_CALLABLE_IDS) {
                DeviceOrchestrationBindRuntimeFunc bind = orch_so_table_[callable_id].bind;
                if (bind != nullptr) {
                    bind(nullptr);
                }
            }
            rt = nullptr;
        }
    });

    if (header != nullptr) {
        const auto status = runtime_status_from_error_codes(
            header->orch_error_code.load(std::memory_order_acquire),
            header->sched_error_code.load(std::memory_order_acquire)
        );
        if (status != 0) return status;
    }
    return run_rc;
}

int32_t AicpuExecutor::finish_failed_init_participant(Runtime *runtime) {
    int32_t expected_threads = runtime->dev.aicpu_thread_num;
    if (expected_threads == 0) expected_threads = 1;
    if (expected_threads < 1 || expected_threads > MAX_AICPU_THREADS) return -1;
    const int32_t affinity_exec_idx = platform_aicpu_affinity_thread_idx();
    if (affinity_exec_idx >= expected_threads) return -1;
    const int32_t shutdown_rc =
        (affinity_exec_idx >= 0) ? sched_ctx_.shutdown(affinity_exec_idx, runtime) : sched_ctx_.retirement_error();
    const int32_t init_err = init_error_code_.load(std::memory_order_acquire);
    const int32_t exec_rc = (init_err != 0) ? init_err : -1;
    return finalize_participant(runtime, expected_threads, exec_rc, shutdown_rc, /*normal_path=*/false);
}

void AicpuExecutor::snapshot_run_terminal(RuntimeContext *active, int32_t participant_count) {
    // The shared header outranks a participant's own return: a thread can
    // finish with a zero return while the state it wrote — a scheduler timeout
    // latched beside a non-negative completed count — is the run's failure.
    terminal_.record_participant(0, sched_ctx_.retirement_error());
    auto *header = active_run_header(active);
    const int32_t orch_error = header != nullptr ? header->orch_error_code.load(std::memory_order_acquire) : 0;
    const int32_t sched_error = header != nullptr ? header->sched_error_code.load(std::memory_order_acquire) : 0;
    const int32_t header_status = runtime_status_from_error_codes(orch_error, sched_error);
    // An earlier orchestration failure can outrank a later async failure.
    // Drain either channel's known records without changing the primary error.
    auto requires_drain = [](int32_t code) {
        return code == SIMPLER_SHORT_PEER_RUN_FAILED || code == SIMPLER_ERROR_PEER_RUN_FAILED ||
               is_kernel_error(code) || is_async_tracking_error(code);
    };
    const bool needs_drain =
        (header != nullptr && !header->is_application_error(orch_error) && requires_drain(orch_error)) ||
        requires_drain(sched_error);
    KernelErrorCleanup cleanup;
    if (needs_drain) {
        sched_ctx_.drain_cancelled_run(platform_aicore_exit_deadline(), cleanup);
        LOG_ERROR(
            "kernel retirement: core_error=%d async_error=%d cores=%u/%u drained=%u complete=%u "
            "primary_code=%d source=%u core=%d task=0x%llx",
            cleanup.core_error, cleanup.async_error, cleanup.released_cores, cleanup.expected_cores,
            cleanup.drained_conditions, cleanup.complete, -header_status, cleanup.source, cleanup.core,
            static_cast<unsigned long long>(cleanup.task_token)
        );
    }
    const int32_t total_participants = (participant_count > 0) ? participant_count : aicpu_thread_num_;
    const bool normal_path = normal_path_claims_.load(std::memory_order_acquire) == total_participants;
    const RunTerminalSelection selection = run_terminal_select(normal_path, header_status, terminal_);

    const uint8_t *payload = nullptr;
    size_t payload_bytes = 0;
    if (selection.verdict == DeviceRunVerdict::Error && header != nullptr) {
        // The header is reset by whichever run occupies the arena next, so
        // the scene is copied out of it here rather than read in place.
        payload = reinterpret_cast<const uint8_t *>(header) + SHARED_MEMORY_ERROR_TAIL_OFFSET;
        payload_bytes = SHARED_MEMORY_ERROR_TAIL_BYTES;
        if (needs_drain) {
            TmrCancelledRunResult<SHARED_MEMORY_ERROR_TAIL_BYTES> snapshot;
            static_assert(sizeof(snapshot) <= DEVICE_RUN_RESULT_PAYLOAD_BYTES);
            std::memcpy(snapshot.header, payload, sizeof(snapshot.header));
            snapshot.retirement = cleanup;
            terminal_publisher_.take(selection, &snapshot, sizeof(snapshot));
            return;
        }
    }
    terminal_publisher_.take(selection, payload, payload_bytes);
}

void AicpuExecutor::handoff_run_terminal() {
    if (!terminal_publisher_.handoff()) {
        // Nothing to publish is the normal shape for a run that never reached
        // its rendezvous; a refused record is a producer defect. Either way the
        // host reads the run as undecided, so say which one happened.
        LOG_INFO("%s", "aicpu_execute: no terminal record handed off for this run");
    }
}

void AicpuExecutor::reset_entry_state() {
    // Only invocation-private coordination is reset. The terminal publisher
    // and resource owners remain valid through teardown and publication.
    completion_gate_.reset_relaxed();
    runtime_init_ready_.store(false, std::memory_order_relaxed);
    terminal_.reset_relaxed();
    normal_path_claims_.store(0, std::memory_order_relaxed);
    aicpu_thread_num_ = 0;
    sched_thread_num_ = 0;
    serial_orch_sched_ = false;
    init_done_.store(false, std::memory_order_relaxed);
    setup_failed_.store(false, std::memory_order_relaxed);
    init_failed_.store(false, std::memory_order_relaxed);
    init_error_code_.store(0, std::memory_order_relaxed);
    hs_setup_done_.store(false, std::memory_order_relaxed);
    hs_arrived_.store(0, std::memory_order_relaxed);
    hs_thread_seq_.store(0, std::memory_order_relaxed);
    thread_idx_.store(0, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
}

void AicpuExecutor::deinit(Runtime *runtime) {
    // Onboard's aligned control prefix is local, not a GM Runtime allocation.
    // The resident descriptor remains the simulator contract.
    const auto view = get_platform_entry_args(platform_aicpu_affinity_thread_idx());
    if (view.runtime_descriptor_bytes == 0) cache_invalidate_range(runtime, sizeof(runtime->dev));
    // Before resetting the retirement state, maintain any lines not covered by
    // the retiring threads. An incomplete or failed retirement proves no prefix.
    if (runtime->get_workers() != nullptr) {
        if (view.runtime_descriptor_bytes == 0 || !sched_ctx_.active_workers_clean_invalidated()) {
            cache_invalidate_range(runtime->get_workers(), sizeof(RuntimeSharedState));
        } else if (const int32_t active = sched_ctx_.cores_total_num(); active < RUNTIME_MAX_WORKER) {
            // Reports and gates occupy separate arrays, each with an unused suffix.
            const void *unused[] = {runtime->get_workers() + active, runtime->get_teardown_gates() + active};
            cache_invalidate_ranges(unused, 2, (RUNTIME_MAX_WORKER - active) * sizeof(Handshake));
        }
    }

    rt = nullptr;
    sched_ctx_.deinit();

    orch_args_cached_.reset();
    launch_entry_storage_.clear();
    // orch_so_table_ entries are intentionally preserved across deinit: they
    // are loaded once by register_callable and consumed by every subsequent
    // run. The destructor releases them at process teardown.

    // Clear dep_gen file-local bookkeeping. No-op when dep_gen is disabled.
    dep_gen_aicpu_finalize();

    reset_entry_state();
    LOG_INFO("DeInit: Runtime execution state reset");

    LOG_INFO("DeInit: AicpuExecutor reset complete");
}

// ===== Public Entry Point =====

// Each invocation owns a new allocation. Construction can overlap other
// instances and never borrows the active executor's per-run state.
extern "C" __attribute__((visibility("default"))) int simpler_aicpu_init_instance(void *arg) {
    if (arg == nullptr) return -SIMPLER_ERROR_TMR_INSTANCE_CREATE_FAILED;
    RuntimeInstanceArgs args;
    std::memcpy(&args, arg, sizeof(args));
    const int rc = runtime_create_instance(args);
    if (rc != 0) LOG_ERROR("TMR instance creation failed with rc=%d", rc);
    return rc;
}

// Device orchestration SO registration entry. Exported directly by the runtime
// (not via a platform forwarding shell): registration is a TMARB-only ability,
// so the symbol lives where the capability does. host_build_graph does not
// export it at all (host-side orchestration has nothing to register).
extern "C" __attribute__((visibility("default"))) int simpler_aicpu_register_callable(void *arg) {
    if (arg == nullptr) {
        LOG_ERROR("%s", "simpler_aicpu_register_callable: null RegisterCallableArgs pointer");
        return -1;
    }
    const RegisterCallableArgs *args = reinterpret_cast<const RegisterCallableArgs *>(arg);
    // `arg` is the launch-arg payload CANN copies into the AICPU arg space
    // (same coherent channel exec reads KernelArgs fields from) — no HBM deref,
    // so unlike the old prewarm path there is no Runtime to cache-invalidate.
    int32_t rc = g_aicpu_executor.load_orch_so(
        args->active_callable_id, args->dev_orch_so_addr, args->dev_orch_so_size, args->device_orch_func_name,
        args->device_orch_config_name, /*thread_idx=*/0
    );
    if (rc != 0) {
        LOG_ERROR("simpler_aicpu_register_callable: SO load failed with rc=%d", rc);
        return rc;
    }
    LOG_INFO("simpler_aicpu_register_callable: completed for callable_id=%d", args->active_callable_id);
    g_aicpu_executor.orch_so_table_[args->active_callable_id].entry_identity = {
        args->active_callable_id, args->residency_generation, args->tensor_count, args->scalar_count
    };
    return 0;
}

/**
 * aicpu_execute - Main AICPU kernel execution entry point
 *
 * This is called by DynTileFwkBackendKernelServer in kernel.cpp.
 * Orchestrates the complete task runtime execution:
 * 1. Initialize executor: scheduler threads handshake cores in parallel (and
 *    barrier when serial, unbound, or runtime DFX requires post-handshake
 *    discovery/init); on the decoupled affinity path the orchestrator returns
 *    directly from init() and waits on hs_setup_done_ inside run_orchestration().
 * 2. Execute tasks on managed cores
 * 3. Cleanup when last thread finishes
 *
 * @param runtime Pointer to Runtime structure
 * @return 0 on success, non-zero on error
 */
extern "C" int32_t aicpu_execute(Runtime *runtime) {
    if (runtime == nullptr) {
        LOG_ERROR("%s", "Invalid argument: null Runtime pointer");
        return -1;
    }

    LOG_INFO("%s", "aicpu_execute: Starting AICPU kernel execution");

    // Each phase is bracketed by its own scope so the start/end boundaries are
    // visible and an early `return` still records the end via the guard dtor.
    bool participates_in_gate = false;
    int32_t init_rc = 0;
    {
        AicpuPhaseScope preamble(AicpuPhase::Preamble);
        // Any thread failing init() aborts the run for that participant; on
        // decoupled affinity paths the orchestrator enters ConfigValidate in
        // parallel with pre_handshake_init() and checks init_failed_ at hs_setup_done_.
        init_rc = g_aicpu_executor.init(runtime, &participates_in_gate);
    }

    int32_t rc = init_rc;
    if (init_rc == 0) {
        AicpuPhaseScope graph_build(AicpuPhase::GraphBuild);
        rc = g_aicpu_executor.run(runtime);
    } else {
        LOG_ERROR("%s", "aicpu_execute: Initialization failed, aborting execution");
        if (!participates_in_gate) return -1;
        rc = g_aicpu_executor.finish_failed_init_participant(runtime);
    }
    if (rc != 0) {
        LOG_ERROR("aicpu_execute: Thread execution failed with rc=%d", rc);
    }

    // The last arrival publishes cleanup eligibility after unbinding. Any
    // participant can win the claim. Only the winner times deinit() as PostOrch,
    // keeping earlier waits and retirement out of the cross-thread time span.
    // It hands off the terminal record after the phase scope closes.
    g_aicpu_executor.cleanup_if_last(runtime);

    if (rc != 0) {
        return rc;
    }

    LOG_INFO("%s", "aicpu_execute: Kernel execution completed successfully");
    return 0;
}
