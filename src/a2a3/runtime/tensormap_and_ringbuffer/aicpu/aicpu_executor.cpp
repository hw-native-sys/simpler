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

#include "aicpu/device_time.h"
#include "aicpu/device_log.h"
#include "aicpu/device_phase_aicpu.h"
#include "aicpu/device_run_result_aicpu.h"
#include "aicpu/device_run_result_base_aicpu.h"
#include "aicpu/orch_so_file.h"
#include "aicpu/platform_entry_args.h"
#include "common/cpu7_device.h"
#include "aicpu/cache_maintenance.h"
#include "entry_cache_maintenance.h"
#include "callable_protocol.h"
#include "common/kernel_args.h"
#include "dispatch_payload.h"
#include "runtime.h"
#include "tensormap_and_ringbuffer/kernel_launch_admission.h"
#include "spin_hint.h"

// Runtime headers (full struct definition for create/destroy + SIMPLER_SCOPE)
#include "runtime_core.h"
#include "runtime_types.h"
#include "shared_memory.h"

// Performance profiling headers
#include "aicpu/chip_swimlane_collector_aicpu.h"
#include "aicpu/scope_stats_collector_aicpu.h"
#include "aicpu/args_dump_aicpu.h"
#include "aicpu/dep_gen_collector_aicpu.h"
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

static int32_t read_runtime_status(Runtime *runtime) {
    if (runtime == nullptr) {
        return 0;
    }

    void *sm = runtime->get_gm_sm_ptr();
    if (sm == nullptr) {
        return 0;
    }

    auto *header = static_cast<SharedMemoryHeader *>(sm);
    int32_t orch_error_code = header->orch_error_code.load(std::memory_order_acquire);
    int32_t sched_error_code = header->sched_error_code.load(std::memory_order_acquire);
    return runtime_status_from_error_codes(orch_error_code, sched_error_code);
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
    simpler::tmr::KernelCallableIdentity kernel_identity{};
    bool in_use{false};
    void *handle{nullptr};
    char path[256]{};
    DeviceOrchestrationFunc func{nullptr};
    DeviceOrchestrationBindRuntimeFunc bind{nullptr};
    DeviceOrchestrationConfigFunc config_func{nullptr};
};

enum class EntryArgsPreparation : uint8_t { NotPrepared, Ready, Rejected };

struct AicpuExecutor {
    int32_t sched_thread_num_;
    bool serial_orch_sched_{false};

    // ===== Thread management state =====
    std::atomic<int32_t> thread_idx_{0};
    std::atomic<bool> init_done_{false};
    std::atomic<bool> init_failed_{false};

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

    // Per-Worker arena backing the RuntimeContext + sm_handle + orch/sched/mailbox
    // sub-regions (created in runtime_create_from_sm, released in runtime_destroy).
    // Default-constructed: libc-backed backend, no ctx.
    DeviceArena runtime_arena_;

    // Entry-arg ChipTaskArgs built (via create_from_entry_storage) from get_orch_args()
    // before scheduler init; consumed by the (*p_func)(orch_args_cached_) below.
    ChipTaskArgs orch_args_cached_;
    simpler::tmr::EntryArgsStorage kernel_args_storage_{};

    // Per-callable_id table. Single orch thread today, so first-write/read
    // race is not possible; if multiple orch threads are ever introduced,
    // guard the in_use=false→true transition with a mutex.
    OrchSoEntry orch_so_table_[MAX_REGISTERED_CALLABLE_IDS];

    // ===== Scheduler context (owns all dispatch/completion/drain state) =====
    SchedulerContext sched_ctx_;

    // ===== Methods =====
    int32_t init(
        Runtime *runtime, EntryArgsPreparation &entry_args_preparation, cpu7::Mode mode = cpu7::Mode::Off,
        bool confirmed = false
    );
    // (Re)load a callable's orchestration SO into orch_so_table_[callable_id].
    // Register-only: the register_callable entry calls this to dlopen and
    // populate the slot. The run path never loads — it consumes an already
    // registered slot (see run()), so loading is solely a registration step.
    int32_t load_orch_so(
        int32_t callable_id, uint64_t dev_orch_so_addr, uint64_t dev_orch_so_size, const char *entry_symbol,
        const char *config_symbol, int32_t thread_idx
    );
    int32_t run(Runtime *runtime, EntryArgsPreparation entry_args_preparation);
    // Graph-build on the orchestrator thread. Returns its status to run()
    // instead of leaving it, so the common teardown still runs. See the
    // definition for what depends on that.
    int32_t run_orchestration(Runtime *runtime, int32_t thread_idx, EntryArgsPreparation entry_args_preparation);
    void deinit(Runtime *runtime);
    void reset_entry_state();
    // Decide this run's terminal record while the state it reads is still
    // valid. Runs inside the completion gate's finalizer, on the last
    // participant out.
    void snapshot_run_terminal(Runtime *runtime);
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

namespace {

// Whether this launch's entry-argument header names values the descriptor
// agrees with, adopting them when it does. Descriptor values stay resident;
// FullFreshen refreshes their active storage before those values are consumed.
bool adopt_launch_entry_args(Runtime *runtime, int32_t thread_idx) {
    // This thread's own slot: `thread_idx` is the gate survivor index the
    // platform entry published under, on this same thread, so the block the
    // view names is the one that thread still owns.
    const PlatformEntryArgs view = get_platform_entry_args(thread_idx);
    if (!simpler::tmr::valid_entry_cache_route(view)) return false;
    const uint32_t source = view.source;
    const uint32_t offset = view.offset;
    const uint32_t tensors = view.tensor_count;
    const uint32_t scalars = view.scalar_count;
    // Decided before any address is formed from these values; the verdict says
    // which check refused, and Adopt is the only one that licenses the read.
    const LaunchEntryArgsVerdict verdict = classify_launch_entry_args(*runtime, source, offset, tensors, scalars);
    if (verdict == LaunchEntryArgsVerdict::Descriptor)
        return simpler::tmr::freshen_entry_descriptor(*runtime, view, cache_invalidate_range);
    if (verdict != LaunchEntryArgsVerdict::Adopt) {
        LOG_ERROR(
            "Thread %d: launch entry-args rejected (verdict=%d, source=%u/%u, offset=%u, counts=%u/%u vs %u/%u)",
            thread_idx, static_cast<int32_t>(verdict), source, static_cast<uint32_t>(runtime->get_entry_args_source()),
            offset, tensors, scalars, runtime->get_entry_tensor_count(), runtime->get_entry_scalar_count()
        );
        return false;
    }

    const void *base = view.args_base;
    if (base == nullptr) {
        LOG_ERROR("Thread %d: launch entry-args base is null", thread_idx);
        return false;
    }
    const void *payload = static_cast<const unsigned char *>(base) + LAUNCH_ENVELOPE_HEADER_BYTES;
    if (!runtime->adopt_entry_args_from_launch(payload, tensors, scalars)) {
        LOG_ERROR("Thread %d: launch entry-args %u/%u were rejected by the storage", thread_idx, tensors, scalars);
        return false;
    }
    return true;
}

}  // namespace

int32_t
AicpuExecutor::init(Runtime *runtime, EntryArgsPreparation &entry_args_preparation, cpu7::Mode mode, bool confirmed) {
    if (runtime == nullptr) {
        LOG_ERROR("runtime is nullptr");
        init_failed_.store(true, std::memory_order_release);
        return -1;
    }

    // All AICPU threads enter init. The per-core AICore handshake is the
    // dominant preamble cost (serial MMIO, ~217 µs of ~283 µs for 72 cores), so
    // it is parallelized: the leader (tidx 0) does the shared setup, every
    // thread handshakes a disjoint slice of cores, then the leader finishes init
    // after a barrier. Non-leaders spin on init_done_.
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
    const bool is_leader = (tidx == 0);

    // Only this thread adopts the launch arguments. The leader's setup does
    // not access entry-argument storage.
    if (affinity_exec_idx >= 0 && nthreads > 1 && tidx == nthreads - 1 && !runtime->dev.serial_orch_sched) {
        const auto entry_view = get_platform_entry_args(tidx);
        const int32_t callable_id = runtime->get_active_callable_id();
        if (entry_view.source == static_cast<uint32_t>(EntryArgsSource::LaunchEnvelope) && callable_id >= 0 &&
            callable_id < MAX_REGISTERED_CALLABLE_IDS && orch_so_table_[callable_id].handle != nullptr &&
            orch_so_table_[callable_id].func != nullptr) {
            entry_args_preparation =
                adopt_launch_entry_args(runtime, tidx) ? EntryArgsPreparation::Ready : EntryArgsPreparation::Rejected;
        }
    }

    if (is_leader) {
        LOG_INFO("AicpuExecutor: Initializing");
        // The 0 → 1 fixup already applied above; derive scheduler count from it.
        aicpu_thread_num_ = nthreads;
        sched_thread_num_ = nthreads - 1;
        serial_orch_sched_ = runtime->dev.serial_orch_sched;
        cpu7::mode = mode;
        const bool observe = cpu7::requested(mode) && confirmed && nthreads == cpu7::owners + 1 &&
                             runtime->get_worker_count() == cpu7::owners * cpu7::cores_per_owner && !serial_orch_sched_;
        if (observe) cpu7::observer.begin();
        cpu7::eligible.store(observe, std::memory_order_relaxed);
        if (cpu7::instrumented(mode)) {
            cpu7::probe = {};
            cpu7::probe.mode = static_cast<uint64_t>(mode);
            cpu7::probe.topology = confirmed;
        }

        hs_arrived_.store(0, std::memory_order_relaxed);
#if SIMPLER_DFX
        // One leader initializes accounting before handshake/configuration can
        // fail. The completed predecessor owns no producer writes here.
        scope_stats_aicpu_begin_run();
#endif
        if (sched_ctx_.pre_handshake_init(runtime, aicpu_thread_num_, sched_thread_num_, get_platform_regs()) != 0) {
            init_failed_.store(true, std::memory_order_release);
            hs_setup_done_.store(true, std::memory_order_release);
            return -1;
        }
        hs_setup_done_.store(true, std::memory_order_release);
    } else {
        while (!hs_setup_done_.load(std::memory_order_acquire)) {
            if (init_failed_.load(std::memory_order_acquire)) return -1;
        }
        if (init_failed_.load(std::memory_order_acquire)) return -1;
    }

    // The orchestrator (top thread, tidx == nthreads-1) does not dispatch to
    // cores, so it skips the handshake entirely and returns to
    // run() immediately to build the graph — overlapping the schedulers' handshake.
    // Core counts it needs are derived from cores_total_num_ (fixed 1:2 ratio) in
    // run(). The remaining (nthreads-1) threads re-partition ALL cores among
    // themselves, so every core still gets its register window opened.
    const bool decouple_orch = (nthreads > 1) && !serial_orch_sched_;
    const bool is_orchestrator = (tidx == nthreads - 1);
    if (decouple_orch && is_orchestrator) {
        return 0;  // do NOT touch the handshake or hs_arrived_ barrier
    }
    const int32_t hs_nthreads = decouple_orch ? (nthreads - 1) : nthreads;

    // Barrier-free scheduler init (the decoupled default). Each scheduler thread
    // handshakes exactly the clusters it will dispatch to (blocked-layout
    // ownership: cluster ci = {ci, N/3+2ci, N/3+2ci+1}, owned by ci % hs_nthreads)
    // and self-assigns them, then returns straight to run(). With no all-thread
    // barrier a thread starts dispatching to its own cores as soon as they come
    // up, independent of peers still handshaking. hs_nthreads == active_sched_threads_
    // in this branch, so handshake ownership matches assign_own_clusters'.
    if (decouple_orch) {
        sched_ctx_.handshake_owned_clusters(runtime, tidx, hs_nthreads);
        sched_ctx_.assign_own_clusters(runtime, tidx);
#if SIMPLER_DFX
        // Profiling subsystems (pmu/dump/dep) need every core's physical_core_id,
        // so gate their one-time leader init behind a barrier — DFX builds only.
        hs_arrived_.fetch_add(1, std::memory_order_acq_rel);
        if (is_leader) {
            while (hs_arrived_.load(std::memory_order_acquire) < hs_nthreads) {}
            if (sched_ctx_.handshake_failed()) {
                sched_ctx_.abort_and_shutdown(runtime);
                init_failed_.store(true, std::memory_order_release);
                init_done_.store(true, std::memory_order_release);
                return -1;
            }
            sched_ctx_.post_handshake_profiling_init(runtime);
            init_done_.store(true, std::memory_order_release);
        } else {
            while (!init_done_.load(std::memory_order_acquire)) {
                if (init_failed_.load(std::memory_order_acquire)) return -1;
            }
            if (init_failed_.load(std::memory_order_acquire)) return -1;
        }
#else
        // Perf path: a scheduler that sees an invalid core report (its own or a
        // peer's, observed so far) latches completed_ via abort_and_shutdown, which
        // stops any peer still entering dispatch (run()'s is_completed() gate). A
        // peer that already passed that gate is not joined here — its own cores are
        // valid (it handshaked them), and the failure ends in the host device reset
        // that reaps every core, so the residual overlap is bounded and
        // non-corrupting. The completion gate is reset per-run in deinit(), not here.
        if (sched_ctx_.handshake_failed()) {
            sched_ctx_.abort_and_shutdown(runtime);
            init_failed_.store(true, std::memory_order_release);
            return -1;
        }
#endif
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

/**
 * Build this run's graph on the orchestrator thread: resolve the registered
 * orchestration SO for the active callable, (re)create the run's shared-memory
 * and runtime context over the prebuilt arena, call the entry, and hand the
 * submitted task count to the scheduler.
 *
 * Returns 0, or -1 after publishing `runtime_init_ready_` so the scheduler
 * peers stop spinning. `rt` is null on every failure path, which is how those
 * peers know to skip dispatch.
 *
 * A failure returns to run() rather than out of it. The caller's teardown tail
 * is what retires this thread's cores and arrives at the completion gate, and
 * the gate expects every participant: a thread that left run() early would keep
 * it one arrival short forever, so no thread would snapshot the terminal record,
 * destroy the runtime or run deinit(), and on the serial and single-thread
 * partitions — the ones where this thread owns a core slice — its workers would
 * stay blocked on return gates no one opens until the op-execute timeout reaped
 * them, reporting 507018 in place of the failure.
 */
int32_t
AicpuExecutor::run_orchestration(Runtime *runtime, int32_t thread_idx, EntryArgsPreparation entry_args_preparation) {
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
            runtime_init_ready_.store(true, std::memory_order_release);
            return -1;
        }
        if (orch_so_table_[callable_id].handle == nullptr || orch_so_table_[callable_id].func == nullptr) {
            LOG_ERROR(
                "Thread %d: callable_id=%d not registered (no orch SO loaded); register before run", thread_idx,
                callable_id
            );
            runtime_init_ready_.store(true, std::memory_order_release);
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
        uint64_t sm_size = 0;
        {
            AicpuPhaseScope config_validate(AicpuPhase::ConfigValidate);
            OrchSoEntry &entry = orch_so_table_[callable_id];
            p_func = &entry.func;
            p_bind = &entry.bind;
            DeviceOrchestrationConfigFunc *p_config_func = &entry.config_func;

            // Entry values arrive either in the descriptor already or as raw
            // bytes appended to this launch's arguments. Adopt the launch form
            // before anything reads the storage, and only after the offset, the
            // counts and the source agree with the descriptor's own — a payload
            // address formed from unchecked values is what this ordering
            // prevents. Runs before create_from_entry_storage below, and only on
            // the orchestrator thread: the scheduler threads are still waiting
            // on runtime_init_ready_, and nothing else reads these values.
            const auto entry_view = get_platform_entry_args(thread_idx);
            const bool kernel_invocation =
                entry_view.source == static_cast<uint32_t>(EntryArgsSource::KernelInvocation);
            bool args_admitted = entry_args_preparation == EntryArgsPreparation::Ready;
            if (entry_args_preparation == EntryArgsPreparation::NotPrepared) {
                args_admitted = kernel_invocation ? simpler::tmr::admit_kernel_launch_entry(
                                                        *runtime, entry_view, entry.kernel_identity,
                                                        get_platform_run_result_epoch(), &kernel_args_storage_
                                                    ) :
                                                    adopt_launch_entry_args(runtime, thread_idx);
            }
            if (!args_admitted) {
                // Pre-runtime failure, reported by the thread's own return: rt
                // and the SM header do not exist yet, so there is no shared
                // error state to latch. The two statements below are the same
                // pair the arg-count rejection a few lines down already uses,
                // and what follows them is that path's, not new code:
                //
                //   `run` sees a non-zero run_orchestration and withholds this
                //   thread's `normal_path` claim -> the release below frees the
                //   scheduler threads from their runtime_init_ready_ spin ->
                //   each sees `rt` null (file-scope, nulled by every run's gate
                //   cleanup), skips dispatch and withholds its own claim ->
                //   every thread still calls sched_ctx_.shutdown to retire the
                //   cores it owns, then terminal_.record_participant, then
                //   arrives at completion_gate_ -> the last arrival runs
                //   snapshot_run_terminal, where run_terminal_select turns an
                //   incomplete normal path carrying a participant failure into
                //   an Error terminal rather than a success or an undecided
                //   read.
                //
                // Returning out of the entry instead would leave the AICore
                // workers waiting on gates nobody releases until the
                // op-execute timeout.
                runtime_init_ready_.store(true, std::memory_order_release);
                return -1;
            }

            // Build the entry-arg once per run; both the config call below and
            // the orchestration entry (consumed at orch_args_cached_) use it.
            const auto &invocation_args = kernel_invocation ? kernel_args_storage_ : runtime->get_orch_args();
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
                        // The registered SO is fine — these run args are
                        // incompatible with it. Run only consumes the slot
                        // (no reload), so leave the table intact and just
                        // fail this run; unblock scheduler threads first so
                        // they don't spin forever.
                        runtime_init_ready_.store(true, std::memory_order_release);
                        return -1;
                    }
                }
            }

            // sm_handle / rt are bound to *this* run's memory and must be
            // (re)created every run, regardless of whether the SO itself was
            // reused above.
            sm_ptr = runtime->get_gm_sm_ptr();
        }

        // Prebuilt-arena fast path. Host uploads the runtime arena image
        // on cache miss; cache hits reuse the resident device arena. AICPU
        // re-wires arena-internal pointers to device addresses below.
        {
            AicpuPhaseScope arena_wire(AicpuPhase::ArenaWire);
            void *prebuilt_arena = runtime->get_prebuilt_arena_base();
            size_t off_runtime = runtime->get_prebuilt_runtime_offset();
            if (prebuilt_arena == nullptr) {
                LOG_ERROR("Thread %d: prebuilt_arena_base is null", thread_idx);
                runtime_init_ready_.store(true, std::memory_order_release);
                return -1;
            }
            runtime_arena_.attach(prebuilt_arena, DeviceArena::kDefaultBaseAlign);
            rt = reinterpret_cast<RuntimeContext *>(static_cast<char *>(prebuilt_arena) + off_runtime);

            // Wire every arena-internal pointer field (host wrote host-mirror
            // addresses; we overwrite them with device addresses).
            runtime_wire_arena_pointers(runtime_arena_, rt->prebuilt_layout, rt);
            sm_size = rt->prebuilt_layout.prepared.sm_bytes;
        }

        // Reset SM state. setup_pointers + init_header_per_ring restore
        // ring flow-control counters, layout metadata, and error flags.
        {
            AicpuPhaseScope sm_reset(AicpuPhase::SmReset);
            memset(rt->sm_handle, 0, sizeof(*rt->sm_handle));
            if (!rt->sm_handle->init_prepared(
                    sm_ptr, sm_size, rt->prebuilt_layout.sizing.task_window_sizes,
                    rt->prebuilt_layout.sizing.heap_sizes, rt->prebuilt_layout.prepared
                )) {
                LOG_ERROR("Thread %d: sm_handle->init_prepared failed", thread_idx);
                rt = nullptr;
                runtime_init_ready_.store(true, std::memory_order_release);
                return -1;
            }
            if (!runtime_reset_for_reuse_prepared(rt->prebuilt_layout, rt)) {
                LOG_ERROR("Thread %d: runtime_reset_for_reuse failed", thread_idx);
                rt = nullptr;
                runtime_init_ready_.store(true, std::memory_order_release);
                return -1;
            }

            // AICore completion mailbox lives in the pooled arena, so its
            // head/tail/seq survive across runs and stay monotonic. We do
            // NOT zero entries[] (256 KB): try_pop only reads a slot whose
            // seq matches the exact current ticket, and a producer writes
            // all payload before release-storing seq, so a prior run's stale
            // seq can never false-match a fresh ticket. The only per-boot
            // need is to discard any messages an error-aborted prior run
            // left undrained (head > tail) so the new consumer starts empty;
            // single-threaded here (no producers yet), tail := head does it.
            rt->aicore_mailbox->tail.store(
                rt->aicore_mailbox->head.load(std::memory_order_acquire), std::memory_order_release
            );

            // Fill ops / core counts (host can't resolve s_runtime_ops's
            // device address nor know the SchedulerContext's core fan-out).
            // aic_count()/aiv_count() carry the handshake-derived cluster
            // count: cores_total_num_/3 on the fixed 1:2 blocked layout, or
            // the core-type-classified count post_handshake_init produces on
            // the serial path.
            runtime_finalize_after_wire(rt, sched_ctx_.aic_count(), sched_ctx_.aiv_count());
#if SIMPLER_DFX
            rt->orchestrator.chip_swimlane_level = get_chip_swimlane_level();
            {
                auto &orch = rt->orchestrator;
                for (int r = 0; r < CHIP_MAX_RING_DEPTH; r++) {
                    auto &alloc = orch.rings[r].task_allocator;
                    scope_stats_set_ring_capacity(
                        r, alloc.window_size(), alloc.heap_capacity(), rt->prebuilt_layout.sizing.dep_pool_capacities[r]
                    );
                }
                scope_stats_set_tensormap_capacity(orch.tensor_map.pool_capacity());
            }
#endif

            // Wire scheduler context to the newly created RuntimeContext before
            // releasing scheduler threads from runtime_init_ready_.
            sched_ctx_.bind_runtime(rt);
        }

        runtime_init_ready_.store(true, std::memory_order_release);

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
        rt_scope_begin(rt);
        (*p_func)(orch_args_cached_);
        rt_scope_end(rt);

#if SIMPLER_DFX
        // Flush the (potentially partially-filled) DepGenBuffer so the host
        // collector can pick it up before this orchestrator thread joins.
        if (is_dep_gen_enabled()) {
            dep_gen_aicpu_flush();
        }
        // Push the partially-filled scope_stats buffer so the host gets the
        // final scope_end records. Idempotent / no-op when disabled.
        scope_stats_aicpu_flush_buffers();
        // After the flushes above, which are the last records either producer
        // can publish, so each settles counters nothing will change again. The
        // identity goes last, so a run killed between the two leaves an entry
        // attributed to nobody rather than to this run.
        if (is_dep_gen_enabled()) {
            dep_gen_aicpu_close_run();
        }
        scope_stats_aicpu_close_run();
#endif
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
int32_t AicpuExecutor::run(Runtime *runtime, EntryArgsPreparation entry_args_preparation) {
    int32_t affinity_exec_idx = platform_aicpu_affinity_thread_idx();
    int32_t thread_idx = (affinity_exec_idx >= 0) ? affinity_exec_idx : (thread_idx_++);
    if (thread_idx < 0 || thread_idx >= aicpu_thread_num_ || thread_idx >= MAX_AICPU_THREADS) {
        LOG_ERROR(
            "Thread index %d out of bounds (active=%d max=%d exec_idx=%d)", thread_idx, aicpu_thread_num_,
            MAX_AICPU_THREADS, affinity_exec_idx
        );
        // Reachable before the orchestrator split: this thread may be the
        // would-be orchestrator, so release the scheduler threads waiting on
        // runtime_init_ready_ (run_orchestration is the only other publisher).
        runtime_init_ready_.store(true, std::memory_order_release);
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
    if (thread_idx >= sched_thread_num_) {
        run_rc = run_orchestration(runtime, thread_idx, entry_args_preparation);
        if (cpu7::instrumented(cpu7::mode)) cpu7::probe.orch_end = get_sys_cnt_aicpu();
        if (run_rc == 0 && cpu7::eligible.load(std::memory_order_relaxed) && !sched_ctx_.is_completed()) {
            const auto generation = cpu7::observer.generation();
            if (cpu7::instrumented(cpu7::mode)) {
                auto &p = cpu7::probe;
                cpu7::observer.observe<true>(
                    generation, cpu7::mode, reg_load_acquire, get_sys_cnt_aicpu, p.open, p.quiet, p.helper_reads,
                    p.changes
                );
            } else {
                uint64_t unused{};
                cpu7::observer.observe<false>(
                    generation, cpu7::mode, reg_load_acquire, get_sys_cnt_aicpu, unused, unused, unused, unused
                );
            }
        }
        if (run_rc != 0) {
            // This thread submitted nothing the scheduler could run, so it has
            // no normal path to vouch for; its return carries the failure.
            normal_path = false;
        }
    }

    // Scheduler thread (orchestrator thread skips dispatch and exits after orchestration)
    if (!sched_ctx_.is_completed() && thread_idx < sched_thread_num_) {
        // Device orchestration: wait for the primary orchestrator to initialize the SM header
        while (!runtime_init_ready_.load(std::memory_order_acquire)) {
            SPIN_WAIT_HINT();
        }
        if (rt == nullptr) {
            LOG_ERROR("Thread %d: rt is null after orchestrator error, skipping dispatch", thread_idx);
            // This thread retires its cores below but never dispatched, so it
            // has no outcome to contribute and cannot vouch for a normal path.
            // Its own return stays 0: the orchestrator that left rt null is the
            // one that reports the failure.
            normal_path = false;
        } else {
            sched_ctx_.bind_runtime(rt);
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

    // This thread has stopped dispatching, so it can retire the cores it owns
    // without waiting for its peers. Retirement stays ahead of the completion
    // gate below because that gate is a last-one-out latch, not a barrier: it
    // opens on the arrival that completes the round, so every participant has
    // to reach it — which is why a failed run_orchestration reports back here
    // instead of returning out of run(). A worker whose gate was never released
    // would spin until the op-execute timeout.
    // platform_retire_aicore_group claims per core, so a concurrent
    // emergency_shutdown sweep and this call retire each core exactly once.
    cpu7::close();
    int32_t shutdown_rc = sched_ctx_.shutdown(thread_idx, runtime);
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

    LOG_INFO("Thread %d: Completed", thread_idx);

    completion_gate_.arrive_and_finalize_if_last(aicpu_thread_num_, [&] {
        // Every other participant's writes are visible here — the gate's
        // arrival is acq_rel and this is the thread that closed it — and
        // nothing has torn the runtime down yet, so this is the one point where
        // the run's final state can be read. Deciding the record here and
        // committing it after teardown is what keeps a teardown fault from
        // landing behind an already-published success.
        if (cpu7::instrumented(cpu7::mode)) {
            auto &p = cpu7::probe;
            p.epoch = get_platform_run_result_epoch();
#ifdef SIMPLER_CPU7_TEST_TOPOLOGY
            std::fprintf(
                stderr, "cpu7 mode=%llu orch=%llu open=%llu quiet=%llu helper=%llu owners=%llu,%llu,%llu\n",
                static_cast<unsigned long long>(p.mode), static_cast<unsigned long long>(p.orch_end),
                static_cast<unsigned long long>(p.open), static_cast<unsigned long long>(p.quiet),
                static_cast<unsigned long long>(p.helper_reads), static_cast<unsigned long long>(p.owner_reads[0]),
                static_cast<unsigned long long>(p.owner_reads[1]), static_cast<unsigned long long>(p.owner_reads[2])
            );
#else
            if (auto base = get_platform_phase_base()) {
                auto *target = reinterpret_cast<cpu7::Probe *>(base + cpu7::probe_offset);
                std::memcpy(target, &p, sizeof(p));
                cache_flush_range(target, sizeof(p));
            }
#endif
        }
        snapshot_run_terminal(runtime);
        aicpu_publish_task_timing_tail_usage(aicpu_thread_num_);
        // Destroy the runtime context. sm_handle / rt are recreated every run so we
        // always tear them down here, but we keep the per-cid orch SO entries
        // alive — they are loaded once by register_callable and consumed by
        // every subsequent run.
        if (rt != nullptr) {
            // Clear g_current_runtime in this DSO and in the orchestration SO before destroying rt.
            const int32_t callable_id = runtime->get_active_callable_id();
            framework_bind_runtime(nullptr);
            if (callable_id >= 0 && callable_id < MAX_REGISTERED_CALLABLE_IDS) {
                DeviceOrchestrationBindRuntimeFunc bind = orch_so_table_[callable_id].bind;
                if (bind != nullptr) {
                    bind(nullptr);
                }
            }
            runtime_destroy(rt, runtime_arena_);
            rt = nullptr;
        }
    });

    return run_rc;
}

void AicpuExecutor::snapshot_run_terminal(Runtime *runtime) {
    // The shared header outranks a participant's own return: a thread can
    // finish with a zero return while the state it wrote — a scheduler timeout
    // latched beside a non-negative completed count — is the run's failure.
    terminal_.record_participant(0, sched_ctx_.retirement_error());
    auto *header = runtime != nullptr ? static_cast<SharedMemoryHeader *>(runtime->get_gm_sm_ptr()) : nullptr;
    const int32_t orch_error = header != nullptr ? header->orch_error_code.load(std::memory_order_acquire) : 0;
    const int32_t sched_error = header != nullptr ? header->sched_error_code.load(std::memory_order_acquire) : 0;
    const int32_t header_status = runtime_status_from_error_codes(orch_error, sched_error);
    // An earlier orchestration failure can outrank a later async failure.
    // Drain either channel's known records without changing the primary error.
    if (orch_error == SIMPLER_ERROR_PEER_RUN_FAILED || sched_error == SIMPLER_ERROR_PEER_RUN_FAILED ||
        is_kernel_error(orch_error) || is_async_tracking_error(orch_error) || is_kernel_error(sched_error) ||
        is_async_tracking_error(sched_error)) {
        KernelErrorCleanup cleanup{};
        sched_ctx_.drain_cancelled_run(platform_aicore_exit_deadline(), cleanup);
        LOG_ERROR(
            "kernel retirement: core_error=%d async_error=%d cores=%u/%u drained=%u complete=%u "
            "primary_code=%d source=%u core=%d task=0x%llx",
            cleanup.core_error, cleanup.async_error, cleanup.released_cores, cleanup.expected_cores,
            cleanup.drained_conditions, cleanup.complete, -header_status, cleanup.source, cleanup.core,
            static_cast<unsigned long long>(cleanup.task_token)
        );
    }
    const bool normal_path = normal_path_claims_.load(std::memory_order_acquire) == aicpu_thread_num_;
    const RunTerminalSelection selection = run_terminal_select(normal_path, header_status, terminal_);

    const uint8_t *payload = nullptr;
    size_t payload_bytes = 0;
    if (selection.verdict == DeviceRunVerdict::Error && runtime != nullptr) {
        void *sm = runtime->get_gm_sm_ptr();
        if (sm != nullptr) {
            // The header is reset by whichever run occupies the arena next, so
            // the scene is copied out of it here rather than read in place.
            payload = reinterpret_cast<const uint8_t *>(sm) + SHARED_MEMORY_ERROR_TAIL_OFFSET;
            payload_bytes = SHARED_MEMORY_ERROR_TAIL_BYTES;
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
    completion_gate_.reset();
    runtime_init_ready_.store(false, std::memory_order_release);
    terminal_.reset();
    normal_path_claims_.store(0, std::memory_order_release);
    aicpu_thread_num_ = 0;
    sched_thread_num_ = 0;
    serial_orch_sched_ = false;
    init_done_.store(false, std::memory_order_release);
    init_failed_.store(false, std::memory_order_release);
    hs_setup_done_.store(false, std::memory_order_release);
    hs_arrived_.store(0, std::memory_order_release);
    hs_thread_seq_.store(0, std::memory_order_release);
    thread_idx_.store(0, std::memory_order_release);
}

void AicpuExecutor::deinit(Runtime *runtime) {
    // 1. Invalidate AICPU cache for the device-copied Runtime range (`dev`).
    //    Next round's Host DMA (rtMemcpy) writes fresh bytes to HBM but
    //    bypasses this cache. Invalidating now ensures next round reads from
    //    HBM. `dev` is the device descriptor: it spans more than the uploaded
    //    prefix, because the gate tail inside it is device-written and still
    //    needs this maintenance.
    const PlatformEntryArgs view = get_platform_entry_args(platform_aicpu_affinity_thread_idx());
    simpler::tmr::clean_entry_runtime(*runtime, view, terminal_publisher_.snapshot_is_ok(), cache_invalidate_range);

    sched_ctx_.deinit();

    orch_args_cached_.reset();
    kernel_args_storage_.clear();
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
    g_aicpu_executor.orch_so_table_[args->active_callable_id].kernel_identity = {
        args->active_callable_id, args->residency_generation, args->tensor_count, args->scalar_count
    };
    return 0;
}

/**
 * aicpu_execute - Main AICPU kernel execution entry point
 *
 * This is called by DynTileFwkBackendKernelServer in kernel.cpp.
 * Orchestrates the complete task runtime execution:
 * 1. Initialize executor: all threads enter init(), which handshakes the cores
 *    in parallel and barriers internally until init is complete (or a thread
 *    failed); its return value is authoritative on every thread.
 * 2. Execute tasks on managed cores
 * 3. Cleanup when last thread finishes
 *
 * @param runtime Pointer to Runtime structure
 * @return 0 on success, non-zero on error
 */
int32_t aicpu_execute_with_observer(Runtime *runtime, cpu7::Mode mode, bool confirmed) {
    if (runtime == nullptr) {
        LOG_ERROR("%s", "Invalid argument: null Runtime pointer");
        return -1;
    }

    LOG_INFO("%s", "aicpu_execute: Starting AICPU kernel execution");

    // Each phase is bracketed by its own scope so the start/end boundaries are
    // visible and an early `return` still records the end via the guard dtor.
    // rc / runtime_rc are declared out here because they outlive their phase.
    // The preparation result belongs to this invocation, including failed init.
    EntryArgsPreparation entry_args_preparation = EntryArgsPreparation::NotPrepared;
    {
        AicpuPhaseScope preamble(AicpuPhase::Preamble);
        // init() barriers every thread internally until init is complete on the
        // leader (or a thread failed), then returns the status — so a non-zero
        // return is authoritative on all threads and no extra spin is needed.
        if (g_aicpu_executor.init(runtime, entry_args_preparation, mode, confirmed) != 0) {
            LOG_ERROR("%s", "aicpu_execute: Initialization failed, aborting execution");
            return -1;
        }
    }

    int32_t rc = 0;
    {
        AicpuPhaseScope graph_build(AicpuPhase::GraphBuild);
        rc = g_aicpu_executor.run(runtime, entry_args_preparation);
    }
    if (rc != 0) {
        LOG_ERROR("aicpu_execute: Thread execution failed with rc=%d", rc);
    }

    // PostOrch measures only the real teardown (deinit), and only on the last
    // thread to finish. Stamping it on every thread would let an orchestrator
    // thread that finished early (it submits then returns while the scheduler
    // threads are still draining) open the window at its early exit, so the
    // cross-thread max(end)-min(start) reduction would absorb the orch-waits-for-
    // sched overlap into post_orch — inflating it well past the actual teardown.
    // read_runtime_status is two atomic loads every thread needs, so it
    // stays outside the scope.
    int32_t runtime_rc = read_runtime_status(runtime);
    // The finalizer publishes cleanup eligibility only after runtime
    // destruction, so exactly one thread reaches teardown and it observes
    // everything the finalizer wrote — including the terminal record it then
    // commits. Committing after the phase scope closes keeps the record behind
    // the last work of this run that the host can still be told about.
    if (g_aicpu_executor.completion_gate_.claim_cleanup()) {
        {
            AicpuPhaseScope post_orch(AicpuPhase::PostOrch);
            LOG_INFO("aicpu_execute: Last thread finished, cleaning up");
            g_aicpu_executor.deinit(runtime);
        }
        g_aicpu_executor.handoff_run_terminal();
    }

    if (runtime_rc != 0) {
        LOG_ERROR("aicpu_execute: simpler runtime failed with rc=%d", runtime_rc);
        return runtime_rc;
    }

    if (rc != 0) {
        return rc;
    }

    LOG_INFO("%s", "aicpu_execute: Kernel execution completed successfully");
    return 0;
}

extern "C" int32_t aicpu_execute(Runtime *runtime) {
#ifdef SIMPLER_CPU7_TEST_TOPOLOGY
    const char *arg = std::getenv("SIMPLER_CPU7_TEST_MODE");
    const int mode = arg ? std::atoi(arg) : 0;
    if (mode < 0 || mode > 5) return -1;
    return aicpu_execute_with_observer(runtime, static_cast<cpu7::Mode>(mode), true);
#else
    return aicpu_execute_with_observer(runtime, cpu7::Mode::Off, false);
#endif
}
