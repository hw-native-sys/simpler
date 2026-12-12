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
 * SimDeviceRunnerBase — shared base class for sim DeviceRunners (a2a3 + a5).
 *
 * Mirrors the onboard DeviceRunnerBase pattern: shared lifecycle / callable
 * registry / arena / tensor-copy methods live here once; per-arch DeviceRunner
 * subclasses (in src/{a2a3,a5}/platform/sim/host/) implement the arch-specific
 * enqueue/poll/drain / finalize / init_* / ensure_binaries_loaded path with
 * their own dlsym'd function-pointer table.
 *
 * Polymorphism keeps the c_api shared glue (c_api_shared.cpp) arch-agnostic —
 * it works through SimDeviceRunnerBase* and dispatches the execution lifecycle,
 * finalize(), and set_dep_gen_enabled() through virtuals.
 */

#pragma once
#include "host/aligned_image_storage.h"

#include <dlfcn.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "runtime_c_api.h"
#include "native_run_execution.h"
#include "run_resource_arena.h"

#include "callable.h"
#include "call_config.h"
#include "prepare_callable_common.h"
#include "utils/device_arena.h"
#include "utils/retained_scheduler_storage.h"
#include "common/kernel_args.h"
#include "common/device_phase.h"
#include "common/device_run_result.h"
#include "common/native_invocation_evidence.h"
#include "common/chip_swimlane_profiling.h"
#include "common/dma_workspace.h"
#include "common/platform_config.h"
#include "common/unified_log.h"
#include "platform_comm/comm.h"
#include "host/execution_mode_latch.h"
#include "host/dfx_execution_coordinator.h"
#include "host/caller_device_buffers.h"
#include "host/memory_allocator.h"
#include "host/chip_swimlane_collector.h"
#include "host/diagnostic_credit_signal.h"
#include "host/dfx_run_config.h"
#include "host/host_phase_records.h"
#include "host/host_phase_run_state.h"
#include "host/run_resource_slots.h"
#include "host/args_dump_collector.h"
#include "host/host_graph_exporter.h"
#include "host/pmu_collector.h"
#include "host/scope_stats_collector.h"
#include "runtime.h"

enum class SchedulerStorageKind;
struct HostApi;  // common/host_api.h — fwd-declared to keep task_interface headers out

// Width sim resolves the CallConfig "auto" sentinel to, deliberately below
// PLATFORM_MAX_BLOCKDIM (24 on a2a3, 36 on a5). The simulator runs one OS
// thread per AICore, so taking the whole modelled chip would be 72-108 threads
// per case; under xdist that is several hundred threads for no added coverage.
// CallConfig exposes no block_dim knob, so this is what a sim run takes.
// Onboard is unaffected — it auto-resolves from the real per-stream core
// limits.
constexpr int SIM_AUTO_BLOCKDIM = 8;

class SimDeviceRunnerBase {
public:
    SimDeviceRunnerBase() {
        commit_run_resources(kDefaultRunResourceSets, build_run_resources(kDefaultRunResourceSets));
    }

    /**
     * Size every per-run resource to the count of run-resource sets this
     * context was granted.
     *
     * The grant is the worker's, not this module's: the module declares what it
     * supports, and the worker decides how much of that this context uses. It
     * arrives once, before any run can name a set. Refused once an arena bank
     * is committed, because a run's lease names its set by index.
     */
    bool set_run_resource_grant(size_t granted);

    /** How many run-resource sets this runner currently holds. */
    size_t run_resource_grant() const { return granted_run_resource_sets_; }

    uint64_t arena_bank_gm_heap_base(uint32_t bank_id) const;

    /**
     * Retained temporary-buffer address held for one pipeline slot, or 0 while
     * that slot holds none. Two slots that have both staged arguments hold
     * distinct buffers; tests read this to prove the split is real.
     */
    uint64_t retained_temp_addr(uint32_t slot_id) const;

    // Public virtual dtor so c_api_shared can `delete` a SimDeviceRunnerBase *
    // (destroy_device_context entrypoint).
    virtual ~SimDeviceRunnerBase() = default;

    // Unspecified runners cannot admit a fixed-family kernel image.
    virtual const char *cpu_sim_target_family() const { return nullptr; }

    // --- Pure / no-op virtuals dispatched from the shared c_api glue ----
    struct PreparedExecution {
        PreparedExecution(
            const NativeRunIdentity &identity_in, Runtime &runtime_in, const CallConfig &config_in,
            uint32_t pipeline_slot_in
        ) :
            identity(identity_in),
            runtime(&runtime_in),
            config(config_in),
            dfx(DfxRunConfig::from(config_in)),
            scope_stats_capacity(runtime_in.scope_stats_capacity()),
            pipeline_slot(pipeline_slot_in) {
            // Device publication and host export share one resolved selection.
            runtime_in.dev.pmu_event_type = dfx.pmu_enabled ? static_cast<uint32_t>(dfx.pmu_event_type) : 0;
        }
        virtual ~PreparedExecution() = default;
        PreparedExecution(const PreparedExecution &) = delete;
        PreparedExecution &operator=(const PreparedExecution &) = delete;
        PreparedExecution(PreparedExecution &&other) noexcept :
            identity(other.identity),
            runtime(std::exchange(other.runtime, nullptr)),
            config(other.config),
            dfx(std::move(other.dfx)),
            scope_stats_capacity(other.scope_stats_capacity),
            pipeline_slot(other.pipeline_slot),
            num_aicore(other.num_aicore),
            launch_aicpu_num(other.launch_aicpu_num),
            dfx_recording_key(other.dfx_recording_key),
            artifact_identity(other.artifact_identity) {}
        PreparedExecution &operator=(PreparedExecution &&) = delete;

        NativeRunIdentity identity{};
        Runtime *runtime{nullptr};
        CallConfig config{};
        /**
         * This run's diagnostics configuration, resolved from its own config.
         *
         * Every phase of the run reads its DFX configuration from here rather
         * than from the runner's members, so that one run answers for its whole
         * lifetime from a single value. A simulated device context takes the
         * execution claim in simpler_prepare_run and therefore never prepares a
         * successor against a live predecessor, so unlike onboard this carries
         * no correctness weight here — it keeps the two runner shapes the same.
         */
        DfxRunConfig dfx{};
        simpler::dfx::scope_stats_runs::CapacityMetadata scope_stats_capacity;
        uint32_t pipeline_slot{UINT32_MAX};
        int num_aicore{0};
        int launch_aicpu_num{0};
        uint64_t dfx_recording_key{0};
        /**
         * This run's whole published identity, copied from its descriptor.
         *
         * `identity` above is what later phase calls address the run by and has
         * no field for `run_id`; a diagnostic artifact needs that plus the
         * submitting Worker's provenance to be attributed to its submission. An
         * all-zero `owner_instance_id` means the caller stated none.
         */
        NativeRunArtifactIdentity artifact_identity{};
    };

    struct ActiveExecution {
        explicit ActiveExecution(std::unique_ptr<PreparedExecution> prepared_in, LaunchProgress progress_in) noexcept :
            prepared(std::move(prepared_in)),
            progress(progress_in) {}
        ActiveExecution(const ActiveExecution &) = delete;
        ActiveExecution &operator=(const ActiveExecution &) = delete;
        ActiveExecution(ActiveExecution &&) noexcept = default;
        ActiveExecution &operator=(ActiveExecution &&) noexcept = default;
        std::unique_ptr<PreparedExecution> prepared;
        LaunchProgress progress{LaunchProgress::NotStarted};
    };

    struct LaunchOutcome {
        int rc{-1};
        LaunchProgress progress{LaunchProgress::NotStarted};
        std::unique_ptr<PreparedExecution> prepared{};
        std::unique_ptr<ActiveExecution> active{};
        LaunchReceipt receipt{};

        bool poisoned() const { return progress == LaunchProgress::Partial; }
    };
    /** Submit a Runtime and retain all state needed to query and drain it. */
    virtual int prepare_execution(
        Runtime &runtime, const CallConfig &config, uint32_t pipeline_slot, const NativeRunIdentity &identity,
        std::unique_ptr<PreparedExecution> *prepared
    ) = 0;
    /**
     * Allocate the active owner before entering the backend. An escaping backend
     * exception returns Partial with that same prepared state still owned; only
     * an explicit NotStarted result returns it for rollback.
     */
    LaunchOutcome launch_execution(std::unique_ptr<PreparedExecution> prepared, LaunchPermit permit) noexcept;
    virtual void abandon_prepared_execution(PreparedExecution &prepared) noexcept = 0;
    /** Return one of the SIMPLER_NATIVE_RUN_POLL_* values without waiting. */
    virtual int poll_execution(const ActiveExecution &active) = 0;
    /**
     * Wait for completion, publish DFX, and release per-run resources.
     *
     * Returns the device result and this run's diagnostics result separately;
     * see `DrainOutcome`.
     */
    virtual DrainOutcome drain_execution(ActiveExecution &active) = 0;
    virtual int finalize() = 0;

    /**
     * Cross-run retention for the DepGen collector, which lives on the arch
     * `DeviceRunner` rather than on this base.
     *
     * The base owns the latch, the flush and the teardown, so it reaches that
     * collector through these. Defaults are no-ops, so a runner without a
     * DepGen collector inherits today's behaviour and a runtime that captures
     * its graph on the host is unaffected.
     */
    virtual void configure_dep_gen_retention(bool /*enabled*/, std::size_t /*budget_bytes*/) {}
    virtual bool dep_gen_retains_runs() const { return false; }
    /**
     * Admit this run before anything is submitted. Non-zero fails the launch.
     *
     * A refusal here has to give back what the other collectors already
     * admitted, or their export slots stay occupied by a run that never
     * reaches a boundary.
     */
    virtual int admit_dep_gen_run(
        const DfxRunConfig & /*dfx*/, uint64_t /*run_epoch*/, simpler::dfx::runs::AdmissionRefusal * /*why*/ = nullptr
    ) {
        return 0;
    }
    /**
     * Whether this run could be admitted to dep_gen's joined path right now.
     *
     * The dep_gen collector lives on the arch runner, so its half of the
     * all-or-nothing admission is asked through here. False where the runtime
     * has no device producer at all, which is also the default for a runner
     * that owns no dep_gen collector.
     */
    virtual bool dep_gen_can_admit_joined_run(uint64_t /*run_epoch*/) const { return false; }
    /** Resolve this run's dep_gen terminal bank, 0 when it holds none. */
    virtual uint64_t dep_gen_run_terminal_bank(uint64_t /*run_epoch*/) const { return 0; }
    /** Release an admitted run whose launch submitted nothing. */
    virtual void withdraw_dep_gen_run(uint64_t /*run_epoch*/) noexcept {}
    virtual bool dep_gen_flush_retained(int /*timeout_ms*/, std::string * /*error*/) { return true; }
    virtual void dep_gen_finish_retained() {}

    /**
     * Hand this thread's finished host-built dependency graph to the exporter.
     *
     * Called from `prepare`, on the thread that ran the orchestration, at the
     * point that thread used to serialize and write the file. With retention
     * off, or for a runtime that captures its graph on the device, this is inert
     * and the caller writes synchronously as before.
     *
     * Reports whether a graph that should have been published was. A failure is
     * sticky until a flush reports it and never changes the run's result.
     */
    bool seal_host_dep_gen_graph(const DfxRunConfig &dfx) noexcept;
    bool host_graph_retains_runs() const { return host_graph_exporter_.retains_runs(); }

    /** Reserve the runner's single active native execution through finalize. */
    bool try_acquire_native_run(const void *owner, const NativeRunIdentity &identity, LaunchPermit *permit);

    /**
     * Re-issue the launch permit for a claim this owner already holds.
     *
     * Only for a launch that proved it submitted nothing and is being left
     * retryable: `launch_execution` consumes the permit by value, and this
     * runner keeps its execution claim from prepare through finalize, so
     * `try_acquire_native_run` cannot mint a second one — its compare-exchange
     * expects an unclaimed slot and this owner is the claimant.
     *
     * Refuses unless `owner` is the current claimant, so it cannot hand a
     * permit to a caller that does not own the run.
     */
    bool reissue_launch_permit(const void *owner, const NativeRunIdentity &identity, LaunchPermit *permit);
    void release_native_run(const void *owner);
    bool native_run_active() const;
    bool native_runs_outstanding() const;
    void retain_run_result(uint32_t pipeline_slot, uint64_t run_epoch);
    void release_run_result(uint64_t run_epoch);
    DeviceRunTerminal device_run_terminal(uint32_t pipeline_slot, uint64_t run_epoch) const;
    /** Cleanup-only terminal storage keeps this context alive for close retry. */
    virtual bool terminal_backing_retained() const {
        return dump_collector_.terminal_backing_retained() || pmu_collector_.terminal_backing_retained() ||
               scope_stats_collector_.terminal_backing_retained();
    }

    bool native_run_owned_by(const void *owner) const;
    bool can_accept_run() const { return !launch_poisoned_.load(std::memory_order_acquire); }
    void poison_launch() noexcept { launch_poisoned_.store(true, std::memory_order_release); }

    // --- Shared methods --------------------------------------------------

    int setup_static_arena(
        RegionBanks banks, size_t gm_heap_size, size_t gm_sm_size, size_t runtime_arena_size, bool fixed_heap = false
    );
    int setup_static_arena(uint32_t arena_bank, size_t gm_heap_size, size_t gm_sm_size, size_t runtime_arena_size) {
        return setup_static_arena(
            RegionBanks{arena_bank, arena_bank, arena_bank}, gm_heap_size, gm_sm_size, runtime_arena_size
        );
    }

    void *acquire_pooled_gm_heap(uint32_t arena_bank);
    void *acquire_pooled_gm_sm(uint32_t arena_bank);
    void *acquire_pooled_runtime_arena(uint32_t arena_bank);
    bool lookup_prebuilt_runtime_arena_cache(
        uint32_t arena_bank, uint64_t hash, const void *key_data, size_t key_size, void **gm_heap_base, void **sm_base,
        void **runtime_arena_base, size_t *runtime_off, const void **image_data, size_t *image_size
    ) const;
    void mark_prebuilt_runtime_arena_cached(
        uint32_t arena_bank, uint64_t hash, const void *key_data, size_t key_size, void *gm_heap_base, void *sm_base,
        void *runtime_arena_base, size_t runtime_off, const void *image_data, size_t image_size
    );

    /**
     * Spawn a device-simulation thread bound to this runner's device.
     *
     * `name` is applied to the thread itself (Linux only, truncated to the
     * kernel's 15-character limit); an empty name leaves the thread unnamed.
     * A sim run holds one thread per simulated AICore plus one per AICPU, so
     * over a hundred of them share this factory — without a name every one
     * reports as the host process's own `comm` and a crash dump cannot say
     * which tier faulted.
     *
     * Returns only after binding succeeds. Failure joins the child without
     * invoking fn and throws std::system_error; an unattached runner is rejected.
     */
    std::thread create_thread(std::function<void()> fn, std::string name = {});
    int attach_current_thread(int device_id);

    void *allocate_tensor(size_t bytes);
    /** Total device memory (bytes) currently committed by this runner's MemoryAllocator. */
    size_t committed_device_memory() const { return mem_alloc_.committed_bytes(); }
    void free_tensor(void *dev_ptr);
    int copy_to_device(void *dev_ptr, const void *host_ptr, size_t bytes);
    int copy_from_device(void *host_ptr, const void *dev_ptr, size_t bytes);

    /**
     * Allocate for a caller and record the allocation as theirs; release it unless a run may still
     * be using it. Same contract as the onboard runner's pair — see
     * host/caller_device_buffers.h. A run's arguments may name only what a caller minted, so this
     * runner's own regions keep going through `allocate_tensor` and stay unrecorded.
     */
    void *allocate_caller_buffer(size_t bytes);
    int free_caller_buffer(void *dev_ptr);

    bool borrow_caller_buffers(uint64_t identity, const CallerDeviceBuffers::Span *spans, size_t count);
    void release_caller_buffers(uint64_t identity, bool keep);

    bool register_domain_buffer_owner(
        uint64_t session, uint64_t allocation, const CallerDeviceBuffers::Span *spans, std::size_t count
    ) {
        return caller_device_buffers_.register_domain_owner(session, allocation, spans, count);
    }

    bool has_domain_buffer_owner(uint64_t session, uint64_t allocation) const {
        return caller_device_buffers_.has_domain_owner(session, allocation);
    }

    CallerDeviceBuffers::DomainReleaseStartStatus start_domain_session_release(uint64_t session) {
        return caller_device_buffers_.start_domain_session_release(session);
    }

    bool begin_domain_session_release(uint64_t session) {
        return caller_device_buffers_.begin_domain_session_release(session);
    }

    bool finish_domain_session_release(uint64_t session, int outcome) {
        if (outcome == SIMPLER_DOMAIN_RELEASE_DEFERRED)
            return caller_device_buffers_.defer_domain_session_release(session);
        if (outcome != SIMPLER_DOMAIN_RELEASE_CONFIRMED && outcome != SIMPLER_DOMAIN_RELEASE_UNCONFIRMED) return false;
        return caller_device_buffers_.finish_domain_session_release(
            session, outcome == SIMPLER_DOMAIN_RELEASE_CONFIRMED
        );
    }

    CallerDeviceBuffers::DomainReleaseStartStatus start_domain_buffer_release(uint64_t session, uint64_t allocation) {
        return caller_device_buffers_.start_domain_release(session, allocation);
    }

    bool begin_domain_buffer_release(uint64_t session, uint64_t allocation) {
        return caller_device_buffers_.begin_domain_release(session, allocation);
    }

    bool finish_domain_buffer_release(uint64_t session, uint64_t allocation, int outcome) {
        if (outcome == SIMPLER_DOMAIN_RELEASE_DEFERRED)
            return caller_device_buffers_.defer_domain_release(session, allocation);
        if (outcome == SIMPLER_DOMAIN_RELEASE_CONFIRMED)
            return caller_device_buffers_.finish_domain_release(session, allocation);
        if (outcome == SIMPLER_DOMAIN_RELEASE_UNCONFIRMED)
            return caller_device_buffers_.mark_domain_release_unconfirmed(session, allocation);
        return false;
    }
    /**
     * Declare which caller allocations `identity` produces; see host/caller_device_buffers.h.
     *
     * @return false when the statement could not be recorded, which the declaring run's bind has
     *         to treat as its own failure: an undeclared producer reads as no producer.
     */
    [[nodiscard]] bool declare_caller_buffer_writes(
        uint64_t identity, const CallerDeviceBuffers::Span *spans, size_t count, size_t *unresolved_out = nullptr
    ) {
        return caller_device_buffers_.declare_writes(identity, spans, count, unresolved_out);
    }

    /** Whether `[addr, addr + bytes)` has no readable content for `identity` yet. */
    bool caller_buffer_written_by_other_run(uint64_t identity, uint64_t addr, uint64_t bytes) const {
        return caller_device_buffers_.written_by_other_run(identity, addr, bytes);
    }
    size_t caller_buffer_count() const { return caller_device_buffers_.caller_allocation_count(); }
    size_t caller_buffer_borrow_count() const { return caller_device_buffers_.borrow_count(); }
    size_t caller_buffer_retained_count() const { return caller_device_buffers_.retained_count(); }

    int device_memset(void *dev_ptr, int value, size_t bytes);

    /**
     * This slot's run-result region, as the address a run's device side
     * publishes into.
     *
     * Handed to the AICPU SO with the run's epoch: the two are only meaningful
     * together, since the host decides what belongs to a run by comparing
     * epochs. Zero for a slot outside the array, which the caller publishes as
     * "no region" exactly as it did before one existed.
     */
    uint64_t run_result_region_base(uint32_t pipeline_slot);
    int request_peer_cancel(uint32_t pipeline_slot, uint64_t run_epoch);
    int peer_cancel_wait_timeout_ms() const { return -1; }

    /**
     * That run's published diagnostic payload, or null when it published none.
     *
     * Null covers every undecided case the channel defines — never published,
     * published under another run's epoch, or self-inconsistent — and they are
     * deliberately not distinguished here: a caller that receives no payload
     * has no diagnostic scene to read either way.
     */
    const uint8_t *device_run_result(uint32_t pipeline_slot, uint64_t run_epoch, size_t *bytes_out) const;

    void get_retained_temp_buffer(uint32_t pipeline_slot, void **addr, size_t *size);
    void set_retained_temp_buffer(uint32_t pipeline_slot, void *addr, size_t size);
    int acquire_graph_staging(uint32_t pipeline_slot, size_t bytes, size_t alignment, void **staging_out);
    /**
     * Take this run's packed Graph section into its run-owned snapshot.
     *
     * Simulation has no launch package and no RTS to copy one: the device side
     * is called in-process with the `Runtime`, so the section is delivered as a
     * host snapshot this runner owns. It is copied out of the bind's staging
     * rather than aliasing it, so a later bind growing that staging cannot move
     * the bytes a run is still reading, and it stays pinned until this slot's
     * next publication or the runner's release.
     *
     * Reports `GraphSectionSource::HostSnapshot` and the snapshot's address.
     */
    int publish_graph_section(
        uint32_t pipeline_slot, const void *bytes, size_t length, uint32_t *source_out, uint64_t *base_out
    );
    void get_graph_staging(uint32_t pipeline_slot, void **addr, size_t *size);
    /**
     * Hand one pipeline slot its retained scheduler-state storage, both sides.
     *
     * Same contract as the onboard runner's: grow-only per slot, host side
     * prepared before the "device" one (host memory here too), the previous
     * block kept when a replacement cannot be allocated, one failed-release
     * record per slot that refuses further growth, and no clearing — the
     * caller writes the whole range it uses before shipping it.
     */
    int acquire_scheduler_state_storage(
        uint32_t pipeline_slot, size_t bytes, size_t alignment, void **device_out, void **host_out,
        SchedulerStorageKind kind
    );
    std::shared_ptr<void> get_orchestration_scratch(uint32_t slot) const {
        return slot < orchestration_scratch_.size() ? orchestration_scratch_[slot] : std::shared_ptr<void>{};
    }
    void set_orchestration_scratch(uint32_t slot, std::shared_ptr<void> scratch) {
        if (slot < orchestration_scratch_.size()) orchestration_scratch_[slot] = std::move(scratch);
    }
    int acquire_sm_mirror(uint32_t pipeline_slot, size_t bytes, size_t alignment, void **addr_out);
    /**
     * Retain the host buffer a run assembles its device execution image in.
     *
     * Same retention contract as the shared-memory mirror above, and for the
     * same reason a run needs it: the publication that ships these bytes is a
     * separate step, so the source has to outlive the preparation that wrote
     * it rather than dying with the caller's frame.
     */
    int acquire_run_image_staging(uint32_t pipeline_slot, size_t bytes, size_t alignment, void **addr_out);
    void clear_temporary_buffer();

    // On sim, allocate_tensor returns a plain host pointer, so the "device"
    // address is already host-readable — register is identity, unregister a
    // no-op. Mirrors the onboard DeviceRunnerBase API (separate class trees).
    void *register_device_memory_to_host(void *dev_ptr, size_t bytes) {
        (void)bytes;
        return dev_ptr;
    }
    void unregister_device_memory_from_host(void *dev_ptr) { (void)dev_ptr; }

    /**
     * Host view of a child-memory address for a host-side orchestrator.
     *
     * Identity here, and holds nothing: `allocate_tensor` already returns host
     * memory, so there is no mapping to establish, cache or release — the
     * onboard counterpart's allocation-lifetime cache has no work to do. The
     * containment check still runs, so a span outside every tracked allocation
     * fails closed exactly as it does onboard.
     */
    void *acquire_child_memory_host_view(void *dev_ptr, size_t bytes);

    int record_device_orch_callable(
        int32_t callable_id, uint64_t chip_buffer_hash, uint64_t chip_dev, const void *orch_so_data,
        size_t orch_so_size, const char *func_name, const char *config_name, std::vector<ArgDirection> signature
    );
    int record_host_orch_callable(
        int32_t callable_id, uint64_t chip_buffer_hash, void *host_dlopen_handle, void *host_orch_func_ptr,
        std::vector<ArgDirection> signature, bool calendar_pgo_disabled
    );
    int unregister_callable(int32_t callable_id);
    std::shared_ptr<void>
    acquire_callable_host_state(int32_t callable_id, CallableHostStateKind kind, HostCallableStateFactory factory);
    void disable_calendar_pgo() { calendar_pgo_disabled_ = true; }
    bool has_callable(int32_t callable_id) const;

    /**
     * Serializes the registration, unregistration and finalize entry points,
     * so an auto-ID scan and the ID it claims are one atomic step with respect
     * to explicit-ID registration and unregistration. Runs, initialization and
     * destroy are still caller-serialized.
     */
    std::mutex &callable_registration_mutex() { return callable_registration_mu_; }

    // One-step bind: install the reference to the callable's
    // registration-owned function tables and its active_callable_id, then run
    // the per-run bind_callable_to_runtime_impl with the state's
    // host_orch_func_ptr + signature. `api` is bound to this run; `orch_args` is a
    // const ChipStorageTaskArgs* (void* keeps task_interface headers out of this
    // header). Returns 0 on success, non-zero on failure.
    int bind_callable_to_runtime(
        Runtime &runtime, int32_t callable_id, const HostApi *api, const void *orch_args,
        const uint64_t *ring_task_window, const uint64_t *ring_heap, const uint64_t *ring_dep_pool
    );

    // Publish this run's core geometry onto `Runtime` before the graph is
    // built: resolves block_dim (SIM_AUTO_BLOCKDIM on auto), derives num_aicore,
    // and publishes worker_count / aicpu_thread_num plus the AIC/AIV-typed
    // handshake array. Callers run this before bind_callable_to_runtime so a
    // host-side orchestrator sees the real core count while it submits, rather
    // than the zeros a freshly constructed Runtime carries. Returns 0 on
    // success, -1 on a bad block_dim / aicpu_thread_num.
    int prepare_launch_shape(Runtime &runtime, const CallConfig &config);
    uint64_t upload_chip_callable_buffer(const ChipCallable *callable);
    int release_chip_callable_buffer(uint64_t hash);
    int launch_device_register(int32_t callable_id);
    int commit_device_register(int32_t callable_id);

    void print_handshake_results();

    void set_executors(std::vector<uint8_t> aicpu_so_binary, std::vector<uint8_t> aicore_kernel_binary) {
        aicpu_so_binary_ = std::move(aicpu_so_binary);
        aicore_kernel_binary_ = std::move(aicore_kernel_binary);
    }

    /**
     * Record whether this Worker asked for an async-DMA workspace.
     */
    void set_dma_workspace_request(bool enable_sdma) { sdma_requested_ = enable_sdma; }
    int ensure_dma_workspace_provisioned();
    int device_id() const { return device_id_; }

    /**
     * This context's execution identity, latched once by whichever init entry
     * constructs it. Simulation supports program mode only: it has no device
     * streams for a caller to lend.
     */
    ExecutionModeLatch &execution_mode_latch() { return execution_mode_latch_; }

    /** True only after simpler_init succeeds and before teardown begins. */
    bool program_initialized() const { return program_initialized_; }
    void set_program_initialized(bool initialized) { program_initialized_ = initialized; }

    uint64_t last_device_wall_ns() const { return device_wall_ns_; }
    // Per-phase AICPU wall (ns) from the most recent run; RunWall aliases
    // last_device_wall_ns(). 0 for a phase that was never stamped. Used to emit
    // device-phase trace markers from the sim c_api, mirroring onboard.
    uint64_t last_device_phase_ns(AicpuPhase phase) const { return device_phase_ns_[static_cast<int>(phase)]; }
    uint64_t last_aicore_wall_ns() const { return aicore_wall_ns_; }
    // Per-phase start offset (ns) on a common device-clock timeline (origin =
    // earliest sub-phase start), so device spans carry a device-domain `ts` and
    // the orch∪sched "Effective" window is computable. 0 for RunWall / unstamped.
    uint64_t last_device_phase_start_ns(AicpuPhase phase) const {
        return device_phase_start_ns_[static_cast<int>(phase)];
    }
    // Per-slot task-timing dispatch/finish (ns) on the same device-clock timeline
    // as the phases. Both 0 for an untagged or incomplete slot. `slot` is 0..15.
    uint64_t last_task_slot_dispatch_ns(int slot) const { return task_slot_dispatch_ns_[slot]; }
    uint64_t last_task_slot_finish_ns(int slot) const { return task_slot_finish_ns_[slot]; }

    void set_chip_swimlane_enabled(int level) { chip_swimlane_level_ = static_cast<ChipSwimlaneLevel>(level); }
    uint32_t chip_swimlane_level() const { return static_cast<uint32_t>(chip_swimlane_level_); }
    void set_pmu_enabled(bool enabled) { pmu_enabled_ = enabled; }
    /** The runner's applied PMU selection, used by legacy HostApi callers; see the onboard base. */
    bool pmu_enabled() const { return pmu_enabled_; }
    /** One recording's host-side JSON section. */
    bool publish_chip_swimlane_extension(
        uint64_t recording_key, ChipSwimlaneExtensionSection section, const char *json_value, size_t json_size
    ) {
        // Handed on as the caller's bytes: the collector copies them once,
        // inside the charge its per-run budget admitted, so no payload-sized
        // temporary is materialized on a path that may refuse it.
        return chip_swimlane_collector_.set_json_extension(recording_key, section, json_value, json_size);
    }
    /** Hand one slot's host-phase state to the run about to bind into it. */
    void begin_host_phase_run(uint32_t pipeline_slot, const DfxRunConfig &dfx);
    HostPhaseRecordPool *host_phase_pool_arm(uint32_t pipeline_slot, bool producer_wants_records) noexcept;
    void host_phase_pool_finish(uint32_t pipeline_slot, uint64_t submitted_tasks, uint64_t invocation_id) noexcept {
        if (pipeline_slot >= host_phase_runs_.size()) return;
        host_phase_runs_[pipeline_slot].records.finish(submitted_tasks, invocation_id);
    }
    /** Hand this run's host-phase state to the resident collector, at launch. */
    void publish_host_phase_run_to_collector(uint32_t pipeline_slot) noexcept;
    bool host_clock_alignment_log_required(uint32_t pipeline_slot) const {
        return pipeline_slot < host_phase_runs_.size() && host_phase_runs_[pipeline_slot].needs_clock_alignment();
    }
    /**
     * This slot's own host-orchestration state, for a run that must not read
     * the collector's single resident copy.
     */
    bool host_orchestrated_for_slot(uint32_t pipeline_slot) const noexcept {
        const auto *state = host_phase_runs_.find(pipeline_slot);
        return state != nullptr && state->host_orchestrated;
    }
    /** Hand this pass's records to the swimlane reader, just before its export. */
    void publish_host_phase_records_to_swimlane(uint32_t pipeline_slot, uint64_t recording_key);
    /**
     * Publish arch-specific runtime metadata into the swimlane export, between
     * the host-phase handoff and the export itself — the only point at which the
     * collector holds this run's records but has not yet serialized them. a5
     * overrides it; every other arch has nothing to add.
     */
    virtual void publish_chip_swimlane_runtime_extensions(uint64_t) {}
    /**
     * Open this run's collection window on the four shared diagnostics
     * collectors it enables, and start their mgmt + poll threads. Each block is
     * gated on `dfx`, this run's own configuration, not on the runner's members.
     * Mirrors the onboard base, where opening the window at launch is what keeps
     * a resident collector's per-run state off a live predecessor. Subclasses
     * with arch-specific collectors (`dep_gen_collector_`) call this and then
     * open and start their own.
     *
     * Returns non-zero when a collector that retains runs would not admit this
     * one; see the onboard base for why that fails the run.
     *
     * `admission` receives which owner declined and whether re-attempting
     * could change the answer, plus the credit generation read before the
     * first owner was asked. All or nothing, including under an exception;
     * see the onboard base.
     */
    /** The outcome of one all-or-nothing admission attempt. */
    struct DiagnosticAdmission {
        simpler::dfx::runs::AdmissionRefusal refusal{simpler::dfx::runs::AdmissionRefusal::None};
        const char *owner{nullptr};
        uint64_t credit_generation{0};
    };

    int start_shared_collectors_for_run(
        const DfxRunConfig &dfx, uint64_t run_epoch, const RunLocalDfxMetadata &run_metadata,
        DiagnosticAdmission *admission = nullptr
    );

    /**
     * Undo one refused admission attempt without waking its own retry.
     *
     * The withdrawal below, with this thread's own capacity returns suppressed
     * and a genuine non-restoration — a quarantine, a fatal owner — published
     * instead. Every path that declines an admission after an earlier owner
     * took one goes through here rather than calling the withdrawal directly;
     * the post-launch withdrawal of a run that submitted nothing deliberately
     * does not, because that run held its admission while others observed it
     * taken.
     */
    void undo_admission_attempt(const DfxRunConfig &dfx, uint64_t dfx_recording_key) noexcept;

    /**
     * Give back what the call above admitted for a run that submitted nothing.
     * Only for a `LaunchProgress::NotStarted` transaction; see the onboard base
     * for why a partial submission must keep its slot.
     *
     * Returns whether every owner's slot is back, which is what separates a
     * restoration — the state every waiter already saw — from a quarantine,
     * where the capacity they saw is gone for good and they must be told.
     */
    bool withdraw_unlaunched_collectors_for_run(const DfxRunConfig &dfx, uint64_t dfx_recording_key) noexcept;

    /**
     * Close one run's PMU window: either today's drain and reconcile, or, when
     * PMU retains runs, the claim-time snapshot that hands the epoch to its
     * background writer.
     *
     * `device_producers_stopped` settles this run's terminal bank on the
     * failure path and nothing else; see
     * `simpler::dfx::runs::settle_failed_run_terminal_bank`. Only a caller that
     * joined its producers may pass it.
     */
    void close_pmu_run_boundary(
        const DfxRunConfig &dfx, uint64_t run_epoch, bool device_execution_complete, bool device_producers_stopped
    );
    void close_scope_stats_run_boundary(
        const DfxRunConfig &dfx, uint64_t run_epoch, bool device_execution_complete, bool device_producers_stopped
    );

    /**
     * Close one run's ArgsDump window: either today's quiesce, reconcile and
     * export, or, when ArgsDump retains runs, the claim-time terminal read,
     * processing proof and leftover decision that hand the run to its
     * background writer.
     *
     * Returns non-zero only on the retained path, when that proof did not land
     * inside the execution claim. Nothing unproved was read and no unprocessed
     * payload was acknowledged, so the producer's own barrier still protects
     * the arena — but the caller owes an error rather than a run that quietly
     * publishes an incomplete file.
     */
    int close_args_dump_run_boundary(
        const DfxRunConfig &dfx, uint64_t run_epoch, bool device_execution_complete, bool device_producers_stopped
    );

    /**
     * Whether a collector may hold a run past its boundary. Default off, and
     * both retaining collectors are configured here for the reason the onboard
     * base gives. PMU retention is independent of swimlane's.
     */
    void set_retain_runs(bool enabled) {
        chip_swimlane_collector_.configure_retained_runs(enabled, simpler::dfx::runs::kDefaultBudgetBytes);
        dump_collector_.configure_retained_runs(enabled, simpler::dfx::runs::kDefaultBudgetBytes);
        pmu_collector_.configure_retained_runs(enabled);
        scope_stats_collector_.configure_retained_runs(enabled, simpler::dfx::runs::kDefaultBudgetBytes);
        configure_dep_gen_retention(enabled, simpler::dfx::runs::kDefaultBudgetBytes);
        // A host-orchestrating runtime's graph is finished inside `prepare` and
        // never reaches a device collector, so it has an owner of its own.
        host_graph_exporter_.configure_retained_runs(enabled, simpler::dfx::runs::kDefaultBudgetBytes);
    }
    bool retains_runs() const {
        return chip_swimlane_collector_.retains_runs() || dump_collector_.retains_runs() ||
               pmu_collector_.retains_runs();
    }
    int flush_diagnostics(int timeout_ms, std::string *error);
    void finish_retained_runs();
    /**
     * Bind the execution queue and recording key to this launch. Chip Swimlane
     * also reserves a terminal bank by recording key. Exhaustion returns
     * SIMPLER_RUNTIME_ERR_DIAGNOSTIC_CAPACITY_FULL with the bank address cleared.
     * A retry of the same prepared execution keeps its recording key.
     */
    int arm_dfx_execution(PreparedExecution &prepared, KernelArgs &kernel_args, bool device_dep_gen);
    bool open_dfx_execution(const KernelArgs &kernel_args);
    int settle_dfx_execution(uint64_t key, bool device_execution_complete);
    virtual bool settle_dep_gen_execution(uint64_t, const DfxExecutionEndRecord &) { return false; }
    virtual void emit_device_dep_gen_graph(const DfxRunConfig &, uint64_t, bool, bool) {}
    void finish_dfx_execution_service() { dfx_execution_.forget_transport(); }

    /**
     * This context's diagnostic credit progress, for a blocked admission.
     *
     * `credit_generation()` is non-blocking and safe under a caller's own
     * lane mutex. `wait_for_credit` must not be: the threads that advance the
     * generation are the collectors' writers, and a waiter holding a lane or
     * collector lock could stop the very release it waits for.
     * `cancel_credit_waits` is non-blocking and proves nothing about a waiter
     * having left.
     */
    uint64_t credit_generation() const { return credit_signal_.generation(); }
    int wait_for_credit(uint64_t seen, int32_t timeout_ms) {
        return static_cast<int>(credit_signal_.wait_for(seen, timeout_ms));
    }
    void cancel_credit_waits() { credit_signal_.cancel(); }

    /** Record that a diagnostic output slot or terminal bank came back. */
    void note_diagnostic_credit_released() { credit_signal_.advance(); }

    /**
     * Whether every owner this run enabled could admit it, all or nothing.
     *
     * Each owner contributes three terms: that it can tell two open runs apart
     * at all — which is the presence of a mapped terminal bank, not a count of
     * free ones — that it has a retained admission free, and that it has a bank
     * this run could publish into. A single owner short declines the whole
     * pair, because a run admitted to some owners and not others would publish
     * a partial diagnostic nothing names as partial. Mirrors the onboard base.
     */
    bool every_enabled_owner_can_admit(const DfxRunConfig &dfx, uint64_t run_epoch) const;

    /**
     * Fill this run's four queue-pair terminal bank addresses into its kernel
     * arguments, from the banks its own admission reserved.
     *
     * Called once every owner has admitted the run and before anything is
     * submitted. Every field is written on every run, including the ones that
     * resolved nothing, so a successor cannot inherit a predecessor's address
     * from reused argument storage. Mirrors the onboard base.
     */
    void resolve_run_terminal_banks(const DfxRunConfig &dfx, uint64_t run_epoch, KernelArgs &kernel_args) const;

    /**
     * Initialize each enabled retained owner's terminal array, once per collector.
     *
     * Already-open owners and owners with retention disabled are skipped. A
     * required array that cannot be initialized returns an error before launch;
     * live counters cannot substitute for its per-run accounting.
     */
    int open_run_terminal_banks_for_enabled_owners(const DfxRunConfig &dfx);

    /** Wire every collector's capacity release to this context's signal. */
    void install_credit_release_notifiers();

    /**
     * Whether any collector still holds retained data a writer has not
     * published.
     *
     * Asked before a stale-shape rebuild, which frees the pools those writers
     * are reading. The joined gate already declines a pair whose shape would
     * rebuild, but an ordinary front run takes the same rebuild and is not
     * covered by that gate — and a retained predecessor's writer outlives its
     * run's native retirement by design, so "no run is executing" is not the
     * same question as "no writer is reading".
     */
    bool retained_consumers_outstanding() const;

    /** The dep_gen half, on the arch runner that owns that collector. */
    virtual bool dep_gen_retained_runs_outstanding() const { return false; }

    /** The dep_gen half, on the arch runner that owns that collector. */
    virtual void install_dep_gen_credit_release_notifier(const std::function<void()> & /*notify*/) {}

    /** The dep_gen half, on the arch runner that owns that collector. */
    virtual int open_dep_gen_run_terminal_banks(const DfxRunConfig & /*dfx*/) { return 0; }
    /** Write this pass's per-event host phase records, if it collected any. */
    void write_host_phase_records_artifact(const std::string &output_prefix, uint32_t pipeline_slot);
    /**
     * Tear down the four shared diagnostics collectors after the launched
     * kernels have synced, in the one order their couplings allow: the clock
     * correlation session closes before the swimlane export reads it, and each
     * collector drains before it reconciles before it exports. Each block is
     * gated on `dfx`, this run's own configuration.
     *
     * Subclasses with arch-specific collectors (`dep_gen_collector_` + its
     * `dep_gen_replay_emit_deps_json` export) inline their own teardown after
     * calling this helper, as on onboard.
     *
     * `dfx_recording_key` identifies the collector state and terminal bank.
     * A retained terminal snapshot requires a completed device execution.
     *
     * `device_producers_stopped` is the separate fact that no producer can
     * still be writing into this run's terminal bank. A simulated device's
     * producers are the AICPU and AICore threads of this process, so a caller
     * that joined them knows it; pass it only from such a caller. It decides
     * whether a *failed* run's bank is returned unread or withdrawn, and it
     * never licenses reading a snapshot the run did not complete.
     */
    /**
     * Returns non-zero for a synchronous Chip Swimlane archive or ArgsDump
     * ownership failure. The caller gives an execution failure precedence.
     */
    int teardown_shared_collectors_after_run(
        const DfxRunConfig &dfx, uint32_t pipeline_slot, bool device_execution_complete, bool device_producers_stopped,
        uint64_t dfx_recording_key
    );

    /**
     * Stop one run's device producers, and hold which run that was.
     *
     * A simulated device's producers are this process's own threads, so
     * stopping them is joining them and `stop` is that join. The run's identity
     * is recorded only after `stop` returns, so a stop that threw part-way
     * leaves none.
     *
     * The proof is held *by identity* rather than as a flag, because runs
     * overlap: a successor is prepared and admitted while its predecessor is
     * still executing, so a flag would let the predecessor's stop answer for
     * the successor — and clearing a flag at admission would let the successor
     * erase a predecessor's proof before its boundary had read it. An epoch
     * does neither: it answers for exactly one run and no other.
     */
    template <typename StopProducers>
    void stop_run_producers(uint64_t run_epoch, StopProducers &&stop) {
        producers_stopped_epoch_ = 0;
        stop();
        producers_stopped_epoch_ = run_epoch;
    }

    /** Whether *this* run's producers were stopped by the call above. */
    bool run_producers_stopped(uint64_t run_epoch) const {
        return run_epoch != 0 && producers_stopped_epoch_ == run_epoch;
    }

    /**
     * Settle this run's diagnostics on the stop this runner performed.
     *
     * The stop is read from `stop_run_producers` rather than supplied here, so
     * a run that was never stopped settles as one: its bank is withdrawn.
     * `device_execution_complete` stays the caller's — stopping the producers
     * says nothing about whether the run reached its terminal publication, and
     * only that decides whether a snapshot is read.
     */
    int settle_run_after_producer_stop(
        const DfxRunConfig &dfx, uint32_t pipeline_slot, uint64_t run_epoch, bool device_execution_complete,
        uint64_t dfx_recording_key = 0
    ) {
        const bool producers_stopped = run_producers_stopped(run_epoch);
        int dfx_rc = 0;
        if (dfx_recording_key != 0) {
            if (producers_stopped) dfx_rc = settle_dfx_execution(dfx_recording_key, device_execution_complete);
            else dfx_execution_.abandon(dfx_recording_key);
        }
        const bool dfx_complete = device_execution_complete && dfx_rc == 0;
        const int close_rc = teardown_shared_collectors_after_run(
            dfx, pipeline_slot, dfx_complete, producers_stopped, dfx_recording_key
        );
        emit_device_dep_gen_graph(dfx, dfx_recording_key, dfx_complete, producers_stopped);
        return close_rc != 0 ? close_rc : dfx_rc;
    }
    // The run whose producers `stop_run_producers` stopped, or zero. Zero is
    // the identity no run carries, so every run that has not reached its stop
    // reads as unstopped.
    uint64_t producers_stopped_epoch_ = 0;

    // Diagnostic artifact root directory (CallConfig::validate() enforces non-empty
    // upstream when any diagnostic is enabled).
    void set_output_prefix(const char *prefix) { output_prefix_ = (prefix != nullptr) ? prefix : ""; }
    const std::string &output_prefix() const { return output_prefix_; }

    // Latch this run's per-run diagnostic config onto the runner's enable_*_
    // members before prepare_execution() uses them. Each arch calls this at prepare;
    // the c_api threads the CallConfig through instead of calling setters.
    // Defined in the .cpp so this header does not need the full CallConfig.
    void apply_call_config(const CallConfig &config);

    size_t aicpu_dlopen_count() const { return aicpu_dlopen_total_; }
    size_t host_dlopen_count() const { return host_dlopen_total_; }

    /**
     * Which device-side scheduler the most recent bind selected, as a
     * SCHEDULER_RUNTIME_MODE_* value, or 0 when no bind has published one.
     *
     * Latched rather than read back from the runtime: the launch descriptor's
     * copy is cleared when a run releases its bindings, so by the time a caller
     * could look it is already 0. Never cleared here — a later bind overwrites
     * it, and `scheduler_mode_publish_count()` is what distinguishes "this bind
     * chose again" from "nothing has changed since the last one".
     */
    uint32_t last_scheduler_runtime_mode() const {
        return last_scheduler_runtime_mode_.load(std::memory_order_relaxed);
    }
    size_t scheduler_mode_publish_count() const {
        return scheduler_mode_publish_total_.load(std::memory_order_relaxed);
    }
    void record_scheduler_runtime_mode(uint32_t mode) {
        last_scheduler_runtime_mode_.store(mode, std::memory_order_relaxed);
        scheduler_mode_publish_total_.fetch_add(1, std::memory_order_relaxed);
    }

protected:
    virtual LaunchTransactionResult launch_execution_impl(PreparedExecution &prepared, LaunchPermit permit) = 0;

    // --- Helpers usable by subclass execution / finalize -----------------
    int ensure_device_initialized();
    virtual int ensure_binaries_loaded() = 0;
    // Hand the orch-SO descriptor to the sim AICPU register entry. Built
    // directly from CallableState by launch_device_register — no Runtime
    // round-trip.
    virtual int invoke_device_register(const RegisterCallableArgs &reg_args) = 0;
    // Registration owns orchestration code; validation leaves Runtime unchanged.
    int validate_active_callable(const Runtime &runtime) const;

    // Bulk-free the shared callable / chip-callable / orch-SO state. Subclass
    // finalize() calls this before mem_alloc_.finalize(). Idempotent.
    void release_callable_state();
    void release_graph_staging();

    /**
     * Release every slot's retained scheduler-state storage.
     *
     * Returns the first failing free's code, having attempted every block, and
     * records each outcome before the slot's entry is cleared.
     */
    int release_scheduler_state_storage();

    /** Drop every retained host SM mirror, returning its pages to the allocator. */
    void release_sm_mirrors();
    void release_run_image_stagings();

    // --- Shared state (protected so subclass execution / init_* / finalize()
    // can read or write directly) ----------------------------------------

    // Configuration. device_id_ is which device this context is on — not a
    // claim of ownership, which the execution-mode latch carries instead. Set
    // once in attach_current_thread() during simpler_init and read afterwards;
    // the user's call sequence is single-threaded with respect to it so plain
    // int is sufficient.
    int device_id_{-1};
    int block_dim_{0};
    int cores_per_blockdim_{PLATFORM_CORES_PER_BLOCKDIM};
    int worker_count_{0};

    // This context's execution identity. Write-once: the first init entry to
    // run latches it, and it never changes afterwards.
    ExecutionModeLatch execution_mode_latch_;
    bool program_initialized_{false};

    // Executor binaries — populated once via set_executors() during simpler_init,
    // owned for the rest of the runner's lifetime.
    std::vector<uint8_t> aicpu_so_binary_;
    std::vector<uint8_t> aicore_kernel_binary_;

    bool sdma_requested_{false};
    void *dma_workspace_handle_{nullptr};
    uint64_t dma_workspace_addr_[DMA_WORKSPACE_KIND_COUNT]{};

    MemoryAllocator mem_alloc_;
    // The device allocations a caller minted through this context, and which runs still hold them
    // — see host/caller_device_buffers.h.
    CallerDeviceBuffers caller_device_buffers_;
    RunResourceSlots<void *> retained_temp_addrs_;
    RunResourceSlots<size_t> retained_temp_sizes_;
    // One pipeline slot's recorded Graph bytes: `staging` is what the
    // recorders build their objects into, grow-only and content-preserving, and
    // `snapshot` is the copy a published run reads. Two buffers rather than one
    // because the device side reads the snapshot in this same process: a later
    // bind growing the staging must not move bytes a run still names. No device
    // member — simulation allocates no device Graph block either.
    struct RetainedGraphStaging {
        std::vector<std::byte> bytes;
        std::vector<std::byte> snapshot;
    };
    RunResourceSlots<RetainedGraphStaging> graph_staging_;
    // Scheduler-state storage, one retained pair per pipeline slot — see
    // HostApi acquire_scheduler_state_storage and
    // utils/retained_scheduler_storage.h, which holds the grow, alignment and
    // failure rules.
    struct SchedulerBindStorage {
        RetainedSchedulerStorage execution;
        RetainedSchedulerStorage profiling;
    };
    RunResourceSlots<SchedulerBindStorage> scheduler_state_storage_;
    // Host mirror of the runtime shared memory, one retained buffer per pipeline
    // slot — see HostApi acquire_sm_mirror. A host-side orchestrator writes its
    // whole shared-memory image here and the bind ships the live prefix, so the
    // buffer is capacity-sized (tens of MB) and stays mapped across binds: one
    // buffer per slot rather than one per bind, because two binds in different
    // slots are in flight at once. `capacity` counts the raw block, which is over-allocated
    // by the requested alignment so the aligned address handed out has the
    // requested bytes behind it.
    //
    // The block is never value-initialized. The caller's layout is init-on-write
    // and it ships only the prefixes it wrote, so the resident set is the pages a
    // bind touches rather than the whole capacity — which is also why this is not a
    // std::vector: `resize` would zero every page of a capacity the caller writes
    // a fraction of, and would copy the old bytes on growth for a buffer whose
    // contents mean nothing between binds.
    using RetainedSmMirror = AlignedImageStorage;
    RunResourceSlots<std::shared_ptr<void>> orchestration_scratch_;
    RunResourceSlots<RetainedSmMirror> sm_mirrors_;

    // Host staging for the device execution image, one retained buffer per
    // pipeline slot — see HostApi acquire_run_image_staging. Same block shape
    // and the same grow-only retention as the mirror above; what differs is
    // what it holds and how long it has to hold it. A bind assembles the
    // bytes here and records where they go; the publication reads them
    // afterwards, so this buffer is what makes the source outlive the
    // preparation. Sized to the image a bind ships rather than to the
    // mirror's capacity.
    RunResourceSlots<RetainedSmMirror> run_image_stagings_;

    // Each arena bank backs the three pooled regions (GM heap / shared
    // shared memory / trb prebuilt runtime arena) for one pipeline slot. They
    // are separate allocations because the combined size can exceed the device
    // allocator's largest contiguous block. Released explicitly in finalize()
    // before mem_alloc_.finalize().
    //
    // A bank's runtime pool stays unreserved when setup_static_arena was
    // invoked with runtime_arena_size == 0 (hbg path).
    static void *arena_alloc_trampoline(void *ctx, size_t size) {
        return static_cast<MemoryAllocator *>(ctx)->alloc(size);
    }
    static void arena_free_trampoline(void *ctx, void *p) { static_cast<MemoryAllocator *>(ctx)->free(p); }
    // One independently committed set of the three pooled regions per pipeline
    // slot, so preparing one bank never mutates a region the active run is
    // executing out of. `cached_*` back setup_static_arena's "fits" check —
    // avoids re-allocating when a later worker init asks for an equal-or-
    // smaller layout. Held by pointer because DeviceArena is neither copyable
    // nor movable, so the array cannot be brace-initialised without naming
    // every bank.
    struct ArenaBank {
        ArenaBank(DeviceArena::AllocFn alloc, DeviceArena::FreeFn free_fn, void *ctx) :
            gm_heap(alloc, free_fn, ctx),
            gm_sm(alloc, free_fn, ctx),
            runtime_pool(alloc, free_fn, ctx) {}

        DeviceArena gm_heap;
        DeviceArena gm_sm;
        DeviceArena runtime_pool;
        size_t cached_gm_heap_size{0};
        size_t cached_gm_sm_size{0};
        size_t cached_runtime_arena_size{0};
    };
    RunResourceSlots<std::unique_ptr<ArenaBank>> arena_banks_;
    ArenaBank &arena_bank(uint32_t bank_id) { return *arena_banks_[bank_id]; }
    // How many run-resource sets every per-set container holds. Written last by
    // `commit_run_resources`, so until a grant is published every bound check
    // still answers for the previous one.
    size_t granted_run_resource_sets_{0};

    /** One built, unpublished grant: every per-set container's new storage. */
    struct RunResourceStaging {
        RunResourceSlots<void *>::Storage retained_temp_addrs;
        RunResourceSlots<size_t>::Storage retained_temp_sizes;
        RunResourceSlots<RetainedGraphStaging>::Storage graph_staging;
        RunResourceSlots<SchedulerBindStorage>::Storage scheduler_state_storage;
        RunResourceSlots<std::shared_ptr<void>>::Storage orchestration_scratch;
        RunResourceSlots<RetainedSmMirror>::Storage sm_mirrors;
        RunResourceSlots<RetainedSmMirror>::Storage run_image_stagings;
        RunResourceSlots<std::unique_ptr<ArenaBank>>::Storage arena_banks;
        RunResourceSlots<HostPhaseRunState>::Storage host_phase_runs;
        RunResourceSlots<NativeInvocationResultStorage>::Storage device_run_results;
    };

    /** Allocate every per-set resource for `granted`; publishes nothing. */
    RunResourceStaging build_run_resources(size_t granted);
    /** Adopt a built grant by swapping every container. Never throws. */
    void commit_run_resources(size_t granted, RunResourceStaging &&staged) noexcept;
    bool prebuilt_runtime_arena_cache_valid_{false};
    uint64_t prebuilt_runtime_arena_cache_hash_{0};
    std::vector<uint8_t> prebuilt_runtime_arena_cache_key_;
    void *prebuilt_runtime_arena_cache_gm_heap_base_{nullptr};
    void *prebuilt_runtime_arena_cache_sm_base_{nullptr};
    void *prebuilt_runtime_arena_cache_runtime_arena_base_{nullptr};
    size_t prebuilt_runtime_arena_cache_runtime_off_{0};
    std::vector<uint8_t> prebuilt_runtime_arena_cache_image_;

    // Simulation state — written by enqueue/init and read by the AICPU /
    // AICore execute functions via the platform-regs setter functions.
    KernelArgs kernel_args_;

    // Platform-level device wall buffer: 8-byte device-resident slot whose
    // address rides on KernelArgs.device_wall_data_base. AICPU writes the
    // run wall (ns) through that pointer; this DeviceRunner pulls it back
    // via copy_from_device after stream sync and caches it for
    // last_device_wall_ns(). Allocated lazily at enqueue, freed in finalize().
    void *device_wall_dev_ptr_{nullptr};
    uint64_t device_wall_ns_{0};
    uint64_t device_phase_ns_[NUM_AICPU_PHASES] = {0};
    uint64_t aicore_wall_ns_{0};
    // Per-phase start offset (ns) from the earliest sub-phase start; see
    // last_device_phase_start_ns().
    uint64_t device_phase_start_ns_[NUM_AICPU_PHASES] = {0};
    // Per-slot task-timing dispatch/finish (ns), offset from the same origin as
    // the phases; see last_task_slot_dispatch_ns() / last_task_slot_finish_ns().
    uint64_t task_slot_dispatch_ns_[NUM_TASK_TIMING_SLOTS] = {0};
    uint64_t task_slot_finish_ns_[NUM_TASK_TIMING_SLOTS] = {0};

    // Chip-callable buffer pool (sim path). Keyed by FNV-1a 64-bit content
    // hash. Each entry owns a host scratch holding the ChipCallable with each
    // child's resolved_addr_ fixed up to the dlopen'd function pointer;
    // chip_dev == (uint64_t)host_scratch. The dlopen handles in
    // dlopen_handles are bulk-dlclose'd in finalize().
    struct ChipCallableBuffer {
        uint64_t chip_dev{0};  // (uint64_t)host_scratch
        uint8_t *host_scratch{nullptr};
        size_t total_size{0};
        int refcount{0};
        std::vector<void *> dlopen_handles;
        // The callable's registration-owned function tables, dense over
        // [0, table_len). Sim performs no upload, so the "device" addresses
        // below are the vectors' own host addresses and the AICPU reads them in
        // place. The object view holds the CoreCallable objects inside
        // `host_scratch`; the entry view holds the host function pointers this
        // registration's dlopen resolved, which is what a device consumer of
        // resolved entries would dispatch through.
        std::vector<uint64_t> object_table;
        std::vector<uint64_t> entry_table;
        uint64_t object_table_dev{0};
        uint64_t entry_table_dev{0};
        uint32_t table_len{0};
    };
    std::unordered_map<uint64_t, ChipCallableBuffer> chip_callable_buffers_;

    // Per-callable_id prepared state. Mirrors onboard.
    struct CallableState {
        // trb path
        uint64_t hash{0};
        uint64_t chip_buffer_hash{0};
        uint64_t dev_orch_so_addr{0};
        size_t dev_orch_so_size{0};
        std::string func_name;
        std::string config_name;
        // common
        std::vector<ArgDirection> signature;
        // hbg path
        void *host_dlopen_handle{nullptr};
        void *host_orch_func_ptr{nullptr};
        bool calendar_pgo_disabled{false};
        std::shared_ptr<void> calendar_cache;
        std::shared_ptr<void> graph_config_structures;
    };
    std::unordered_map<int32_t, CallableState> callables_;
    // Held by every registration/unregistration entry point and by
    // finalize_device. It makes an auto-ID scan and its claim atomic against
    // an explicit-ID claim of the same slot; runs, initialization and destroy
    // are serialized by their callers instead.
    std::mutex callable_registration_mu_;
    bool calendar_pgo_disabled_{false};
    std::unordered_set<int32_t> aicpu_seen_callable_ids_;
    size_t aicpu_dlopen_total_{0};
    size_t host_dlopen_total_{0};
    // Written on the bind path, read by the caller's thread.
    std::atomic<uint32_t> last_scheduler_runtime_mode_{0};
    std::atomic<size_t> scheduler_mode_publish_total_{0};
    // AICPU executor SO: load-once, matching onboard's aicpu_runtime_registered_ pattern.
    // The aicpu_executor g_aicpu_executor static lives inside the dlopen'd DSO;
    // reloading it destroys orch_so_handle_ and breaks the orch-SO cache-hit path.
    bool aicpu_so_loaded_{false};

    Runtime *last_runtime_{nullptr};

    std::atomic<const void *> active_native_run_{nullptr};
    std::atomic<bool> launch_poisoned_{false};

    // Dynamically loaded executor libraries (shared infra; the dlsym'd function-
    // pointer table itself lives on the subclass since signatures diverge
    // per-arch — a2a3 vs a5 differ on aicore_execute and several setters).
    void *aicpu_so_handle_{nullptr};
    void *aicore_so_handle_{nullptr};
    std::string aicpu_so_path_;
    std::string aicore_so_path_;

    // Performance / diagnostics collectors shared across arches.
    /**
     * This context's diagnostic credit progress, and what a blocked admission
     * waits on.
     *
     * Advanced by every path that frees an output slot or a terminal bank, so
     * a run declined for capacity has something to block on instead of a busy
     * loop. Reached from the extension only through the three C entries, which
     * carry integers and the opaque handle and nothing else.
     */
    simpler::dfx::credit::DiagnosticCreditSignal credit_signal_;

    /**
     * Whether the collectors' credit callbacks have been installed.
     *
     * One-shot. They are assigned before any collector thread starts and
     * never reassigned, so a background writer calling one never races the
     * assignment.
     */
    bool credit_notifiers_installed_{false};

    simpler::dfx::ExecutionCoordinator dfx_execution_;
    ChipSwimlaneCollector chip_swimlane_collector_;
    // Not a collector: the pool the runtime's prepare path writes into, read by
    // whichever per-event views the run enabled. Its two readers are gated
    // independently, so it belongs to neither.
    // One entry per pipeline slot, indexed by the run descriptor's slot. Only
    // one is ever live here — sim prepares under the exclusive execution claim,
    // so it stages no successor (see `supports_concurrent_native_prepare_ctx`
    // in c_api_shared.cpp). The array keeps this storage the same shape as the
    // onboard base's, which is what lets the shared host-phase code index by
    // slot without a per-platform branch.
    RunResourceSlots<HostPhaseRunState> host_phase_runs_;
    /**
     * One run's device-side terminal result, per pipeline slot.
     *
     * The same obligation the onboard base carries (see
     * common/device_run_result.h): a runtime folds what the host needs into
     * this region and publishes it before its kernel returns, so a run's own
     * status is readable without naming shared state a later run resets. Here
     * the simulated device writes host memory directly, so the region is the
     * storage itself rather than a cached copy of a device allocation, and no
     * transfer stands between the publisher and the reader.
     *
     * Value-initialized once and never cleared per run: `published` carries the
     * publishing run's epoch, so a slot still holding an earlier run's record
     * fails the epoch comparison rather than being mistaken for this run's.
     */
    RunResourceSlots<NativeInvocationResultStorage> device_run_results_;
    mutable std::mutex retained_result_mu_;
    std::unordered_map<uint64_t, DeviceRunResultRegion> retained_run_results_;
    ArgsDumpCollector dump_collector_;
    PmuCollector pmu_collector_;
    ScopeStatsCollector scope_stats_collector_;
    // The host-built graph's owner. Not a device collector: nothing it holds
    // is written by the device, and no run boundary reads it.
    simpler::dfx::host_graph::HostGraphExporter host_graph_exporter_;

    /**
     * The core and AICPU-thread counts a resident collector's pools were built
     * for.
     *
     * Collector pool topology is derived from those counts: buffer seeding
     * covers pools [0, aicpu_thread_num), and a core's recycled lane is
     * `(core / PLATFORM_CORES_PER_BLOCKDIM) % aicpu_thread_num`. A collector
     * that stays initialized across runs therefore holds pools shaped for the
     * run that built them, so a later run with different counts must rebuild
     * them rather than reuse pools whose lanes it maps differently.
     */
    struct CollectorShape {
        bool latched{false};
        int num_aicore{0};
        int aicpu_thread_num{0};
        int launch_aicpu_num{0};
    };

    /**
     * True once collectors are built and this run's counts differ from theirs,
     * i.e. their pools must be released and rebuilt before this run seeds them.
     *
     * The release frees device memory the collectors are holding, so it is only
     * safe while no other run is executing against them. Nothing here enforces
     * that. What guarantees it is the caller: `arm_collectors_for_run()` is the
     * sole user, and it runs from the launch arming, under the execution claim.
     * A simulated context takes that claim at prepare and never overlaps two
     * runs, so this holds here by construction; the call stays in the launch
     * arming anyway, because the two runner shapes are kept identical.
     */
    bool collector_shape_is_stale(int num_aicore, int aicpu_thread_num, int launch_aicpu_num) const {
        return collector_shape_.latched &&
               (collector_shape_.num_aicore != num_aicore || collector_shape_.aicpu_thread_num != aicpu_thread_num ||
                collector_shape_.launch_aicpu_num != launch_aicpu_num);
    }

    void latch_collector_shape(int num_aicore, int aicpu_thread_num, int launch_aicpu_num) {
        collector_shape_ = CollectorShape{true, num_aicore, aicpu_thread_num, launch_aicpu_num};
    }

    /** Called by the subclass's finalize_collectors(): no pools are built now. */
    void clear_collector_shape() { collector_shape_ = CollectorShape{}; }

    CollectorShape collector_shape_{};

    // Enablement flags. A run's own diagnostics configuration travels on its
    // PreparedExecution::dfx; the runner keeps only what a device-context query
    // answers from, plus the artifact root the host-phase pool arms against.
    ChipSwimlaneLevel chip_swimlane_level_{ChipSwimlaneLevel::DISABLED};  // resolved from set_chip_swimlane_enabled()
    bool pmu_enabled_{false};                                             // resolved from set_pmu_enabled()
    std::string output_prefix_{};                                         // diagnostic artifact root directory
};

namespace simpler::common::sim_host {

// Shared utility used by ensure_binaries_loaded() / upload_chip_callable_buffer()
// to materialize an in-memory DSO into a temporary file for dlopen. mkstemp +
// fchmod 0755 + write_all + close; on success out_path receives the path.
bool create_temp_so_file(const std::string &path_template, const uint8_t *data, size_t size, std::string *out_path);

}  // namespace simpler::common::sim_host
