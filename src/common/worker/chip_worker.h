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

#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "../platform_comm/comm.h"
#include "../task_interface/call_config.h"
#include "../task_interface/task_args.h"
#include "chip_run_args.h"
#include "host/chip_swimlane_runs.h"
#include "callable_artifacts.h"
#include "task_interface/ccu_build_identity.h"
#include "native_run_storage_tag.h"
#include "run_resource_arena.h"
#include "runtime_c_api.h"
#include "types.h"

struct RegionBanks;

template <class Run>
class QueuedSubmission;

class ChipWorkerNativeRun;
class ChipWorker;
class NativeSubmissionState;
class CallArgumentSnapshot;
struct NativeCallArguments;

class ChipRun;
class ChipRunLane;
struct ChipRunCancelFlag;
class RuntimeModule;
struct ChipRunLaneState;

// A current-context preflight refusal occurs before lane progress or native
// phase mutation; it supplies no execution or completion verdict.
class ExecutionContextRefused : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// This invocation enqueued no operator kernel, and its native input bindings and
// preparation resources have all been released. It supplies no verdict about
// any other run or about whether the execution environment accepts a retry.
class RunPreparationRefused : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// The native borrow guard refused a free before releasing the caller allocation.
class DeviceBufferInUse : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class CoreSwimlaneCaptureFailed : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class UnsupportedRuntimeOperation : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// Physical communication windows were reclaimed, but removing old host-side
// handshake marker files failed. New domain admission stays closed, while
// callers and base teardown may treat window reclamation as confirmed.
class CommMarkerCleanupError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class ChipWorker : public std::enable_shared_from_this<ChipWorker> {
public:
    // Host-only identity of one native environment binding, including retained
    // rollback debt. It is independent of Buffer and pipeline lease generations.
    struct ExecutionEnvironment {
        uint64_t process_id;
        uint64_t incarnation;
        uint64_t context_generation;
        int device_id;
        bool borrowed;
    };

    ChipWorker() = default;
    static std::shared_ptr<ChipWorker> for_device_group(std::string directory, std::vector<int32_t> device_ids);
    ~ChipWorker();

    ChipWorker(const ChipWorker &) = delete;
    ChipWorker &operator=(const ChipWorker &) = delete;

    /// Bind the runtime library, cache platform binaries, and attach the
    /// calling thread to owned `device_id`, or validate its borrowed context.
    /// A successful init can only be called once per lifetime —
    /// the runtime and device cannot be changed after init.
    ///
    /// Every host module contains its own logger implementation and binds it to
    /// the process-owned state before use. On sim, libcpu_sim_context.so is
    /// retained in a process-wide registry because host_runtime.so resolves PTO
    /// simulator hooks from its RTLD_GLOBAL symbol scope.
    /// Both owned and borrowed contexts copy `runtime_env` once. A null
    /// pointer selects runtime defaults. Backing is admitted on demand.
    /// Owned contexts provision the platform's Worker-global DMA workspaces at init.
    /// `sdma_warmup_path`, when non-empty, is the vector-only ELF that walks the
    /// SDMA control path once per channel once that workspace is live, moving
    /// the cold-start cost off the first TPREFETCH_ASYNC. An empty path (or an arch that builds no such ELF)
    /// only costs that first-call latency.
    ///
    /// A nonzero slot_directory_size lets a managed onboard runtime report
    /// admissible sets after each prepare. The grant bounds identities only.
    /// Without this reporting protocol the bootstrap grant bounds admission.
    ///
    /// borrowed_context_generation selects the caller-owned, already-current RTS
    /// context. It must be nonzero; absent means the existing owned-device init.
    /// Both onboard routes manage internal workspace and accept an optional byte budget.
    /// Borrowed init supports no SDMA or simulator policy.
    /// The caller keeps its context current through successful finalize. Failed
    /// rollback requires explicit finalize if it could not close; that worker
    /// cannot be reinitialized.
    /// Onboard admission allows one execution ChipWorker per process/device,
    /// across both modes and all runtime modules. Other framework operators
    /// and simulator virtual devices do not participate in that reservation.
    /// Logical terminal close without confirmed cleanup retains the device
    /// reservation until process exit; it does not establish device recovery.
    /// disable_pgo=true bypasses A5 HBG online Calendar PGO for temporary DFX
    /// use. Its use is discouraged in production releases.

    void init(
        const std::string &host_lib_path, const std::string &aicpu_path, const std::string &aicore_path,
        const std::string &dispatcher_path, int device_id, const RuntimeEnv *runtime_env = nullptr,
        const std::string &sim_context_path = "", const std::string &sdma_warmup_path = "",
        bool collect_across_runs = false, uint64_t workspace_budget_bytes = 0, bool manage_workspace = false,
        uint32_t slot_directory_size = 0, std::optional<uint64_t> borrowed_context_generation = std::nullopt,
        bool disable_pgo = false, uint32_t required_a5_calendar_host_contract = 0
    );

    /**
     * Publish every diagnostic run this chip has closed, then report.
     *
     * Only meaningful when the worker was initialized with `collect_across_runs`; a
     * chip without one has nothing deferred and returns success. Throws on a
     * run whose artifact is missing.
     */
    void flush_diagnostics(int timeout_ms);

    /// Tear down everything: device resources and runtime library.
    /// Terminal — the object cannot be reused after this.
    void finalize();

    // Launch a cid previously staged via register_callable. The lane snapshots
    // the occupied slots into the fixed argument layout of the loaded runtime.
    // Per-stage timing (host wall, on-NPU device wall + AICPU phase breakdown) is emitted by the
    // platform as `[STRACE]` log markers — see src/common/log/.../strace.h — not returned, so the
    // L3 dispatcher and L2 child are observed uniformly.
    void
    run(int32_t callable_id, ChipArgsView args, const CallConfig &config, volatile int32_t *accepted_state = nullptr,
        int32_t accepted_value = 0);
    void run_with_lease(
        int32_t callable_id, ChipArgsView args, const CallConfig &config, const PipelineSlotLease &lease,
        volatile int32_t *accepted_state = nullptr, int32_t accepted_value = 0, uint64_t run_id = 0,
        uint64_t dispatch_id = 0, NativeRunProvenance provenance = {}
    );

    /**
     * Progressable native-run lifecycle.
     *
     * prepare_native_run snapshots argument descriptors and scalars before
     * binding. The caller can reuse the container after successful prepare
     * and must keep the tensor buffers alive through finalization. A resource
     * wait requires the same callable, directions, tensor addresses, shapes
     * and scalars on retry.
     *
     * Preparation does not launch device work. launch_native_run returns only
     * after the backend crosses its launch fence (or terminates with an error), while
     * poll and wait observe completion. HOST outputs can change during
     * execution and are valid only after successful finalization.
     * The blocking run() overloads compose these phases. A successful prepare
     * requires the caller to finalize the handle even if launch fails. Worker
     * close drains any remaining runs, including ones with no external handle.
     *
     * Lease generation gates admission. Every successful prepare returns a
     * distinct handle, including repeated calls under the same pipeline lease.
     * Finalization invalidates all copies for operations. Diagnostic fields
     * remain readable after the slot and storage have been reused.
     */
    ChipWorkerNativeRun prepare_native_run(
        int32_t callable_id, ChipArgsView args, const CallConfig &config, const PipelineSlotLease &lease,
        uint64_t run_id = 0, uint64_t dispatch_id = 0, volatile int32_t *accepted_state = nullptr,
        int32_t accepted_value = 0, NativeRunProvenance provenance = {}
    );
    /**
     * What a launch attempt did, for the one outcome that is not a failure.
     *
     * `DiagnosticCreditFull` means every output slot or terminal bank some
     * enabled owner needs is still held by a run ahead: nothing was submitted,
     * nothing was admitted, and the run is unchanged and launchable again once
     * credit moves. Every other non-zero result still throws, because it is
     * this run's failure.
     */
    enum class NativeLaunch : int { Launched, DiagnosticCreditFull };
    NativeLaunch launch_native_run(
        const ChipWorkerNativeRun &run, void *caller_stream = nullptr, bool *observes_shared_streams = nullptr
    );
    void validate_caller_stream(void *caller_stream);
    void validate_execution_context() const;
    /**
     * Launch `run` ordered behind `predecessor`, which must be a run this
     * ChipWorker launched and has not yet reaped.
     *
     * `run`'s native submission reaches the device while `predecessor` is still
     * executing; the device still executes one operator at a time, ordered by a
     * queued wait for the predecessor's whole-operator completion boundary.
     *
     * Returns false, having launched nothing and consumed nothing, when the
     * backend cannot order the two — an unsupported runtime, or a moment at
     * which it cannot. The run is still prepared and the caller is expected
     * to `launch_native_run` it later. Every other failure throws, exactly as
     * `launch_native_run` does.
     */
    bool launch_native_run_joined(
        const ChipWorkerNativeRun &run, const ChipWorkerNativeRun &predecessor, void *caller_stream = nullptr,
        bool *observes_shared_streams = nullptr
    );
    bool poll_native_run(const ChipWorkerNativeRun &run);
    void bind_peer_cancel(const ChipWorkerNativeRun &run, const int32_t *request);
    void wait_native_run(const ChipWorkerNativeRun &run);
    void finalize_native_run(const ChipWorkerNativeRun &run);

    /**
     * Run #2267's late-read retention fixture over a launched predecessor and a
     * prepared successor on another slot. See `run_retention_probe.h`.
     *
     * Onboard only: it measures a stream-level property, and no simulated
     * backend has the streams. Throws when the loaded runtime does not export
     * it, which for an onboard module means the build is stale.
     *
     * Leaves both runs finalizable, and the caller still owes
     * `finalize_native_run` for each, including any remaining drain and DFX teardown.
     */
    RunRetentionProbeReport probe_run_retention(
        const ChipWorkerNativeRun &run, const ChipWorkerNativeRun &successor, const RunRetentionProbeConfig &config
    );

    /**
     * What the *first* captured `finalize()` observed about its device
     * teardown, or false when none was captured.
     *
     * First rather than latest: a teardown that failed keeps the context and
     * the module loaded so an explicit retry can finish the job, and the
     * attempt that failed is the one describing what happened to the device.
     * A retry therefore does not overwrite it.
     *
     * Empty on a module that exports no report accessor, on a capture that
     * itself failed, and on every `finalize()` reached with no context.
     */
    bool teardown_report(SimplerTeardownReport *out) const;

    /** Whether one workspace report could be produced, and why not. */
    enum class WorkspaceReportStatus : uint32_t {
        /** This context's workspace regions have no owner: a simulated
            backend, or any route that asked for neither management nor a
            budget — a chip child included, unless its parent opted in. */
        Disabled = 0,
        /** `out` carries this context's accounting. */
        Available = 1,
        /** This context is managed but its accounting could not be read. */
        Unavailable = 2,
    };

    /**
     * Read this context's workspace accounting.
     *
     * Three answers rather than two, because "not managed" and "managed but
     * unreadable" have opposite safety consequences: a caller that protects
     * teardown on this must refuse on `Unavailable` and must not mistake it
     * for `Disabled`. Whether this context is managed is this object's own
     * recorded fact, independent of any query succeeding — and it is a
     * different question from whether a finite budget is enforced, which the
     * report answers through `budget_enforced`.
     */
    WorkspaceReportStatus workspace_report(SimplerWorkspaceReport *out) const noexcept;

    ChipRun submit_chip_run(
        int32_t callable_id, ChipArgsView args, const CallConfig &config, const PipelineSlotLease &lease,
        uint64_t run_id, uint64_t dispatch_id, volatile int32_t *accepted_state = nullptr, int32_t accepted_value = 0,
        bool activated = true, NativeRunProvenance provenance = {}
    );
    // Direct admission uses the lane's capacity and generations. With a caller
    // stream, success means the whole run and its exit wait have been enqueued;
    // a non-joinable predecessor is drained before returning. The caller owns
    // the stream through retirement. HOST output access requires a successful result.
    // run() is the blocking composition without caller stream ordering.
    ChipRun submit_chip_run(
        int32_t callable_id, ChipArgsView args, const CallConfig &config, volatile int32_t *accepted_state = nullptr,
        int32_t accepted_value = 0, void *caller_stream = nullptr, ChipRun *prepared_out = nullptr,
        bool framework_owned = false, std::shared_ptr<ChipRunCancelFlag> peer_cancel = nullptr,
        bool defer_launch = false
    );
    // Keep out and the stream through the last execution, including when
    // submission fails after preparation. Then call out.finalize_after_last_use().
    void submit_caller_owned_run(
        int32_t callable_id, const ChipStorageTaskArgs &args, const CallConfig &config, void *caller_stream,
        ChipRun &out
    );
    // The owner retains this worker, callable, storage and stream through
    // consumption and safe retirement; preparation does not launch device work.
    std::shared_ptr<NativeSubmissionState> prepare_chip_submission(
        int32_t callable_id, const CallArgumentSnapshot &values, const CallConfig &config, void *caller_stream
    );

    std::pair<int, bool> observe_framework_submissions();
    bool transfer_native_run(const ChipWorkerNativeRun &run, bool *context_destroyed);

    void close_chip_run_lane(bool report_run_error = true);
    /**
     * Stop the run lane admitting anything further, finishing every run that
     * has not launched without launching it. @see ChipRunLane::stop_admission.
     */
    void stop_chip_run_lane_admission() noexcept;
    /// Terminal CCU admission fence; keeps native carriers until all peers confirm stop.
    void fence_chip_run_lane() noexcept;

    // Per-callable_id preparation. Requires init() first and a callable_id
    // in [0, MAX_REGISTERED_CALLABLE_IDS) (cap 64). An ID that is already
    // registered is rejected; unregister it before reuse.
    void register_callable(int32_t callable_id, const void *callable);
    /// Register with a runtime-assigned ID in either initialization mode.
    int32_t register_callable(const void *callable, size_t callable_size);
    void unregister_callable(int32_t callable_id);

    /// Number of distinct callable_ids the AICPU has been asked to dlopen for
    /// on the bound device. Returns 0 when not initialized or the runtime
    /// variant has no per-cid registration support. Used by tests to assert
    /// that register_callable + repeated run do not trigger redundant
    /// AICPU dlopens.
    size_t aicpu_dlopen_count() const;

    /// Number of host-side dlopens (host_build_graph variant). Mirrors
    /// `aicpu_dlopen_count` for the trb path; returns 0 on device-orch variants.
    size_t host_dlopen_count() const;

    /// Cumulative successful AICore stream creations in the runner's pool.
    /// Both new pairs and replacements count. Reuse and bootstrap streams
    /// do not count. Simulation returns zero.
    size_t run_stream_set_create_count() const;

    /// Which device-side scheduler the most recent bind selected
    /// (SCHEDULER_RUNTIME_MODE_*); 0 when none was published. Only the a5
    /// host_build_graph runtime publishes one.
    uint32_t last_scheduler_runtime_mode() const;

    /// How many scheduler selections this worker's binds have published.
    size_t scheduler_mode_publish_count() const;

    /// Calls whose completion this worker has recorded and whose result has not
    /// been delivered yet, and the largest such backlog it has sampled.
    ///
    /// Each outstanding result keeps a native carrier until finalization
    /// returns it. Physical retirement frees the execution slot, so the
    /// result backlog can grow beyond the number of concurrent executions.
    /// The count includes calls whose finalization is still running.
    ///
    /// **Recorded, not probed.** A call whose device work has finished stays
    /// uncounted until a poll or wait records it, because establishing that
    /// on demand would mean a device call from a diagnostic read. So this is a
    /// lower bound on what the device has actually finished.
    ///
    /// The high-water mark is sampled wherever the backlog is counted — every
    /// preparation and every read of either accessor — so a backlog that grows
    /// and drains entirely between two samples is not recorded.
    size_t unobserved_completed_run_count() const noexcept;
    size_t unobserved_completed_run_high_water() const noexcept;

    void validate_new_memory_request() const;
    uint64_t malloc(size_t size);
    /** Transfer fresh VMM storage into this initialized owner; a refusal transfers no ownership. */
    void adopt_shared_buffer(
        uint64_t base, size_t logical_bytes, size_t physical_bytes, CallerStorageReleaseFn release_storage,
        void *storage
    );
    bool supports_shareable_storage() const noexcept;
    // Own rollback debt before acquiring storage; adoption transfers it to the allocator.
    void retain_pending_storage(CallerStorageReleaseFn release_storage, void *storage);
    void release_pending_storage(void *storage);
    void free(uint64_t ptr);
    void copy_to(uint64_t dst, uint64_t src, size_t size);
    void copy_from(uint64_t dst, uint64_t src, size_t size);

    bool host_ddr_mapping_supported() const noexcept;
    uint64_t map_host_ddr(uint64_t host, uint64_t bytes);
    void unmap_host_ddr(uint64_t host);
    /// Terminally stop admission and prove Host last use without unregistering
    /// mappings or resetting their device context. Failure retains all debt.
    /// True means quarantined carriers still require terminal owner teardown.
    bool quiesce_host_uses();

    /// One span of a caller device allocation a run names. The lane's
    /// vocabulary for the borrow it takes on a run's behalf; the wire form it
    /// becomes is the platform's (`CallerBufferSpan`).
    struct CallerDeviceSpan {
        uint64_t addr{0};
        uint64_t bytes{0};
    };

    /// Take `borrow_id`'s reference on the caller allocations covering `spans`,
    /// retaining every known allocation even if another span is external.
    /// For eager Kernel submissions only, the application prefix may include
    /// caller-owned external storage. The suffix always requires native owners.
    /// False refuses joined admission but can still hold lifetime references.
    /// Other native errors reject admission rather than granting a serial fallback.
    ///
    /// The three `device_*_caller_buffer(s)_ctx` entries are mandatory C ABI,
    /// like the rest of the `device_*_ctx` family: `init` resolves them with
    /// `RuntimeModule::required`, which throws when one is missing, so a bound runtime
    /// always has them. (The two `HostApiOps` entries this capability adds are
    /// the optional half — those are null-guarded, and a platform publishing
    /// neither behaves as it did.) False therefore means what the paragraph
    /// above says — at least one span named no caller allocation of this context — or that
    /// this worker holds no device context at all, which is only so before
    /// `init` and after `finalize`.
    bool borrow_caller_device_spans(
        uint64_t borrow_id, const CallerDeviceSpan *spans, size_t count,
        std::optional<size_t> kernel_application_count = std::nullopt
    );

    /// Drop the borrow. With `keep`, ordinary release is refused for the
    /// remaining device generation. Only a confirmed owner reset can retire
    /// that storage; a borrowed Kernel context cannot perform the reset.
    void release_caller_device_borrow(uint64_t borrow_id, bool keep) noexcept;

    /// Distributed communication primitives (optional — only available when
    /// the bound runtime exports comm_*).  Wraps the backend-neutral C API
    /// defined in src/<arch>/platform/include/host/comm.h.
    ///
    /// Unlike the raw C API (which takes a caller-owned aclrtStream),
    /// ChipWorker's comm_init owns ACL + stream lifetime internally:
    ///   - On onboard, comm_init drives ensure_acl_ready_ctx + creates an
    ///     aclrtStream via the DeviceRunner, stashes the stream, and pairs
    ///     it with comm_destroy which destroys it.  This keeps ACL out of
    ///     the Python layer (matching the doc's L2-boundary contract:
    ///     device-side lifecycle stays in C++, not leaking up as
    ///     ensure_acl_ready / aclrtCreateStream surface area).
    ///   - On sim, ACL / stream are no-ops; the stashed stream is null.
    ///
    /// Multi-domain bootstrap allocates a hidden base communicator plus one
    /// symmetric pool, then derives per-domain views with comm_derive_context.
    uint64_t comm_init(int rank, int nranks, const std::string &rootinfo_path);
    uint64_t comm_alloc_windows(uint64_t comm_handle, size_t win_size);
    uint64_t comm_get_local_window_base(uint64_t comm_handle);
    size_t comm_get_window_size(uint64_t comm_handle);
    uint64_t comm_derive_context(
        uint64_t comm_handle, const std::vector<uint32_t> &rank_ids, uint32_t domain_rank, size_t window_offset,
        size_t window_size
    );
    /// Allocate a fresh per-rank window for a subset identified by `rank_ids`.
    /// Only participating ranks call this with the same `allocation_id`.
    /// A nonempty `host_shm_name` selects Host backing. Only retained Host domains
    /// with all rank windows mapped and no auxiliary workspaces can join runs.
    /// Returns (device_ctx, local_window_base, actual_window_size).
    /// ownership_flag records cleanup responsibility, including an unpublished allocation
    /// retained after failure; a set flag does not imply a usable device context.
    std::tuple<uint64_t, uint64_t, size_t> comm_alloc_domain_windows(
        uint64_t comm_handle, uint64_t allocation_id, const std::vector<uint32_t> &rank_ids, uint32_t domain_rank,
        size_t window_size, uint32_t workspace_mask = 0, uint64_t *ownership_flag = nullptr,
        const std::string &host_shm_name = {}, const CommWorkspaceConfig *workspace_config = nullptr,
        bool retain_after_run = false
    );
    bool communication_cleanup_confirmed() const noexcept {
        return !comm_cleanup_unconfirmed_ && !ccu_cleanup_unconfirmed_ && unconfirmed_ccu_run_count_ == 0;
    }
    static constexpr uint32_t kCcuConfirmProducersStopped = 11;
    static constexpr uint32_t kCcuStopMissions = 12;
    /// The parent joins all producer confirmations before requesting mission stops.
    void control_ccu_terminal(uint32_t operation);
    /// Called after the parent confirms mission stops on all peers.
    void reclaim_stopped_ccu_owners();
    uint64_t register_ccu_callable(
        uint64_t comm_handle, uint64_t collective_id, int32_t callable_id, const std::vector<uint32_t> &rank_ids,
        uint32_t domain_rank, const simpler::ccu::ExpectedBuildIdentity &expected_identity, uint32_t workspace_mask,
        uint64_t allocation_id = 0, uint32_t ccu_id = UINT32_MAX
    );
    uint64_t prepare_ccu_run_set(
        uint64_t comm_handle, const std::vector<uint64_t> &registrations, uint64_t generation, uint64_t dispatch_id
    );
    int control_ccu_run_set(uint64_t comm_handle, uint64_t run_set_id, uint32_t operation);
    void release_ccu_registration(uint64_t comm_handle, uint64_t registration_id);
    uint64_t prepare_ccu_run(
        uint64_t comm_handle, uint64_t registration_id, uint64_t generation, uint64_t dispatch_id,
        uint64_t allocation_id
    );
    int control_ccu_run(uint64_t comm_handle, uint64_t allocation_id, uint32_t operation, uint64_t generation);
    /// Release the rank's resources after the caller drains all domain users.
    /// `allocation_id` identifies the allocation. `rank_count` is the subset
    /// size and `domain_rank` is the caller's dense rank in it. Backends with
    /// a subset barrier use those values for its participant count and rank.
    /// A2/A3 Host domains release registrations independently after the fence.
    void
    comm_release_domain_windows(uint64_t comm_handle, uint64_t allocation_id, size_t rank_count, uint32_t domain_rank);
    std::vector<uint8_t> comm_query_domain_fabric_handle(uint64_t comm_handle, uint64_t allocation_id);
    /// Locally roll back a domain the coordinating owner has never published to device users.
    void
    comm_abort_domain_windows(uint64_t comm_handle, uint64_t allocation_id, size_t rank_count, uint32_t domain_rank);
    std::tuple<std::vector<uint8_t>, uint64_t, size_t> comm_global_domain_prepare(
        uint64_t domain_id, uint32_t domain_rank, uint32_t rank_count, size_t window_size, uint32_t profile
    );
    uint64_t comm_global_domain_import(uint64_t domain_id, const std::vector<uint8_t> &descriptors);
    void comm_global_domain_release(uint64_t domain_id);
    void comm_global_domain_unmap(uint64_t domain_id);
    void comm_barrier(uint64_t comm_handle);
    void comm_destroy(uint64_t comm_handle);
    void comm_destroy_all();

    int device_id() const { return device_id_; }
    bool initialized() const { return initialized_; }
    bool is_wse_runtime() const { return wse_runtime_; }
    std::optional<ExecutionEnvironment> execution_environment() const { return execution_environment_; }
    unsigned pipeline_depth() const { return pipeline_contract_.pipeline_depth; }
    size_t runtime_slot_count() const { return runtime_bufs_.size(); }
    int native_prepare_mode() const;
    bool supports_concurrent_native_prepare() const;

    /** Whether this worker's context sizes its own concurrency. */
    bool automatic_admission() const { return automatic_admission_; }

    /**
     * Run-resource sets the context reports it can hold right now, or the
     * granted count when it does not size itself.
     */
    uint32_t admissible_run_resource_sets() const;

    /**
     * Give up every resource a waiting plan on this slot still holds.
     *
     * Called by the lane for a run it is abandoning that asked to wait, because
     * such a run holds things an unprepared run does not. Reports failure when
     * the run could still have reached the device, which the caller must treat
     * as a reason not to hand its borrows back.
     */
    int abort_run_plan(const ChipWorkerNativeRun &attempt);
    /**
     * Whether this worker may order one run's native submission behind
     * another's right now, which is both a runtime capability and a
     * moment-to-moment fact about the device streams.
     */
    bool supports_joined_native_launch() const;
    /**
     * Whether `run` may be ordered behind `predecessor` while both collect
     * swimlane diagnostics.
     *
     * Read-only: nothing is armed, reserved or submitted, so a false answer
     * costs the caller only the round it asked in, and a true answer is not a
     * reservation. The backend rechecks everything it would need when the
     * launch actually arms.
     */
    bool supports_joined_diagnostic_launch(const ChipWorkerNativeRun &run, const ChipWorkerNativeRun &predecessor);

    /**
     * The device context and the three credit entries, for a caller that must
     * keep calling them after this worker may be gone.
     *
     * Handed out once, to be copied into storage that outlives the worker: a
     * parked waiter reaches the runtime through that copy, never through
     * `worker->`, because the lane holds the worker as a raw pointer and a
     * waiter is exactly the thing that can outlive it.
     */
    using CreditGenerationFn = decltype(&simpler_diagnostic_credit_generation_ctx);
    using CreditWaitFn = decltype(&simpler_wait_diagnostic_credit_ctx);
    using CreditCancelFn = decltype(&simpler_cancel_diagnostic_credit_waits_ctx);

    struct CreditEntries {
        void *ctx = nullptr;
        CreditGenerationFn generation = nullptr;
        CreditWaitFn wait = nullptr;
        CreditCancelFn cancel = nullptr;
    };
    CreditEntries credit_entries() const {
        return CreditEntries{device_ctx_, credit_generation_fn_, credit_wait_fn_, credit_cancel_fn_};
    }
    /// Includes resources that cannot participate in ordered early launch.
    bool holds_live_comm_resources() const;
    /**
     * Declare whether this worker's host side still owns exported device
     * regions — resources this class does not itself create and so cannot see.
     *
     * While it does, no run is ordered behind another: those regions are
     * released before the child's device reset, so a run that could still be
     * naming them when a peer's failure ends the generation must not be queued
     * behind that peer.
     */
    void set_exported_device_regions_live(bool live) { exported_device_regions_live_ = live; }
    bool exported_device_regions_live() const { return exported_device_regions_live_; }

    /// Diagnostic snapshot of this run's opaque host storage, or zero when
    /// unavailable. The caller must exclude finalization while using the address.
    uint64_t runtime_buffer_addr(const ChipWorkerNativeRun &run) const;

    /// Committed GM heap base of one arena bank on the bound runner, or 0 when
    /// that bank has never been committed or the platform shares one arena set.
    uint64_t arena_bank_gm_heap_base(uint32_t bank_id) const;

    /// Retained temporary-buffer address the bound runner holds for one
    /// pipeline slot, or 0 while that slot holds none.
    uint64_t retained_temp_addr(uint32_t slot_id) const;
    size_t committed_device_memory() const;
    DeviceMemoryInfo device_memory_info() const;
    bool supports_heap_sizing() const noexcept;
    void require_heap_sizing_supported(const char *op) const;
    SimplerHeapProbeReport probe_heap(int32_t callable_id, const ChipStorageTaskArgs *args) const;
    void set_heap_capacity(uint64_t heap_bytes);
    bool has_fixed_memory_windows() const noexcept { return initialized_ && get_fixed_memory_window_fn_ != nullptr; }
    std::pair<uint64_t, uint64_t> get_fixed_memory_window(int32_t core_id, int32_t device_id = -1) const;
    std::pair<uint64_t, uint64_t>
    import_gm_range(uint64_t token, uint32_t source_device, uint64_t offset, uint64_t bytes);
    void release_gm_range(uint64_t token);

private:
    void require_callable_calendar_pgo_support(const ChipCallable &callable) const;

    struct DeviceGroup {
        std::string directory;
        std::vector<int32_t> device_ids;
    };
    std::optional<DeviceGroup> device_group_;
    using DestroyDeviceContextFn = void (*)(void *);
    using DeviceMallocCtxFn = void *(*)(void *, size_t);
    using DeviceFreeCtxFn = void (*)(void *, void *);
    using DeviceFreeCallerBufferCtxFn = decltype(&device_free_caller_buffer_ctx);
    using DeviceBorrowCallerBuffersCtxFn = decltype(&device_borrow_caller_buffers_ctx);
    using DeviceReleaseCallerBuffersCtxFn = decltype(&device_release_caller_buffers_ctx);
    using DeviceRegisterDomainOwnerCtxFn = decltype(&device_register_domain_owner_ctx);
    using DeviceDomainOwnerRegisteredCtxFn = decltype(&device_domain_owner_registered_ctx);
    using DeviceBeginDomainReleaseCtxFn = decltype(&device_begin_domain_release_ctx);
    using DeviceFinishDomainReleaseCtxFn = decltype(&device_finish_domain_release_ctx);
    using DeviceBeginDomainSessionReleaseCtxFn = decltype(&device_begin_domain_session_release_ctx);
    using DeviceFinishDomainSessionReleaseCtxFn = decltype(&device_finish_domain_session_release_ctx);
    using CommQueryDomainAllocationFn = decltype(&comm_query_domain_allocation);

    using CopyToDeviceCtxFn = int (*)(void *, void *, const void *, size_t);
    using CopyFromDeviceCtxFn = int (*)(void *, void *, const void *, size_t);
    using GetRuntimeSizeFn = size_t (*)();
    using GetRuntimeAlignmentFn = size_t (*)();
    using GetCommittedDeviceMemoryFn = size_t (*)(void *);
    using GetDeviceMemoryInfoFn = decltype(&device_memory_info_ctx);
    using GetFixedMemoryWindowFn = decltype(&get_fixed_memory_window_ctx);
    using GetDomainMemoryWindowFn = decltype(&get_domain_memory_window_ctx);
    using ImportGmRangeFn = decltype(&import_gm_range_ctx);
    using ReleaseGmRangeFn = decltype(&release_gm_range_ctx);
    // From host_runtime.so. Single platform-side init that does (a) thread
    // attach + device-id record, (b) executor binary takeover, (c) onboard
    // CANN dlog sync, (d) async-DMA workspace provisioning. Reads the current
    // log level off HostLogger itself.
    using SimplerInitFn = decltype(&simpler_init);
    using SimplerRegisterCallableFn = int (*)(void *, int32_t, const void *);
    using SimplerRunFn = decltype(&simpler_run);
    using SimplerPrepareRunFn = decltype(&simpler_prepare_run);
    using SimplerNativeRunFn = decltype(&simpler_launch_run);
    using SimplerFinalizeRunFn = decltype(&simpler_finalize_run_with_detail);
    using ObserveFrameworkSubmissionsFn = decltype(&simpler_observe_framework_submissions);
    using SimplerJoinedLaunchFn = decltype(&simpler_launch_run_joined);
    using ValidateExecutionContextFn = decltype(&simpler_validate_execution_context);
    using ValidateCallerStreamFn = decltype(&simpler_validate_caller_stream);
    // Optional ACL symbols use SDK pointer arguments. The status pointer
    // addresses opaque storage for the SDK enum, not a C++ int object.
    using AclCaptureInfoFn = int (*)(void *, void *, void **);
    using AclModelDestroyRegisterFn = int (*)(void *, void (*)(void *), void *);
    using CallerStreamLaunchFn = decltype(&simpler_launch_run_on_stream);
    // Resolved optionally rather than through `RuntimeModule::required`: only onboard
    // modules carry the retention fixture, so a hard requirement would oblige
    // every simulated and stand-in runtime to export a stub of it.
    using SimplerProbeRunRetentionFn = decltype(&simpler_probe_run_retention);
    using GetTeardownReportFn = decltype(&get_teardown_report);
    using SupportsConcurrentNativePrepareFn = int (*)(void *);
    using SupportsJoinedDiagnosticLaunchFn = int (*)(void *, void *, void *);
    using GetArenaBankGmHeapBaseFn = uint64_t (*)(void *, uint32_t);
    using GetRetainedTempAddrFn = uint64_t (*)(void *, uint32_t);
    using GetPipelineContractFn = const PipelineContract *(*)();
    using GetA5CalendarHostContractVersionFn = decltype(&simpler_a5_calendar_host_contract_version);
    using SimplerUnregisterCallableFn = int (*)(void *, int32_t);
    using GetAicpuDlopenCountFn = size_t (*)(void *);
    using FinalizeDeviceFn = int (*)(void *);
    using ExecutionEnvironmentReleasableFn = int (*)(void *);
    using EnsureAclReadyFn = int (*)(void *, int);
    using CreateCommStreamFn = void *(*)(void *);
    using DestroyCommStreamFn = int (*)(void *, void *);
    using CommInitFn = void *(*)(int, int, void *, const char *);
    using BindWorkerCommFn = void (*)(DeviceContextHandle, void *);
    using CommAllocWindowsFn = int (*)(void *, size_t, uint64_t *);
    using CommGetLocalWindowBaseFn = int (*)(void *, uint64_t *);
    using CommGetWindowSizeFn = int (*)(void *, size_t *);
    using CommDeriveContextFn = int (*)(void *, const uint32_t *, size_t, uint32_t, size_t, size_t, uint64_t *);
    using CommAllocDomainWindowsFn = int (*)(
        void *, uint64_t, const uint32_t *, size_t, uint32_t, size_t, uint32_t, uint64_t *, uint64_t *, size_t *,
        const CommWorkspaceConfig *
    );
    using CommAllocHostDomainWindowsFn = int (*)(
        void *, uint64_t, const uint32_t *, size_t, uint32_t, size_t, uint32_t, const char *, uint64_t *, uint64_t *,
        size_t *, const CommWorkspaceConfig *
    );
    using CommReleaseDomainWindowsFn = int (*)(void *, uint64_t, size_t, uint32_t);
    using CommQueryDomainFabricHandleFn = int (*)(void *, uint64_t, uint8_t *, size_t);
    using CommRegisterCcuCallableFn = int (*)(
        void *, uint32_t, uint64_t, const uint32_t *, size_t, uint32_t, const void *, size_t, const uint8_t *,
        const uint8_t *, uint64_t *
    );
    using CommPrepareCcuRunFn = int (*)(void *, uint64_t, uint64_t, uint64_t, uint64_t *);
    using CommGlobalDomainPrepareFn =
        int (*)(uint64_t, uint32_t, uint32_t, size_t, uint32_t, CommGlobalDomainDescriptor *, uint64_t *);
    using CommGlobalDomainImportFn = int (*)(uint64_t, const CommGlobalDomainDescriptor *, size_t, uint64_t *);
    using CommGlobalDomainReleaseFn = int (*)(uint64_t);
    using CommBarrierFn = int (*)(void *);
    using CommNotifyCleanupFailedFn = void (*)(void *);
    using CommDestroyFn = int (*)(void *);

    struct CommSession {
        void *handle = nullptr;
        void *stream = nullptr;
        bool is_base = false;
        bool handle_consumed = false;
        uint64_t owner_pid = 0;
        uint64_t device_ctx = 0;
        uint64_t local_window_base = 0;
        size_t window_size = 0;
        int nranks = 0;
    };

    void *create_comm_stream_checked(const char *op_name);
    int destroy_comm_stream_best_effort(void *stream, int *rc);
    CommSession *find_comm_session(uint64_t comm_handle);
    CommSession *create_comm_session(void *handle, void *stream, bool is_base, int nranks = 0);
    int destroy_comm_session(CommSession &session);
    int destroy_comm_sessions();
    void release_domain_windows(
        uint64_t comm_handle, uint64_t allocation_id, size_t rank_count, uint32_t domain_rank, bool abort_initialization
    );
    enum class CommReleaseMode { LocalAbort, Collective, CollectiveWithVote };
    template <typename Begin, typename Vote, typename Release, typename Finish>
    int run_comm_release(
        void *handle, bool has_owner, CommReleaseMode mode, const char *invalid_owner, Begin begin, Vote vote,
        Release release, Finish finish
    );
    uint64_t create_base_comm(int rank, int nranks, const std::string &rootinfo_path);
    int clear_comm_sessions();
    bool has_recoverable_ccu_runs() const noexcept;
    void notify_comm_session_cleanup_failed(const CommSession &session) const noexcept;
    void notify_comm_cleanup_failed() const noexcept;
    void notify_untracked_comm_handle_cleanup_failed(void *handle) const noexcept;
    void retain_unconfirmed_comm_cleanup() noexcept;
    void retain_unconfirmed_ccu_cleanup() noexcept;
    void retain_unconfirmed_comm_stream(void *stream);
    void require_comm_cleanup_confirmed() const;
    void require_ccu_run_admission() const;
    void control_tracked_ccu_runs(uint32_t control);
    void require_native_ccu_producers_stopped() const;
    void observe_native_ccu_producers();
    void fence_chip_run_lane_impl(bool require_peer_barrier) noexcept;
    void release_standalone_ccu_fence() noexcept;
    bool has_irrecoverable_comm_failure() const noexcept;
    bool has_retryable_comm_deferral() const noexcept;
    void require_comm_reclamation_permanently_safe() const;
    void require_comm_reclamation_safe() const;

    std::shared_ptr<RuntimeModule> runtime_module_;
    decltype(&simpler_allocate_program_input) allocate_program_input_{nullptr};
    void capture_program_inputs(int32_t callable_id, NativeCallArguments &call) const;
    DestroyDeviceContextFn destroy_device_context_fn_ = nullptr;
    DeviceMallocCtxFn device_malloc_ctx_fn_ = nullptr;
    DeviceFreeCtxFn device_free_ctx_fn_ = nullptr;
    DeviceFreeCallerBufferCtxFn device_free_caller_buffer_ctx_fn_ = nullptr;
    DeviceBorrowCallerBuffersCtxFn device_borrow_caller_buffers_ctx_fn_ = nullptr;
    decltype(&device_borrow_kernel_buffers_ctx) device_borrow_kernel_buffers_ctx_fn_ = nullptr;
    DeviceReleaseCallerBuffersCtxFn device_release_caller_buffers_ctx_fn_ = nullptr;
    DeviceRegisterDomainOwnerCtxFn device_register_domain_owner_ctx_fn_ = nullptr;
    DeviceDomainOwnerRegisteredCtxFn device_domain_owner_registered_ctx_fn_ = nullptr;
    DeviceBeginDomainReleaseCtxFn device_begin_domain_release_ctx_fn_ = nullptr;
    DeviceFinishDomainReleaseCtxFn device_finish_domain_release_ctx_fn_ = nullptr;
    DeviceBeginDomainSessionReleaseCtxFn device_begin_domain_session_release_ctx_fn_ = nullptr;
    DeviceFinishDomainSessionReleaseCtxFn device_finish_domain_session_release_ctx_fn_ = nullptr;
    CommQueryDomainAllocationFn comm_query_domain_allocation_fn_ = nullptr;

    CopyToDeviceCtxFn copy_to_device_ctx_fn_ = nullptr;
    CopyFromDeviceCtxFn copy_from_device_ctx_fn_ = nullptr;
    GetRuntimeSizeFn get_runtime_size_fn_ = nullptr;
    GetRuntimeAlignmentFn get_runtime_alignment_fn_ = nullptr;
    GetCommittedDeviceMemoryFn device_committed_memory_fn_ = nullptr;
    GetDeviceMemoryInfoFn device_memory_info_fn_ = nullptr;
    GetFixedMemoryWindowFn get_fixed_memory_window_fn_ = nullptr;
    GetDomainMemoryWindowFn get_domain_memory_window_fn_ = nullptr;
    ImportGmRangeFn import_gm_range_fn_ = nullptr;
    ReleaseGmRangeFn release_gm_range_fn_ = nullptr;
    SimplerInitFn simpler_init_fn_ = nullptr;
    SimplerRegisterCallableFn register_callable_fn_ = nullptr;
    using SimplerRegisterCallableV2Fn = decltype(&simpler_register_callable_v2);
    SimplerRegisterCallableV2Fn register_callable_v2_fn_ = nullptr;
    SimplerRunFn run_fn_ = nullptr;
    SimplerPrepareRunFn prepare_caller_run_fn_ = nullptr;
    SimplerPrepareRunFn prepare_run_fn_ = nullptr;
    SimplerNativeRunFn launch_run_fn_ = nullptr;
    ValidateExecutionContextFn validate_execution_context_fn_ = nullptr;
    ValidateCallerStreamFn validate_caller_stream_fn_ = nullptr;
    AclCaptureInfoFn acl_capture_info_fn_ = nullptr;
    AclModelDestroyRegisterFn acl_model_destroy_register_fn_ = nullptr;
    CallerStreamLaunchFn launch_run_on_stream_fn_ = nullptr;
    using CallerStreamSubmitFn = decltype(&simpler_submit_run_on_stream);
    CallerStreamSubmitFn submit_run_on_stream_fn_ = nullptr;
    SimplerJoinedLaunchFn launch_run_joined_fn_ = nullptr;
    decltype(&simpler_enqueue_run_held) enqueue_run_held_fn_ = nullptr;
    decltype(&simpler_release_execution_gate) release_execution_gate_fn_ = nullptr;
    decltype(&supports_execution_gate_ctx) supports_execution_gate_fn_ = nullptr;
    SimplerNativeRunFn poll_run_fn_ = nullptr;
    SimplerNativeRunFn query_run_completion_fn_ = nullptr;
    SimplerNativeRunFn observes_shared_streams_fn_ = nullptr;
    decltype(&simpler_bind_peer_cancel) peer_cancel_fn_ = nullptr;
    SimplerNativeRunFn wait_run_fn_ = nullptr;
    SimplerNativeRunFn wait_run_completion_fn_ = nullptr;
    decltype(&simpler_progress_run_observation) progress_run_observation_fn_ = nullptr;
    SimplerFinalizeRunFn finalize_run_fn_ = nullptr;
    SimplerNativeRunFn transfer_completed_run_fn_ = nullptr;
    ObserveFrameworkSubmissionsFn observe_framework_submissions_fn_ = nullptr;
    SimplerProbeRunRetentionFn probe_run_retention_fn_ = nullptr;
    GetTeardownReportFn get_teardown_report_fn_ = nullptr;
    // The first captured teardown observation, kept by value so it outlives
    // the context destruction and the dlclose that follow a successful
    // finalize. Write-once: a later finalize cannot replace a real result.
    SimplerTeardownReport teardown_report_{};
    bool teardown_report_captured_ = false;
    using SimplerSetRetainRunsFn = decltype(&simpler_set_retain_runs_ctx);
    using SimplerSetRetainedEpochLimitFn = decltype(&simpler_set_retained_epoch_limit_ctx);
    using SimplerSetRunResourceGrantFn = decltype(&simpler_set_run_resource_grant_ctx);
    using SimplerFlushDiagnosticsFn = decltype(&simpler_flush_diagnostics_ctx);
    SimplerSetRetainRunsFn set_retain_runs_fn_ = nullptr;
    // Optional: a module built before the capacity grant exports no such
    // symbol, and a null pointer leaves `retained_epoch_limit_granted_` at the
    // shipped figure.
    SimplerSetRetainedEpochLimitFn set_retained_epoch_limit_fn_ = nullptr;
    SimplerSetRunResourceGrantFn set_run_resource_grant_fn_ = nullptr;
    // What the backend actually granted, recorded only on a success return.
    // The joined-diagnostic gate reads it, so a refused request can never let
    // the lane order more runs than the collector can hold.
    size_t retained_epoch_limit_granted_ = simpler::dfx::runs::kMaxOpenEpochs;
    using SimplerSetWorkspaceBudgetFn = decltype(&simpler_set_workspace_budget_ctx);
    using SimplerAdmissibleRunResourceSetsFn = decltype(&simpler_admissible_run_resource_sets_ctx);
    using SimplerAbortRunPlanFn = decltype(&simpler_abort_run_plan_ctx);
    using SimplerEnableWorkspaceManagementFn = decltype(&simpler_enable_workspace_management_ctx);
    using SimplerGetWorkspaceReportFn = decltype(&simpler_get_workspace_report_ctx);
    using SimplerHeapSizingSupportedFn = decltype(&simpler_heap_sizing_supported);
    using SimplerProbeHeapBytesFn = decltype(&simpler_probe_heap_bytes_ctx);
    using SimplerSetHeapCapacityFn = decltype(&simpler_set_heap_capacity_ctx);
    class HeapControlLease {
    public:
        HeapControlLease(const ChipWorker *worker, ChipRunLane *lane) noexcept :
            worker_(worker),
            lane_(lane) {}
        HeapControlLease(const HeapControlLease &) = delete;
        HeapControlLease &operator=(const HeapControlLease &) = delete;
        HeapControlLease(HeapControlLease &&other) noexcept :
            worker_(std::exchange(other.worker_, nullptr)),
            lane_(std::exchange(other.lane_, nullptr)) {}
        HeapControlLease &operator=(HeapControlLease &&) = delete;
        ~HeapControlLease() noexcept;
        ChipRunLane *lane() const noexcept { return lane_; }

    private:
        const ChipWorker *worker_{nullptr};
        ChipRunLane *lane_{nullptr};
    };
    [[nodiscard]] HeapControlLease acquire_idle_heap_control_lease(const char *op) const;
    SimplerSetWorkspaceBudgetFn set_workspace_budget_fn_ = nullptr;
    SimplerAdmissibleRunResourceSetsFn admissible_run_resource_sets_fn_ = nullptr;
    SimplerAbortRunPlanFn abort_run_plan_fn_ = nullptr;
    bool automatic_admission_ = false;
    // Resolved for the retained compatibility entry, which a direct C caller
    // may still invoke before init. `init` no longer calls it: the program
    // init entry installs the manager for every caller.
    SimplerEnableWorkspaceManagementFn enable_workspace_management_fn_ = nullptr;
    SimplerGetWorkspaceReportFn get_workspace_report_fn_ = nullptr;
    SimplerHeapSizingSupportedFn heap_sizing_supported_fn_ = nullptr;
    SimplerProbeHeapBytesFn probe_heap_bytes_fn_ = nullptr;
    SimplerSetHeapCapacityFn set_heap_capacity_fn_ = nullptr;
    bool heap_sizing_supported_{false};
    // Latched when init accepted a budget. A caller protecting teardown reads
    // this, never "the last query worked", so a failed query cannot pass for a
    // context that never had a budget.
    // Management and a finite limit are separate predicates: a managed context
    // may enforce no limit, and the report must not confuse the two.
    bool workspace_managed_ = false;
    bool workspace_limit_latched_ = false;
    SimplerFlushDiagnosticsFn flush_diagnostics_fn_ = nullptr;
    SupportsConcurrentNativePrepareFn supports_concurrent_native_prepare_fn_ = nullptr;
    SupportsConcurrentNativePrepareFn supports_joined_native_launch_fn_ = nullptr;
    SupportsJoinedDiagnosticLaunchFn supports_joined_diagnostic_launch_fn_ = nullptr;
    // The credit bridge. A runtime that exports none of these leaves the
    // slots null, which degrades to "no credit wait": the caller re-asks on
    // its own next pass, exactly as it does today.
    CreditGenerationFn credit_generation_fn_ = nullptr;
    CreditWaitFn credit_wait_fn_ = nullptr;
    CreditCancelFn credit_cancel_fn_ = nullptr;
    GetArenaBankGmHeapBaseFn get_arena_bank_gm_heap_base_fn_ = nullptr;
    GetRetainedTempAddrFn get_retained_temp_addr_fn_ = nullptr;
    SimplerUnregisterCallableFn unregister_callable_fn_ = nullptr;
    GetAicpuDlopenCountFn get_aicpu_dlopen_count_fn_ = nullptr;
    GetAicpuDlopenCountFn get_host_dlopen_count_fn_ = nullptr;
    GetAicpuDlopenCountFn get_run_stream_set_create_count_fn_ = nullptr;
    // Resolved optionally rather than through `RuntimeModule::required`: only the a5
    // host_build_graph module records a scheduler selection, so a hard
    // requirement would oblige every other runtime to export a stub.
    using GetLastSchedulerRuntimeModeFn = uint32_t (*)(void *);
    GetLastSchedulerRuntimeModeFn get_last_scheduler_runtime_mode_fn_ = nullptr;
    GetAicpuDlopenCountFn get_scheduler_mode_publish_count_fn_ = nullptr;
    FinalizeDeviceFn finalize_device_fn_ = nullptr;
    ExecutionEnvironmentReleasableFn execution_environment_releasable_fn_ = nullptr;
    EnsureAclReadyFn ensure_acl_ready_fn_ = nullptr;
    CreateCommStreamFn create_comm_stream_fn_ = nullptr;
    DestroyCommStreamFn destroy_comm_stream_fn_ = nullptr;
    CommInitFn comm_init_fn_ = nullptr;
    BindWorkerCommFn bind_worker_comm_fn_ = nullptr;
    CommAllocWindowsFn comm_alloc_windows_fn_ = nullptr;
    CommGetLocalWindowBaseFn comm_get_local_window_base_fn_ = nullptr;
    CommGetWindowSizeFn comm_get_window_size_fn_ = nullptr;
    CommDeriveContextFn comm_derive_context_fn_ = nullptr;
    CommAllocDomainWindowsFn comm_alloc_domain_windows_fn_ = nullptr;
    CommAllocHostDomainWindowsFn comm_alloc_host_domain_windows_fn_ = nullptr;
    CommReleaseDomainWindowsFn comm_release_domain_windows_fn_ = nullptr;
    CommQueryDomainFabricHandleFn comm_query_domain_fabric_handle_fn_ = nullptr;
    CommReleaseDomainWindowsFn comm_abort_domain_windows_fn_ = nullptr;
    CommReleaseDomainWindowsFn comm_defer_domain_release_vote_fn_ = nullptr;
    using CommRegisterDomainCcuFn = int (*)(
        void *, uint64_t, uint64_t, uint32_t, const void *, size_t, const uint8_t *, const uint8_t *, uint64_t *
    );
    using CommPrepareCcuRunSetFn = int (*)(void *, const uint64_t *, size_t, uint64_t, uint64_t *, uint64_t *);
    using CommControlCcuRunSetFn = int (*)(void *, uint64_t, uint32_t);
    using CommReleaseCcuRegistrationFn = int (*)(void *, uint64_t);
    CommRegisterDomainCcuFn comm_register_domain_ccu_fn_ = nullptr;
    CommPrepareCcuRunSetFn comm_prepare_ccu_run_set_fn_ = nullptr;
    CommControlCcuRunSetFn comm_control_ccu_run_set_fn_ = nullptr;
    CommReleaseCcuRegistrationFn comm_release_ccu_registration_fn_ = nullptr;
    std::map<std::pair<uint64_t, uint64_t>, uint64_t> ccu_run_set_dispatches_;
    CommRegisterCcuCallableFn comm_register_ccu_callable_fn_ = nullptr;
    CommPrepareCcuRunFn comm_prepare_ccu_run_fn_ = nullptr;
    using CommControlCcuRunFn = int (*)(void *, uint64_t, uint32_t, uint64_t);
    CommControlCcuRunFn comm_control_ccu_run_fn_ = nullptr;
    CommGlobalDomainPrepareFn comm_global_domain_prepare_fn_ = nullptr;
    CommGlobalDomainImportFn comm_global_domain_import_fn_ = nullptr;
    decltype(&comm_query_global_domain_allocation) comm_query_global_domain_allocation_fn_ = nullptr;
    CommGlobalDomainReleaseFn comm_global_domain_release_fn_ = nullptr;
    CommGlobalDomainReleaseFn comm_global_domain_unmap_fn_ = nullptr;
    CommBarrierFn comm_barrier_fn_ = nullptr;
    CommNotifyCleanupFailedFn comm_notify_cleanup_failed_fn_ = nullptr;
    CommDestroyFn comm_destroy_fn_ = nullptr;
    CommDestroyFn comm_defer_destroy_vote_fn_ = nullptr;
    void *device_ctx_ = nullptr;
    std::vector<CommSession> comm_sessions_;
    // Empty spans retain the identity of an untracked or partially initialized allocation.
    struct JoinedDomainAllocation {
        size_t rank_count;
        uint32_t domain_rank;
        std::vector<CallerDeviceSpan> spans;
    };
    std::map<std::pair<uint64_t, uint64_t>, JoinedDomainAllocation> joined_domain_spans_;
    uint64_t comm_join_generation_ = 1;
    bool comm_join_unsupported_ = false;
    void advance_comm_join_generation();
    /// Zero rejects early launch. A nonzero generation identifies the complete domain snapshot.
    uint64_t joined_comm_generation() const;
    uint64_t append_joined_comm_spans(std::vector<CallerDeviceSpan> &spans) const;
    std::unordered_map<uint64_t, size_t> comm_session_index_;
    std::unordered_set<uint64_t> consumed_comm_handles_;
    struct GlobalDomain {
        enum class Phase { Incomplete, Prepared, Imported, Closing, Unmapped };
        Phase phase = Phase::Incomplete;
        size_t ranks = 0;
        uint64_t local_base = 0;
        size_t mapping_size = 0;
        std::vector<CallerDeviceSpan> spans;
    };
    std::unordered_map<uint64_t, GlobalDomain> global_domains_;
    // Direct MPI has no CommHandle. Use the stable table identity as the registry namespace only.
    uint64_t global_domain_session() const { return reinterpret_cast<uint64_t>(&global_domains_); }
    void register_domain_owner(uint64_t session, uint64_t id, const std::vector<CommAllocationSpan> &views);
    void reclaim_global_domain(uint64_t id, const GlobalDomain &domain, bool unmap);
    uint64_t base_comm_handle_ = 0;
    bool pending_session_marker_error_ = false;
    // Only matching, confirmed stream stop retires a launched CCU generation.
    std::set<std::tuple<uint64_t, uint64_t, uint64_t>> unstopped_ccu_runs_;
    std::set<std::tuple<uint64_t, uint64_t, uint64_t>> unconfirmed_ccu_runs_;
    std::atomic<size_t> unconfirmed_ccu_run_count_{0};
    mutable std::mutex ccu_preparation_mu_;
    std::unordered_map<uint64_t, uint64_t> prepared_ccu_workspaces_;
    std::map<std::tuple<uint64_t, uint64_t, uint64_t>, uint64_t> ccu_preparation_keys_;
    std::unordered_map<int32_t, RegisteredCallableArtifacts> callable_artifacts_;

    uint32_t resource_bank_for_slot(uint32_t kind, uint32_t slot_id) const;
    RegionBanks region_banks_for_slot(uint32_t slot_id) const;

    enum class NativeRunPhase : uint8_t {
        PREPARING,
        PREPARED,
        ENQUEUED_HELD,
        LAUNCHED,
        REAPED,
        CALLER_SUBMITTED,
        ISOLATED,  // Destruction is unproven. No operation can enter this carrier again.
        RETIRED,   // The carrier has been detached. Only handle diagnostics remain.
    };
    class PreparedRunIncompatible : public std::runtime_error {
    public:
        using std::runtime_error::runtime_error;
    };
    /**
     * This run's device resources are not available yet, and a consumer that
     * holds some of them has a finish this context will reach.
     *
     * Distinct from `PreparedRunIncompatible`, which is about a layout two runs
     * cannot share and clears when the run ahead retires, and from a failure,
     * which ends the run. The caller keeps the run queued with everything it
     * holds; the worker's saved plan is what the next attempt continues from,
     * so the caller's orchestration callback is not invoked again.
     */
    class PreparedRunResourceWait : public std::runtime_error {
    public:
        using std::runtime_error::runtime_error;
    };
    class RuntimeStorage {
    public:
        RuntimeStorage() = default;
        RuntimeStorage(size_t size, size_t alignment, std::shared_ptr<RuntimeModule> module);
        ~RuntimeStorage();
        RuntimeStorage(RuntimeStorage &&other) noexcept;
        RuntimeStorage &operator=(RuntimeStorage &&other) noexcept;
        RuntimeStorage(const RuntimeStorage &) = delete;
        RuntimeStorage &operator=(const RuntimeStorage &) = delete;

        // Unproven completion retains the allocation for the process lifetime.
        void *data() { return data_; }
        const void *data() const { return data_; }
        size_t size() const noexcept { return size_; }

        /**
         * Give up ownership of the block without freeing it.
         *
         * For a run whose carrier could not be proved destroyed. The block then
         * outlives this object, which is the whole point: a carrier the device
         * or the AICPU may still reach must not have its bytes returned to the
         * allocator, and no owner that dies can keep it. Deliberately a leak —
         * a bounded one, with the reason logged, which is what the alternative
         * of reusing those bytes cannot offer.
         */
        void abandon() noexcept;

    private:
        void *data_{nullptr};
        size_t size_{0};
        std::shared_ptr<RuntimeModule> module_;
    };

    friend class ChipWorkerNativeRun;
    // Only the immutable identity may be read without native_run_mu_. Storage
    // can be accessed outside the lock during prepare, a lease or finalization.
    struct NativeRunEntry {
        NativeRunEntry(
            ChipWorker &worker, uint32_t slot, uint64_t lease_generation, uint64_t run = 0, uint64_t dispatch = 0
        ) noexcept :
            owner(&worker),
            slot_id(slot),
            generation(lease_generation),
            run_id(run),
            dispatch_id(dispatch) {}

        ChipWorker *const owner;
        const uint32_t slot_id;
        const uint64_t generation;
        const uint64_t run_id;
        const uint64_t dispatch_id;
        // The runtime borrows this snapshot through cleanup, which worker teardown
        // may perform after the lane and client have dropped their handles.
        std::shared_ptr<const NativeCallArguments> call;
        RuntimeStorage storage;
        NativeRunPhase phase{NativeRunPhase::PREPARING};
        bool op_in_flight{false};
        bool finalize_reserved{false};
        // PREPARED can survive a partially submitted launch failure.
        bool launch_attempted{false};
        // Physical stop observed without retiring the runtime's execution owners.
        bool producer_stop_confirmed{false};
        /** First writer wins: an established error is never replaced by a later one. */
        int pending_rc{0};
        bool pending_rc_set{false};
        bool result_observed{false};
        bool permits_prepared_successor{false};

        bool idle_for_teardown() const noexcept {
            return phase != NativeRunPhase::PREPARING && !op_in_flight && !finalize_reserved;
        }

        bool blocks_slot_reuse() const noexcept {
            return finalize_reserved || (phase != NativeRunPhase::REAPED && phase != NativeRunPhase::CALLER_SUBMITTED);
        }
    };
    /** What the storage tag says after a finalize that reached the C entry. */
    enum class RunStorageTag : uint8_t { Destroyed, Canonical, Retained, Noncanonical };
    /** Which operation a lease is being taken for; decides blocking and the admitted phases. */
    enum class NativeRunOp : uint8_t {
        Launch,
        HeldEnqueue,
        HeldClaimPredecessor,
        ReleaseGate,
        BindPeerCancel,
        Poll,
        QueryCompletion,
        InspectStorage,
        WaitCompletion,
        Wait,
        Finalize,
        Probe,
        Predecessor,
        ProbeSuccessor
    };
    /** Why a lease was refused, or that the run had already completed. */
    enum class LeaseStatus : uint8_t { Acquired, AlreadyComplete, Stale, Reserved, Busy };
    ChipWorkerNativeRun prepare_native_run_on_slot(
        int32_t callable_id, std::shared_ptr<const NativeCallArguments> call, const CallConfig &config,
        PipelineSlotLease lease, uint64_t run_id, uint64_t dispatch_id, volatile int32_t *accepted_state,
        int32_t accepted_value, bool admit_pipeline_generation, NativeRunProvenance provenance,
        SimplerPrepareRunFn prepare, ChipWorkerNativeRun *waiting_attempt = nullptr
    );
    void submit_native_run_to_caller(const ChipWorkerNativeRun &run, void *caller_stream);
    bool supports_execution_gate() const;
    // The predecessor supplies only the execution claim, never a device event.
    bool
    enqueue_native_run_held(const ChipWorkerNativeRun &run, const ChipWorkerNativeRun *predecessor, bool &credit_full);
    void release_native_run_held(const ChipWorkerNativeRun &run);
    bool progress_native_run_observation(const ChipWorkerNativeRun &run);
    bool poll_native_run_impl(const ChipWorkerNativeRun &run, bool observation_requested);
    void wait_native_run_completion(const ChipWorkerNativeRun &run);
    std::exception_ptr cleanup_native_runs_noexcept() noexcept;
    std::exception_ptr stop_and_cleanup_native_runs();
    void clear_runtime_binding(bool release_device_reservation = true);
    void abandon_after_failed_teardown(std::exception_ptr error) noexcept;
    /** How many runs remain tracked and not proved destroyed, including live runs. */
    size_t unproven_native_run_count() const noexcept;
    bool has_isolated_native_run() const noexcept;
    /**
     * Detach the run storage of every run not proved destroyed.
     *
     * Return the number of blocks retained for the rest of the process.
     */
    size_t abandon_unproven_native_run_storage() noexcept;

    /** Fill the write-once teardown copy from the still-live context; never throws. */
    void capture_teardown_report_noexcept() noexcept;

    friend struct ChipRunLaneState;
    friend class ChipRunLane;
    friend class ChipRun;
    friend class NativeSubmissionState;
    bool wse_runtime_{false};
    int signature_capacity() const;
    ChipRunArgs snapshot_args(ChipArgsView args) const;
    bool is_device_kernel(ChipArgsView args, const CallConfig &config) const;
    void configure_runtime_storage(uint32_t slots, size_t size, size_t alignment);
    // Slots start empty and cache at most one idle host carrier each. A live
    // run owns its carrier until finalize, even if its slot is reused earlier.
    size_t runtime_storage_size_{0};
    size_t runtime_storage_alignment_{0};
    std::vector<RuntimeStorage> runtime_bufs_;
    // The worker owns cleanup even when every caller has dropped its handle.
    // Retirement detaches storage before the last external handle can outlive it.
    std::unordered_set<std::shared_ptr<NativeRunEntry>> native_runs_;
    mutable std::mutex native_run_mu_;
    bool native_runs_closing_{false};
    mutable size_t active_heap_controls_{0};
    std::atomic<uint64_t> execution_process_id_{0};
    /**
     * Retired-but-unobserved entries, and the largest count sampled so far.
     * Counting walks the active runs, so it requires `native_run_mu_` held.
     */
    size_t count_unobserved_completed_locked() const noexcept;
    mutable size_t unobserved_completed_high_water_{0};
    void validate_execution_process() const;
    /** Signalled whenever an operation lease is released or a run entry is removed. */
    mutable std::condition_variable native_run_ops_done_;

    // Both entries are reserved together under native_run_mu_. While the
    // lease is held, finalization must wait before touching either carrier.
    class NativeRunOpLease {
    public:
        explicit NativeRunOpLease(
            LeaseStatus status, NativeRunEntry *entry = nullptr, NativeRunEntry *predecessor = nullptr
        ) noexcept;
        NativeRunOpLease(const NativeRunOpLease &) = delete;
        NativeRunOpLease &operator=(const NativeRunOpLease &) = delete;
        ~NativeRunOpLease();

        const LeaseStatus status;
        NativeRunEntry *const entry;
        NativeRunEntry *const predecessor;
    };
    bool launch_leased_run(
        const ChipWorkerNativeRun &run, const NativeRunOpLease &lease, void *caller_stream,
        bool *observes_shared_streams
    );
    enum class LeaseWait : uint8_t { Block, Immediate };
    [[nodiscard]] NativeRunOpLease acquire_native_run_op(
        const ChipWorkerNativeRun &run, NativeRunOp op, const ChipWorkerNativeRun *predecessor = nullptr,
        LeaseWait wait = LeaseWait::Block
    );
    /** Classify the storage tag the runtime leaves behind, without dereferencing the object. */
    RunStorageTag read_run_storage_tag(const void *storage) const noexcept;
    /** Which run phases one operation may be taken for. */
    static bool native_run_op_admits_phase(NativeRunOp op, NativeRunPhase phase);
    /** Decide one run's lease eligibility; `native_run_mu_` is held by the caller. */
    LeaseStatus inspect_native_run_locked(const NativeRunEntry *entry, NativeRunOp op) const;
    /** Report a refused lease with the reason the caller is owed. */
    [[noreturn]] static void
    throw_native_run_lease_error(const ChipWorkerNativeRun &run, LeaseStatus lease, const char *operation);
    void note_native_run_launched(NativeRunEntry &entry) noexcept;
    void note_native_run_completion(NativeRunEntry &entry, int rc, bool result_observed = true) noexcept;
    void note_native_run_result(NativeRunEntry &entry, int rc) noexcept;
    void note_native_run_wait(NativeRunEntry &entry, int rc) noexcept;
    void drop_preparing_native_run(const std::shared_ptr<NativeRunEntry> &entry) noexcept;
    void retire_native_run_locked(const std::shared_ptr<NativeRunEntry> &entry) noexcept;
    /** Whether a finalization reports to a caller or is closing this worker down. */
    enum class FinalizeMode : uint8_t { Caller, Teardown, FrameworkTransfer };
    /** Why a finalization has something to report; the message belongs to whoever raises it. */
    enum class FinalizeFault : uint8_t {
        None,
        /** The handle is empty, foreign or already finalized. */
        Stale,
        /** Another caller owns this run's finalization. */
        Reserved,
        /** The teardown returned success with the carrier still canonical. */
        NonDestroying,
        /** The carrier's tag is neither destroyed nor canonical, or teardown progress is unknown. */
        UnknownDestruction,
        /** A nonzero code, carried in `rc`. */
        Failed,
    };
    /**
     * What one finalization established, in a form that costs no allocation to produce.
     *
     * `captured` is the original exception when one came out of the runtime or the bookkeeping;
     * everything else is a reason and a code. A message is built only by a caller that raises,
     * which is what lets the finalization itself be `noexcept` with nothing to construct —
     * teardown, which has no caller to report to, builds nothing at all.
     */
    struct NativeRunFinalizeOutcome {
        FinalizeFault fault{FinalizeFault::None};
        char detail[96]{};
        int rc{0};
        bool no_submission_released{false};
        bool context_destroyed{false};
        std::exception_ptr captured;
    };
    // Cleanup facts survive a persisted run error; its code establishes neither.
    void finalize_native_run_impl(
        const ChipWorkerNativeRun &run, bool *no_submission_released, bool *context_destroyed = nullptr
    );
    NativeRunFinalizeOutcome
    finalize_native_run_entry(const std::shared_ptr<NativeRunEntry> &entry, FinalizeMode mode) noexcept;
    void clear_finalize_reservation_noexcept(NativeRunEntry &entry) noexcept;
    PipelineSlotGenerationFilter pipeline_generations_;
    PipelineContract pipeline_contract_{0, 1, {}};
    // Set by the host side that owns exported device regions, which this class
    // neither creates nor tracks. Plain: written and read from the one thread
    // that drives this worker's control commands and its run lane.
    bool exported_device_regions_live_ = false;
    bool comm_reclamation_unconfirmed_ = false;
    // A backend retained communication references; device reset is not a cleanup proof.
    bool comm_cleanup_unconfirmed_ = false;
    std::atomic<bool> ccu_cleanup_unconfirmed_{false};
    std::atomic<bool> ccu_admission_closed_{false};
    bool ccu_producers_stopped_ = false;
    bool ccu_missions_stopped_ = false;
    bool ccu_terminal_reclaimed_ = false;
    bool ccu_terminal_finished_ = false;
    bool ccu_terminal_peer_barrier_required_ = false;
    std::atomic<bool> terminal_reclamation_fenced_{false};
    std::unique_ptr<ChipRunLane> run_lane_;
    // Names a successful binding or an init whose rollback still needs close.
    // Cleared only after successful teardown. Control calls run on the owning
    // thread, as enforced by Worker.close().
    std::optional<ExecutionEnvironment> execution_environment_;
    bool device_owner_reserved_ = false;
    struct HostDdrMapping {
        uint64_t bytes;
        uint64_t mapped{0};
        unsigned registered{0};
        bool closing{false};
    };
    mutable std::mutex host_ddr_mutex_;
    std::unordered_map<uint64_t, HostDdrMapping> host_ddr_mappings_;
    int (*quiesce_host_uses_fn_)(void *) = nullptr;
    bool host_uses_quiesced_ = false;
    int device_id_ = -1;
    bool initialized_ = false;
    std::mutex pending_storage_mu_;
    std::unordered_map<void *, CallerStorageReleaseFn> pending_storage_;
    bool finalized_ = false;
};

// Copies name a single prepare attempt. A handle cannot be reconstructed
// from trace fields, and dropping it never performs device cleanup.
class ChipWorkerNativeRun {
public:
    ChipWorkerNativeRun() = default;
    explicit operator bool() const noexcept { return entry_ != nullptr; }
    uint32_t slot_id() const noexcept { return entry_ ? entry_->slot_id : 0; }
    uint64_t generation() const noexcept { return entry_ ? entry_->generation : 0; }
    uint64_t run_id() const noexcept { return entry_ ? entry_->run_id : 0; }
    uint64_t dispatch_id() const noexcept { return entry_ ? entry_->dispatch_id : 0; }

private:
    friend class ChipWorker;
    explicit ChipWorkerNativeRun(std::shared_ptr<ChipWorker::NativeRunEntry> entry) noexcept :
        entry_(std::move(entry)) {}
    std::shared_ptr<ChipWorker::NativeRunEntry> entry_;
};
