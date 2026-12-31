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
 * simpler host-runtime C API — canonical header
 *
 * Declares all C-linkage functions exported by the host runtime .so.
 * Both the ChipWorker (consumer, resolves public symbols via dlsym) and the
 * platform implementations (producers, define all symbols) include this file.
 *
 * Required API — resolved by ChipWorker via dlsym (every host_runtime.so must
 * export all of these; runtimes without a real backend ship not-supported
 * stubs rather than omitting symbols):
 *   - lifecycle:    create_device_context, destroy_device_context,
 *                   simpler_init, finalize_device
 *   - sizing:       get_runtime_size, get_runtime_alignment
 *   - device-mem:   device_malloc_ctx, device_free_ctx,
 *                   committed_device_memory_ctx, device_memory_info_ctx,
 *                   copy_to_device_ctx, copy_from_device_ctx
 *   - prepared run: simpler_register_callable, simpler_prepare_run,
 *                   simpler_launch_run, simpler_launch_run_joined,
 *                   simpler_poll_run, simpler_wait_run,
 *                   simpler_finalize_run_with_detail, simpler_finalize_run,
 *                   simpler_run, simpler_launch_run_on_stream,
 *                   simpler_validate_caller_stream, simpler_validate_kernel_operator,
 *                   simpler_validate_execution_context,
 *                   simpler_unregister_callable,
 *                   get_aicpu_dlopen_count, get_host_dlopen_count,
 *                   get_run_stream_set_create_count
 *   - kernel mode:  simpler_kernel_mode_init, simpler_kernel_mode_prepare_callable
 *   - pipeline:     get_pipeline_contract,
 *                   supports_concurrent_native_prepare_ctx,
 *                   supports_joined_native_launch_ctx,
 *                   supports_joined_diagnostic_launch_ctx,
 *                   get_arena_bank_gm_heap_base_ctx,
 *                   get_retained_temp_addr_ctx
 *   - ACL/stream:   ensure_acl_ready_ctx, create_comm_stream_ctx,
 *                   destroy_comm_stream_ctx
 *   - comm:         comm_init, comm_alloc_windows, comm_get_local_window_base,
 *                   comm_get_window_size, comm_barrier, comm_destroy
 *
 * Optional API — resolved opportunistically; a runtime built before these
 * entries lacks the capability. ChipWorker falls back to the required
 * with_detail entry when the finalizer cannot report the error origin.
 *   - prepared run: simpler_finalize_run_with_origin, simpler_query_run_cleanup
 *   - registration: simpler_register_callable_v2
 *   - calendar:     simpler_a5_calendar_host_contract_version
 *   - pinned input: simpler_register_program_input_pool (A5 Program)
 *
 * WSE also exports get_chip_args_size() for its fixed argument snapshot.
 *
 * Native-run storage: caller allocates at least get_runtime_size() bytes with
 * get_runtime_alignment() alignment, zero-initializes it before first use, and
 * keeps its address stable from prepare through finalize. After confirmed release
 * the same storage may be reused without re-zeroing. The storage must not be moved,
 * copied, or used for overlapping runs while it contains a prepared run. The
 * caller must serialize phase functions for a given context/storage pair;
 * poll/wait/finalize are not concurrent operations on the same run.
 * Status codes and the meaning of nonterminal wait results are defined in runtime_status/error_codes.h.
 */

#pragma once

#include <stddef.h>
#include <stdint.h>

#include "device_memory_info.h"
#include "../runtime_status/error_codes.h"

// Worker capacities and per-run options are defined in task_interface/call_config.h.
#ifdef __cplusplus
#include <memory>
struct RuntimeEnv;
struct CallConfig;
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef void *RuntimeHandle;
/** Opaque simpler runner handle, not an ACL/RTS current-context handle. */
typedef void *DeviceContextHandle;

/** Attach the child's shared input mapping through runner teardown. An unpinned pool is never published. */
int simpler_register_program_input_pool(
    DeviceContextHandle ctx, int device, void *base, size_t bytes, unsigned *pinned
);

#ifdef __cplusplus
/** Onboard pinned input lease. Only handle destruction may outlive the runner. */
int simpler_allocate_program_input(DeviceContextHandle ctx, size_t bytes, size_t alignment, std::shared_ptr<void> *out);
#endif

enum {
    PTO_PIPELINE_MAX_RESOURCES = 8,
    SIMPLER_A5_CALENDAR_HOST_CONTRACT_VERSION = 2,
};

/**
 * How a resource moves across the KernelLaunch boundary. The disposition is
 * decided by the data flow, not by who populates the region: whether its
 * content must arrive on every run, and whether the host must read back what
 * the device wrote.
 */
typedef enum PipelineResourceClass {
    /* This run's own content must arrive, so the device may still be reading
       the previous run's copy while the next run is prepared. One copy per
       in-flight run, selected by the lease's slot. */
    PTO_PIPELINE_DELIVERED = 0,
    /* Neither delivered per run nor read back by the host: whoever populates it
       does so once, and device ops run one at a time, so one instance is
       reused across runs. */
    PTO_PIPELINE_SCRATCH = 1,
    /* Execution context (stream) a run uses while its op runs and is reaped.
       One instance per execution role: the platform holds the stream for the
       runner's lifetime. Not selected by a pipeline slot. */
    PTO_PIPELINE_EXEC_HANDLE = 2,
    /* A device-written result is leased by its call through observation.
       A successor may use the slot while this call still owns its result. */
    PTO_PIPELINE_REPORTED = 3,
    /* Shared scratch sized by host orchestration. The platform leases the
       GM heap from its heap pool and the writable runtime image from its
       runtime arena. Launches sharing a backing must execute in order. */
    PTO_PIPELINE_POOLED_SCRATCH = 4,
} PipelineResourceClass;

typedef enum PipelineResourceKind {
    /* Zero is not a resource: it is what an entry a runtime never filled in
       reads as, so a declaration that overstates resource_count is rejected
       instead of decaying into a valid-looking resource. */
    PTO_PIPELINE_KIND_UNSPECIFIED = 0,
    PTO_PIPELINE_GM_HEAP = 1,
    PTO_PIPELINE_GM_SM = 2,
    PTO_PIPELINE_RUNTIME_IMAGE = 3,
    PTO_PIPELINE_TASK_ARGS = 4,
    PTO_PIPELINE_AICPU_STREAM = 5,
    PTO_PIPELINE_AICORE_STREAM = 6,
} PipelineResourceKind;

typedef struct PipelineResource {
    uint32_t kind;
    uint32_t resource_class;
    /* Program: must be 0. Kernel: SCRATCH states nonzero required usable bytes
       per copy; DELIVERED may state 0 when host orchestration determines its
       size at bind time; EXEC_HANDLE states 0; REPORTED states 0 until its
       pool decides the size at acquire time. POOLED_SCRATCH states 0 in both
       modes; host orchestration determines its required size before acquire.
       The number is a per-copy requirement for the resource named by `kind`:
       it is neither committed HBM nor a capacity budget, and the declared
       resources are not a complete manifest of what a context commits. */
    uint64_t bytes_per_copy;
} PipelineResource;

/**
 * Runtime-owned declaration of resources that cross KernelLaunch.
 *
 * `pipeline_depth` is the only replication count: DELIVERED needs one copy per
 * in-flight run; SCRATCH, REPORTED and EXEC_HANDLE need one. Per-resource copy
 * counts stay derivable from the class, so a runtime that wants a cheap
 * resource replicated and an expensive one shared says so by classifying them,
 * not by carrying a second global count.
 */
typedef struct PipelineContract {
    uint32_t resource_count;
    uint32_t pipeline_depth;
    PipelineResource resources[PTO_PIPELINE_MAX_RESOURCES];
} PipelineContract;

/**
 * Where one dispatch came from in the submitting Worker's tree.
 *
 * Identifies the Worker and parent task for collective admission and diagnostic
 * attribution, independently of which diagnostics are enabled. **An all-zero
 * `owner_instance_id` means the whole structure is unstated**, which is what a
 * caller reaching the native lane without a Worker mailbox leaves behind: the
 * remaining fields are then not read, and no consumer may treat their zeros as
 * an identity. A stated nonce is a full-width random draw, so all-zero cannot
 * collide with a real one.
 */
typedef struct NativeRunProvenance {
    /** The submitting Worker's incarnation nonce; all-zero ⇔ nothing stated. */
    uint8_t owner_instance_id[8];
    /** Index of the chip child serving the dispatch. */
    uint32_t chip_rank;
    /** That child's own count of diagnostic dispatches before this one. */
    uint32_t capture_index;
    /** Parent task slot, and this member's place in a grouped dispatch. */
    uint32_t task_slot;
    uint32_t group_index;
    uint32_t group_size;
} NativeRunProvenance;

/**
 * Ownership token for one pipeline resource slot.
 *
 * `slot_id` selects the delivered copies; a scratch or reported resource is not
 * indexed by it. `generation` changes every time that slot is leased, so
 * delayed completion or cleanup from an older run cannot mutate resources now
 * owned by its successor. Generation zero is reserved for an invalid or
 * uninitialised lease.
 */
typedef struct PipelineSlotLease {
    uint32_t slot_id;
    uint32_t reserved;
    uint64_t generation;
} PipelineSlotLease;

/**
 * One run's whole published identity, by value.
 *
 * Assembled from a prepared run's descriptor and owned by every stage that
 * keeps it, so no consumer dereferences the submitter's storage. Deliberately
 * excludes the descriptor's acceptance sink and its value — a caller pointer
 * and its sentinel, which must never reach output metadata. As in
 * `NativeRunProvenance`, an all-zero `owner_instance_id` means that this
 * caller supplied no owner identity.
 */
typedef struct NativeRunArtifactIdentity {
    uint64_t run_id;
    uint64_t dispatch_id;
    uint64_t generation;
    uint8_t owner_instance_id[8];
    uint32_t pipeline_slot;
    uint32_t chip_rank;
    uint32_t capture_index;
    uint32_t task_slot;
    uint32_t group_index;
    uint32_t group_size;
} NativeRunArtifactIdentity;

/**
 * Immutable resource and trace identity copied into one prepared run.
 * `pipeline_slot` and `arena_bank` must be smaller than the run-resource grant
 * this context was given (`simpler_set_run_resource_grant_ctx`); they remain
 * explicit because some runtimes map a leased slot to a different arena bank.
 * Phase calls use the live prepared context. Lease and dispatch metadata can
 * repeat across unrelated calls. A non-null acceptance sink is written
 * only at the real kernel-launch marker.
 */
typedef struct NativeRunDescriptor {
    uint32_t pipeline_slot;
    uint32_t arena_bank;
    uint64_t run_id;
    uint64_t generation;
    uint64_t dispatch_id;
    volatile int32_t *accepted_state;
    int32_t accepted_value;
    /**
     * Nonzero to have this run construct a whole-operator completion boundary,
     * so that another run may later be ordered behind it.
     *
     * A multi-slot worker needs the boundary even for its first run: a
     * successor may become admissible only once that preparation commits.
     * Single-slot workers can use a single-kernel boundary.
     */
    uint32_t joinable_boundary;
    /** Worker/parent identity for collective admission and artifact attribution. */
    NativeRunProvenance provenance;
    /** Size in bytes of the caller's argument object. Required on WSE, ignored on other platforms. */
    uint32_t chip_args_size;
    /** Eager operator whose framework owns the asynchronous result. Never set for tickets or capture. */
    uint32_t framework_operator;
    /** This execution's immutable CCU controls for AICPU READY admission. Zero without CCU. */
    uint64_t ccu_workspace_addr;
    /**
     * Optional owner of this attempt's RESOURCE_WAIT cancellation. Supply a
     * distinct object per attempt and keep it alive through cancellation or
     * retry and until all callbacks using it return. Neither the descriptor
     * nor runtime storage is distinct across retries. Only the address is
     * compared. Leave null if the caller only retries or closes the context.
     */
    const void *wait_owner;
    /** Optional per-tensor H2D sources. The call retains these through device completion. */
    const void *const *program_inputs;
} NativeRunDescriptor;

/**
 * What one late-read retention probe is asked to do.
 *
 * A launched successor receives successor_gate_addr as its kernel argument.
 * The test owns that device allocation through finalization. The kernel
 * acknowledges entry and waits for the probe to release it. The control arm
 * releases the gate before synchronizing the stream pair. The direct-read
 * arm releases it after sampling completion on both sides of the read.
 */
typedef struct RunRetentionProbeConfig {
    uint32_t launch_successor;
    uint32_t boundary_timeout_ms;
    uint32_t successor_start_timeout_ms;
    uint32_t use_retained_sync;
    uint64_t successor_gate_addr;
} RunRetentionProbeConfig;

/**
 * What that probe observed. Every `_rc` is 0 on success; the first non-zero one
 * is the step the sequence stopped at, and the fields after it are unset.
 *
 * Durations are diagnostic monotonic nanoseconds. The direct-read arm
 * must observe Pending before and after reading the predecessor while the
 * successor gate is held. The control must observe Complete after release
 * and whole-pair synchronization.
 */
typedef struct RunRetentionProbeReport {
    int32_t launch_rc;
    int32_t boundary_wait_rc;
    int32_t pair_retire_rc;
    int32_t successor_launch_rc;
    int32_t successor_start_rc;
    int32_t successor_drain_rc;
    int32_t retained_sync_rc;
    int32_t execution_state;
    int32_t execution_code;
    uint32_t execution_source;
    uint32_t successor_completion_before_read;
    uint32_t successor_completion_after_read;
    uint32_t successor_started;
    int32_t successor_gate_rc;
    uint64_t boundary_wait_ns;
    uint64_t successor_start_ns;
    uint64_t record_read_ns;
    uint64_t decision_ns;
    uint64_t candidate_drain_ns;
    uint64_t reference_sync_ns;
    uint64_t successor_drain_ns;
    char execution_reason[96];
} RunRetentionProbeReport;

/* Per-stage run timing is no longer returned. The platform emits it as
 * `[STRACE]` log markers (host stages + the AICPU device-phase breakdown,
 * gated on SIMPLER_HOST_STRACE) — parse with simpler_setup.tools.strace_timing.
 * See docs/dfx/host-trace.md. */

/**
 * Which teardown branch `finalize_device` took.
 *
 * NORMAL and FATAL are different code paths, not severities: the fatal branch
 * is the one `device_unusable_` selects, and it is the only one that runs a
 * recovery wrapper with a post-reset probe.
 */
typedef enum TeardownPath {
    TEARDOWN_PATH_UNKNOWN = 0,
    TEARDOWN_PATH_NORMAL = 1,
    TEARDOWN_PATH_FATAL = 2,
} TeardownPath;

/**
 * How far the *last* reset attempt got. Describes that attempt alone — the
 * cumulative counters beside it are what say whether any earlier attempt
 * reached a reset API.
 *
 * TEARDOWN_STAGE_API_OK_NO_PROBE and TEARDOWN_STAGE_API_OK_PROBE_RUN are
 * orthogonal facts rather than an ordering: the first is a reset call that
 * returned 0 with nothing checked afterwards, the second is a reset call that
 * returned 0 with a post-reset probe behind it.
 */
typedef enum TeardownResetStage {
    TEARDOWN_STAGE_UNKNOWN = 0,
    /* No reset arm was reached at all. */
    TEARDOWN_STAGE_NOT_ATTEMPTED = 1,
    /* The branch declined to attempt: a kernel context owns no device reset. */
    TEARDOWN_STAGE_REFUSED = 2,
    /* ACL init or the device bind failed, so this attempt called no reset API. */
    TEARDOWN_STAGE_PREAMBLE_FAILED = 3,
    /* A reset API ran in this attempt and returned non-zero. */
    TEARDOWN_STAGE_API_FAILED = 4,
    /* A reset API returned 0 and this path runs no probe behind it. */
    TEARDOWN_STAGE_API_OK_NO_PROBE = 5,
    /* A reset API returned 0 and the post-reset probe ran; the
       TEARDOWN_FLAG_PROBE_CONFIRMED bit says whether it passed. */
    TEARDOWN_STAGE_API_OK_PROBE_RUN = 6,
} TeardownResetStage;

/** Which reset entry the recorded invocations used. */
typedef enum TeardownResetApi {
    TEARDOWN_RESET_API_NONE = 0,
    TEARDOWN_RESET_API_RT_DEVICE_RESET = 1,
    TEARDOWN_RESET_API_ACL_RESET_DEVICE = 2,
    TEARDOWN_RESET_API_ACL_RESET_DEVICE_FORCE = 3,
} TeardownResetApi;

enum {
    /* `last_reset_api_rc` holds a real return value. Clear means no reset API
       was invoked, which is a different fact from one that returned 0. */
    TEARDOWN_FLAG_LAST_RESET_API_RC_VALID = 1u << 0,
    /* `recovery_sequence_rc` holds a real return value. Only the fatal branch
       runs a recovery wrapper, so the normal branch leaves this clear rather
       than reporting a zero it never obtained. */
    TEARDOWN_FLAG_RECOVERY_SEQUENCE_RC_VALID = 1u << 1,
    /* The post-reset probe ran and passed. Set only with
       TEARDOWN_STAGE_API_OK_PROBE_RUN and a valid zero recovery rc. */
    TEARDOWN_FLAG_PROBE_CONFIRMED = 1u << 2,
    TEARDOWN_FLAG_RESERVED_MASK = ~0x7u,
    /* Bumped when a field changes meaning; a reader that does not recognise
       the value treats the whole record as absent. */
    TEARDOWN_REPORT_SCHEMA = 1,
};

/**
 * What one `finalize_device` observed about the device teardown it performed.
 *
 * Observation only. No field asserts that device work has stopped, and a
 * confirmed reset invalidates that device generation's allocations rather than
 * making an old pointer reusable.
 *
 * Two scopes coexist and are named apart on purpose. `reset_stage` is the last
 * attempt's stage; `last_reset_api_rc`, its validity bit and both counters are
 * cumulative over the whole teardown, which is what keeps a final
 * PREAMBLE_FAILED from implying no reset API ever ran.
 *
 * `schema` is the commit marker on the wire: the producer fills every other
 * field first and releases `schema` last, so a reader that sees
 * TEARDOWN_REPORT_SCHEMA has the whole record.
 */
enum {
    /* Bumped when a field changes meaning; a reader that does not recognise
       the value treats the whole record as absent. */
    WORKSPACE_REPORT_SCHEMA = 1,
};

/**
 * What the workspace manager of one device context currently accounts for.
 *
 * Observation plus one safety input. `live_blocked` is the only field a caller
 * acts on: it counts runs that still reference workspace and whose completion
 * a caller can still prove by finalizing them, which is what makes refusing a
 * teardown on it a refusal the caller can resolve.
 *
 * `budget_enforced` is 0 for every context that never latched a budget, which
 * is the default. `coverage_is_partial` is always 1: external tensors,
 * run-result and diagnostics regions, registered code, device ELF, RTS
 * argument blocks and provider memory are outside this budget, so
 * `limit_bytes` is not a Worker-wide or device-wide memory ceiling.
 *
 * `blocks_published` never wraps: it saturates, because a caller uses "this
 * context never published a block" as the one fact that exempts it from the
 * teardown check, and a wrapped counter would fake that exemption.
 *
 * `schema` is the commit marker on the wire: the producer fills every other
 * field first and releases `schema` last, so a reader that sees
 * WORKSPACE_REPORT_SCHEMA has the whole record.
 */
typedef struct SimplerWorkspaceReport {
    uint32_t schema;
    uint32_t budget_enforced;
    uint32_t coverage_is_partial;
    /* Runs still holding workspace whose proof can still arrive. */
    uint32_t live_blocked;
    uint64_t limit_bytes;
    /* Backing bytes charged against the budget, retained generations included. */
    uint64_t reserved_bytes;
    /* Bytes relinquished without a confirmed free. Outstanding use, a retained
       mapping or a fatal device error can prevent individual release. */
    uint64_t relinquished_bytes;
    /* Bytes in quarantined host mappings that remain registered. */
    uint64_t quarantined_mapped_bytes;
    uint32_t release_unconfirmed_blocks;
    uint32_t quarantined_blocks;
    /* 1 when any block's release or retirement could not be proven. */
    uint32_t proof_unavailable;
    /* Saturating count of blocks this context ever published. */
    uint32_t blocks_published;
    /* Terminal-sweep release failures for allocations outside this budget. */
    uint32_t foreign_release_failures;
    int32_t last_foreign_release_rc;
} SimplerWorkspaceReport;

typedef struct SimplerTeardownReport {
    uint32_t schema;
    int32_t child_pid;
    int32_t device_id;
    uint8_t path;
    uint8_t reset_stage;
    uint8_t reset_api;
    uint8_t flags;
    int32_t last_reset_api_rc;
    int32_t recovery_sequence_rc;
    int32_t teardown_rc;
    uint16_t reset_api_invocations_total;
    uint16_t recovery_attempts_total;
    uint64_t reserved;
} SimplerTeardownReport;

enum {
    SIMPLER_TEARDOWN_REPORT_BYTES = 40,
};

/* ===========================================================================
 * Public API (resolved by ChipWorker via dlsym)
 * =========================================================================== */

/**
 * Return this runtime's immutable program-mode resource declaration.
 * Program resources have bytes_per_copy == 0. Both AICPU_STREAM and
 * AICORE_STREAM must appear exactly once, each with class EXEC_HANDLE.
 * ChipWorker rejects unserviceable declarations before creating a context.
 */
const PipelineContract *get_pipeline_contract(void);

/**
 * Return the A5 host_build_graph Calendar host contract version supported by
 * this host runtime module (launch descriptor layout, physical-capacity
 * register table and shared allocation generation). Exported only by A5
 * host_build_graph libhost_runtime.so (onboard and sim).
 */
uint32_t simpler_a5_calendar_host_contract_version(void);

/**
 * Create a new device context (heap-allocated DeviceRunner).
 * Each ChipWorker should own one context for the lifetime of its init→finalize cycle.
 * The caller serializes init/finalize/destroy against other operations on this
 * handle. The mode latch protects identity, not the runner's whole lifecycle.
 * finalize_device is additionally serialized against callable registration and
 * unregistration; initialization and destroy are not.
 * Finalize must establish resource retirement before destroy; the handle's
 * immutable mode alone is not evidence that its resources can be released.
 * An already-fatal Program owner may close with retained unknown runs only
 * after a reset and its probes confirm generation end. That exceptional zero
 * return is terminal environment teardown, not successful execution; old run
 * carriers remain abandoned and subsequent run operations are rejected.
 * @return Opaque handle on success, NULL on failure.
 */
DeviceContextHandle create_device_context(void);

/**
 * Construct one participating device's context. The sibling IDs are physical device IDs in
 * launch order. The parent owns the private group directory through initialization of every
 * member. All arguments are borrowed for this call. Returns NULL on failure.
 */
DeviceContextHandle
create_device_context_for_group(const char *directory, const int32_t *device_ids, size_t count, int32_t device_id);

/**
 * Destroy a device context created by create_device_context().
 * The caller must finalize every prepared native run and check finalize_device()
 * before destruction. Onboard runtimes refuse destruction while caller storage
 * still needs owner close, or while active runs, prepared storage, kernel
 * resources, external borrows or retained diagnostics still require the context.
 * This entry returns void.
 */
void destroy_device_context(DeviceContextHandle ctx);

/** Return the byte size of the opaque prepared-run storage. */
size_t get_runtime_size(void);

/** Return the required byte alignment of the opaque prepared-run storage. */
size_t get_runtime_alignment(void);

/** WSE only. Compare with sizeof(wse::ChipArgs) before passing a snapshot to this runtime. */
size_t get_chip_args_size(void);

/**
 * Allocate device memory in the given device context, on a caller's request.
 * A5 Program memory operations require no execution timeout setup after ACL device binding.
 * After a confirmed terminal reset, new onboard allocations require a fresh handle even if ACL is rebound.
 *
 * The allocation is recorded as the caller's, which is what lets a run's arguments name it and what
 * makes `device_free_caller_buffer_ctx` able to refuse a release a run still needs. Memory the
 * context allocates for itself does not come through here and is not nameable by a run.
 */
void *device_malloc_ctx(DeviceContextHandle ctx, size_t size);
/** Return zero after releasing storage and its metadata; nonzero leaves the allocation retained. */
typedef int (*CallerStorageReleaseFn)(void *storage, void *base);

/**
 * Adopt a fresh allocation. Ownership of storage transfers only on success.
 * A confirmed terminal reset also ends the onboard handle's ability to adopt storage.
 * A5 refuses new storage after a fatal error or while close still owes ACL cleanup after
 * the storage sweep. The original owner retains the storage and its release callback.
 * logical_bytes bounds views; physical_bytes includes padding and controls HBM accounting.
 */
int device_adopt_caller_buffer_ctx(
    DeviceContextHandle ctx, void *base, size_t logical_bytes, size_t physical_bytes,
    CallerStorageReleaseFn release_storage, void *storage
);

/** Free device memory previously allocated in the given device context. */
void device_free_ctx(DeviceContextHandle ctx, void *dev_ptr);

/**
 * Release a caller allocation, unless a run may still be using it.
 *
 * The caller keeps the right to release throughout; this answers only whether now is safe. The
 * check and the release are one step inside the context, so a borrow taken between a caller's
 * question and its release cannot be missed.
 *
 * @return 0 when the allocation is gone, PTO_RUNTIME_ERR_INVALID_STATE when a borrow still holds
 *         it, PTO_RUNTIME_ERR_INTERNAL when an unusable A5 device precludes release,
 *         or a failure from context selection or storage release.
 */
int device_free_caller_buffer_ctx(DeviceContextHandle ctx, void *dev_ptr);

/** One span of a caller device allocation a run names. */
typedef struct CallerBufferSpan {
    uint64_t addr;
    uint64_t bytes;
} CallerBufferSpan;

/**
 * Take `borrow_id`'s reference on known caller allocations and registered native domain views.
 *
 * Every known allocation is retained, including when other spans are external. Re-borrowing
 * replaces this id's set. The caller must release the id even after incomplete coverage.
 * Onboard borrows taken before device binding remain external until released or replaced.
 * Automatic retirement of a pipeline slot with the same number leaves the external lease intact.
 * After binding, external callers use IDs with the high bit set. Low IDs name pipeline slots.
 *
 * @return 0 when every span resolved; PTO_RUNTIME_ERR_INVALID_STATE when any did not, so joined
 *         admission stays refused while references to known allocations remain held.
 */
int device_borrow_caller_buffers_ctx(
    DeviceContextHandle ctx, const CallerBufferSpan *spans, uint32_t count, uint64_t borrow_id
);

/**
 * Retain known allocations for a direct eager Kernel. The first application_count spans
 * may also be wholly external, in which case their lifetime belongs to the caller.
 * Remaining spans must be registered domain views. A refusal takes no references.
 */
int device_borrow_kernel_buffers_ctx(
    DeviceContextHandle ctx, const CallerBufferSpan *spans, uint32_t count, uint32_t application_count,
    uint64_t borrow_id
);

/** Register native allocation views after the communication backend proves their owner. */
int device_register_domain_owner_ctx(
    DeviceContextHandle ctx, uint64_t session, uint64_t allocation, const CallerBufferSpan *spans, uint32_t count
);

/** 1 for an enrolled owner (including revoked), 0 for absent, negative for query failure. */
int device_domain_owner_registered_ctx(DeviceContextHandle ctx, uint64_t session, uint64_t allocation);

/** Reserve all enrolled session owners atomically before an implicit backend close. */
int device_begin_domain_session_release_ctx(DeviceContextHandle ctx, uint64_t session);

enum {
    SIMPLER_DOMAIN_RELEASE_UNCONFIRMED = 0,
    SIMPLER_DOMAIN_RELEASE_CONFIRMED = 1,
    SIMPLER_DOMAIN_RELEASE_DEFERRED = 2,  // Backend proved it did not start release. Keep revoked views for retry.
};

/** Settle a reserved backend close using a SIMPLER_DOMAIN_RELEASE_* result. */
int device_finish_domain_session_release_ctx(DeviceContextHandle ctx, uint64_t session, int outcome);

/** Revoke new loans and reserve one platform release; refuses while any consumer remains. */
int device_begin_domain_release_ctx(DeviceContextHandle ctx, uint64_t session, uint64_t allocation);

/** Settle a reserved allocation release using a SIMPLER_DOMAIN_RELEASE_* result. */
int device_finish_domain_release_ctx(DeviceContextHandle ctx, uint64_t session, uint64_t allocation, int outcome);

/**
 * Drop `borrow_id`'s reference, or retain the referenced allocation until its device
 * generation is retired.
 *
 * Nonzero `keep` indicates that the last device consumer could not be proven finished.
 * Ordinary release is refused. An owned device's confirmed reset may retire the allocation.
 */
void device_release_caller_buffers_ctx(DeviceContextHandle ctx, uint64_t borrow_id, int keep);

/**
 * Total device HBM (bytes) currently committed by this device context's
 * MemoryAllocator (user tensors + pooled arenas + Graph execution blocks +
 * runtime buffers). Excludes HCCL/VMM comm windows. Returns 0 on NULL ctx.
 */
size_t committed_device_memory_ctx(DeviceContextHandle ctx);

/**
 * Query the target device's ACL_HBM_MEM free/total byte snapshot. The caller
 * owns `info`; valid output is published only when the function returns 0.
 * Unsupported backends return PTO_RUNTIME_ERR_UNSUPPORTED.
 */
int device_memory_info_ctx(DeviceContextHandle ctx, DeviceMemoryInfo *info);

/**
 * Optional for platforms whose caller memory is fixed for the device context's lifetime.
 * A nonnegative core_id selects its application window; -1 selects device-global storage.
 * On success publish a device address and extent in bytes. A configured device without the
 * selected memory kind returns PTO_RUNTIME_ERR_UNSUPPORTED.
 */
int get_fixed_memory_window_ctx(DeviceContextHandle ctx, int32_t core_id, uint64_t *base, uint64_t *bytes);
int get_domain_memory_window_ctx(
    DeviceContextHandle ctx, int32_t device_id, int32_t core_id, uint64_t *base, uint64_t *bytes
);

// Optional fixed-GM grant operations; supported by the WSE simulation backend.
int import_gm_range_ctx(
    DeviceContextHandle ctx, uint64_t token, uint32_t source_device, uint64_t source_offset, uint64_t bytes,
    uint64_t *base
);
int release_gm_range_ctx(DeviceContextHandle ctx, uint64_t token);

/**
 * Let the swimlane collector hold a run past its own boundary. Latched once at
 * device init.
 *
 * Off by default: every diagnostic path keeps today's behaviour, including the
 * artifact's name and the guarantee that a run's file exists when its `run()`
 * returns. With it on, a run's records outlive its boundary, a predecessor's
 * host-side ingest and file write overlap the successor's device execution, and
 * the files appear under a reserved artifact directory.
 *
 * Separate from `simpler_init` rather than an argument to it: the init
 * signature is resolved by name across the runtime .so boundary, so extending
 * it would break every module that does not ship in lockstep.
 */
int simpler_set_retain_runs_ctx(DeviceContextHandle ctx, int32_t enabled);

/**
 * Bypass the A5 HBG online Calendar PGO cache and training for this context.
 * Call before the context claims an execution mode. Returns
 * PTO_RUNTIME_ERR_INVALID_STATE after a mode claim or
 * PTO_RUNTIME_ERR_UNSUPPORTED for other runtimes. Temporary DFX interface.
 */
int simpler_disable_calendar_pgo_ctx(DeviceContextHandle ctx);

/** Return 1 if callable registration honors the per-callable Calendar PGO policy. */
int simpler_callable_calendar_pgo_opt_out_supported(void);

/**
 * Raise how many retained runs this context's swimlane collector may hold open
 * at once, and report whether it was granted.
 *
 * Optional, and resolved by `dlsym` like the gate above: a module built before
 * this exports no such symbol, and the caller then keeps the shipped capacity.
 * A module that exports it still refuses whatever it cannot serve — a limit
 * outside its range, a runtime with no joined-diagnostic backend, or a
 * collector already in use — and a refusal changes nothing, so the caller may
 * carry on at the shipped capacity rather than treating it as an error.
 *
 * Returns 0 when the limit is in force. Only a 0 return licenses the caller to
 * record the larger grant.
 */
int simpler_set_retained_epoch_limit_ctx(DeviceContextHandle ctx, int32_t limit);

/**
 * Tell this context how many run-resource sets its worker granted it, so every
 * per-run resource is built to that count.
 *
 * The module declares in its `PipelineContract` what it can support; a worker
 * decides how much of that this context uses, and that decision is not derivable
 * here. So it is published once, after the context is created and before any run
 * names a set.
 *
 * Optional, and resolved by `dlsym` like the gate above: a module built before
 * this exports no such symbol, and its own default sizing then stands. A module
 * that exports it refuses a grant it cannot build or one that would change the
 * meaning of a set a run already holds, and a refusal leaves the previous sizing
 * in force.
 *
 * Returns 0 when the grant is in force. Only a 0 return licenses the caller to
 * hand this context a set index above its previous sizing.
 */
int simpler_set_run_resource_grant_ctx(DeviceContextHandle ctx, uint32_t granted);

/**
 * The name the gate above shipped under, forwarding to it.
 *
 * Both are exported by every runtime module built from this tree, and each is
 * resolved by `dlsym` rather than linked, so a caller and a module from
 * different builds still find one name in common.
 */
int simpler_set_dfx_session_ctx(DeviceContextHandle ctx, int32_t enabled);

/**
 * Latch a finite workspace budget on this context, once, at init.
 *
 * Both onboard init entries install ownership management without a request.
 * This adds an optional finite limit, applied before workspace allocation.
 * The first accepted request stands: a second is refused rather than replacing
 * it. A module without this symbol cannot honor a requested limit, and the
 * caller must fail instead of running without that limit.
 *
 * The budget covers HOST argument staging and the pooled arena regions. It is
 * not a device-wide ceiling; see SimplerWorkspaceReport.
 *
 * @return 0 on success, PTO_RUNTIME_ERR_INVALID_ARGUMENT for a zero budget or a
 *         second call, PTO_RUNTIME_ERR_UNSUPPORTED on a backend that manages no
 *         workspace.
 */
int simpler_set_workspace_budget_ctx(DeviceContextHandle ctx, uint64_t limit_bytes);

/**
 * Ask for workspace ownership management with no byte limit.
 *
 * Compatibility entry: both owned and borrowed onboard initialization install
 * management by default. Calling this before init reserves the once-only
 * request slot also used by `simpler_set_workspace_budget_ctx`.
 *
 * @return 0 on success, PTO_RUNTIME_ERR_INVALID_ARGUMENT when this context has
 *         already made a request, PTO_RUNTIME_ERR_INVALID_STATE once
 *         management is installed
 */
int simpler_enable_workspace_management_ctx(DeviceContextHandle ctx);

/**
 * Read this context's workspace accounting into a caller-owned record.
 *
 * `out_bytes` is the caller's `sizeof`, so a module built against a shorter
 * record is refused rather than written past. Valid output is published only
 * when the call returns 0 and `schema` is recognised; a caller protecting a
 * teardown must treat any other outcome as "unknown", never as "not managed" —
 * the two have opposite safety consequences.
 *
 * @return 0 on success, PTO_RUNTIME_ERR_INVALID_ARGUMENT for a null or short
 *         record, PTO_RUNTIME_ERR_UNSUPPORTED on a context that manages no
 *         workspace.
 */
int simpler_get_workspace_report_ctx(DeviceContextHandle ctx, SimplerWorkspaceReport *out, size_t out_bytes);

/**
 * Let this context size its own run concurrency from the resources it proves.
 *
 * Owned and borrowed onboard contexts enable this before the first
 * preparation. Any finite workspace budget still applies to allocations.
 *
 * @return 0 on success, PTO_RUNTIME_ERR_UNSUPPORTED without managed
 *         workspace, PTO_RUNTIME_ERR_INVALID_STATE with outstanding runs
 */
int simpler_enable_automatic_admission_ctx(DeviceContextHandle ctx);

/**
 * Run-resource sets this context reports it can hold.
 *
 * A count of identities, never a byte figure. One until a run has completed its
 * resource commit; it then grows with what the context has proved and shrinks
 * when those resources are reclaimed or become unprovable. Equal to the grant
 * on a context that does not size itself.
 */
uint32_t simpler_admissible_run_resource_sets_ctx(DeviceContextHandle ctx);

/**
 * Cancel only a parked prepare for the supplied non-null wait_owner.
 * A retry takes over its saved plan and disarms the previous cancellation.
 * A late or repeated cancellation returns success without disturbing another
 * attempt. A live reservation or execution on the matching slot prevents
 * cancellation and returns PTO_RUNTIME_ERR_INVALID_STATE.
 */
int simpler_abort_run_plan_ctx(DeviceContextHandle ctx, uint32_t pipeline_slot, const void *wait_owner);

/**
 * Publish every diagnostic run this context has closed, then report.
 *
 * Returns 0 when each promised file exists — a published partial counts, an
 * absent file does not. `error` receives a NUL-terminated reason on failure
 * and is untouched on success. A zero or negative `timeout_ms` waits with the
 * collector's own budget.
 */
int simpler_flush_diagnostics_ctx(DeviceContextHandle ctx, int32_t timeout_ms, char *error, size_t error_capacity);

/**
 * A snapshot of this context's diagnostic credit progress.
 *
 * Monotonic. Every release of a diagnostic output slot or terminal bank
 * advances it, as does an owner becoming fatal, cancellation and teardown — so
 * "the value changed" is the whole of what a waiter needs, and no caller has to
 * name which owner it is waiting for.
 *
 * Non-blocking and safe to call while holding the caller's own lane mutex. A
 * runtime that does not export it leaves the caller with no progress
 * information, which the caller reads as "re-ask next round".
 */
uint64_t simpler_diagnostic_credit_generation_ctx(DeviceContextHandle ctx);

/**
 * Block until the credit generation differs from `seen`.
 *
 * Must NOT be called while holding the caller's lane mutex or any collector
 * lock: the threads that advance the generation are the collectors' own
 * writers, and a waiter holding either could stop the release it is waiting
 * for.
 *
 * @return 1 when the generation advanced, 0 when `timeout_ms` elapsed, and a
 *         negative value when waits were cancelled, the context is shutting
 *         down, or the handle is not one this runtime owns.
 */
int simpler_wait_diagnostic_credit_ctx(DeviceContextHandle ctx, uint64_t seen, int32_t timeout_ms);

/**
 * Make every present and future credit wait on this context return.
 *
 * Non-blocking and idempotent: it sets the cancelled flag, broadcasts, and
 * returns. It proves nothing about any waiter having left — that is the
 * caller's own to establish — which is what makes it safe to call from a
 * thread that is itself inside a guarded call.
 */
void simpler_cancel_diagnostic_credit_waits_ctx(DeviceContextHandle ctx);

/** Copy host memory to a device pointer within the given device context. */
int copy_to_device_ctx(DeviceContextHandle ctx, void *dev_ptr, const void *host_ptr, size_t size);

/** Copy device memory to a host pointer within the given device context. */
int copy_from_device_ctx(DeviceContextHandle ctx, void *host_ptr, const void *dev_ptr, size_t size);

/**
 * One-shot platform-side init. Called once by ChipWorker::init() after the
 * runtime module's private HostLogger has been bound to process-owned state.
 * Its responsibilities, in order:
 *
 *   1. (Onboard only) Sync CANN dlog with
 *      HostLogger::get_instance().cann_level() via
 *      dlog_setlevel(-1, level, 0), unless ASCEND_GLOBAL_LOG_LEVEL was
 *      externally configured, in which case CANN keeps the user's choice.
 *      This must run before step 2 because CANN snapshots the device-side
 *      log session's level when binding the device; a later
 *      dlog_setlevel would not re-level the already-opened device session.
 *      The threshold is read from the state bound by ChipWorker immediately
 *      after dlopen.
 *
 *   2. Attach the calling thread to `device_id` (rtSetDevice on A2/A3, aclrtSetDevice on A5,
 *      pto_cpu_sim_bind_device + pto_cpu_sim_acquire_device on sim) and
 *      record the device id on the DeviceRunner so subsequent device-ops
 *      can re-attach their own caller threads idempotently.
 *
 *   3. Take ownership of the AICPU + AICore executor binaries (copied into
 *      DeviceRunner-owned vectors). All subsequent simpler_register_callable /
 *      simpler_run invocations reuse this resident pair — no binary bytes
 *      cross the C ABI on per-run paths.
 *
 *   4. Provision supported async-DMA workspaces before AICPU initialization.
 *      The scheduler publishes their addresses through each core's GlobalContext
 *      or the A5 HBG control block. get_dma_workspace(args, kind) returns
 *      nullptr for an unprovisioned slot.
 *
 *      SDMA communication domains on A2/A3 and A5 borrow the address and
 *      size in CommContext. Simulators supply inert scratch without streams.
 *
 *      `sdma_warmup_binary` / `sdma_warmup_size` carry the vector-only ELF that
 *      walks the SDMA control path once per channel against the workspace just
 *      provisioned, so the first TPREFETCH_ASYNC does not pay that cold start.
 *      A null/empty buffer, or a warmup the platform cannot run, still
 *      initializes successfully — the only cost is first-call latency. A warmup
 *      whose device launch or sync fails does fail init, because that card is
 *      then poisoned.
 *
 *   5. Retain a copy of `runtime_env` for the lifetime of the context.
 *      Null selects defaults. Sizing is validated before device attachment.
 *      Preparation acquires backing through normal resource admission.
 *
 * Returns 0 on success, PTO_RUNTIME_ERR_INVALID_ARGUMENT for invalid
 * capacities, PTO_RUNTIME_ERR_INVALID_STATE for a live or kernel context,
 * and a nonzero status on attach or provisioning failure.
 */
int simpler_init(
    DeviceContextHandle ctx, int device_id, const uint8_t *aicpu_binary, size_t aicpu_size,
    const uint8_t *aicore_binary, size_t aicore_size, const uint8_t *dispatcher_binary, size_t dispatcher_size,
    const RuntimeEnv *runtime_env, const void *sdma_warmup_binary, uint64_t sdma_warmup_size
);

/**
 * Required runtime entry for initialization diagnostics; NULL means no detail.
 * The context owns the returned string; copy it before cleanup, destruction,
 * or another initialization attempt. Initialization and cleanup are serialized
 * by the caller. Backends with no detail still export this entry and return NULL.
 */
const char *simpler_get_init_error_ctx(DeviceContextHandle ctx);

/**
 * Release all device resources held by the context.
 * Must be called before destroy_device_context() / dlclose(). Returns an error
 * without teardown while a prepared native run remains unfinalized. Onboard
 * ordinary cleanup cannot release permanently retained caller storage. Program owner
 * close enters device recovery for that storage; borrowed Kernel close refuses.
 * Close also retires caller allocations and adopted storage on an unbound handle.
 * A failed caller release retains ownership for retry or confirmed owner reset.
 * Managed A5 cleanup preserves the original release error if its recovery attempt also fails.
 */
int finalize_device(DeviceContextHandle ctx);

/* ===========================================================================
 * Per-callable_id preparation
 *
 * These entries decouple the one-shot prep work (kernel upload + orch SO
 * H2D + caching keyed by `callable_id`) from each `simpler_run` invocation,
 * so the per-run cost shrinks to "rebuild Runtime args + launch". Callers
 * keep a stable small-int `callable_id` per ChipCallable; the platform side
 * caches the prepared state in a fixed-size table (cap 64, see
 * MAX_REGISTERED_CALLABLE_IDS in the AICPU executor) and rejects ids outside
 * `[0, 64)`. Lifetime: caller must `unregister_callable` before
 * `finalize_device` to release the device-side orch SO buffer; kernels stay
 * resident until finalize regardless. Register and unregister mutate state
 * referenced by a prepared run, so both are rejected from successful prepare
 * until its matching finalize.
 *
 * The table is a slot array on both host and AICPU, and the slot number is
 * the callable_id itself. A registration occupies one slot until
 * `unregister_callable`; a later registration may reuse it. Capacity is a
 * slot count, not a memory budget: with all 64 slots occupied, explicit and
 * auto-ID registration both fail until an ID is unregistered, and a consumer
 * whose working set exceeds 64 resident callables must recycle IDs or raise
 * the table size on both sides in a protocol change.
 *
 * Registration and unregistration entry points serialize against each other
 * on one context, so an auto-ID scan and the slot it claims are atomic with
 * respect to an explicit-ID claim of the same slot. `finalize_device` takes
 * the same lock, so teardown cannot clear the registry under a registration.
 * Runs, initialization and destroy still rely on the caller contract.
 * =========================================================================== */

/**
 * Stage a callable for repeated cheap launches under the given `callable_id`.
 *
 * Uploads child kernels into the DeviceRunner's func_id-keyed cache, copies
 * the orchestration SO bytes into a device-resident buffer keyed by the SO's
 * ELF Build-ID hash (so two callable_ids with identical SO share one buffer),
 * and prewarms device-orchestration callables by loading their AICPU-side SO
 * table entry before the first real task. Subsequent
 * `simpler_run(callable_id, ...)` calls reuse this state.
 *
 * `device_id` and the executor binaries are not threaded through this entry
 * — they were captured by context initialization and live on the DeviceRunner.
 * Owned contexts attach their device; borrowed contexts validate the caller
 * context and register on their context-owned control stream. Unknown device
 * registration completion retains the callable until context close.
 * Callable-registry mutation is rejected while a native run is prepared or
 * executing on this context.
 *
 * A callable_id that is already registered is rejected with
 * PTO_RUNTIME_ERR_INVALID_ARGUMENT; unregister the ID before reusing it.
 *
 * @return 0 on success, negative on error (NULL ctx, callable_id out of
 *         range or already registered, upload/copy failure, or AICPU
 *         prewarm failure).
 */
int simpler_register_callable(DeviceContextHandle ctx, int32_t callable_id, const void *callable);

/**
 * Register on an initialized PROGRAM or KERNEL context with an unused ID.
 * KERNEL contexts use the kernel preparation path internally. The entry does
 * not initialize the context; an uninitialized, failed-init or finalized
 * context returns INVALID_STATE. `callable` points to a canonical ChipCallable
 * image of exactly `callable_size` bytes, fully validated before it is hashed
 * or uploaded.
 *
 * The registry is shared with explicit-ID registration, so both draw from the
 * same MAX_REGISTERED_CALLABLE_IDS (64) slots. Each successful call owns a
 * distinct ID, even for equal images; upload sharing follows the runtime's
 * existing image cache. Exhaustion returns INVALID_STATE.
 *
 * Registration and unregistration serialize internally on the context, so
 * concurrent auto-ID and explicit-ID registration cannot claim the same slot.
 * Registration is refused with PTO_RUNTIME_ERR_INTERNAL while a native run is
 * prepared or executing on the context. finalize_device takes the same lock;
 * runs, initialization and destroy do not, and callers still order those.
 *
 * Explicit-ID registration rejects an already registered ID with
 * INVALID_ARGUMENT; auto-ID never returns an occupied slot. IDs may be reused
 * after unregister, so callers retire all users first and discard stale IDs.
 *
 * @return 0 on success, PTO_RUNTIME_ERR_INVALID_ARGUMENT for a null output
 *         pointer or malformed image, PTO_RUNTIME_ERR_INVALID_STATE for an
 *         uninitialized/wrong-mode context or exhausted slots, and
 *         PTO_RUNTIME_ERR_INTERNAL for an outstanding native run or an
 *         unexpected failure. On failure *out_callable_id is -1 and cleanup
 *         ownership stays with the runtime.
 */
int simpler_register_callable_v2(
    DeviceContextHandle ctx, const void *callable, size_t callable_size, int32_t *out_callable_id
);

/**
 * Launch a callable previously staged via `simpler_register_callable`.
 *
 * Looks up the prepared state by `callable_id`, restores the kernel func_id ↔
 * dev_addr table onto a fresh Runtime, and dispatches without re-uploading
 * kernels or re-copying the orch SO. The AICPU side dispatches via
 * `orch_so_table_[callable_id]` (see runtime.h::set_active_callable_id).
 * Successful TRB prepare has already populated that table; if a future
 * fallback leaves a callable prepared but not prewarmed, the first successful
 * run commits the AICPU seen state only after the device-side load succeeds.
 *
 * `device_id` and the executor binaries are not threaded through this entry
 * — they were captured by `simpler_init` and live on the DeviceRunner.
 *
 * Per-stage run timing is not returned — the platform emits it as `[STRACE]`
 * log markers (see docs/dfx/host-trace.md).
 *
 * `config` carries diagnostics, output_prefix and calendar PGO mode.
 * Ring capacities come from context initialization.
 * Prepare copies the POD into the native-run context before returning.
 *
 * `args` and `descriptor->chip_args_size` follow the same platform layout
 * contract as simpler_prepare_run().
 *
 * `descriptor` carries this run's immutable resource selection, trace identity,
 * and optional launch-acceptance sink. It is copied before prepare returns. The
 * platform release-stores the acceptance value only after the real
 * kernel-launch marker; the sink is not retained after this blocking call.
 *
 * On A5 HBG, AICPU settles URMA queues before its stream completes.
 * An unverified drain keeps the Run and its borrowed buffers live.
 *
 * @return 0 on success or an error code. On SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE,
 * keep the context, runtime storage, staged argument snapshot and borrowed
 * buffers alive while retrying simpler_finalize_run(). On
 * SIMPLER_RUNTIME_ERR_RESOURCE_WAIT the retry contract of simpler_prepare_run()
 * applies. If a confirmed local A2/A3 Program device failure has either
 * numeric value, simpler_run logs the device code and returns
 * PTO_RUNTIME_ERR_INTERNAL. Neither retry is valid for that failure.
 */
int simpler_run(
    DeviceContextHandle ctx, RuntimeHandle runtime, int32_t callable_id, const void *args, const CallConfig *config,
    const NativeRunDescriptor *descriptor
);

/**
 * Build and bind one run into caller-owned opaque storage without launching it.
 * A successful prepare must be paired with simpler_finalize_run(), even when
 * launch is abandoned or fails. Pass a wse::ChipArgs snapshot on WSE and a
 * ChipStorageTaskArgs snapshot on other platforms. Before erasing the type
 * of a WSE snapshot, set descriptor->chip_args_size to sizeof(snapshot)
 * even for an empty signature.
 * For staged Program tensors the runtime borrows this immutable snapshot
 * through final release, including finalize retries.
 *
 * SIMPLER_RUNTIME_ERR_RESOURCE_WAIT can park an already built graph. Retry
 * with the same callable, directions, ordered tensor descriptors (including
 * addresses) and scalars. The snapshot container may move between attempts.
 * Keep tensor backing buffers alive across retries through finalization or
 * cancellation of the parked plan.
 *
 * Caller-owned preparation consumes read-only HOST/NONE controls. The caller
 * keeps borrowed device tensors and the execution environment alive until
 * finalizing the original run.
 * See the storage size/alignment/lifetime contract at
 * the top of this header. `descriptor` is required and copied before this
 * function returns. A non-null acceptance sink in the descriptor must remain
 * valid until launch returns or the prepared run is finalized without launch.
 *
 * Onboard kernel contexts use this same per-invocation preparation and
 * finalize path. The caller must keep its borrowed device current. Arguments
 * must be DEVICE/NONE or HOST/NONE; host tensor consumption is supported only
 * by a host-orchestrating runtime. No implicit tensor transfer is performed.
 * This preparation can allocate and synchronously publish metadata and must
 * run outside capture. Borrowed execution requires simpler_launch_run_on_stream.
 *
 * A clean failed preparation writes a host-only release marker into the
 * destroyed carrier. Only the same context and storage can consume it, once,
 * before reuse. Zero alone only proves destruction. The caller owns the
 * storage exclusively through consumption. A new preparation discards an
 * unconsumed marker before it can reject an invalid descriptor.
 *
 * Onboard prepare is non-reentrant on one thread within a loaded runtime
 * module, including calls for a different context or through simpler_run().
 * A nested call returns PTO_RUNTIME_ERR_INVALID_STATE before validating its
 * arguments or modifying runtime storage, reservations, plans, or acceptance
 * sinks. The outer prepare remains owned until it returns or unwinds; a later
 * sequential call is permitted. This guard does not serialize different
 * threads, which remain subject to the context's native reservation rules.
 *
 */
int simpler_prepare_run(
    DeviceContextHandle ctx, RuntimeHandle runtime, int32_t callable_id, const void *args, const CallConfig *config,
    const NativeRunDescriptor *descriptor
);

/** Prepare a Kernel run for caller-owned submission. Reject writable HOST controls
 * before orchestration; on A5 onboard host_build_graph, return
 * PTO_RUNTIME_ERR_UNSUPPORTED before acquiring any queue claim when scalar arguments
 * match an URMA context published by this worker. Eligible A5 HBG images are
 * uploaded once on a private stream. Prepare waits for that upload and reports
 * any error before returning a usable handle. This applies both before and
 * during recording and to eager submissions. The caller keeps the original handle,
 * stream and device tensors through the final execution and retries finalization on
 * cleanup failure. */
int simpler_prepare_caller_run(
    DeviceContextHandle ctx, RuntimeHandle runtime, int32_t callable_id, const void *args, const CallConfig *config,
    const NativeRunDescriptor *descriptor
);

enum {
    PTO_NATIVE_PREPARE_UNAVAILABLE = 0,
    PTO_NATIVE_PREPARE_CONCURRENT = 1,
    // Concurrent prepare uses application DEVICE arguments only for their addresses and metadata.
    PTO_NATIVE_PREPARE_DEVICE_ADDRESS_ONLY = 2,
};

/** Return the supported preparation mode for a run in another pipeline slot. */
int supports_concurrent_native_prepare_ctx(DeviceContextHandle ctx);

/**
 * Launch a prepared run. Returns only after the platform has published its
 * real kernel-launch marker, or after execution terminates before that marker.
 * The acceptance sink captured by prepare is published at that marker; an
 * execution failure before the marker leaves it unchanged. Kernel runs may use a caller stream via
 * simpler_launch_run_on_stream.
 */
int simpler_launch_run(DeviceContextHandle ctx, RuntimeHandle runtime);

/**
 * Check the execution environment before per-call preparation. Program mode
 * queries RTS capture status and rejects capture. The generic Kernel pre-check
 * skips the RTS capture query and leaves stream submission to RTS (runs bound
 * to an A5 HBG URMA domain enforce capture rejection in
 * simpler_launch_run_on_stream). No run is admitted or published. A successful
 * check does not reserve the stream; the caller serializes capture changes and
 * keeps it live through finalization.
 */
int simpler_validate_caller_stream(DeviceContextHandle ctx, void *caller_stream);

/** Require an eager Kernel caller with STOP_ON_FAILURE before handing submission
 *  to a framework queue. Never change the borrowed Context's failure policy. */
int simpler_validate_kernel_operator(DeviceContextHandle ctx, void *caller_stream);

/**
 * Validate the current borrowed RTS context before changing host run state.
 * Owned/unclaimed contexts impose no current-context requirement. This call
 * neither binds a device nor mutates resources; restoration permits retry.
 */
int simpler_validate_execution_context(DeviceContextHandle ctx);

/**
 * Submit a prepared native run between the caller stream's preceding and
 * following work. Kernel submission skips the RTS capture query unless the
 * prepared eager run is bound to an A5 HBG URMA domain; when bound to an URMA
 * domain, it queries RTS capture status, returns PTO_RUNTIME_ERR_UNSUPPORTED
 * for any status other than NONE, and propagates the SDK status code if the
 * query fails. The caller keeps its stream, original run and external tensors
 * alive through finalization, including all uses by a model recorded on the
 * stream. A non-null predecessor follows the joined-launch contract.
 *
 * Host recording support does not qualify the runtime's device replay reset
 * protocol; repeated hardware replay still requires that implementation.
 */
int simpler_launch_run_on_stream(
    DeviceContextHandle ctx, RuntimeHandle runtime, void *caller_stream, RuntimeHandle predecessor
);

/** Submit a run prepared by simpler_prepare_caller_run. Its caller keeps the original handle and
 * device inputs through its last use. Success releases its submission slot.
 * Finalize after all uses end, including work on other streams. A failed
 * submission still requires finalization. Writable host outputs are unsupported. */
int simpler_submit_run_on_stream(DeviceContextHandle ctx, RuntimeHandle runtime, void *caller_stream);

/**
 * Return nonzero when this context can order one prepared run's native
 * submission behind another run that is already executing.
 *
 * Time-varying, unlike the compile-time runtime capability it folds in: a code
 * publication can leave the AICore stream needing replacement, and replacing it
 * under a run that is still executing on it is not possible. A caller that gets
 * zero launches ordinarily.
 */
int supports_joined_native_launch_ctx(DeviceContextHandle ctx);

/**
 * Return nonzero when two runs may use joined launch with device diagnostics.
 * Both runs must have compatible effective settings and each enabled collector
 * must have capacity for the successor. Pairs with all diagnostics disabled use
 * the ordinary joined launch path.
 *
 * Read-only and allocation-free: it arms nothing, reserves nothing and takes no
 * device action. A nonzero answer is therefore not a reservation — admission
 * rechecks capacity and fatality under its own lock — and a zero answer is an
 * ordinary decline the caller absorbs by launching at the front later.
 *
 * Both handles must name live prepared storage owned by this context, as for
 * the other native-run entry points.
 */
int supports_joined_diagnostic_launch_ctx(DeviceContextHandle ctx, RuntimeHandle successor, RuntimeHandle predecessor);

/**
 * Launch a prepared run ordered behind `predecessor`, which must be a run
 * launched on the same context and still executing.
 *
 * The successor's native submission reaches the device while the predecessor is
 * still executing; the device still executes one at a time, ordered by a queued
 * wait for the predecessor's whole-operator completion boundary. Each call
 * keeps its own result. Explicit observation synchronizes that call's retained
 * streams, so later work on those streams can affect its latency or returned
 * SDK error. Per-call SDK error isolation is not promised.
 *
 * Returns PTO_RUNTIME_ERR_UNSUPPORTED, having changed nothing, when this
 * context, this runtime or this moment cannot order the two — the run is still
 * prepared and the caller is expected to launch it ordinarily once it reaches
 * the front. Every other non-zero return is an ordinary launch failure with the
 * same meaning it has for simpler_launch_run().
 */
int simpler_launch_run_joined(DeviceContextHandle ctx, RuntimeHandle runtime, RuntimeHandle predecessor);

/** Whether this context can enqueue work behind a private activation gate. */
int supports_execution_gate_ctx(DeviceContextHandle ctx);

/** Submit a prepared call without authorizing execution. A non-null predecessor
 * supplies execution-claim admission only. Unsupported leaves the call prepared.
 */
int simpler_enqueue_run_held(DeviceContextHandle ctx, RuntimeHandle runtime, RuntimeHandle predecessor);

/** Publish an immutable GO (1) or CANCEL (2) to this live call. The caller holds
 * the native operation lease through this call. Submission does not prove retirement.
 */
int simpler_release_execution_gate(DeviceContextHandle ctx, RuntimeHandle runtime, uint32_t decision);

/**
 * Query this run's completion without waiting and retire it when ready.
 * Retirement may perform synchronous Program output D2H. Returns POLL_*.
 * COMPLETE proves physical retirement. Wait/finalize must still establish
 * success before reading HOST outputs, which may already have changed.
 */
int simpler_poll_run(DeviceContextHandle ctx, RuntimeHandle runtime);

/** Optional terminal preflight. Observe physical completion without retiring execution or releasing run storage. */
int simpler_query_run_completion(DeviceContextHandle ctx, RuntimeHandle runtime);
/** Optional host-only query after launch. Returns 1 if strong observation synchronizes the runner's shared
 * Program streams and can finish before the next submission. Other backends retain eager refill. */
int simpler_run_observes_shared_streams(DeviceContextHandle ctx, RuntimeHandle runtime);
/** Bind a parent-owned cancellation word before launch. The word must remain
 * mapped until this native run is finalized; only its parent publishes 0 -> 1.
 * Unsupported backends leave the run unchanged. */
int simpler_bind_peer_cancel(DeviceContextHandle ctx, RuntimeHandle runtime, const int32_t *request);

/**
 * Internal blocking physical progress under the runtime's existing timeout.
 * Zero proves own boundaries and queued-wait consumption, and retires execution
 * resources. Never synchronizes whole streams or reads the private result.
 * An error retains unresolved debt and does not prove device stop.
 */
int simpler_wait_run_completion(DeviceContextHandle ctx, RuntimeHandle runtime);

/**
 * Cooperatively advance a requested physical completion wait. Zero with
 * *complete == 0 keeps the run live; zero with *complete == 1 proves owned
 * retirement. Nonzero preserves the actual wait error without proving stop.
 * The runtime owns the same per-synchronization budgets as its blocking wait.
 * Healthy pending work does not block the progress owner; expiry may perform
 * the SDK's bounded final check. The semantic observer is still separate.
 */
int simpler_progress_run_observation(DeviceContextHandle ctx, RuntimeHandle runtime, int *complete);

/**
 * Observe the actual run streams once; may include later queued work.
 * For a valid launched run, SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE means the
 * operation failed before observation; retain the run for retry. Every other
 * return records the observer result, not proof of physical completion; use
 * poll or wait_run_completion to establish that separate fact.
 * On A5 onboard HBG, a failed bind while retrying URMA drain verification
 * preserves an observed execution error and leaves the queue claim held.
 * A completed local A2/A3 Program in simulation can have a device code
 * numerically equal to WAIT_INCOMPLETE. Wait reports PTO_RUNTIME_ERR_INTERNAL
 * in that case and finalization reports the original device code.
 * The reserved incomplete status only describes a wait. Host consumers
 * and runtime modules must be rebuilt together for this contract.
 */
int simpler_wait_run(DeviceContextHandle ctx, RuntimeHandle runtime);

/**
 * Wait if needed and release the opaque prepared run. Once launched, HOST
 * outputs may change before finalization. Use them only after success.
 * A failed execution leaves OUT and INOUT contents unspecified.
 * Also safely aborts a run that was prepared but never launched.
 * A launch explicitly known not to have submitted execution-visible work
 * leaves its release marker after successful cleanup. A returned
 * NotStarted transaction supplies that fact; a backend exception or an absent
 * ActiveExecution alone does not. The original launch error remains observable.
 * Onboard binding-cleanup failure keeps the carrier live for a finalize retry.
 * That carrier cannot be launched again.
 * An unverified A5 HBG URMA drain retains the queue claim, domain and borrowed
 * buffers for device recovery and preserves any earlier execution error.
 */
int simpler_finalize_run(DeviceContextHandle ctx, RuntimeHandle runtime);

typedef enum SimplerRunCleanup {
    SIMPLER_RUN_CLEANUP_UNKNOWN = 0,
    SIMPLER_RUN_CLEANUP_RELEASED = 1,
    SIMPLER_RUN_CLEANUP_RETRYABLE = 2,
} SimplerRunCleanup;

/**
 * Optional, read-only query after a finalize variant returns. Use the original
 * context and storage, serialized with all run operations, before reuse.
 * A primary error can survive both a failed cleanup and its successful retry.
 * RELEASED ends this run's borrow and permits storage reuse. RETRYABLE means
 * keep inputs and storage alive and retry finalize only. UNKNOWN grants
 * neither reuse nor retry. A successful finalize needs no query.
 * This operation does not wait, consume a release marker or validate outputs.
 */
SimplerRunCleanup simpler_query_run_cleanup(DeviceContextHandle ctx, RuntimeHandle runtime);

/**
 * Finalize and optionally retrieve the first orchestrator fatal. Pass a zeroed
 * buffer of at least 96 bytes for detail, or nullptr and zero to omit it.
 * The runtime and its host consumers must be rebuilt together.
 */
int simpler_finalize_run_with_detail(DeviceContextHandle ctx, RuntimeHandle runtime, char *detail, size_t capacity);

/** Optional Worker variant. Finalizes once and preserves the selected error's
 * origin. A reported error carries no proof of release or physical completion. */
SimplerFinalizeResult
simpler_finalize_run_with_origin(DeviceContextHandle ctx, RuntimeHandle runtime, char *detail, size_t capacity);

struct EndpointFailureIdentity;
/** Preserve the same error origin and copy the optional endpoint identity before releasing the context. */
SimplerFinalizeResult simpler_finalize_run_with_endpoint(
    DeviceContextHandle ctx, RuntimeHandle runtime, char *detail, size_t capacity,
    struct EndpointFailureIdentity *endpoint
);

// Retire eager DEVICE/NONE work once physical completion and cleanup are proven.
// The framework owns asynchronous error observation on its caller stream.
// Diagnostics and model references require their own finalization paths.
int simpler_transfer_completed_kernel_run(DeviceContextHandle ctx, RuntimeHandle runtime);

/**
 * Committed GM heap base of one arena bank, or 0 when that bank has never been
 * committed or the platform keeps a single shared arena set. Reports which
 * device allocation a bank actually owns; changes nothing.
 */
uint64_t get_arena_bank_gm_heap_base_ctx(DeviceContextHandle ctx, uint32_t bank_id);

/**
 * Retained temporary-buffer address held for one pipeline slot, or 0 while that
 * slot holds none. Reports which staging buffer a slot actually owns; changes
 * nothing.
 */
uint64_t get_retained_temp_addr_ctx(DeviceContextHandle ctx, uint32_t slot_id);

/**
 * Drop the prepared state for `callable_id` and release the per-id share of
 * the device orch SO buffer. The buffer itself is freed only when its
 * hash-keyed refcount drops to zero (different callable_ids with identical
 * SO share one allocation).
 *
 * Kernel binaries uploaded by `simpler_register_callable` remain resident — they are
 * shared across callables by func_id and only released by `finalize_device`.
 *
 * AICPU-side dlopen state in `orch_so_table_[callable_id]` is NOT released by
 * this call. It is reclaimed lazily when the cid is reused (the next
 * `launch_device_register` triggers `dlclose` + reload), or at process
 * exit. Long-running processes that register / unregister cids without ever
 * reusing them will hold the AICPU SO handle until shutdown.
 * Rejected while a native run is prepared or executing on this context.
 *
 * @return 0 on success or if callable_id was not registered, negative on error.
 */
int simpler_unregister_callable(DeviceContextHandle ctx, int32_t callable_id);

/**
 * Run #2267's late-read retention probe over two already-prepared runs.
 *
 * This is a fixture entry, not a production one, and nothing inside the product
 * calls it: it deliberately creates a state production admission refuses — a
 * predecessor that has completed and been read but not finalized, while its
 * successor executes on the same streams. Reaching that state needs a launch
 * permit minted rather than claimed and a pair-owner retirement performed
 * without the drain that normally accompanies it, neither of which is
 * expressible through the ordinary phase entries.
 *
 * It exists because the property node #2267 turns on — that a completed run's
 * result survives its successor, and that reading it does not wait for that
 * successor — cannot be demonstrated by the production path, whose drain
 * synchronizes the whole stream pair and therefore waits for the successor by
 * construction.
 *
 * Both runtimes must hold runs prepared on *distinct* pipeline slots and not
 * yet launched. On return both runs are complete and awaiting
 * `simpler_finalize_run`, which the caller still owes for each, exactly as
 * after an ordinary launch/wait. `runtime_successor` may be NULL when
 * `config->launch_successor` is 0.
 *
 * @return 0 when the sequence ran to completion, negative on a setup refusal.
 *         A device error inside the sequence is reported through the report's
 *         per-step `_rc` fields and still returns 0 — the probe's job is to
 *         measure, not to decide.
 */
int simpler_probe_run_retention(
    DeviceContextHandle ctx, RuntimeHandle runtime, RuntimeHandle runtime_successor,
    const RunRetentionProbeConfig *config, RunRetentionProbeReport *report
);

/**
 * Number of distinct callable_ids the AICPU has been asked to dlopen for on
 * the device bound to `ctx`. Returns 0 on runtime variants without per-cid
 * registration support. Used by tests to assert that `simpler_register_callable` +
 * repeated `simpler_run` calls do not trigger redundant AICPU dlopens.
 */
size_t get_aicpu_dlopen_count(DeviceContextHandle ctx);

/**
 * Number of host-side dlopens triggered by `simpler_register_callable` on the host
 * orchestration variants (host_build_graph). Mirrors `get_aicpu_dlopen_count`
 * for the trb path. Returns 0 on runtime variants whose orchestration runs on
 * the device.
 */
size_t get_host_dlopen_count(DeviceContextHandle ctx);

/**
 * Cumulative successful AICore stream creations in the stream pool of the
 * runner bound to `ctx`. A2/A3 and A5 can lease exclusive stream pairs to
 * joinable Program runs. Each new pair or replacement of a stale or retired
 * AICore stream adds one. Reuse and bootstrap streams do not count.
 * Simulation returns zero.
 */
size_t get_run_stream_set_create_count(DeviceContextHandle ctx);

/**
 * Which device-side scheduler the most recent bind on `ctx` selected, as a
 * SCHEDULER_RUNTIME_MODE_* value; 0 means no bind has published a selection.
 *
 * Optional: ChipWorker resolves it with a bare dlsym, so a module that does not
 * export it is a fact about the backend rather than a stale build. Only the a5
 * host_build_graph runtime publishes a selection — every other arch and runtime
 * reports 0 because nothing ever calls the recording hook.
 *
 * The value is latched by the runner, not read back from the runtime: the
 * launch descriptor's copy is cleared when a run releases its bindings.
 */
uint32_t get_last_scheduler_runtime_mode(DeviceContextHandle ctx);

/**
 * How many times a bind on `ctx` has published a scheduler selection. Separates
 * "this bind selected again" from "the latch still holds an older run's value",
 * which a mode alone cannot express. Optional, like the getter above.
 */
size_t get_scheduler_mode_publish_count(DeviceContextHandle ctx);

/**
 * Copy out what this context's `finalize_device` observed about its own device
 * teardown.
 *
 * Optional: ChipWorker resolves it with a bare dlsym, so a module that does
 * not export it is a fact about the backend rather than a stale build.
 *
 * Exporting it is not the same as publishing one. A platform runner is shared
 * by every runtime built on it, so a module answers
 * PTO_RUNTIME_ERR_UNSUPPORTED unless its own runtime opts in — the record's
 * fields describe that runtime's actual reset paths, and a runtime whose paths
 * were not traced against them publishes nothing rather than a report it
 * cannot stand behind.
 *
 * Call it after `finalize_device` returns and before the context is destroyed;
 * there is no other window in which the recording owner is still alive.
 *
 * @return 0 when `out` was filled, PTO_RUNTIME_ERR_UNSUPPORTED when this
 *         runtime publishes no teardown report or this context recorded none,
 *         PTO_RUNTIME_ERR_INVALID_ARGUMENT on a null or wrongly sized
 *         destination.
 */
int get_teardown_report(DeviceContextHandle ctx, void *out, size_t out_bytes);

/* ===========================================================================
 * Kernel-mode lifecycle
 *
 * A context has one of two execution modes for its whole lifetime, decided by
 * which init entry runs first. simpler_init latches program mode — the
 * exclusive-device path driven through the prepared-run family
 * above. simpler_kernel_mode_init latches kernel mode, which borrows the
 * caller's already-current device. Native calls use the prepared-run family
 * above. Caller-owned runs use simpler_prepare_caller_run and
 * simpler_submit_run_on_stream for ordinary submission and graph recording.
 * Its caller edges order the whole operator on the explicitly supplied stream.
 * No borrowed path resets or synchronizes the whole device. Cold-path bring-up,
 * registration and private storage initialization may wait on a context-owned
 * stream. Partial enqueue cleanup
 * may synchronize the bound caller and private streams to prove references are
 * consumed. The caller retains a recorded run through all model uses before
 * finalization.
 *
 * Identity is a write-once property of the context, not a state that evolves:
 * ExecutionModeLatch on the platform runner holds it, the first init entry to
 * run latches it, and it never changes — not on finalize, not on error. There
 * is no separate declaration call to forget, and no unlatch, so a handle from
 * a failed kernel init can never be recycled into a program context.
 * simpler_init latches PROGRAM before touching any process or runner state, so
 * the mutual exclusion is enforced on every program init. Every kernel-mode
 * guard on the device/ACL lifecycle and arena paths keys on the latch reading
 * kernel. A call that conflicts with the context's execution mode returns
 * PTO_RUNTIME_ERR_INVALID_STATE.
 *
 * Each call supplies its own config. TMR init validates config-derived scratch
 * sizes. HBG uses a fixed GM heap: ring_heap[0] selects its capacity, with zero
 * selecting 256 MiB. The first successful allocation fixes capacity and address
 * for the context; later calls must request the same capacity, and preparation
 * rejects graphs exceeding it. The separate execution arena may grow while
 * retained runs keep the backing they reference. Failed staging preserves
 * committed regions. Ordered HBG runs share heap and writable execution storage
 * but retain their own initial images. Concurrent Host preparation does not
 * permit overlapping device use of shared scratch; launches and model replays
 * must preserve the context's execution order.
 * Caller-owned runs retain the backing named by their prepared resources until
 * finalization, including while recorded models can still use those addresses.
 *
 * Every host_runtime.so exports both entries. Simulators validate arguments
 * before returning PTO_RUNTIME_ERR_UNSUPPORTED from init. Without a live
 * kernel context, callable preparation returns PTO_RUNTIME_ERR_INVALID_STATE.
 * In kernel mode finalize_device() releases only context-owned resources
 * and never resets the device or finalizes ACL. device_id_ records which
 * device a context is on rather than a claim on it, so a kernel context
 * reaches that teardown path; the platform finalize() skips the per-thread
 * device bind on a kernel latch, because the caller already holds its own
 * device current.
 *
 * Structural argument errors return PTO_RUNTIME_ERR_INVALID_ARGUMENT before
 * capability or lifecycle checks. These entries accept only POD structs,
 * serialized blobs, and device/stream pointers — never framework objects.
 * The caller stream is explicit and borrowed: a native execution retains its
 * handle through finalization, and simpler never destroys it.
 * =========================================================================== */

/**
 * Initialize a kernel-mode context on the caller's already-current device.
 *
 * A successful call latches kernel mode on the context — mutually exclusive
 * with the program-mode simpler_init — and the latch controls the
 * kernel-mode guards on the platform's device/ACL lifecycle.
 *
 * Takes no device ownership: no device reset and no ACL init/finalize. Creates
 * only context-owned persistent handles used by preparation and launch.
 * Bring-up and preparation can wait on the private initialization stream.
 * Neither waits on a caller stream or the device. Normal launch remains
 * asynchronous. The required `runtime_env` is copied at initialization.
 * Each simpler_prepare_run() copies its own diagnostic and calendar options.
 * `context_generation` is a nonzero host-process-unique identity minted by the
 * caller for sequential contexts; generation zero is invalid.
 * The native RTS context current at init is borrowed as well as the device.
 * Callable prepare/unregister, per-run prepare/finalize and context close
 * require that same context current on the calling thread. A mismatch is
 * rejected before mutation; restoring it permits retry. Simpler never calls
 * SetCurrentContext on the caller's behalf. The caller keeps this context
 * alive through successful close; handle comparison cannot detect a destroyed
 * context whose address has been recycled.
 *
 * Structural argument errors and invalid worker capacities return
 * PTO_RUNTIME_ERR_INVALID_ARGUMENT. Invalid generated resource contracts or
 * C++ exceptions during admission return PTO_RUNTIME_ERR_INTERNAL.
 * Simulated variants return PTO_RUNTIME_ERR_UNSUPPORTED and establish nothing.
 * Both onboard runtimes retain the validated capacities and resource
 * contract. HBG determines per-run image sizes at bind time.
 */
int simpler_kernel_mode_init(
    DeviceContextHandle ctx, int device_id, const uint8_t *aicpu_binary, size_t aicpu_size,
    const uint8_t *aicore_binary, size_t aicore_size, const uint8_t *dispatcher_binary, size_t dispatcher_size,
    const RuntimeEnv *runtime_env, uint64_t context_generation
);

/**
 * Stage one callable for kernel-mode launches, outside ACLGraph capture.
 *
 * `callable` points to a canonical ChipCallable image of exactly
 * `callable_size` bytes. Validating every flexible-array offset before the
 * image is hashed or uploaded is the implementation's obligation; the shared
 * entry validation checks only the image's alignment, its size floor, and the
 * callable id range. Preparation may allocate persistent state and enqueue
 * asynchronous device work on context-owned streams. Registration synchronizes
 * its internal AICPU control stream before committing the callable, but never
 * synchronizes a caller stream or the device. Preparation neither accepts nor
 * retains a caller stream; the current caller/capture stream is supplied
 * independently to each launch.
 *
 * A callable_id that is already registered is rejected with
 * PTO_RUNTIME_ERR_INVALID_ARGUMENT. Registration is refused with
 * PTO_RUNTIME_ERR_INTERNAL while a native run is prepared or executing on the
 * context; retire the run before reusing the registry.
 */
int simpler_kernel_mode_prepare_callable(
    DeviceContextHandle ctx, int32_t callable_id, const void *callable, size_t callable_size
);

#ifdef __cplusplus
}
#endif
