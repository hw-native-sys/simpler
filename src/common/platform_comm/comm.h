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
 * Backend-neutral distributed communication C API.
 *
 * Provides primitives for multi-rank communication: init, create
 * subcommunicators, allocate shared windows, query local window base, query
 * window size, derive domain contexts, barrier, and destroy.
 *
 * Implementations:
 *   onboard/host/comm_hccl.cpp — HCCL backend (links CANN hccl/hccl_fwk)
 *   sim/host/comm_sim.cpp      — malloc-based simulation
 *
 * All functions are compiled into libhost_runtime.so. The linker selects
 * the implementation at build time (onboard vs sim), with no runtime
 * dispatch or virtual functions.
 */

#pragma once

#include <stddef.h>
#include <stdint.h>

#include "common/dma_workspace.h"

#ifdef __cplusplus
#include <type_traits>

inline constexpr uint32_t kSdmaWorkspaceBit = 1U << DMA_WORKSPACE_SDMA;
inline constexpr uint32_t kSdmaCmoBit = 1U << 31;  // Private A5 queues, no separate engine slot.
inline constexpr uint32_t sdma_workspace_mask(bool cmo) { return kSdmaWorkspaceBit | (cmo ? kSdmaCmoBit : 0U); }

extern "C" {
#endif

typedef struct CommHandle_ *CommHandle;

typedef enum CommCcuMode { COMM_CCU_MODE_MS = 0, COMM_CCU_MODE_SCHED = 1 } CommCcuMode;

// Host-side options copied through the domain-allocation control request.
typedef struct CommWorkspaceConfig {
    uint32_t urma_jetties_per_aiv;
    uint32_t urma_sq_depth;
    uint32_t ccu_mode;
    uint32_t rdma_qp_num;     // RDMA requires 1..8; unused RDMA options may be zero-initialized.
    uint32_t rdma_base_port;  // Zero requests automatic per-domain reservation.
    char rdma_local_ip[64];
} CommWorkspaceConfig;
#ifdef __cplusplus
static_assert(std::is_trivially_copyable_v<CommWorkspaceConfig> && std::is_standard_layout_v<CommWorkspaceConfig>);
static_assert(sizeof(CommWorkspaceConfig) == 84);
static_assert(offsetof(CommWorkspaceConfig, rdma_qp_num) == 12);
static_assert(offsetof(CommWorkspaceConfig, rdma_base_port) == 16);
static_assert(offsetof(CommWorkspaceConfig, rdma_local_ip) == 20);
#endif
// Abort (also for run sets): 0 confirms stop; 1 awaits completion after successful abort;
// COMM_RECLAMATION_UNCONFIRMED retains owners after an SDK error.
// Internal callable execution controls: activate=1, stop/poll=3, abort=4, discard preparation=7.
int comm_control_ccu_run(CommHandle h, uint64_t registration_id, uint32_t operation, uint64_t generation);

// Domain allocation failures that callers can distinguish from generic ACL errors.
typedef enum CommDomainStatus {
    COMM_DOMAIN_WORKSPACE_UNSUPPORTED = -2,
    COMM_DOMAIN_URMA_CONFIG_INVALID = -3,
    COMM_DOMAIN_URMA_INIT_FAILED = -4,
    COMM_DOMAIN_URMA_WORKSPACE_INVALID = -5,
} CommDomainStatus;

// The backend still owns resources whose reclamation could not be confirmed.
// Callers must retain the handle, its stream and device environment; retrying
// destruction is not supported without a backend-specific recovery contract.
enum { COMM_RECLAMATION_UNCONFIRMED = -6 };

// Initialization failed but its unpublished allocation still owns resources.
// Join every participant's allocation request before aborting these owners;
// a peer may still be importing an exported handle. This is not a usable domain.
enum { COMM_INITIALIZATION_ABORT_REQUIRED = -7 };

// Admission is stopped without implying an unconfirmed resource reclamation.
enum { COMM_DOMAIN_ADMISSION_STOPPED = -8 };

// Device resources were confirmed reclaimed, but removing stale handshake
// marker files failed. New-domain admission remains stopped, while
// comm_destroy() remains permitted.
enum { COMM_RECLAMATION_MARKER_CLEANUP_FAILED = -9 };

// Allocation reply ownership: zero means no result has been reported yet.
enum { COMM_DOMAIN_OWNED = 1, COMM_DOMAIN_REJECTED = 2 };

/** One published byte extent backed by a native communication allocation. */
typedef struct CommAllocationSpan {
    uint64_t addr;
    uint64_t bytes;
} CommAllocationSpan;

/**
 * Query all published context/window views of one live domain allocation.
 * A null spans with zero capacity queries the required count. Insufficient
 * capacity reports that count without writing any spans. Other failures set
 * count_out to zero. The caller serializes this query with allocation/release.
 */
int comm_query_domain_allocation(
    CommHandle h, uint64_t allocation_id, CommAllocationSpan *spans, size_t capacity, size_t *count_out
);

#define COMM_GLOBAL_DOMAIN_VERSION 2U
#define COMM_GLOBAL_DOMAIN_HANDLE_BYTES 256U
#define COMM_GLOBAL_DOMAIN_DESCRIPTOR_BYTES 288U

typedef enum CommGlobalDomainProfile {
    COMM_GLOBAL_DOMAIN_PROFILE_SIM_SHM = 1,
    COMM_GLOBAL_DOMAIN_PROFILE_A3_FABRIC = 2,
    COMM_GLOBAL_DOMAIN_PROFILE_A5_FABRIC = 3,
} CommGlobalDomainProfile;

typedef struct CommGlobalDomainDescriptor {
    uint32_t version;
    uint32_t profile;
    uint32_t domain_rank;
    uint32_t rank_count;
    uint64_t mapping_size;
    uint32_t handle_size;
    uint32_t reserved;
    uint8_t handle[COMM_GLOBAL_DOMAIN_HANDLE_BYTES];
} CommGlobalDomainDescriptor;

#ifdef __cplusplus
static_assert(
    sizeof(CommGlobalDomainDescriptor) == COMM_GLOBAL_DOMAIN_DESCRIPTOR_BYTES,
    "CommGlobalDomainDescriptor wire size drift"
);
static_assert(offsetof(CommGlobalDomainDescriptor, version) == 0, "CommGlobalDomainDescriptor.version offset drift");
static_assert(offsetof(CommGlobalDomainDescriptor, profile) == 4, "CommGlobalDomainDescriptor.profile offset drift");
static_assert(
    offsetof(CommGlobalDomainDescriptor, domain_rank) == 8, "CommGlobalDomainDescriptor.domain_rank offset drift"
);
static_assert(
    offsetof(CommGlobalDomainDescriptor, rank_count) == 12, "CommGlobalDomainDescriptor.rank_count offset drift"
);
static_assert(
    offsetof(CommGlobalDomainDescriptor, mapping_size) == 16, "CommGlobalDomainDescriptor.mapping_size offset drift"
);
static_assert(
    offsetof(CommGlobalDomainDescriptor, handle_size) == 24, "CommGlobalDomainDescriptor.handle_size offset drift"
);
static_assert(offsetof(CommGlobalDomainDescriptor, reserved) == 28, "CommGlobalDomainDescriptor.reserved offset drift");
static_assert(offsetof(CommGlobalDomainDescriptor, handle) == 32, "CommGlobalDomainDescriptor.handle offset drift");
#endif

/** Supported engine slots and optional SDMA features. */
uint32_t dma_workspace_supported_mask(void);

/**
 * Number of channels to warm for a successfully provisioned SDMA owner.
 * Its ISA channels come first, followed by any private A5 CMO queues.
 */
uint32_t dma_workspace_channel_count(const void *handle);

/**
 * Provision the async-DMA workspaces named in required_mask for the current
 * device (aclrtGetDevice) and write their device addresses into addr_out[kind]
 * (0 where unused), for kind in [0, count). Bit `1u << kind` selects an
 * engine slot. Success guarantees a nonzero address for each selected slot.
 * kSdmaCmoBit requests a private queue set without adding a public slot.
 *
 * Called once at owned Worker init. A request for A5 CMO includes the ISA slot.
 * The private A5 CMO query uses the Worker's resolved stream_sync_timeout_ms.
 * Other backends do not synchronize a CMO query and ignore that argument.
 * Onboard, the host passes the addresses in InitArgs. Simulators call the resident
 * AICPU setter directly. SDMA domains borrow the address and size in CommContext.
 * The Worker releases the provider after its communications close.
 * On success *handle_out owns the provider resources and must be released with
 * dma_workspace_release(). Bits outside dma_workspace_supported_mask() are
 * rejected, so provisioning fails fast on a platform/runtime without SDMA.
 *
 * The SDMA slot always points to the ISA view. A5 keeps the optional CMO
 * binding in its own prefix outside the bytes owned by PTO-ISA.
 * A failed provision may return a non-null handle when reclamation cannot be
 * confirmed. Retain that handle, keep the device addresses unpublished, and
 * stop using this owner; a non-null handle alone does not imply successful Init.
 *
 * @return 0 on success, nonzero on failure. The private A5 CMO query preserves
 *         the STARS submission or synchronization error. A retained handle
 *         indicates unconfirmed reclamation independently of that status.
 */
int dma_workspace_provision(
    uint32_t required_mask, uint64_t *addr_out, int count, void **handle_out, int32_t stream_sync_timeout_ms
);

/**
 * Release an owner returned by dma_workspace_provision(). Ordinary teardown
 * destroys provider resources before freeing the caller-owned device allocation.
 * Returns 0 and consumes the handle on success (including a null handle).
 * COMM_RECLAMATION_UNCONFIRMED retains the handle and allocation identity;
 * the caller must preserve them and stop using the owner. Repeated release of
 * an unconfirmed owner returns the same error without retrying device teardown.
 */
int dma_workspace_release(void *handle);

/** Consume the onboard Host descriptor after a confirmed reset invalidated all device handles. */
void dma_workspace_abandon_after_reset(void *handle);

/** Bind the owned program Worker's non-owning SDMA view to an onboard base communicator. */
void comm_bind_sdma_workspace(CommHandle h, const void *owner);

/**
 * Initialize a communicator for the given rank.
 *
 * The caller is responsible for ACL/device lifecycle before this call:
 *   - aclInit() must have been performed at least once in the process
 *     (DeviceRunner::ensure_acl_ready() is the canonical owner).
 *   - aclrtSetDevice() must be in effect on the current thread.
 *   - `stream` is a pre-created aclrtStream owned by the caller; this
 *     module does not create or destroy streams.
 *
 * On the HCCL backend this performs the RootInfo exchange (rank 0 writes
 * the file, others wait) and HcclCommInitRootInfo.
 *
 * @param rank           This process's rank (0-based).
 * @param nranks         Total number of ranks.
 * @param stream         Caller-owned aclrtStream (passed as void*) used for
 *                       HCCL operations like HcclBarrier.  Sim backend
 *                       ignores it.
 * @param rootinfo_path  Filesystem path used to exchange root info between
 *                       ranks (rank 0 writes, others read). For multi-rank
 *                       A2/A3 teardown, all ranks must be able to create
 *                       markers in the same local directory and map rank
 *                       0's arrival marker with read/write MAP_SHARED
 *                       access. Do not truncate the marker while mapped.
 * @return Opaque handle, or NULL on failure.
 */
CommHandle comm_init(int rank, int nranks, void *stream, const char *rootinfo_path);

/**
 * Allocate RDMA / shared-memory windows and populate the device context.
 *
 * On HCCL this builds a per-rank symmetric pool via the public ACL IPC
 * primitives (aclrtMalloc + aclrtIpcMemGetExportKey / SetImportPid /
 * ImportByKey) and enables cross-card P2P via aclrtDeviceEnablePeerAccess.
 * On sim it mallocs a shared region and partitions it.
 *
 * @param h               Handle from comm_init().
 * @param win_size        Window size hint (bytes per rank).  The backend
 *                        may allocate more; actual size is stored in the
 *                        returned device context.
 * @param device_ctx_out  Receives a device pointer to a CommContext
 *                        struct that can be passed to device kernels.
 * @return 0 on success, non-zero on failure.
 */
int comm_alloc_windows(CommHandle h, size_t win_size, uint64_t *device_ctx_out);

/**
 * Get the base address of this rank's local window.
 *
 * Window buffers allocated via comm_alloc_windows() are contiguous per
 * rank.  This returns the start of the local rank's region.
 *
 * @param h         Handle from comm_init().
 * @param base_out  Receives the device-pointer base address.
 * @return 0 on success, non-zero on failure.
 */
int comm_get_local_window_base(CommHandle h, uint64_t *base_out);

/**
 * Get the actual per-rank window size allocated by the backend.
 *
 * @param h         Handle from comm_init().
 * @param size_out  Receives the actual per-rank window size in bytes.
 * @return 0 on success, non-zero on failure.
 */
int comm_get_window_size(CommHandle h, size_t *size_out);

/**
 * Derive a domain-local CommContext from an allocated base communicator.
 *
 * The base handle must already have completed comm_alloc_windows().  The
 * derived context remaps dense domain ranks onto base-communicator ranks and
 * adds window_offset to each selected base rank window.  The returned
 * device_ctx_out points to a backend-owned device CommContext that remains
 * valid until comm_destroy(base).
 *
 * @param h                Allocated base communicator handle.
 * @param rank_ids         Base-communicator rank ids in domain rank order.
 * @param rank_count       Number of domain ranks.
 * @param domain_rank      This caller's dense rank in the domain.
 * @param window_offset    Byte offset of this domain slice in the base window.
 * @param window_size      Visible per-rank window size for this domain.
 * @param device_ctx_out   Receives the derived device CommContext pointer.
 * @return 0 on success, non-zero on failure.
 */
int comm_derive_context(
    CommHandle h, const uint32_t *rank_ids, size_t rank_count, uint32_t domain_rank, size_t window_offset,
    size_t window_size, uint64_t *device_ctx_out
);

/**
 * Allocate a fresh per-rank symmetric window pool for a subset of ranks.
 *
 * Unlike comm_alloc_windows() which allocates the single base pool once at
 * bootstrap, this allocates an additional pool for a dynamically-derived
 * domain (a subset of the base communicator).  Multiple concurrent
 * allocations are disambiguated by `allocation_id`, which is mixed into
 * every internal handshake / barrier filename so a second allocation
 * does not collide with the first.
 *
 * This is a collective operation across the subset only: every
 * participating chip must call this with matching arguments; non-members
 * of the subset do NOT call it.  Internal file barriers synchronise the
 * subset, so the parent (orchestrator) only needs to dispatch and wait
 * for completion — it does not need to broker the cross-rank handshake.
 *
 * On HCCL this performs aclrtMalloc + the same Path-D IPC pattern as
 * comm_alloc_windows but on a fresh per-allocation buffer.  On sim it
 * shm_opens a fresh POSIX shm scoped by `allocation_id`.
 *
 * Resources allocated here remain owned by the base handle; either an
 * explicit comm_release_domain_windows() or final comm_destroy(base)
 * frees them.
 *
 * @param h                       Base handle from comm_init().
 * @param allocation_id           Caller-assigned unique id; scopes the
 *                                handshake / barrier filenames.  Must be
 *                                strictly increasing on each onboard handle,
 *                                including failed/released allocations. Calls
 *                                on a handle must be serialized.
 * @param rank_ids                Base-communicator rank ids in dense
 *                                domain order (length rank_count).
 * @param rank_count              Number of subset members.
 * @param domain_rank             This caller's dense rank in the subset.
 * @param window_size             Requested bytes per rank. Backend may round
 *                                up to its allocation granularity.
 * @param workspace_mask          Requested async engines, bit N for CommWorkspaceKind N.
 *                                Zero creates synchronous mapped windows only.
 *                                All members must request the same mask.
 *                                A5 accepts compiled engines; RDMA requires its
 *                                own domain. A2/A3 and sim require zero.
 * @param device_ctx_out          Receives a device pointer to a new
 *                                CommContext for the subset.
 * @param local_window_base_out   Receives this rank's local window start
 *                                address (for buffer carving on the
 *                                caller side).
 * @param actual_window_size_out  Receives the allocated per-rank byte extent.
 * @param workspace_config       Optional engine configuration; null uses one URMA
 *                               jetty per AIV and provider-default SQ depth.
 *                               All members must request the same configuration.
 * @return 0 on success. COMM_INITIALIZATION_ABORT_REQUIRED means initialization
 *         failed with an unpublished owner: join all allocation requests, then
 *         call comm_abort_domain_windows for this allocation. Output pointers
 *         are not published. Other non-zero values report failure; the retained
 *         error contract also applies to COMM_RECLAMATION_UNCONFIRMED.
 */
int comm_alloc_domain_windows(
    CommHandle h, uint64_t allocation_id, const uint32_t *rank_ids, size_t rank_count, uint32_t domain_rank,
    size_t window_size, uint32_t workspace_mask, uint64_t *device_ctx_out, uint64_t *local_window_base_out,
    size_t *actual_window_size_out,
    const CommWorkspaceConfig *workspace_config
#ifdef __cplusplus
    = nullptr
#endif
);

/**
 * Initialize a Host-backed domain window identified by host_shm_name, a bare
 * name of at most 31 ASCII letters, digits, underscores or hyphens.
 * The native rank creates, registers and unlinks its local POSIX backing.
 * The caller supplies the name and may borrow a CPU mapping. Local device
 * mappings support MTE. On A5, a Host domain with an empty workspace mask imports and registers peer
 * Host windows in the requesting process for synchronous MTE reads through
 * windowsIn. A Host URMA domain publishes the local Host DDR device mapping in
 * windowsIn[rankId] and leaves peer entries zero. Asynchronous reads use the
 * peer MR addresses in the URMA workspace.
 * On A2/A3, the SDMA bit enables peer mappings for the
 * Worker-owned SDMA workspace.
 * Abort and release use the same entry points as comm_alloc_domain_windows.
 * This symbol is optional on other backends.
 */
int comm_alloc_host_domain_windows(
    CommHandle h, uint64_t allocation_id, const uint32_t *rank_ids, size_t rank_count, uint32_t domain_rank,
    size_t window_size, uint32_t workspace_mask, const char *host_shm_name, uint64_t *device_ctx_out,
    uint64_t *local_window_base_out, size_t *actual_window_size_out,
    const CommWorkspaceConfig *workspace_config
#ifdef __cplusplus
    = nullptr
#endif
);

/* Register/cache all callable kernels for a rank topology, independently of window allocation.
 * collective_id is assigned once by the parent across all participating ranks.
 * The returned registration_id is rank-local. The communicator owns registration
 * resources until confirmed comm_destroy. */
int comm_register_ccu_callable(
    CommHandle h, uint32_t workspace_mask, uint64_t collective_id, const uint32_t *rank_ids, size_t rank_count,
    uint32_t domain_rank, const void *module_package, size_t module_package_size, const uint8_t sdk_build_id[32],
    const uint8_t pto_isa_build_id[32], uint64_t *registration_id
);
/* Domain registration and execution-set APIs are optional backend symbols. */
int comm_register_domain_ccu(
    CommHandle h, uint64_t allocation_id, uint64_t collective_id, uint32_t ccu_id, const void *module_package,
    size_t module_package_size, const uint8_t sdk_build_id[32], const uint8_t pto_isa_build_id[32],
    uint64_t *registration_id
);
int comm_release_ccu_registration(CommHandle h, uint64_t registration_id);
int comm_prepare_ccu_run_set(
    CommHandle h, const uint64_t *registrations, size_t count, uint64_t generation, uint64_t *set_id,
    uint64_t *workspace
);
int comm_control_ccu_run_set(CommHandle h, uint64_t set_id, uint32_t operation);

/* Prepare independent run storage; valid while a previous execution is active. */
int comm_prepare_ccu_run(
    CommHandle h, uint64_t registration_id, uint64_t generation, uint64_t allocation_id, uint64_t *workspace
);

/**
 * Release the per-rank resources of a published communication domain.
 *
 * Frees domain-owned local/peer windows, communication resources and the
 * device-side CommContext. The caller must prove all domain users have
 * stopped before invoking this API. A2/A3 Host-backed domains release
 * each rank's resources independently after that fence. Backends that
 * use a native subset barrier scope it by `allocation_id` and use
 * `rank_count` for its participant count and `domain_rank` for the caller's position.
 * A3 RDMA checks every local QP's submitted/reclaimed counters before entering
 * that barrier. An unconfirmed drain retains the entire domain without teardown.
 *
 * Domain VMM mappings and imported physical handles are released explicitly.
 * Shared workspace borrows end here; process-wide EnablePeerAccess routes and
 * communicator-owned workspaces remain owned by their enclosing lifetime.
 * COMM_RECLAMATION_UNCONFIRMED retains the domain on h, including on allocation
 * rollback, and forbids further use or destruction of the enclosing session.
 * A marker unlink failure after confirmed reclamation returns
 * COMM_RECLAMATION_MARKER_CLEANUP_FAILED: admission remains stopped, but
 * comm_destroy is permitted.
 *
 * @param h               Base handle from comm_init().
 * @param allocation_id   Same id passed to the domain allocation entry point.
 * @param rank_count      Number of subset members.
 * @param domain_rank     This caller's dense rank in the subset.
 * @return 0 on success, non-zero on failure.
 */
int comm_release_domain_windows(CommHandle h, uint64_t allocation_id, size_t rank_count, uint32_t domain_rank);

#define COMM_FABRIC_HANDLE_BYTES 128U

/** Copy the local Fabric handle of a live ordinary device domain. Returns 1
 * for Fabric, 0 for another active backing, or a negative error. The caller
 * serializes this query with allocation and release. */
int comm_query_domain_fabric_handle(CommHandle h, uint64_t allocation_id, uint8_t *handle, size_t handle_bytes);

/**
 * Participate in the collective domain-release readiness vote as not locally ready
 * without freeing any windows so peers defer together and retry safely.
 */
int comm_defer_domain_release_vote(CommHandle h, uint64_t allocation_id, size_t rank_count, uint32_t domain_rank);

/**
 * Participate in the collective communicator-destroy readiness vote as not locally
 * ready without tearing down the communicator so peers defer together and retry.
 */
int comm_defer_destroy_vote(CommHandle h);

/**
 * Roll back an unpublished domain without a release collective. The parent
 * must have joined all allocation requests and proved the domain was never
 * exposed to device users. Successful participants can abort even when another
 * member failed initialization. Retained-error ownership matches release.
 */
int comm_abort_domain_windows(CommHandle h, uint64_t allocation_id, size_t rank_count, uint32_t domain_rank);

/**
 * Create one local window for a Global CommDomain and export its transport
 * descriptor. This operation has no
 * HCCL or filesystem bootstrap dependency.
 *
 * The caller relays the descriptor through its control plane. It later
 * passes
 * the complete rank-ordered table to comm_global_domain_import(). A live
 * domain_id is unique within one
 * ChipWorker process.
 */
int comm_global_domain_prepare(
    uint64_t domain_id, uint32_t domain_rank, uint32_t rank_count, size_t window_size, uint32_t profile,
    CommGlobalDomainDescriptor *descriptor_out, uint64_t *local_window_base_out
);

/**
 * Import every peer descriptor and publish a device CommContext.
 *
 * descriptors must contain exactly one entry
 * for every dense domain rank.
 * The returned context and imported mappings remain live until
 * comm_global_domain_unmap(). The local owner window survives that operation.
 */
int comm_global_domain_import(
    uint64_t domain_id, const CommGlobalDomainDescriptor *descriptors, size_t descriptor_count, uint64_t *device_ctx_out
);

/** Optional owner query for an imported global domain. Same span contract as comm_query_domain_allocation. */
int comm_query_global_domain_allocation(
    uint64_t domain_id, CommAllocationSpan *spans, size_t capacity, size_t *count_out
);

/**
 * Release the local owner window after this rank has unmapped its imports.
 * The coordinator must confirm all rank tasks are quiescent and every rank's
 * unmap has succeeded before invoking release on any rank.
 */
int comm_global_domain_release(uint64_t domain_id);

/**
 * Revoke this rank's peer imports while retaining its owner window.
 *
 * The caller must confirm that tasks using the domain have stopped before
 * invoking unmap. Owner release requires successful unmap on every rank.
 */
int comm_global_domain_unmap(uint64_t domain_id);

/**
 * Synchronize all ranks.
 *
 * Blocks until every rank in the communicator has called comm_barrier().
 * Onboard A2/A3 and A5 also restore the caller's ACL context and confirm
 * barrier completion on the caller's stream before returning success.
 * A2/A3 also checks stream completion after a failed HCCL submission
 * before returning the original submission error.
 * If context restoration or stream synchronization fails, A2/A3 returns
 * COMM_RECLAMATION_UNCONFIRMED and A5 returns the original ACL error.
 * COMM_RECLAMATION_UNCONFIRMED forbids further use or destruction of the
 * communicator and requires retaining its stream, device context and runtime.
 *
 * @param h  Handle from comm_init().
 * @return 0 on success, non-zero on failure.
 */
int comm_barrier(CommHandle h);

/**
 * Mark communication cleanup unconfirmed and publish the peer abort marker.
 *
 * Host-only filesystem publication; performs no device or HCCL teardown.
 *
 * @param h  Handle from comm_init().
 */
void comm_notify_cleanup_failed(CommHandle h);

/**
 * Destroy the communicator and release all resources.
 *
 * COMM_DOMAIN_ADMISSION_STOPPED refuses destruction before releasing anything, so the handle can be retried.
 * COMM_RECLAMATION_UNCONFIRMED retains the owner and its dependent stream/device environment for teardown.
 * Other outcomes consume the handle.
 *
 * @param h  Handle from comm_init().
 * @return 0 on success, non-zero on failure.
 */
int comm_destroy(CommHandle h);

#ifdef __cplusplus
}
static_assert(
    std::is_trivially_copyable_v<CommAllocationSpan> && std::is_standard_layout_v<CommAllocationSpan> &&
    sizeof(CommAllocationSpan) == 16
);
#endif
