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
 * @file chip_swimlane_collector.h
 * @brief Platform-agnostic performance data collector with dynamic memory management.
 *
 * Architecture:
 * - BufferPoolManager<ChipSwimlaneModule>: shared mgmt-thread infrastructure that polls
 *   the AICPU ready queue, replenishes per-core / per-thread free queues, and
 *   hands full buffers off to collector thread shards.
 * - ChipSwimlaneCollector: collector thread shards copy records from manager ready queues
 *   into host vectors; the owner thread exports the swimlane visualization after stop().
 *
 * Memory operations are injected through callbacks for sim/onboard portability.
 */

#pragma once

#include "host/producer_never_started.h"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <map>
#include <new>
#include <memory>
#include <optional>
#include <utility>
#include <string>
#include <thread>
#include <vector>

#include "common/chip_swimlane_extension.h"
#include "common/chip_swimlane_profiling.h"
#include "host/chip_swimlane_runs.h"
#include "host/soc_frequency.h"
#include "host/host_phase_records.h"
#include "host/dfx_execution_publish.h"
#include "host/dfx_execution_service.h"
#include "common/memory_barrier.h"
#include "common/platform_config.h"
#include "common/unified_log.h"
#include "host/profiler_base.h"

// ---------------------------------------------------------------------------
// L2 Perf profiling Module (drives BufferPoolManager<ChipSwimlaneModule>)
// ---------------------------------------------------------------------------

/**
 * L2 Perf has four distinct buffer kinds going through one ready queue per
 * AICPU thread:
 *   - kind 0: per-core    ChipSwimlaneAicpuTaskBuffer      (task records)
 *   - kind 1: per-thread  ChipSwimlaneAicpuSchedPhaseBuffer (scheduler phase records)
 *   - kind 2: per-thread  ChipSwimlaneAicpuOrchPhaseBuffer  (orchestrator phase records)
 *   - kind 3: per-core    ChipSwimlaneAicoreTaskBuffer     (AICore-written records)
 * The ReadyQueueEntry::kind flag picks among them.
 */

/**
 * Buffer kind discriminator carried in ReadyBufferInfo and used to index the
 * per-kind recycled pool inside BufferPoolManager. Values match
 * ChipSwimlaneBufferKind 1:1.
 *
 * The underlying type is stated rather than left implicit, so the
 * representation this shares with the device-side kind is visible at the
 * declaration. A value outside the four enumerators is representable either
 * way; the host counts such a buffer as unroutable instead of indexing a
 * per-class array with it.
 */
enum class ProfBufferType : uint32_t {
    AICPU_TASK = 0,
    AICPU_SCHED_PHASE = 1,
    AICPU_ORCH_PHASE = 2,
    AICORE_TASK = 3,
};

/**
 * Information about a ready (full) buffer, passed from mgmt thread to main thread.
 */
struct ReadyBufferInfo {
    ProfBufferType type;
    uint32_t index;         // core_index (task) or thread_idx (phase)
    uint32_t slot_idx;      // Reserved (unused in free queue design)
    void *dev_buffer_ptr;   // Device address of the full buffer
    void *host_buffer_ptr;  // Host-mapped address (sim: same as dev)
    uint32_t buffer_seq;    // Sequence number for ordering
    /**
     * Identity the producer published with the hand-off, not read back from the
     * payload. It survives a payload this host cannot read, which is the whole
     * reason it travels in the descriptor.
     *
     * Zero means no identity reached this host: either the producer published
     * none, or it did not declare the hand-off schema and its bytes were
     * refused. Both are statements about the hand-off, never a run id.
     */
    uint32_t record_count;   // Records the producer says this buffer carries
    uint64_t recording_key;  // Run that produced them; 0 = no identity published
    uint64_t execution_sequence{0};
};

struct ChipSwimlaneModule {
    using DataHeader = ChipSwimlaneDataHeader;
    using ReadyEntry = ReadyQueueEntry;
    using ReadyBufferInfo = ::ReadyBufferInfo;
    using FreeQueue = ChipSwimlaneFreeQueue;  // all pool types share the same free_queue layout

    static constexpr int kBufferKinds = 4;
    static constexpr uint32_t kReadyQueueSize = PLATFORM_PROF_READYQUEUE_SIZE;
    static constexpr uint32_t kHostPoolQueueSize =
        PLATFORM_MAX_CORES * PLATFORM_PROF_BUFFERS_PER_CORE +
        PLATFORM_MAX_AICPU_THREADS * (PLATFORM_PROF_SCHED_BUFFERS_PER_THREAD + PLATFORM_PROF_ORCH_BUFFERS_PER_THREAD) +
        PLATFORM_MAX_CORES * PLATFORM_AICORE_BUFFERS_PER_CORE;
    static constexpr uint32_t kAicpuTaskRecycledQueueSize = PLATFORM_MAX_CORES * PLATFORM_PROF_BUFFERS_PER_CORE;
    static constexpr uint32_t kAicoreTaskRecycledQueueSize = PLATFORM_MAX_CORES * PLATFORM_AICORE_BUFFERS_PER_CORE;
    static constexpr uint32_t kPhaseRecycledQueueSize =
        (PLATFORM_PROF_SCHED_BUFFERS_PER_THREAD > PLATFORM_PROF_ORCH_BUFFERS_PER_THREAD ?
             PLATFORM_PROF_SCHED_BUFFERS_PER_THREAD :
             PLATFORM_PROF_ORCH_BUFFERS_PER_THREAD) *
        2;
    static constexpr uint32_t kHostRecycledQueueSize =
        (kAicpuTaskRecycledQueueSize > kAicoreTaskRecycledQueueSize ?
             (kAicpuTaskRecycledQueueSize > kPhaseRecycledQueueSize ? kAicpuTaskRecycledQueueSize :
                                                                      kPhaseRecycledQueueSize) :
             (kAicoreTaskRecycledQueueSize > kPhaseRecycledQueueSize ? kAicoreTaskRecycledQueueSize :
                                                                       kPhaseRecycledQueueSize));
    static constexpr uint32_t kSlotCount = PLATFORM_PROF_SLOT_COUNT;
    static constexpr const char *kSubsystemName = "ChipSwimlaneModule";
    // Producers are the scheduler threads (task / sched-phase records) plus the
    // orchestrator (orch-phase records) — one per AICPU thread.
    static constexpr int kMaxCollectorThreads = PLATFORM_MAX_AICPU_THREADS;

    /**
     * How many retained runs this collector's storage is *built* for, and how
     * many transport cuts may be armed beside them.
     *
     * Swimlane's own ceiling, deliberately not `dfx::runs::kMaxOpenEpochs`:
     * that constant is shared with five other collector families, and every one
     * of them sizes an array and a fixed-budget term from it. Raising it there
     * would change their approved limits; raising it here changes only this
     * collector.
     *
     * The ceiling is what the arrays are sized to. How many of those slots a
     * given collector may actually use is `active_epoch_limit()`, which a
     * backend grants once before this collector is initialized and which
     * defaults to `dfx::runs::kMaxOpenEpochs` — so a collector nobody grants
     * anything to behaves exactly as it does today.
     *
     * Cuts match recordings because a cut is armed at `run_close` and released only
     * once the writer reaches a terminal verdict: with N runs admitted, N may
     * be closed and unpublished at once. Fewer cuts than recordings would not
     * refuse — `cut_arm` returning -1 downgrades that run to `CutUnknown` —
     * so the two counts are kept equal rather than tuned.
     */
    static constexpr size_t kMaxOpenEpochs = simpler::dfx::runs::kMaxSwimlaneOpenEpochs;
    static constexpr size_t kMaxCutSlots = kMaxOpenEpochs;

    /**
     * Startup-only batch allocation size for proactive_replenish. Sched and
     * orch phase pools are sized independently
     * (PLATFORM_PROF_{SCHED,ORCH}_BUFFERS_PER_THREAD).
     */
    static constexpr int batch_size(int kind) {
        constexpr int kPerfBatch = PLATFORM_PROF_BUFFERS_PER_CORE - PLATFORM_PROF_SLOT_COUNT;
        constexpr int kSchedBatch = PLATFORM_PROF_SCHED_BUFFERS_PER_THREAD - PLATFORM_PROF_SLOT_COUNT;
        constexpr int kOrchBatch = PLATFORM_PROF_ORCH_BUFFERS_PER_THREAD - PLATFORM_PROF_SLOT_COUNT;
        constexpr int kAicoreBatch = PLATFORM_AICORE_BUFFERS_PER_CORE - PLATFORM_PROF_SLOT_COUNT;
        int b = kPerfBatch;
        switch (static_cast<ChipSwimlaneBufferKind>(kind)) {
        case ChipSwimlaneBufferKind::AicpuTask:
            b = kPerfBatch;
            break;
        case ChipSwimlaneBufferKind::AicpuSchedPhase:
            b = kSchedBatch;
            break;
        case ChipSwimlaneBufferKind::AicpuOrchPhase:
            b = kOrchBatch;
            break;
        case ChipSwimlaneBufferKind::AicoreTask:
            b = kAicoreBatch;
            break;
        }
        return b < 1 ? 1 : b;
    }

    // The recycled watermark is a steady-state low-water mark, not an
    // additional startup preallocation target. Keep half of the init-seeded
    // surplus per shard; kinds with no surplus keep a minimal reserve.
    // Cores are spread across the live collector shards, so each shard owns
    // ceil(cores / shard_count) of them. The watermark must therefore grow as
    // the shard count shrinks — sizing it against the platform's max thread
    // count instead would under-provision a run with fewer AICPU threads.
    static constexpr int cores_per_shard(int shard_count) {
        return shard_count > 0 ? (PLATFORM_MAX_CORES + shard_count - 1) / shard_count : PLATFORM_MAX_CORES;
    }

    static constexpr int half_initial_surplus_warm_target(int buffers_per_core, int shard_count) {
        int surplus_per_core = buffers_per_core > static_cast<int>(PLATFORM_PROF_SLOT_COUNT) ?
                                   buffers_per_core - static_cast<int>(PLATFORM_PROF_SLOT_COUNT) :
                                   0;
        int initial_surplus = surplus_per_core * cores_per_shard(shard_count);
        return initial_surplus > 0 ? (initial_surplus + 1) / 2 : 1;
    }

    static constexpr int recycled_warm_target(int kind, int shard_count) {
        switch (static_cast<ChipSwimlaneBufferKind>(kind)) {
        case ChipSwimlaneBufferKind::AicpuTask:
            return half_initial_surplus_warm_target(PLATFORM_PROF_BUFFERS_PER_CORE, shard_count);
        case ChipSwimlaneBufferKind::AicoreTask:
            return half_initial_surplus_warm_target(PLATFORM_AICORE_BUFFERS_PER_CORE, shard_count);
        case ChipSwimlaneBufferKind::AicpuSchedPhase:
        case ChipSwimlaneBufferKind::AicpuOrchPhase:
            return 0;
        }
        return 0;
    }

    static int kind_of(const ReadyBufferInfo &info) { return static_cast<int>(info.type); }

    static DataHeader *header_from_shm(void *shm) { return get_chip_swimlane_header(shm); }

    /**
     * Pull the producer's schema declaration into the host view.
     *
     * Required, not an optimisation: on a platform whose host shadow is a
     * separate allocation the host zeroes it and nothing else on the drain path
     * refreshes this field, so without this read a current producer reads as an
     * undeclared one and every hand-off loses its identity.
     *
     * Reports the read, not a policy: a transfer that failed answers `kFailed`
     * and leaves the field as it was, because a read that did not happen is
     * evidence about the link and none at all about what the producer declared.
     * The caller is what decides when to ask and what an answer licenses.
     */
    template <typename Mgr>
    static profiling_common::HandoffSchemaRead refresh_handoff_schema(Mgr &mgr, DataHeader *header) {
        if (mgr.read_range_from_device(&header->handoff_schema, sizeof(header->handoff_schema)) != 0) {
            return profiling_common::HandoffSchemaRead::kFailed;
        }
        rmb();
        return header->handoff_schema == kChipSwimlaneHandoffSchema ? profiling_common::HandoffSchemaRead::kDeclared :
                                                                      profiling_common::HandoffSchemaRead::kUndeclared;
    }

    template <typename Mgr>
    static void refresh_replenish_metadata(Mgr &mgr, DataHeader *header) {
        mgr.read_range_from_device(&header->num_sched_phase_threads, sizeof(header->num_sched_phase_threads));
        mgr.read_range_from_device(&header->num_orch_phase_threads, sizeof(header->num_orch_phase_threads));
        rmb();
    }

    /**
     * Branch on entry.kind to pick the per-core task state, per-thread sched-
     * or orch-phase state, or per-core AICore state. Returns nullopt for
     * out-of-range kind or core_index.
     */
    /** Records the buffer behind each kind can hold. */
    static uint32_t payload_record_capacity(ChipSwimlaneBufferKind kind) {
        switch (kind) {
        case ChipSwimlaneBufferKind::AicpuTask:
            return static_cast<uint32_t>(PLATFORM_PROF_BUFFER_SIZE);
        case ChipSwimlaneBufferKind::AicoreTask:
            return static_cast<uint32_t>(PLATFORM_AICORE_BUFFER_SIZE);
        case ChipSwimlaneBufferKind::AicpuSchedPhase:
        case ChipSwimlaneBufferKind::AicpuOrchPhase:
            return static_cast<uint32_t>(PLATFORM_PHASE_RECORDS_PER_THREAD);
        }
        return 0;
    }

    static std::optional<profiling_common::EntrySite<ChipSwimlaneModule>>
    resolve_entry(void *shm, DataHeader *header, int /*q*/, const ReadyEntry &entry, bool identity_trusted) {
        const int num_cores = static_cast<int>(header->num_cores);
        const ChipSwimlaneBufferKind kind = entry.kind;

        // Validate kind first — out-of-range silently falling into the wrong
        // branch reads a wrong-typed pool.
        if (kind != ChipSwimlaneBufferKind::AicpuTask && kind != ChipSwimlaneBufferKind::AicpuSchedPhase &&
            kind != ChipSwimlaneBufferKind::AicpuOrchPhase && kind != ChipSwimlaneBufferKind::AicoreTask) {
            LOG_ERROR("ChipSwimlaneModule: invalid entry kind=%u", static_cast<uint32_t>(kind));
            return std::nullopt;
        }

        // Sched/orch phase entries are indexed by thread_idx; task/aicore by core_index.
        const bool is_phase =
            (kind == ChipSwimlaneBufferKind::AicpuSchedPhase) || (kind == ChipSwimlaneBufferKind::AicpuOrchPhase);
        if (is_phase) {
            if (entry.core_index >= static_cast<uint32_t>(PLATFORM_MAX_AICPU_THREADS)) {
                LOG_ERROR("ChipSwimlaneModule: invalid phase entry: thread=%u", entry.core_index);
                return std::nullopt;
            }
        } else {
            if (entry.core_index >= static_cast<uint32_t>(num_cores)) {
                LOG_ERROR(
                    "ChipSwimlaneModule: invalid task entry: core=%u kind=%u", entry.core_index,
                    static_cast<uint32_t>(kind)
                );
                return std::nullopt;
            }
        }

        profiling_common::EntrySite<ChipSwimlaneModule> site;
        site.kind = static_cast<int>(kind);
        site.info.index = entry.core_index;
        site.info.slot_idx = 0;
        site.info.dev_buffer_ptr = reinterpret_cast<void *>(entry.buffer_ptr);
        site.info.host_buffer_ptr = nullptr;  // filled by ProfilerAlgorithms
        site.info.buffer_seq = entry.buffer_seq;
        // Read only once this host has seen the producer declare the schema.
        // The decision is passed in rather than re-read here: the declaration
        // field has one writer, and a reader on another drain shard must not
        // race it. A build that predates the identity fields leaves those bytes
        // as whatever the storage last held, so an undeclared producer yields
        // "no identity published" rather than a wrong one.
        site.info.record_count = identity_trusted ? entry.record_count : 0;
        site.info.recording_key = identity_trusted ? entry.recording_key : 0;
        site.info.execution_sequence = identity_trusted ? entry.execution_sequence : 0;

        // A count larger than the buffer this entry selects cannot have come
        // from a correct producer, and believing it would invent records for a
        // run that never wrote them -- on the very path where the payload is
        // unreadable and nothing else can contradict it. The whole entry is
        // rejected rather than the count clamped: a field this wrong is
        // evidence about the descriptor, not about the count alone.
        const uint32_t capacity = payload_record_capacity(kind);
        if (identity_trusted && entry.record_count > capacity) {
            LOG_ERROR(
                "ChipSwimlaneModule: entry claims %u records for a kind=%u buffer that holds at most %u",
                entry.record_count, static_cast<uint32_t>(kind), capacity
            );
            return std::nullopt;
        }

        switch (kind) {
        case ChipSwimlaneBufferKind::AicpuTask: {
            auto *state = get_perf_buffer_state(shm, static_cast<int>(entry.core_index));
            site.free_queue = &state->free_queue;
            site.buffer_size = sizeof(ChipSwimlaneAicpuTaskBuffer);
            site.info.type = ProfBufferType::AICPU_TASK;
            break;
        }
        case ChipSwimlaneBufferKind::AicpuSchedPhase: {
            auto *state = get_sched_phase_buffer_state(shm, static_cast<int>(entry.core_index));
            site.free_queue = &state->free_queue;
            site.buffer_size = sizeof(ChipSwimlaneAicpuSchedPhaseBuffer);
            site.info.type = ProfBufferType::AICPU_SCHED_PHASE;
            break;
        }
        case ChipSwimlaneBufferKind::AicpuOrchPhase: {
            auto *state = get_orch_phase_buffer_state(shm, static_cast<int>(entry.core_index));
            site.free_queue = &state->free_queue;
            site.buffer_size = sizeof(ChipSwimlaneAicpuOrchPhaseBuffer);
            site.info.type = ProfBufferType::AICPU_ORCH_PHASE;
            break;
        }
        case ChipSwimlaneBufferKind::AicoreTask: {
            auto *ac_state = get_aicore_buffer_state(shm, static_cast<int>(entry.core_index));
            site.free_queue = &ac_state->free_queue;
            site.buffer_size = sizeof(ChipSwimlaneAicoreTaskBuffer);
            site.info.type = ProfBufferType::AICORE_TASK;
            break;
        }
        }
        return site;
    }

    template <typename Cb>
    static void for_each_instance(void *shm, DataHeader *header, Cb &&cb) {
        const int num_cores = static_cast<int>(header->num_cores);

        // AicpuTask: per-core (kind 0)
        for (int i = 0; i < num_cores; i++) {
            auto *state = get_perf_buffer_state(shm, i);
            cb(/*kind=*/static_cast<int>(ChipSwimlaneBufferKind::AicpuTask), &state->free_queue,
               sizeof(ChipSwimlaneAicpuTaskBuffer));
        }

        // AicoreTask: per-core (kind 3)
        for (int i = 0; i < num_cores; i++) {
            auto *ac_state = get_aicore_buffer_state(shm, i);
            cb(/*kind=*/static_cast<int>(ChipSwimlaneBufferKind::AicoreTask), &ac_state->free_queue,
               sizeof(ChipSwimlaneAicoreTaskBuffer));
        }

        // AicpuSchedPhase: per-thread (kind 1) — gated on the header's
        // sched-phase thread count (zero when phase init never ran).
        // Bounds-clamp against PLATFORM_MAX_AICPU_THREADS so a corrupted
        // device-shared value can't walk off the pool array.
        int num_sched_phase_threads = static_cast<int>(header->num_sched_phase_threads);
        if (num_sched_phase_threads > PLATFORM_MAX_AICPU_THREADS) {
            num_sched_phase_threads = 0;
        }
        for (int t = 0; t < num_sched_phase_threads; t++) {
            auto *state = get_sched_phase_buffer_state(shm, t);
            cb(/*kind=*/static_cast<int>(ChipSwimlaneBufferKind::AicpuSchedPhase), &state->free_queue,
               sizeof(ChipSwimlaneAicpuSchedPhaseBuffer));
        }

        // AicpuOrchPhase: per-thread (kind 2) — same bounds clamp.
        int num_orch_phase_threads = static_cast<int>(header->num_orch_phase_threads);
        if (num_orch_phase_threads > PLATFORM_MAX_AICPU_THREADS) {
            num_orch_phase_threads = 0;
        }
        for (int t = 0; t < num_orch_phase_threads; t++) {
            auto *state = get_orch_phase_buffer_state(shm, t);
            cb(/*kind=*/static_cast<int>(ChipSwimlaneBufferKind::AicpuOrchPhase), &state->free_queue,
               sizeof(ChipSwimlaneAicpuOrchPhaseBuffer));
        }
    }
};

// Memory callbacks — thin aliases for the canonical profiling_common shapes.
// alloc / free are std::function so callers bind their MemoryAllocator via
// lambda capture; register / unregister stay as plain function pointers
// because they wrap stateless HAL globals (halHost*).
using ChipSwimlaneAllocCallback = profiling_common::ProfAllocCallback;
using ChipSwimlaneRegisterCallback = profiling_common::ProfRegisterCallback;
using ChipSwimlaneUnregisterCallback = profiling_common::ProfUnregisterCallback;
using ChipSwimlaneFreeCallback = profiling_common::ProfFreeCallback;

// =============================================================================
// ChipSwimlaneCollector
// =============================================================================

/**
 * Performance data collector.
 *
 * Lifecycle:
 *   1. initialize()                — allocate shared memory, pre-fill free_queues,
 *                                    hand the memory context to the base via
 *                                    set_memory_context().
 *   2. start(tf)                   — inherited from ProfilerBase: assembles a
 *                                    MemoryOps from the stashed callbacks and
 *                                    launches the mgmt + poll threads.
 *   3. ... device execution ...
 *   4. stop()                      — joins both threads in the correct order
 *                                    (mgmt first so its final-drain entries
 *                                    have a consumer).
 *   5. read_phase_header_metadata() — single-shot read of the core→thread
 *                                    mapping from ChipSwimlaneDataHeader.
 *   6. reconcile_counters()        — device-side three-bucket accounting for
 *                                    both PERF and PHASE pools (total /
 *                                    collected / dropped).
 *   7. export_swimlane_json() / finalize().
 *
 * Host never reads from device-side `current_buf_ptr` to recover records:
 * device flush is the only data path. A non-zero `current_buf_ptr` after stop()
 * means the pool still owns that buffer, which is legitimate — a run with
 * nothing to publish, or one whose enqueue failed, keeps it for the next run's
 * init to reuse in place. Only a retained buffer whose `count` is non-zero is a
 * bug: those records were neither delivered nor charged to `dropped`.
 */
class ChipSwimlaneCollector : public profiling_common::ProfilerBase<ChipSwimlaneCollector, ChipSwimlaneModule> {
public:
    using Base = profiling_common::ProfilerBase<ChipSwimlaneCollector, ChipSwimlaneModule>;

    ChipSwimlaneCollector() = default;
    ~ChipSwimlaneCollector();
    /** Join host readers without a final device drain. */
    void stop_for_device_failure();
    /** Forget backing only after confirmed reset and host-reader stop. */
    void abandon_after_device_reset();

    ChipSwimlaneCollector(const ChipSwimlaneCollector &) = delete;
    ChipSwimlaneCollector &operator=(const ChipSwimlaneCollector &) = delete;

    // ProfilerBase contract
    static constexpr int kIdleTimeoutSec = PLATFORM_PROF_TIMEOUT_SECONDS;
    static constexpr const char *kSubsystemName = "ChipSwimlane";

    /**
     * Initialize performance profiling.
     *
     * Allocates the shared-memory region (header + per-core / per-thread
     * BufferStates), pre-allocates initial ChipSwimlaneAicpuTaskBuffers and PhaseBuffers,
     * and seeds the per-pool free_queues + the framework's recycled pools.
     *
     * @param num_aicore               Number of AICore instances
     * @param device_id                Device ID (forwarded to register_cb)
     * @param chip_swimlane_level   Collection granularity (DISABLED / TASK_TIMING
     *                                 / SCHEDULE_TIMING / SCHED_PHASES / ORCH_PHASES).
     *                                 Sets the initial pool layout and the collector's
     *                                 export level. The device consumes its own
     *                                 invocation's Runtime descriptor level.
     * @param alloc_cb                 Device memory allocation callback
     * @param register_cb              Memory registration callback (nullptr for
     *                                 simulation and non-SVM platforms)
     * @param free_cb                  Device memory free callback
     * @param user_data                Opaque pointer forwarded to callbacks
     * @param output_prefix            Per-task directory; chip_swimlane_records.json
     *                                 lands here. Required (non-empty);
     *                                 CallConfig::validate() enforces this
     *                                 upstream.
     * @return 0 on success, error code on failure
     */
    // Allocates the device-side resources.
    //
    // The pool-array offsets are fixed at compile time from PLATFORM_MAX_CORES,
    // so the host and AICPU sides cannot disagree about them. num_aicore and
    // aicpu_thread_num decide which of those fixed slots get buffers, and a
    // core's recycled lane is assigned modulo aicpu_thread_num — so a collector
    // that outlives a run holds pools shaped for those two counts, and the
    // caller rebuilds it when a later run changes them.
    //
    // The level is taken here because it selects the orch phase pool, and the
    // pools are built once for every run this collector serves. The rest of a
    // run's configuration is bound by begin_run(), which runs once per run and
    // may run either side of this.
    int initialize(
        int num_aicore, int aicpu_thread_num, int device_id, ChipSwimlaneLevel chip_swimlane_level,
        const ChipSwimlaneAllocCallback &alloc_cb, ChipSwimlaneRegisterCallback register_cb,
        const ChipSwimlaneFreeCallback &free_cb, ChipSwimlaneUnregisterCallback unregister_cb = nullptr,
        simpler::dfx::SocFrequency::Factory frequency_factory = nullptr,
        simpler::dfx::DeviceFrequencyConfig device_frequency = {}
    );

    /**
     * Open a host collection window: clear previous export records, counters
     * and receipts, and bind this run's output prefix and level. Device level
     * selection belongs to the invocation descriptor; this operation writes no
     * device configuration or producer counters.
     */
    void begin_run(const std::string &output_prefix, ChipSwimlaneLevel chip_swimlane_level) {
        output_prefix_ = output_prefix;
        chip_swimlane_level_ = chip_swimlane_level;
        json_extensions_.fill({});
        reset_host_phase_records();
        // The previous run's live figures are not this run's; a comparison must
        // report unknown until this run's reconcile has produced its own.
        live_counters_ = LiveTaskCounters{};
        aicore_accounting_ = AicoreAccounting{};
        terminal_reported_ = false;
        terminal_snapshot_ = RunTerminalSnapshot{};
        terminal_consistency_ = RunTerminalConsistency{};
        handoff_report_ = HandoffReport{};
        transport_retired_buffers_ = 0;
        reset_collector_shards();
        validate_run_pool();
    }

    /**
     * One host-side JSON section, published by the run that produced it.
     *
     * The recording is the publication's identity, not a hint. Under retention a
     * successor is admitted while its predecessor still executes, so the
     * predecessor publishes *after* the `begin_run`-equivalent that would have
     * cleared a resident slot — one shared slot therefore belongs to no run,
     * and the section goes into the bucket this recording holds. A publication
     * naming a run this collector does not hold open is refused; so is a second
     * publication of the same section by the same run.
     *
     * Non-retained mode keeps the resident slots, where one run reaches the
     * device at a time and `begin_run` clears them per run.
     *
     * Charged to that run's own host budget before the copy is made — measured
     * from the caller's bytes, so a payload the budget refuses is never
     * materialized here — and accepted only while that run's bucket is still
     * `Admitting`, which is the window between its `run_begin` and its
     * `run_close`. After the close the bucket's storage belongs to the writer.
     */
    bool set_json_extension(
        uint64_t recording_key, ChipSwimlaneExtensionSection section, const char *json_value, size_t json_size
    );

    /**
     * Per-buffer callback invoked by ProfilerBase's poll loop. Dispatches on
     * info.type to copy either an ChipSwimlaneAicpuTaskBuffer (PERF_RECORD) into the per-core
     * record vector, or a ChipSwimlaneAicpuSchedPhaseBuffer / ChipSwimlaneAicpuOrchPhaseBuffer into the per-thread
     * phase-record vector.
     */
    void on_buffer_collected(const ReadyBufferInfo &info, int collector_shard);

    /**
     * One hand-off the drain path retired without delivering it.
     *
     * Called on a drain shard, before that queue's consumed count advances, so
     * a cut cannot complete over a loss that is not yet recorded. Charges the
     * run whose identity the producer published with the descriptor; a
     * hand-off whose descriptor did not validate, whose recording is absent, or
     * whose recording names no open run is counted as unattributable and charged to
     * nobody — attributing it to whichever run is executing is the error this
     * whole mechanism exists to remove.
     */
    void on_handoff_retired(const profiling_common::RetiredHandoff<ChipSwimlaneModule> &retired);

    /**
     * Per-shard AICore records as collected, each with the run it came from.
     * Exposed for the identity/ownership tests, which need the pre-merge view:
     * the merge into `collected_aicore_records_` only runs at reconcile.
     */
    const std::vector<std::vector<ChipSwimlaneAicoreTaskRecord>> &collected_aicore_records_for_test() const {
        return recording_stores_[0].aicore[0];
    }

    /** Per-shard AICPU task records as collected, each with its run. */
    const std::vector<std::vector<ChipSwimlaneAicpuTaskRecord>> &collected_perf_records_for_test() const {
        return recording_stores_[0].perf[0];
    }

    /**
     * This run's AICore accounting as `reconcile_aicore_counters` produced it:
     * the device's own totals, what the host accepted, and what the host
     * declined. Valid only after a reconcile pass for the same run.
     */
    struct AicoreAccountingView {
        bool known{false};
        bool identity_ok{false};
        uint64_t device_total{0};
        uint64_t device_dropped{0};
        uint64_t host_collected{0};
        uint64_t host_skipped{0};
        uint64_t skipped_unwritten{0};
        uint64_t skipped_overflow{0};
        uint64_t skipped_bad_core{0};
        uint64_t foreign_identity{0};
    };
    AicoreAccountingView aicore_accounting_for_test() const {
        return {aicore_accounting_.known,          aicore_accounting_.identity_ok,    aicore_accounting_.device_total,
                aicore_accounting_.device_dropped, aicore_accounting_.host_collected, aicore_accounting_.host_skipped,
                aicore_skipped_unwritten_,         aicore_skipped_overflow_,          aicore_skipped_bad_core_,
                aicore_foreign_identity_};
    }

    /**
     * Publish per-core core_type (AIC/AIV/...) so the host emit path can
     * resolve the lane label without consulting an AICPU task record. Required
     * for TASK_TIMING (level=1) where complete_task is bypassed and the
     * AICore record alone is on disk. Caller is the device_runner, on both
     * onboard and sim, and both read the same host-side launch-shape rule
     * (`Runtime::core_type_rule`) — not the handshake region, whose core_type
     * word carries each AICore's own report.
     *
     * Safe to call multiple times; the last call wins.
     *
     * @param types  CoreType[n] table indexed by core_id
     * @param n      table length (typically `num_aicore`)
     */
    void set_core_types(const CoreType *types, int n);

    /**
     * Whether this run's orchestrator phases come from a host orchestrator.
     *
     * Known when the runner arms the host phase pool, which is during bind and
     * therefore before initialize() — early enough for the device orch-phase
     * pool to be left unallocated, which is the point. The records themselves
     * arrive later, via set_host_phase_records().
     */
    void set_host_orchestrated(bool host_orchestrated) noexcept { host_orchestrated_ = host_orchestrated; }

    /**
     * Supply this run's host phase records, projected to the ones the swimlane
     * places against device timestamps.
     *
     * The records are the platform runner's, not this collector's: their other
     * reader is enabled independently. The runner hands them over before
     * export_swimlane_json(), which is also after initialize() — unlike the
     * records themselves, which a host-orchestrating runtime writes during bind,
     * before the device collector is provisioned.
     *
     * @param submit_records   records whose kind submits a task, in order
     * @param upload_records   records whose kind is a host-to-device transfer, in
     *                         order; host work the device waits on, so it belongs
     *                         beside the device lanes
     * @param submitted_tasks  what the producer reported submitting, for the
     *                         completeness check
     * @param total_records    every record the producer attempted, of any kind
     * @param dropped_records  records the pool could not store
     */
    void set_host_phase_records(
        std::vector<HostPhaseRecord> submit_records, std::vector<HostPhaseRecord> upload_records,
        uint64_t submitted_tasks, uint64_t total_records, uint64_t dropped_records
    );
    bool set_host_phase_records_for_run(uint64_t key, const simpler::dfx::HostPhaseRecordStore &records);
    /**
     * Export collected records as a Chrome Trace Event JSON (swimlane view).
     * Writes <output_prefix>/chip_swimlane_records.json — directory is captured at
     * initialize() time.
     *
     * Seals this run's data out of the collector and writes from the sealed
     * copy, so the writer reads no mutable collector state. The sealed data is
     * consumed here and released on return.
     *
     * @return 0 on success, error code on failure
     */
    int export_swimlane_json();

    /**
     * Free all device memory and unregister mappings. Idempotent on a
     * collector that was never initialized.
     *
     * @param unregister_cb  Memory unregister callback (nullptr in sim mode)
     * @param free_cb        Memory free callback
     * @param user_data      Opaque pointer forwarded to callbacks
     * @return 0 on success, error code on failure
     */
    int finalize(ChipSwimlaneUnregisterCallback unregister_cb, const ChipSwimlaneFreeCallback &free_cb);

    /**
     * Join every thread this collector owns, writer first.
     *
     * The order is the contract: a seal waits on the reader shards'
     * acknowledgement that they hold no reference, so the writer has to finish
     * while those shards are still running. Idempotent; fatal shutdown also
     * joins the writer before the readers. Preparation starts the writer when
     * it has something to seal.
     */
    void stop() {
        stop_run_writer();
        Base::stop();
    }

    /**
     * @return true if initialize() succeeded and finalize() has not run.
     */
    bool is_initialized() const { return shm_host_ != nullptr; }

    /**
     * Device pointer to the ChipSwimlaneDataHeader. Set kernel_args.chip_swimlane_data_base
     * to this after initialize() succeeds so the AICPU side can find the
     * shared memory.
     */
    void *get_chip_swimlane_setup_device_ptr() const { return perf_shared_mem_dev_; }

    /**
     * Device pointer to a uint64_t[num_aicore] table where each entry will
     * hold this core's `&ChipSwimlaneAicoreTaskPool::rotation` device address. Host
     * only allocates the bytes here; AICPU populates the entries inside
     * `chip_swimlane_aicpu_init`. Freed by finalize(). Set kernel_args.chip_swimlane_aicore_rotation_table
     * to this so the AICore kernel entry can index by block_idx and feed the
     * per-core rotation channel into `set_chip_swimlane_aicore_head_slot()`. Returns
     * nullptr before initialize() succeeds.
     */
    void *get_aicore_ring_addr_table_device_ptr() const { return aicore_ring_addr_table_dev_; }

    /**
     * Read AICPU phase metadata that lives in ChipSwimlaneDataHeader (not on the
     * buffer pipeline): the core→thread mapping plus a has-data signal
     * derived from accumulated per-event records. Single-shot — must be
     * called after stop() so the shm region has settled.
     */
    void read_phase_header_metadata();

    // Check that the requested level has a device orch pool, without changing
    // shared configuration or producer-owned state.
    void validate_run_pool();

    /**
     * Sum per-core / per-thread total_record_count and dropped_record_count
     * for both the PERF and PHASE pools, cross-check
     * `collected + dropped == device_total`, and LOG_ERROR any non-zero
     * current_buf_ptr (which would indicate a device-side flush failure that
     * left a buffer un-enqueued — see .claude/rules/discipline.md).
     * The PHASE block is skipped silently when no phase activity was
     * recorded (runtimes that don't emit phase records). Must be called
     * after stop().
     */
    void reconcile_counters();

    /**
     * One producer class's retained terminal accounting for one run.
     *
     * `producers` counts the entries that carried the expected recording key, so a class
     * whose pools were disabled reports zero producers rather than zero records
     * — the two are different facts.
     *
     * `reported_indices` records *which* indices those were, not merely how
     * many. Cardinality alone cannot tell a complete set from one where an
     * unexpected index stands in for a missing expected one.
     */
    struct RunTerminalClassSnapshot {
        int producers{0};
        uint64_t total{0};
        uint64_t dropped{0};
        // What the producers actually committed to the ready queue, and what
        // was still unsettled when they closed. Summed over the entries that
        // carried this run's recording key, like `total` / `dropped`.
        uint64_t published_records{0};
        uint64_t published_buffers{0};
        uint64_t live_at_close{0};
        // At least one entry hit the device's saturation sentinel, so this
        // class's figures are bounds rather than counts.
        bool saturated{false};
        std::vector<int> reported_indices;
    };

    /**
     * A run's retained terminal snapshot, read back from its bank.
     *
     * `transport_ok` says the bank's bytes reached the host: the device copy
     * succeeded, or the platform shares memory and no copy was needed. It is a
     * property of the read, not of the contents — an all-zero bank and a bank
     * holding only another run's entries are both successfully read.
     *
     * `valid` says at least one entry carried this run's recording key. It is entry
     * presence, never coverage and never read success; a class's `producers`
     * count is what carries how much of that class reported.
     *
     * The two combine into distinct outcomes, and a reader must not collapse
     * them. `!transport_ok` means the input never arrived: nothing about the run
     * is known, and no verdict follows. `transport_ok && !valid` means the bank
     * was read and holds no entry for this run, which is a real observation —
     * every expected producer is absent, which the consistency verdict reports
     * as `Partial`, not as unknown.
     *
     * A matching non-zero key is the per-entry test. It also covers the
     * allocation's lifetime without a second mechanism: `initialize()` refuses
     * while a region is held, so a new one only follows `finalize()`, which nulls
     * the region pointer, and the new region's entries start at the zeroed
     * no-snapshot state.
     */
    struct RunTerminalSnapshot {
        bool transport_ok{false};
        bool valid{false};
        uint64_t recording_key{0};
        int foreign_entries{0};  // entries holding some other run's recording
        RunTerminalClassSnapshot aicpu_task;
        RunTerminalClassSnapshot aicore_task;
        RunTerminalClassSnapshot sched_phase;
        RunTerminalClassSnapshot orch_phase;
        std::array<uint32_t, PLATFORM_MAX_AICPU_THREADS> scheduler_dropped_records{};
    };

    /**
     * How one producer class's retained snapshot compares with the live pool
     * counters that `reconcile_counters` summed for the same run.
     *
     * Both sides are device-derived and written by the same producer, so this
     * states whether the retained copy agrees with the live one. It is not a
     * record-loss finding: host-collected loss is reconcile's own
     * `collected + dropped == total` check, which stays authoritative.
     */
    enum class RunTerminalVerdict {
        Unknown,        // a required input was missing or unreadable
        NotApplicable,  // no producer of this class was expected on this run
        Unexpected,     // an entry carries this run's recording at an index outside the expected set
        Partial,        // an expected index published no entry for this run
        Disagree,       // the expected indices all reported, but the sums differ
        Agree,          // the expected indices all reported and the sums match
    };

    /**
     * Return the device address of `bank_index`'s first terminal entry for the
     * run identified by `recording_key`, or nullptr when there is nothing to arm (no
     * region, no device allocation, bank out of range, or a zero recording key). The
     * caller publishes the result into KernelArgs; a nullptr becomes a zero
     * field, which the device reads as "publish no snapshot".
     *
     * Deliberately does not clear the bank. The previous occupant's snapshot
     * stays readable until this run's producers overwrite their own entries, and
     * zeroing here would destroy it at the one moment a reader might still want
     * it. Entries start zeroed by the region's initialization memset.
     */
    void *arm_run_terminal_bank(uint32_t bank_index, uint64_t recording_key);

    /**
     * Take a terminal bank for `recording_key`, or report that none is free.
     *
     * The banks are a fixed device resource and a run is not: a bank is held by
     * whichever recording acquired it until that run's report releases it, so the
     * mapping is by recording and not by the set a run happens to borrow. Asking
     * again for a recording that already holds one answers with the same bank,
     * which is what makes arming idempotent across a re-prepare.
     *
     * Returns the bank index, or -1 when every bank is held. A caller that gets
     * -1 has not lost its diagnostic: the banks come back as runs retire, so
     * the question is asked again next round rather than answered once.
     */
    int acquire_run_terminal_bank(uint64_t recording_key);

    /** Which bank `recording_key` holds, or -1 when it holds none. */
    int run_terminal_bank_of(uint64_t recording_key) const;

    /**
     * Whether `recording_key` could take a terminal bank right now.
     *
     * The question a scheduling round asks before ordering a further diagnostic
     * run behind the ones already open: a run with no bank would publish no
     * snapshot, so it waits for one instead of launching without it. Asked
     * again every round, and the banks come back as runs retire.
     */
    bool can_take_run_terminal_bank(uint64_t recording_key) const;
    bool has_free_run_terminal_bank() const;

    /**
     * Give back the bank `recording_key` held, so another run may take it.
     *
     * Only for a run whose bank is proved finished with: its snapshot has been
     * consumed — reported, or copied into the recording's own bucket — or it never
     * submitted anything, so no producer can be holding the address. Those are
     * the proofs that the *data* is done with; `discard_run_terminal_bank` adds
     * the one for a run whose data is worthless but whose producers are proved
     * gone. A run whose completion is merely unobserved is quarantined instead.
     */
    void release_run_terminal_bank(uint64_t recording_key);

    /**
     * Give back the bank `recording_key` held without reading it, on proof that
     * every producer that could write into it has terminated.
     *
     * The failed-run counterpart of `release_run_terminal_bank`. What the bank
     * holds is not this run's accounting — the run never reached its terminal
     * publication, so the entries are whatever its producers managed before the
     * failure, mixed with whatever the previous occupant left. None of it is
     * read: no consumer is waiting on it, the host never copies it, and an entry
     * that outlives this recording is counted as foreign by the next occupant's
     * snapshot, which compares each entry's own stamp. So the storage is free
     * and saying so costs nothing but the bytes.
     *
     * The proof is the caller's and it is about producers, not about success:
     * a simulated device's producers are host threads, and joining them
     * establishes that none remains. A real device's do not become observable
     * this way — there the answer is `quarantine_run_terminal_bank`.
     */
    void discard_run_terminal_bank(uint64_t recording_key);

    /**
     * Withdraw the bank `recording_key` held, without returning it.
     *
     * For a run that reached the device and whose producers could not be proved
     * stopped. The AICPU may still be writing into that bank, so handing it to
     * another run would let two producers share it and would publish one run's
     * accounting as another's. A quarantined bank is never reissued; it comes
     * back only when the region itself goes, at `finalize`.
     */
    void quarantine_run_terminal_bank(uint64_t recording_key);

    /** How many banks are withdrawn, for a caller reporting degraded capacity. */
    int quarantined_run_terminal_banks() const;

    /**
     * Read back the snapshot armed for `recording_key` at `bank_index`.
     *
     * Only sound after that run's completion has been established positively —
     * this performs no synchronization of its own and assumes no producer is
     * still writing. Callers gate on the device completion fence.
     */
    RunTerminalSnapshot read_run_terminal_snapshot(uint32_t bank_index, uint64_t recording_key);

    /**
     * One producer class's snapshot-vs-live consistency result.
     *
     * `expected_count` is meaningful only for the task classes, whose expected
     * index set is `[0, num_aicore_)` and is host-known. The phase classes have
     * no host-side expected set — see `run_terminal_consistency`.
     */
    struct RunTerminalClassConsistency {
        RunTerminalVerdict verdict{RunTerminalVerdict::Unknown};
        int expected_count{0};
        int reported_count{0};
        int missing_count{0};
        int unexpected_count{0};
    };

    struct RunTerminalConsistency {
        RunTerminalClassConsistency aicpu_task;
        RunTerminalClassConsistency aicore_task;
        RunTerminalClassConsistency sched_phase;
        RunTerminalClassConsistency orch_phase;
    };

    /**
     * Compare this run's retained snapshot with the live pool counters
     * `reconcile_counters` summed for the same run.
     *
     * Scope: snapshot-vs-live consistency for one run under the current
     * exclusivity, per-run reset and completion-fence preconditions. It does
     * not establish that a run's accounting is complete, that the host lost no
     * records, or that snapshots would remain sound under overlapping runs.
     *
     * Only the task classes are compared. Their expected index set is
     * `[0, num_aicore_)`, which the host supplies to `initialize()` and
     * therefore knows independently of anything the device reports. Both have a
     * live counterpart: `reconcile_counters` sums the AICPU pool and
     * `reconcile_aicore_counters` the AICore one, from the same refreshed
     * mirror. For either, the sums compared are the producers' own
     * total/dropped — the host's accepted and declined record counts are a
     * separate quantity, reported by reconcile and never folded into these.
     *
     * The phase classes report `Unknown`: their producer counts exist only as
     * untagged device observations in the shared header, which no per-run reset
     * clears, so a successful read cannot distinguish this run's counts from a
     * previous run's. Supplying an independent phase denominator needs
     * configuration the host does not have, and is not attempted here.
     *
     * Must be called after `reconcile_counters` for the same run, which is what
     * captures the live side.
     */
    RunTerminalConsistency run_terminal_consistency(const RunTerminalSnapshot &snapshot) const;

    /**
     * Read the snapshot, compare it with the live counters, and log both beside
     * `reconcile_counters`' accounting. Diagnostic only: it changes no run
     * outcome and reconcile stays authoritative. The snapshot and verdict are
     * retained for `seal_run_export()`; no second bank read is performed.
     */
    void report_run_terminal_snapshot(uint32_t bank_index, uint64_t recording_key);

    /**
     * How one producer class's handoff compares with what the host received.
     *
     * Deliberately refuses a numeric verdict in every state where the inputs
     * are not a closed set: a saturated counter is a bound, an unsettled
     * producer never finished its accounting, an inconsistent triple means one
     * of the three wrapped before saturation was in place, a class whose
     * expected producers did not all report is a partial sum, and an untrusted
     * record figure came from a buffer whose own count was out of range. None
     * of those is a completion signal, and none of them is reported as loss.
     */
    enum class HandoffVerdict {
        Unknown,           // no readable terminal, or no independent coverage to judge this class by
        NotApplicable,     // this class has no producer on this run
        Incomplete,        // the reporting producers are not the expected set, so the sums are partial
        Saturated,         // a device counter reached its sentinel
        Unsettled,         // live_at_close != 0: the producer's own accounting did not close
        Inconsistent,      // dropped + published > total
        RecordsUntrusted,  // buffers agree, but a malformed count means the records cannot be compared
        Shortfall,         // fewer buffers received than the device committed
        Overrun,           // more buffers received than the device committed
        RecordMismatch,    // buffers agree, records do not
        Match,             // buffers and records both agree
    };

    /**
     * Whether the terminal entries summed for a class are the whole class.
     *
     * Independent of anything the device reports: the task classes are judged
     * against `[0, num_aicore_)`, the index set the host itself passed to
     * `initialize()`. The phase classes have no such denominator — how many
     * threads produce is not host-known — so their coverage is `Unknown` and
     * stays that way. An absent phase class is therefore never reported as
     * `NotApplicable`: "no producer exists" and "the producers did not report"
     * are not distinguishable without an expected set, and claiming the former
     * would be claiming more than the data supports.
     */
    enum class HandoffCoverage {
        Unknown,        // this class has no host-independent expected set
        NotApplicable,  // the expected set is empty: no producer of this class exists on this run
        Incomplete,     // an expected producer published no entry, or an entry sits at an unexpected index
        Complete,       // exactly the expected producers published an entry
    };

    struct HandoffClassReport {
        HandoffVerdict verdict{HandoffVerdict::Unknown};
        // Coverage and record trust are orthogonal to the verdict and to each
        // other, and both are retained whatever the verdict says: a class can
        // be fully covered with untrusted records, or trusted-but-partial.
        HandoffCoverage coverage{HandoffCoverage::Unknown};
        bool records_trusted{false};
        int expected_producers{0};
        int reported_producers{0};
        int missing_producers{0};
        int unexpected_producers{0};
        uint64_t published_buffers{0};
        uint64_t received_buffers{0};
        uint64_t published_records{0};
        uint64_t received_records{0};
        uint64_t observed_buffers{0};
        uint64_t invalid_index_buffers{0};
        uint64_t foreign_recording_buffers{0};
        uint64_t malformed_count_buffers{0};
        uint64_t live_at_close{0};
        // device_total - device_dropped - published_records, and only in the
        // states where that subtraction is meaningful.
        uint64_t silent_loss{0};
        bool silent_loss_known{false};
    };

    /**
     * The four classes plus what the transport layer saw around them.
     *
     * `presented_buffers` counts every buffer the poll loop handed the
     * collector, before any classification, so a buffer of an unroutable kind
     * is still accounted — as `unroutable_buffers`, which no class receipt can
     * hold.
     *
     * `transport_retired_buffers` is the layer above: the drain path resolves
     * each ready entry before delivery and retires the ones whose kind or index
     * does not validate, so those never reach the collector at all and are not
     * in `presented_buffers`. A non-zero value means observation here is not
     * the whole transport picture for this run.
     */
    struct HandoffReport {
        HandoffClassReport aicpu_task;
        HandoffClassReport aicore_task;
        HandoffClassReport sched_phase;
        HandoffClassReport orch_phase;
        uint64_t presented_buffers{0};
        uint64_t unroutable_buffers{0};
        uint64_t transport_retired_buffers{0};
    };

    /** This run's handoff report, as `report_run_terminal_snapshot` produced it. */
    HandoffReport handoff_report_for_test() const { return handoff_report_; }

    /** This recording's charged transport loss: {buffers, records}. */
    std::pair<uint64_t, uint64_t> transport_loss_for_test(uint64_t recording_key) const {
        for (const auto &bucket : retained_runs_) {
            std::scoped_lock lk(bucket.loss_mu);
            if (bucket.loss_state == LossState::Free || bucket.loss_key != recording_key) continue;
            return {bucket.transport_retired, bucket.transport_retired_records};
        }
        return {0, 0};
    }

    /**
     * Run just before a charge takes a bucket's accounting lock.
     *
     * Lets a test park a charge in the window a reset, a seal or a release
     * races, which is the only window the exclusion has to survive: once the
     * lock is taken, validation and both writes are one critical section.
     * Holding no lock here is what lets the racing thread make progress.
     *
     * The callable is held behind a shared pointer and the charging thread
     * takes its own reference before invoking it, so replacing or clearing the
     * hook while it is executing cannot destroy the callable under its caller.
     */
    void set_pre_charge_hook_for_test(std::function<void()> hook) {
        auto next = hook ? std::make_shared<std::function<void()>>(std::move(hook)) : nullptr;
        std::scoped_lock lk(pre_charge_hook_mu_);
        pre_charge_hook_ = std::move(next);
    }

    uint64_t unattributable_handoffs_for_test() const {
        return unattributable_handoffs_.load(std::memory_order_relaxed);
    }

    /**
     * Substitute how the run writer's thread is obtained.
     *
     * `start_run_writer()` has exactly one construction point, and this is it.
     * A factory that throws there is the only way to reach the preparation's
     * rollback: no caller can make a thread fail to spawn, and the rollback is
     * what keeps a collector whose writer never started from claiming to
     * retain. Unset in production, where the writer is the same plain
     * `std::thread` it has always been.
     *
     * Read on the lane that prepares retention, so it must be set before the
     * first admission and not moved while one is in flight.
     */
    void set_writer_thread_factory_for_test(std::function<std::thread(std::function<void()>)> factory) {
        writer_thread_factory_ = std::move(factory);
    }

    /** One open recording's run-local metadata, as its admission captured it. */
    struct PendingRunMetadata {
        bool found{false};
        std::vector<CoreType> core_types;
        bool host_orchestrated{false};
    };
    /**
     * Inspection only, and only for a recording this caller has admitted and not
     * yet closed.
     *
     * `run_close` hands the bucket to the writer, which may publish it and
     * return the slot to `Free` at any moment after that; `retained_mu_` makes
     * one bucket's read internally consistent but does not extend its life. So
     * a recording is readable here strictly between its `run_begin` and its
     * `run_close` -- after the close, a run's own artifact is what says what it
     * recorded.
     */
    PendingRunMetadata pending_metadata_for_test(uint64_t recording_key) const {
        PendingRunMetadata out;
        std::scoped_lock lk(retained_mu_);
        for (const auto &bucket : retained_runs_) {
            if (bucket.state.load(std::memory_order_acquire) == static_cast<int>(RecordingState::Free)) continue;
            if (bucket.recording_key.load(std::memory_order_acquire) != recording_key) continue;
            out.found = true;
            out.core_types = bucket.pending.core_types;
            out.host_orchestrated = bucket.pending.host_orchestrated;
            break;
        }
        return out;
    }

    /**
     * The host bytes retention reserves before it admits anything.
     *
     * Fixed once the collector is sized, so it is meaningful only between
     * `initialize()` and the first admission -- which is where a caller choosing
     * a budget needs it.
     */
    size_t retained_fixed_overhead_for_test() const { return retained_fixed_overhead(); }

    /**
     * One completed run's diagnostic data, owned by that run.
     *
     * A plain owned value: every field is held by value, the record streams are
     * moved out of the collector and the rest is copied, so no element aliases
     * collector storage that a later `begin_run()` reuses. It is an ordinary
     * mutable aggregate — the writer takes it by `const &`, which is what keeps
     * serialization from touching it; nothing here is enforced by the type.
     *
     * The accounting fields are not serialized. They are held so this object is
     * the whole of the run's diagnostic state and no reader has to go back to
     * the collector for part of it.
     *
     * `sched_phase_dropped_records` and `num_orch_phase_threads` come from the
     * shared-memory header at seal time, which is what lets the writer run
     * without a region.
     */
    struct RunExport {
        std::string output_prefix;
        ChipSwimlaneLevel level{ChipSwimlaneLevel::DISABLED};
        std::array<std::string, static_cast<size_t>(ChipSwimlaneExtensionSection::Count)> json_extensions{};

        std::vector<std::vector<ChipSwimlaneAicpuTaskRecord>> perf_records;
        std::vector<std::vector<ChipSwimlaneAicoreTaskRecord>> aicore_records;
        std::vector<std::vector<ChipSwimlaneAicpuSchedPhaseRecord>> sched_phase_records;
        std::vector<std::vector<ChipSwimlaneAicpuOrchPhaseRecord>> orch_phase_records;

        int num_aicore{0};
        std::vector<CoreType> core_types;
        std::vector<int8_t> core_to_thread;

        bool host_orchestrated{false};
        bool host_phase_records_present{false};
        std::vector<HostPhaseRecord> host_submit_records;
        std::vector<HostPhaseRecord> host_upload_records;
        uint64_t host_phase_submitted_tasks{0};
        uint64_t host_phase_total_records{0};
        uint64_t host_phase_dropped_records{0};

        std::vector<uint32_t> sched_phase_dropped_records;
        uint32_t num_orch_phase_threads{0};

        uint64_t total_perf_collected{0};
        uint64_t total_sched_phase_collected{0};
        uint64_t total_orch_phase_collected{0};
        uint64_t total_aicore_collected{0};
        AicoreAccountingView aicore_accounting{};
        bool has_phase_data{false};
        uint64_t armed_recording_key{0};
        bool terminal_reported{false};
        RunTerminalSnapshot terminal_snapshot;
        RunTerminalConsistency terminal_consistency;

        // An empty path selects the fixed output name.
        std::string artifact_path;
        simpler::dfx::runs::CollectionVerdict collection{};
        /**
         * The submission this run's records belong to.
         *
         * Owned here, inside the bucket's export, because the writer publishes
         * from `bucket.pending` and must not reach back into any caller's
         * storage. An all-zero `owner_instance_id` means the admitting caller
         * stated no identity, which is the only state a reader may not match on.
         */
        NativeRunArtifactIdentity artifact_identity{};
        bool recorded_window{false};
        bool device_execution_ends{false};
        // Correlation with the existing Host chip.run span, outside collection routing.
        simpler::dfx::HostInvocation host_invocation{};
        uint64_t recording_ordinal{0};
        std::optional<DfxExecutionEndRecord> execution_end;
        std::shared_ptr<simpler::dfx::SocFrequency> frequency;
        bool has_host_preparation_file{false};
        bool direct_destination{false};
        HandoffReport handoff{};
    };

    /**
     * Detach this run's diagnostic data from the collector.
     *
     * Merges any unmerged shards, then moves the record streams out and copies
     * the rest, and releases the per-shard duplicates the merge left behind. On
     * return the collector holds none of this run's records, so a subsequent
     * `begin_run()` cannot reach them. Call after the last writer — the
     * host-phase insertion — and after the metadata and accounting reads;
     * `export_swimlane_json()` is that point today.
     *
     * Shares `merge_collector_shards`' precondition: the collector threads must
     * be quiesced, since this both reads and clears the per-shard vectors they
     * would otherwise be appending to.
     *
     * Like reconcile and export, not idempotent: a second seal returns a scope
     * whose record streams are already gone.
     */
    RunExport seal_run_export();

    struct FrequencyExport {
        simpler::dfx::runs::HostBudget &budget;
        std::atomic<size_t> refused{0};
        std::atomic<size_t> empty{0};
        std::atomic<size_t> failed{0};
        std::atomic<size_t> overwritten{0};
    };

    /**
     * Write `<output_prefix>/chip_swimlane_records.json` from sealed data.
     *
     * Only optional frequency sampling uses the retained writer's budget and
     * diagnostics. Task rows depend exclusively on the sealed run.
     *
     * @return 0 on success, error code on failure
     */
    static int write_swimlane_json(const RunExport &data, FrequencyExport *sampling = nullptr);

    /**
     * @return Per-core ChipSwimlaneAicpuTaskRecord vectors (indexed by core_index). For tests.
     */
    const std::vector<std::vector<ChipSwimlaneAicpuTaskRecord>> &get_records() const { return collected_perf_records_; }

private:
    friend struct ChipSwimlaneCollectorTestPeer;
    static constexpr size_t kProducerClasses = 4;  // indexed by ProfBufferType

    /**
     * What the transport presented and what this run validly received, for one
     * producer class.
     *
     * Deliberately three layers rather than one number. `observed_buffers` is a
     * transport fact and is incremented before anything is checked.
     * `received_*` are run-owned: a buffer only reaches them once its kind,
     * index and recording are valid, so a foreign-recording buffer can never discharge
     * the current run's handoff. Retention — how many records the host actually
     * kept — stays in the `total_*_collected` figures above and is a third
     * quantity again.
     *
     * `received_records` is added only when the buffer's own count is within
     * capacity; a malformed count still counts the buffer, because the handoff
     * happened, but its record figure is not trustworthy and
     * `malformed_count_buffers` is what marks the producer's record verdict
     * untrusted.
     */
    struct HandoffReceipt {
        uint64_t observed_buffers{0};
        uint64_t invalid_index_buffers{0};
        uint64_t foreign_recording_buffers{0};
        uint64_t malformed_count_buffers{0};
        uint64_t received_buffers{0};
        uint64_t received_records{0};
    };

    struct alignas(64) CollectorShardCounters {
        uint64_t total_perf_collected{0};
        uint64_t total_sched_phase_collected{0};
        uint64_t total_orch_phase_collected{0};
        // AICore records this shard accepted into its vectors: the device's
        // buffer count less every slot the host itself declined. The four
        // reasons are counted separately below rather than folded in, because a
        // record the host dropped is not a record the device dropped and the
        // two must not be summed into one figure.
        uint64_t total_aicore_collected{0};
        uint64_t aicore_skipped_unwritten{0};  // start_time == 0
        uint64_t aicore_skipped_overflow{0};   // buffer count above capacity
        uint64_t aicore_skipped_bad_core{0};   // core index outside this run's set
        // Records whose buffer carried another run's stamp, or none. Kept out
        // of both `collected` and the skip tallies: they belong to no side of
        // this run's conservation check.
        uint64_t aicore_foreign_identity{0};
        bool has_phase_data{false};
        // Every buffer the poll loop handed this shard, counted before the kind
        // is used to pick a class — a kind outside the four is `unroutable` and
        // has no class receipt to land in, but it is still a buffer this
        // collector was handed.
        uint64_t buffers_presented{0};
        uint64_t unroutable_buffers{0};
        // Handoff receipt, kept apart from retention above. `observed` counts
        // every buffer the transport presented for this class, before any
        // validation, so a buffer this host declines is still visible
        // somewhere. The three reject tallies are the reasons it was declined;
        // `received_*` count only what was valid enough to attribute to this
        // run's producer.
        //
        // Per shard, so the collector threads never share a counter; merged at
        // reconcile on the owning thread after quiesce.
        HandoffReceipt receipt[kProducerClasses]{};
    };
    static_assert(
        sizeof(CollectorShardCounters) % 64 == 0, "CollectorShardCounters must not share cache lines across shards"
    );

    template <typename T>
    using RecordsByInstance = std::vector<std::vector<T>>;
    template <typename T>
    using RecordsByCollector = std::vector<RecordsByInstance<T>>;

    // Shared memory pointers. shm_host_ / device_id_ live on ProfilerBase
    // (set via set_memory_context in initialize()).
    void *perf_shared_mem_dev_{nullptr};

    // Standalone uint64_t[num_aicore] table holding per-core ChipSwimlaneAicoreTaskBuffer
    // addresses. Allocated in initialize(), freed in finalize(). AICore reads
    // ring_table[block_idx] via KernelArgs::chip_swimlane_aicore_rotation_table.
    void *aicore_ring_addr_table_dev_{nullptr};

    int num_aicore_{0};
    // Total AICPU threads launched this run. The dedicated orchestrator runs on
    // the last one (aicpu_thread_num_ - 1); used to report its thread number in
    // the phase-metadata log (orch-phase is a single pool, so its index alone
    // does not encode the AICPU thread).
    int aicpu_thread_num_{0};
    ChipSwimlaneLevel chip_swimlane_level_{ChipSwimlaneLevel::DISABLED};
    simpler::dfx::SocFrequency::Factory frequency_factory_{nullptr};
    std::shared_ptr<simpler::dfx::SocFrequency> device_frequency_;

    // Per-core core_type table populated by set_core_types(). Indexed by
    // core_id; size matches num_aicore_ once populated. Used by the level=1
    // emit path which has no AICPU record to read core_type from.
    std::vector<CoreType> core_types_;

    // Per-task output directory captured at initialize() time. Consumed by
    // export_swimlane_json() to build <prefix>/chip_swimlane_records.json.
    std::string output_prefix_;
    std::array<std::string, static_cast<size_t>(ChipSwimlaneExtensionSection::Count)> json_extensions_{};

    // Merged data, populated from per-collector shards after collector threads join.
    std::vector<std::vector<ChipSwimlaneAicpuTaskRecord>> collected_perf_records_;

    // Collected AICore records (per-core vectors). Each entry is a full
    // ChipSwimlaneAicoreTaskRecord captured from a rotated ChipSwimlaneAicoreTaskBuffer.
    std::vector<std::vector<ChipSwimlaneAicoreTaskRecord>> collected_aicore_records_;

    // AICPU phase profiling data — separate per-thread vectors for sched and
    // orch records (kind-tagged at routing time; no parse-time discrimination).
    std::vector<std::vector<ChipSwimlaneAicpuSchedPhaseRecord>> collected_sched_phase_records_;
    std::vector<std::vector<ChipSwimlaneAicpuOrchPhaseRecord>> collected_orch_phase_records_;
    std::vector<HostPhaseRecord> host_submit_records_;
    std::vector<HostPhaseRecord> host_upload_records_;

    // Core-to-thread mapping (core_id → scheduler thread index, -1 = unassigned)
    std::vector<int8_t> core_to_thread_;

    // Each open recording owns its store. A successor can start while a
    // shard still copies buffers from its predecessor.
    struct RecordingStore {
        RecordsByCollector<ChipSwimlaneAicpuTaskRecord> perf;
        RecordsByCollector<ChipSwimlaneAicoreTaskRecord> aicore;
        RecordsByCollector<ChipSwimlaneAicpuSchedPhaseRecord> sched_phase;
        RecordsByCollector<ChipSwimlaneAicpuOrchPhaseRecord> orch_phase;
        std::vector<CollectorShardCounters> counters;
    };
    std::array<RecordingStore, ChipSwimlaneModule::kMaxOpenEpochs> recording_stores_{};

    RecordingStore &store(size_t slot) { return recording_stores_[slot < recording_stores_.size() ? slot : 0]; }
    const RecordingStore &store(size_t slot) const {
        return recording_stores_[slot < recording_stores_.size() ? slot : 0];
    }

    // Running totals used at reconcile time to cross-check device-side counters.
    uint64_t total_perf_collected_{0};
    uint64_t total_sched_phase_collected_{0};
    uint64_t total_orch_phase_collected_{0};
    // Merged AICore accounting. `collected` is what the host accepted; the four
    // skip tallies are what it declined, each for its own reason. They are
    // reported beside the device's own totals, never added to them.
    uint64_t total_aicore_collected_{0};
    uint64_t aicore_skipped_unwritten_{0};
    uint64_t aicore_skipped_overflow_{0};
    uint64_t aicore_skipped_bad_core_{0};
    uint64_t aicore_foreign_identity_{0};
    bool has_phase_data_{false};
    // Which recording store the merged view currently holds, or -1 for none. A
    // bare flag could not tell one recording's merge from another's, which is how
    // a second seal ends up exporting an empty artifact.
    int merged_slot_{-1};
    // Set once the runner has handed over a pass's host phase records, which is
    // also what makes the host orchestrator this run's record source.
    bool host_orchestrated_{false};
    bool host_phase_records_present_{false};
    uint64_t host_phase_total_records_{0};
    uint64_t host_phase_dropped_records_{0};
    uint64_t host_phase_submitted_tasks_{0};
    // Set when a run's host-side publication did not complete, so the recording's
    // metadata snapshot knows the state above describes less than the run
    // produced. Per run: `run_begin` clears it with the state itself.
    bool host_state_incomplete_{false};

    // The live pool figures reconcile_counters summed for the current run, kept
    // so the terminal-snapshot comparison reads the same numbers reconcile
    // logged rather than re-deriving them.
    //
    // `live_ok` is false until a reconcile pass for this run has produced them,
    // and `begin_run` clears it: a previous run's live figures are not this
    // run's, and comparing against them would report agreement that was never
    // established.
    struct LiveTaskCounters {
        bool live_ok{false};
        bool mirror_ok{false};  // the bulk device mirror reconcile reads succeeded
        uint64_t aicpu_task_total{0};
        uint64_t aicpu_task_dropped{0};
    };
    LiveTaskCounters live_counters_{};

    // The AICore pool's per-run accounting, produced by
    // `reconcile_aicore_counters` from the mirror reconcile already refreshed.
    //
    // `host_collected` counts records this host accepted; `host_skipped` counts
    // the slots it declined for its own four reasons. They are separate fields
    // because a host-side reduction is not a device-side drop, and the
    // comparison must never present one as the other.
    struct AicoreAccounting {
        bool known{false};
        // True only when an expected run identity exists AND every record
        // carried it. False covers both a foreign record and no expected
        // identity at all; in either case the conservation figures are not
        // evidence about a run, however few records arrived.
        bool identity_ok{false};
        uint64_t device_total{0};
        uint64_t device_dropped{0};
        uint64_t host_collected{0};
        uint64_t host_skipped{0};
        uint64_t foreign_identity{0};
    };
    AicoreAccounting aicore_accounting_{};

    // The run identity the last successful `arm_run_terminal_bank` was given.
    // 0 whenever this collector holds none: before any arm, after one that
    // failed for any reason, and after `finalize`. With 0 the host can
    // attribute no record to a run, so the AICore accounting carries no
    // verdict rather than inheriting the previous run's identity.
    uint64_t armed_recording_key_{0};

    // Which run holds each terminal bank, or 0 for a free one. The banks are a
    // fixed device resource and a run is not, so a bank is keyed by the recording
    // that acquired it and comes back when that run's snapshot has been
    // reported, or when its producers are proved stopped and the snapshot is
    // discarded. Keyed by recording rather than by the run-resource set a run
    // borrows: the sets are as many as the grant allows and the banks are
    // three, so the two counts do not have to agree for either to be correct.
    uint64_t bank_key_[PLATFORM_RUN_TERMINAL_BANKS]{};
    // A bank whose holder could not prove its device work finished *and* could
    // not prove its producers stopped. Never reissued: a producer may still be
    // writing into it, and the host cannot tell from here. Cleared only by
    // `finalize`, where the region goes away.
    bool bank_quarantined_[PLATFORM_RUN_TERMINAL_BANKS]{};

    // Per-class handoff receipt, summed from the shards at merge time.
    HandoffReceipt merged_receipt_[kProducerClasses]{};
    uint64_t merged_presented_buffers_{0};
    uint64_t merged_unroutable_buffers_{0};
    // What the drain path retired before it could be presented, captured in
    // reconcile because `report_drain_drops()` consumes the counter.
    uint64_t transport_retired_buffers_{0};
    /**
     * Retired hand-offs this collector could not attribute to any run.
     *
     * Collector-lifetime and never reset by a run boundary: the loss outlives
     * the run that was open when it happened, and no later observation can
     * decide whose it was. Published on every run sealed while it is non-zero,
     * as a completeness statement about that run rather than a count of its
     * own losses.
     *
     * Cleared exactly once, at the first successful retention setup, so losses
     * counted before this collector ever retained a run cannot downgrade the
     * artifacts of runs it retains afterwards. See `ever_retained_`.
     */
    std::atomic<uint64_t> unattributable_handoffs_{0};
    /**
     * Whether retention setup has ever completed successfully on this
     * collector -- not whether an artifact was written, and not whether
     * retention is configured on right now.
     *
     * It is the error-reporting policy boundary. While false, a hand-off this
     * collector cannot charge is counted and logged and nothing is made sticky:
     * a run that never retained answers for its own loss through its own
     * artifact, and a later flush has nothing to add. Once true it stays true
     * through disable, finalize, rebuild and every subsequent default-mode run,
     * because a sticky failure recorded under retention has to remain
     * observable after the configuration that produced it is gone.
     *
     * Published with release under `retained_mu_` at the tail of
     * `ensure_retained_runs_ready`, after the writer has started -- readiness
     * alone is not enough, because the writer spawn can still throw and take
     * the whole preparation back down.
     */
    std::atomic<bool> ever_retained_{false};
    /** Reported once: this transport delivers hand-offs with no identity. */
    std::atomic<bool> unverified_handoff_reported_{false};
    mutable std::mutex pre_charge_hook_mu_;
    std::shared_ptr<std::function<void()>> pre_charge_hook_;
    /** The hook as of now, kept alive for as long as the caller holds it. */
    std::shared_ptr<std::function<void()>> pre_charge_hook() const {
        std::scoped_lock lk(pre_charge_hook_mu_);
        return pre_charge_hook_;
    }
    HandoffReport handoff_report_{};

    // What `report_run_terminal_snapshot` read and concluded for this run, kept
    // so the seal can carry it without a second bank read. `begin_run` clears
    // the flag: a predecessor's terminal verdict is not this run's.
    bool terminal_reported_{false};
    RunTerminalSnapshot terminal_snapshot_{};
    RunTerminalConsistency terminal_consistency_{};

    // -------------------------------------------------------------------------
    // Cross-run collection
    // -------------------------------------------------------------------------

    enum class RecordingState : int {
        Free = 0,
        Admitting,    // run_begin through run_close; buffers may still arrive after the target lands
        Closing,      // admission withdrawn, waiting for every shard to drop its reference
        Sealed,       // records moved out; the writer owns them until the file is published
        Quarantined,  // a close that could not be proved safe: nothing is moved, nothing is freed
    };

    /**
     * Whether a bucket's loss counters may still be charged, and by whom.
     *
     * `Free` is a refusal, not an absence of information: the slot holds no
     * run, so a descriptor naming one has named a run this collector does not
     * hold and its records are unattributed. A bucket reaches `Free` through
     * every release path -- a sealed run's publication and a withdrawn run's
     * rollback alike -- so neither leaves counters a later charge can reach.
     */
    enum class LossState : uint8_t { Free, Open, Sealed };

    struct ExecutionReceipt {
        // Program stores its rows in the ordinary shard arrays. For a live
        // recording the receipt owns them until the service detaches it.
        std::unique_ptr<RunExport> live;
        size_t charged_bytes{0};
        std::optional<DfxExecutionEndRecord> end;
        std::array<uint64_t, kProducerClasses> received_buffers{};
        std::array<uint64_t, kProducerClasses> received_records{};
        uint64_t retired_buffers{0};
        uint64_t retired_records{0};

        uint64_t settled_buffers() const;
    };
    static constexpr size_t kReceiptBytes = sizeof(std::pair<const uint64_t, ExecutionReceipt>) + 4 * sizeof(void *);

    /**
     * One open recording. Slots are the capacity bound: a bucket occupies one in
     * every state except `Free`, and only publication (or a terminal release
     * that proved its references gone) hands it back.
     */
    struct RecordingBucket {
        std::atomic<uint64_t> recording_key{0};
        std::atomic<int> state{static_cast<int>(RecordingState::Free)};
        // False after a budget refusal: the class receipts keep counting, the
        // records are not kept, and the artifact says so.
        std::atomic<bool> retain{true};
        bool target_installed{false};
        bool recorded_window{false};
        int cut_slot{-1};
        // The capture request this run's cut published. Every question about
        // that cut is asked against it, because an acknowledgement of a later
        // request says nothing about this capture.
        uint64_t cut_request{0};
        std::chrono::steady_clock::time_point closed_at{};
        // Only non-END collectors own a private artifact directory. Kernel
        // recordings share one lazy destination across all enabled features.
        std::string artifact_dir;
        simpler::dfx::RecordingOutput output;
        // Everything the writer needs, captured at run_close while the device
        // state is still this run's.
        RunExport pending{};
        LiveTaskCounters live{};
        AicoreAccounting aicore{};
        RunTerminalSnapshot terminal{};
        bool terminal_ok{false};
        /**
         * Whether this run's caller-sized metadata was kept in full.
         *
         * Cleared when the budget refused the core-type copy at `run_begin`, or
         * refused a section this run published through `set_json_extension`. It
         * has to be remembered rather than re-derived at close: the close-time
         * charge is a different allocation, and a sibling bucket publishing in
         * between can credit enough for it to succeed. Without this the
         * artifact would claim complete metadata for a run whose core types, or
         * whose published section, were dropped.
         */
        bool admission_metadata_complete{true};
        // A late L1 buffer can reclaim the table even after the host metadata snapshot.
        bool graph_kernel_ids_evicted{false};
        bool host_inputs_closed{false};
        /**
         * Guards this bucket's loss accounting as one unit: the identity it is
         * being charged against, what that identity may still accept, and the
         * two counters.
         *
         * A drain shard validates the identity and performs both additions
         * while holding it; `run_begin` resets the counters and installs the
         * new identity while holding it; the close takes its snapshot and marks
         * the bucket sealed while holding it; `release_run_slot` retires the
         * identity while holding it. Those four are the only writers, so a
         * charge can never straddle a reset, a seal or a release -- which an
         * atomic label and a later re-check cannot prevent, because the
         * re-check only observes corruption it has already caused.
         *
         * Leaf lock. Taken under `retained_mu_` by the run-table writers and on
         * its own by a drain shard; never held across device I/O, a
         * reference-release wait, or an error callback.
         */
        mutable std::mutex loss_mu;
        /** Identity these counters belong to. Guarded by `loss_mu`. */
        uint64_t loss_key{0};
        /**
         * What that identity may still accept. Guarded by `loss_mu` and moved
         * in the same critical section as `loss_key`, so a charge decides
         * generation and authority from one consistent pair rather than from a
         * state word it read outside the lock.
         */
        LossState loss_state{LossState::Free};
        uint64_t transport_retired{0};
        // Records inside those buffers, from the descriptors that named them.
        uint64_t transport_retired_records{0};
        bool device_execution_ends{false};
        // The service delivers ENDs in order for each key. This watermark
        // prevents a late buffer from recreating an already released receipt.
        uint64_t last_published_sequence{0};
        std::map<uint64_t, ExecutionReceipt> executions;
        // Host bytes this recording holds, charged before each retained allocation
        // by whichever collector shard made it and credited when the storage is
        // actually released.
        std::atomic<size_t> charged_bytes{0};
        simpler::dfx::runs::CollectionVerdict verdict{};
    };

    /**
     * A collector shard's private view of the recording table.
     *
     * Refreshed only at the top of a poll iteration, while the shard holds no
     * bucket reference, and only after it has read the control epoch — which is
     * what makes the ack it then publishes unable to describe a stale view.
     */
    struct ShardRecordingView {
        struct Entry {
            uint64_t recording_key{0};
            int slot{-1};
            bool retain{true};
        };
        std::array<Entry, ChipSwimlaneModule::kMaxOpenEpochs> entries{};
        size_t count{0};

        int slot_for(uint64_t recording_key, bool *retain_out) const {
            for (size_t i = 0; i < count; i++) {
                if (entries[i].recording_key == recording_key && entries[i].slot >= 0) {
                    if (retain_out != nullptr) *retain_out = entries[i].retain;
                    return entries[i].slot;
                }
            }
            return -1;
        }
    };

public:
    /** Counts a test can assert on without reaching into collector internals. */
    struct RetainedRunStats {
        // Whether the preparation a retained run needs is in place.
        bool ready{false};
        // Every recording that left a readable artifact: settled, content-partial
        // and cut-unknown together. The rows below say which kind each was.
        uint64_t published{0};
        uint64_t partial{0};
        uint64_t cut_unknown{0};
        uint64_t write_failed{0};
        uint64_t quarantined{0};
        uint64_t counter_exhausted{0};
        uint64_t late_after_seal{0};
        uint64_t unknown_recording{0};
        uint64_t no_bucket{0};
        // AICore records sealed as belonging to the run that owns
        // them, and records whose stamp matched no open recording's identity. Summed
        // over every sealed recording, which is what makes a late predecessor
        // buffer's classification visible at all: the artifact carries the rows
        // but not the count behind them.
        uint64_t aicore_collected{0};
        uint64_t aicore_foreign{0};
        size_t open_slots{0};
        size_t host_charged{0};
        uint64_t budget_refusals{0};
        // Storage a close could not prove safe to release; freed only once the
        // collector's reader threads have actually been joined.
        bool release_deferred{false};
        bool fatal{false};
    };

    /**
     * Whether this collector holds a run past its own boundary, and the host
     * budget the retained runs' records share. Configuration, latched before
     * `initialize()`; nothing is allocated here.
     *
     * Off is the shipped shape: each run's window replaces the last and its
     * artifact is written at its own boundary. On lets a run's records outlive
     * its boundary — up to `kMaxOpenEpochs` at once — which is what moves the
     * sealing and the file write off it.
     */
    void configure_retained_runs(bool retain_across_runs, size_t budget_bytes);

    /**
     * Raise how many runs this collector may hold open at once.
     *
     * Returns false and changes **nothing** unless every condition holds: the
     * limit is between the shared default and this module's ceiling, the
     * collector has not been initialized, no reader or writer thread has been
     * started, retention has not been prepared, and no slot holds a run. Those
     * are checked before the single write, so a refusal leaves the previous
     * grant, the budget and the arrays exactly as they were — a caller that
     * reaches this through the C API cannot resize a collector that is already
     * serving runs, and does not have to be trusted to call it early.
     *
     * Granting more does not open a wider launch: it answers what this
     * collector can hold, and the backend decides separately whether a run may
     * be ordered behind another.
     */
    bool set_retained_epoch_limit(size_t limit);

    /** How many runs this collector may hold open at once. */
    size_t active_epoch_limit() const { return active_epoch_limit_; }

    /** Whether this collector is configured to hold a run past its boundary. */
    bool retains_runs() const { return retain_across_runs_; }

    /** Explicit model windows share this table without changing ordinary policy. */
    bool has_retained_run_table() const { return retained_ready_.load(std::memory_order_acquire); }
    bool recorded_window_open(uint64_t recording_key) const;

    /**
     * Whether this collector has ever completed retention setup.
     *
     * The reporting-policy boundary, not a configuration read: it never goes
     * back to false, so a caller that consults a sticky failure gate must use
     * this rather than `retains_runs()`, which a rebuild can turn off while the
     * failure it hid is still unreported.
     */
    bool ever_retained() const { return ever_retained_.load(std::memory_order_acquire); }

    /**
     * Whether this collector is ready to admit a retained run right now.
     *
     * Readiness, fatality and free capacity are three separate facts and a
     * caller that wants to know whether a run may be admitted needs all of
     * them. `can_admit_retained_run()` answers the conjunction under the one
     * mutex that makes it consistent.
     */
    bool can_admit_retained_run() const;

    /**
     * Whether this collector holds no unpublished retained run.
     *
     * True without an admitted ordinary or explicit model window, and once
     * every admitted run's writer has published. A writer may still be reading
     * this collector's pools — which outlives a run's native retirement.
     */
    bool retained_runs_idle() const;

    /**
     * Tell the owning context that this collector's capacity may have moved.
     *
     * Set once by the runner after init. Over-notifying is free — a woken
     * admission re-attempts and parks again — while under-notifying costs a
     * blocked run its whole deadline.
     */
    void set_credit_release_notifier(std::function<void()> notifier) { credit_notifier_ = std::move(notifier); }

    /**
     * Open one run's window on a collector that retains runs.
     *
     * The first such run also reserves the artifact directory and the host
     * budget. Blocks while every retained slot is occupied — the writer frees
     * them and never waits on a caller — and fails once the collector is
     * fatal.
     *
     * False is an admission result, never a configuration answer: it says this
     * run cannot be retained, not that the collector does not retain runs.
     * `retains_runs()` answers the second question, and a caller that reads a
     * refusal as "take the single-run path" would run `begin_run()`, whose
     * reset drops the records a predecessor is still publishing. So a refusal
     * fails the run.
     *
     * `core_types` and `host_orchestrated` are this run's own, taken at
     * admission rather than at close. The resident copies a close would read
     * are written by whichever run launched last, so under an early-enqueued
     * successor a predecessor's close would publish its successor's core types;
     * the bucket owns them from here instead. `core_types` may be empty when
     * the caller has none, in which case the bucket keeps none.
     */
    bool run_begin(
        uint64_t recording_key, const std::string &output_prefix, ChipSwimlaneLevel level, const CoreType *core_types,
        int core_type_count, bool host_orchestrated, const NativeRunArtifactIdentity *artifact_identity = nullptr,
        simpler::dfx::runs::AdmissionRefusal *why = nullptr
    );

    /** Program passes the recording directory already reserved for all its features. */
    bool run_begin_execution(
        uint64_t key, const std::string &output_prefix, ChipSwimlaneLevel level, const CoreType *core_types,
        int core_type_count, bool host_orchestrated, const NativeRunArtifactIdentity *artifact_identity,
        simpler::dfx::runs::AdmissionRefusal *why, simpler::dfx::HostInvocation host_invocation = {}
    );

    /**
     * Install this run's target and hand it to the writer.
     *
     * Called on the teardown thread while the run still holds its execution
     * claim, which is what makes the per-queue capture consistent: the device
     * has stopped and the successor has not launched.
     *
     * The terminal bank is resolved from `recording_key` here rather than taken as
     * an argument: a bank is held by the recording that acquired it, so no caller
     * can be in a position to name the right index, and one passing a run's
     * resource-set index would read another run's accounting. This also settles
     * the bank, and the two facts it settles it on are separate:
     * `device_execution_complete` decides whether the snapshot is *valid* to
     * read, and `device_producers_stopped` decides whether the bank is *safe*
     * to hand on. A completed run is both. A failed run whose every producer is
     * proved terminated — which a simulated device can establish by joining the
     * threads that are its producers, and a real one cannot — reads nothing and
     * still returns the bank. Only a run that is neither is quarantined.
     */
    void run_close(uint64_t recording_key, bool device_execution_complete, bool device_producers_stopped = false);

    // A Program submission has one END, consumed at its ordinary run close.
    bool accept_execution_end(const DfxExecutionEndRecord &record);

    // The service retries a live END until all its ready buffers settle.
    simpler::dfx::PublishResult publish_execution(const DfxExecutionEndRecord &end);

    /**
     * Hold one recorded node's receipts and one prepared metadata snapshot.
     * This does not change the ordinary retention policy. Device record arrays
     * in `metadata` must be empty; the collector receives those from its pools.
     * A window with Device ENDs takes a collector recording key and shares
     * its output with the other features of the same recording.
     */
    bool begin_recorded_window(
        uint64_t recording_key, const RunExport &metadata, const CoreType *core_types = nullptr,
        int core_type_count = 0, const simpler::dfx::HostPhaseRecordStore *host_records = nullptr,
        simpler::dfx::runs::AdmissionRefusal *why = nullptr, simpler::dfx::RecordingOutput output = {}
    );

    /**
     * Close after the caller proves every use of the recorded node quiescent.
     * Waits for reader references and the transport cut to retire, independently
     * of file publication. A retry resumes an in-flight cut or arms a new
     * one if no slot was available or capture failed. Failed retirement
     * retains storage until reader join.
     */
    bool close_recorded_window(uint64_t recording_key, int timeout_ms);

    /**
     * Withdraw a run that was admitted and never launched.
     *
     * `run_begin` claims a slot before anything is submitted, so a launch that
     * ends having submitted nothing leaves that slot occupied with no target:
     * the writer services only closed runs, a flush waits only for them, and
     * `kMaxOpenEpochs` such runs exhaust the capacity the next admission waits
     * on. This is the non-publishing counterpart of `run_close` — it withdraws
     * admission and proves every shard has dropped its reference, exactly as a
     * seal does, then releases the slot without promising a file, because the
     * run produced none.
     *
     * Acts only on a run matching `recording_key` that is still admitting and has
     * no target installed, so a predecessor's records — closed, or open under
     * another identity — are unreachable from here. An admission that never
     * happened is a no-op.
     *
     * Returns false when the release could not be proved: the storage then
     * stays quarantined for the reader-join teardown, as it does for any other
     * unprovable release. Callers must not reach here for a run whose
     * submission is partial or ambiguous — a device-side producer may still be
     * writing into that slot.
     *
     * Every outcome is published before anything fallible is attempted. The
     * slot goes back before the line that reports it, and an unprovable
     * release — including one whose acknowledgement could not be asked for at
     * all — quarantines with the fatal set and every waiter woken first. So a
     * diagnostic that cannot allocate can neither strand the slot outside the
     * writer's service nor replace the failure that brought the caller here.
     */
    bool abandon_run(uint64_t recording_key);
    // Submitted wrappers need proof that cancellation prevented every producer from entering.
    bool withdraw_never_started_run(uint64_t recording_key, const ProducerNeverStartedProof &proof);

    /**
     * Stop admitting runs and publish every retained run up to that point.
     *
     * The pre-teardown step: it does not join the writer and frees nothing,
     * because the reader shards whose acknowledgement a seal waits on are
     * still running. `stop()` owns the writer's lifetime and `finalize()` owns
     * the storage. Idempotent — a second call finds the watermark already set
     * and flushes an empty set.
     */
    void finish_retained_runs();

    /**
     * Wait until every run up to the current close watermark is published.
     *
     * Returns false and fills `error` when any of them ended without a file, or
     * when the wait ran out. Ordinary published partials keep their existing
     * verdict-only policy; a recorded window with known loss fails quality.
     * A nonzero key follows that admitted run's run_close and waits only for
     * its publication. The owning execution claim prevents identity reuse.
     */
    bool flush_retained_runs(int timeout_ms, std::string *error, uint64_t recording_key = 0);

    /** Collector-shard hook called by ProfilerBase's poll loop. */
    void refresh_retained_run_view(int collector_shard);

    /**
     * Transport progress hook called by ProfilerBase at the transitions a
     * publisher waits on. Cheap and a no-op while no run is retained.
     */
    void note_transport_progress();

    /**
     * Report that this run's host-side publication did not complete.
     *
     * The recording's metadata snapshot copies whatever the collector holds when
     * the run closes, so a publication that failed — before it wrote anything,
     * or part-way through — leaves that snapshot describing less than the run
     * produced. The recording settles in the same state a refused metadata charge
     * leaves it in: the artifact still carries whatever did reach the
     * collector, reports `metadata_complete: false`, and its verdict is a
     * partial rather than a publication.
     *
     * Takes no reason and writes no log line. It runs on a path where an
     * allocation has just failed, and building a message there could throw
     * before this flag — the part a reader depends on — was ever set. Naming
     * the failure is the caller's, after this returns.
     */
    void note_host_state_incomplete();
    void note_host_state_incomplete(uint64_t key);

    /**
     * Report that a run's recording could not be closed.
     *
     * The close is a recording's only exit and the only thing that hands its slot
     * back, so a close that failed leaves the collector one slot short for the
     * rest of its life. That is a collector-level failure rather than one run's,
     * and it belongs where a flush and `close()` both read it.
     *
     * A fixed reason, published through `publish_fatal()`: this runs where an
     * allocation may have just failed, so nothing a waiter reads may depend on
     * building a string.
     */
    void note_boundary_close_failed();

    RetainedRunStats retained_run_stats_for_test() const;

private:
    bool withdraw_admitted_run(uint64_t recording_key, bool require_admission);

    /**
     * Take one unused `swimlane-<k>` under `output_root`, by exclusive creation.
     *
     * `mkdir` fails EEXIST without a window, so two processes sharing a root
     * take different directories by construction and no index is derived from
     * a pid, which repeats. One run owns what this reserves: `run_begin` calls
     * it once per admission, so a withdrawal can give the directory back
     * without asking whether another run is publishing into it.
     */
    bool reserve_artifact_directory(const std::string &output_root, std::string *reserved_dir);

    /** Set up the bounded collector and writer once, independently of per-run output. */
    bool ensure_retained_runs_ready();
    bool begin_run_window(
        uint64_t recording_key, const std::string &output_prefix, ChipSwimlaneLevel level, const CoreType *core_types,
        int core_type_count, bool host_orchestrated, const NativeRunArtifactIdentity *artifact_identity,
        simpler::dfx::runs::AdmissionRefusal *why, const RunExport *recorded_metadata,
        const simpler::dfx::HostPhaseRecordStore *host_records = nullptr,
        simpler::dfx::HostInvocation host_invocation = {}, simpler::dfx::RecordingOutput output = {}
    );
    void install_run_cut(size_t slot);
    static bool execution_receipt_settled(uint64_t sequence, const ExecutionReceipt &receipt);

    /**
     * Spawn the writer. A no-op before a run can be retained, and idempotent.
     *
     * The writer exists exactly while `writer_thread_` is joinable, which is
     * also the condition `stop_run_writer()` tests — so a spawn that throws
     * leaves no state claiming a writer that is not there, and the original
     * exception reaches the caller.
     */
    void start_run_writer();

    /** Stop and join the writer. Idempotent, and the only place that joins it. */
    void stop_run_writer();

    /**
     * Give back the budget, the caps and the artifact directory.
     *
     * Only from `finalize()`, after `stop()` has joined the writer and every
     * reader shard: a slot still occupied here belonged to a reader, and only
     * `release_deferred_run_storage()` may touch it.
     */
    void release_retained_run_resources();

    int find_run_slot(uint64_t recording_key) const;
    void writer_main();
    void service_retained_runs();
    void finish_retained_run(size_t slot, simpler::dfx::runs::Verdict verdict, const char *detail);
    bool seal_run_for_export(size_t slot, simpler::dfx::runs::Verdict verdict);
    bool publish_sealed_run(size_t slot);
    std::mutex seal_mutex_;
    int publish_run_file(RunExport &data, const std::string &path);
    int publish_host_preparation(RecordingBucket &bucket);
    void collect_execution_rows(size_t slot, ExecutionReceipt &receipt, const ReadyBufferInfo &info, uint32_t count);
    ExecutionReceipt *get_execution_receipt(size_t slot, uint64_t sequence, bool *late = nullptr);
    /**
     * Publish the collector's fatal state and wake every waiter, allocating
     * nothing.
     *
     * The sticky flag, the progress bump, the permanent summary's own copy and
     * the wakeup are all in place before anything that can throw is attempted:
     * they are what a waiting capacity claim or flush barrier reads, and a
     * caller often reaches here because an allocation has just failed. Two
     * things here can throw and neither is load-bearing — the human-readable
     * `fatal_reason_`, and the log line, which is not a non-throwing call
     * because an unbound host logger writes synchronously through a file sink
     * it constructs on first use. Both are guarded, so failing to name the
     * fatal leaves it recorded and unnamed rather than unrecorded, and cannot
     * displace the failure that brought the caller here.
     *
     * `reason` must outlive the call; the summary copies it into its own fixed
     * buffer.
     */
    void publish_fatal(const char *reason);

    /** `publish_fatal` with a composed reason the caller already built. */
    void set_fatal(const std::string &reason);
    void release_run_slot(size_t slot);
    void bump_control_view();
    size_t retained_fixed_overhead() const;
    /**
     * Charge host bytes to one recording before the allocation they pay for.
     *
     * The normal path uses only atomic accounting. L1 record storage can
     * reclaim its own optional Graph table before a final refusal.
     * A refusal withdraws retention for the rest of that recording —
     * receipts keep counting and the artifact reports the loss — rather than
     * blocking the shard, which would hold up the very acknowledgement the
     * publisher is waiting for.
     */
    bool charge_run_bytes(size_t slot, size_t bytes, bool record_storage = false);
    bool reclaim_graph_kernel_ids(size_t slot, size_t bytes);
    void credit_run_bytes(size_t slot, size_t bytes);

    /**
     * Make room for `count` more records in one instance's vector, charged to
     * the recording before the allocation happens.
     *
     * The charge covers two copies. Ordinary sealing builds a merged copy
     * while the per-shard vectors still exist. A live stream goes directly
     * to the writer, but its old and new allocations can coexist during
     * vector growth.
     *
     * False means the records are not to be kept: either the byte arithmetic
     * was not representable or the budget declined. A failed allocation hands
     * the charge straight back, so neither a refusal nor a failure leaves bytes
     * charged for memory that does not exist.
     */
    template <typename T>
    bool reserve_run_records(std::vector<T> &dst, uint32_t count, size_t slot, ExecutionReceipt *live = nullptr) {
        const size_t want = dst.size() + static_cast<size_t>(count);
        // With no retained run this is the reservation the legacy path has
        // always made, exceptions and all: nothing about the default path's
        // behaviour is decided by an accountant it does not have.
        if (!retained_ready_.load(std::memory_order_acquire)) {
            dst.reserve(want);
            return true;
        }
        if (want <= dst.capacity()) return true;
        size_t bytes = 0;
        if (!simpler::dfx::runs::checked_bytes(want - dst.capacity(), 2 * sizeof(T), &bytes)) return false;
        if (live != nullptr) {
            // A live allocation refusal only affects this execution. A later
            // one may fit as soon as the writer releases its predecessor.
            if (!host_budget_.charge(bytes)) return false;
            retained_runs_[slot].charged_bytes.fetch_add(bytes, std::memory_order_acq_rel);
        } else if (!charge_run_bytes(slot, bytes, /*record_storage=*/true)) {
            return false;
        }
        try {
            dst.reserve(want);
            if (live != nullptr) live->charged_bytes += bytes;
        } catch (const std::bad_alloc &) {
            credit_run_bytes(slot, bytes);
            return false;
        }
        return true;
    }
    /**
     * Read a field of the shared-memory region into caller-owned storage.
     *
     * Never into the host shadow: the drain owners keep refreshing their own
     * queue cursors and pool metadata there while a run closes, so a bulk or
     * even a narrow write into the shadow from this thread would be a second
     * writer on words that have exactly one.
     */
    bool read_shm_field(const volatile void *host_field, void *dst, size_t size);
    /** Release storage a close deferred, after the reader threads are joined. */
    void release_deferred_run_storage();
    /** Earliest instant an unpublished recording needs servicing again, if any. */
    std::optional<std::chrono::steady_clock::time_point> next_writer_wakeup() const;
    /** Bytes every admitted recording reserves for metadata a platform maximum bounds. */
    size_t retained_run_fixed_bytes() const;
    /**
     * Charge this run's caller-sized metadata, measured at its sources.
     *
     * Called before a byte of it is copied, so a refusal costs nothing and
     * leaves nothing unaccounted. False means the copies must not be made and
     * the artifact has to say its metadata is incomplete.
     */
    bool admit_run_metadata(size_t slot);

    // Configuration, latched before initialize(); no state of its own.
    bool retain_across_runs_{false};
    size_t retained_budget_bytes_{simpler::dfx::runs::kDefaultBudgetBytes};
    // The whole readiness condition for retaining a run: published by
    // `ensure_retained_runs_ready()` after every step it takes has succeeded,
    // and cleared by `release_retained_run_resources()`. Atomic because the
    // reader shards and the writer test it.
    std::atomic<bool> retained_ready_{false};
    std::atomic<bool> fatal_{false};
    std::string fatal_reason_;
    // Labels this collector incarnation in every artifact it writes. Each run's
    // directory is its own and lives on its bucket; this is not a path.
    uint64_t artifact_dir_index_{0};
    std::array<RecordingBucket, ChipSwimlaneModule::kMaxOpenEpochs> retained_runs_{};
    std::atomic<size_t> execution_end_windows_{0};
    /**
     * How many of `retained_runs_` this collector may use.
     *
     * The arrays above are built to the module ceiling; this is the bound every
     * admission, capacity answer, budget term and preparation loop reads. It
     * stays at the shared default until a backend grants more through
     * `set_retained_epoch_limit`, so an ungranted collector allocates, reserves
     * and admits exactly what it does today — including never sizing the slots
     * past it, which is what keeps the ceiling off the heap.
     *
     * Written once, before this collector is initialized and before any reader
     * or writer thread exists; read without a lock everywhere after that.
     */
    size_t active_epoch_limit_{simpler::dfx::runs::kMaxOpenEpochs};
    std::array<ShardRecordingView, profiling_common::BufferPoolManager<ChipSwimlaneModule>::kMaxCollectorShards>
        shard_views_{};
    std::function<void()> credit_notifier_;
    mutable std::mutex retained_mu_;
    std::condition_variable retained_cv_;
    std::thread writer_thread_;
    // Null in production: `start_run_writer()` then constructs the writer
    // directly, as it always has. See `set_writer_thread_factory_for_test`.
    std::function<std::thread(std::function<void()>)> writer_thread_factory_;
    // The writer's own loop condition, not a record of whether one exists:
    // `writer_thread_.joinable()` is that record, and the two are set and
    // cleared together so a failed spawn leaves neither.
    std::atomic<bool> writer_running_{false};
    // Bumped under `retained_mu_` by everything the publisher waits on, so a
    // wakeup that lands before the publisher reaches its wait is not lost: it
    // compares the counter it read before servicing against the current one.
    uint64_t progress_{0};
    // Some slot's storage is held pending a reader join. Raised where the
    // deferral is decided — a quarantined seal, or a slot still occupied at
    // teardown — and cleared only by `release_deferred_run_storage()`, which
    // the collector's finalize calls after `stop()` has joined every reader.
    std::atomic<bool> release_deferred_{false};
    simpler::dfx::runs::HostBudget host_budget_;
    FrequencyExport frequency_export_{host_budget_};
    simpler::dfx::runs::ErrorSummary run_errors_;
    std::atomic<uint64_t> close_watermark_{0};
    std::atomic<uint64_t> late_after_seal_{0};
    std::atomic<uint64_t> unknown_recording_{0};
    std::atomic<uint64_t> no_run_slot_{0};
    std::atomic<uint64_t> retained_aicore_collected_{0};
    std::atomic<uint64_t> retained_aicore_foreign_{0};
    std::array<std::atomic<uint64_t>, simpler::dfx::runs::kMaxTombstones> tombstones_{};
    std::atomic<size_t> tombstone_cursor_{0};

    void reconcile_aicore_counters();

    /**
     * Map a collector thread's shard index onto `collector_counters_`.
     *
     * Precondition, and the reason the out-of-range return is unreachable in
     * production: `ProfilerBase` spawns exactly `shard_count_` collector
     * threads with indices `[0, shard_count_)` and passes each its own index
     * down to `on_buffer_collected`, while `reset_collector_shards` sizes
     * `collector_counters_` to that same count. Returns `shard_count` on a
     * violation, which callers must treat as "no shard owns this call".
     */
    size_t normalize_collector_shard(int collector_shard) const;
    bool producer_index_in_range(ProfBufferType type, uint32_t index) const;
    bool read_buffer_identity(
        const ReadyBufferInfo &info, uint64_t *key_out, uint32_t *count_out, uint32_t *capacity_out,
        uint32_t *local_seq_out = nullptr, uint64_t *execution_sequence_out = nullptr
    ) const;

    /**
     * Whether the hand-off's two statements of identity agree.
     *
     * The descriptor and the payload are written by the same producer while it
     * still owns the buffer, so recording, sequence and record count must match. A
     * disagreement is evidence that the hand-off or the buffer's reuse went
     * wrong between them; preferring either side would publish one run's
     * records under another's name. `reason_out` names the field that differed.
     */
    /** Add without wrapping past the maximum. Caller holds `loss_mu`. */
    static void saturating_add(uint64_t &counter, uint64_t amount) {
        counter = amount > UINT64_MAX - counter ? UINT64_MAX : counter + amount;
    }

    static bool handoff_identity_agrees(
        const ReadyBufferInfo &info, uint64_t buffer_key, uint32_t buffer_count, uint32_t buffer_seq,
        const char **reason_out
    );
    // Only a validated producer index can be copied. The slot's key may
    // belong to a predecessor even when a successor has armed a new bank.
    bool note_buffer_observed(const ReadyBufferInfo &info, int collector_shard, size_t slot, uint64_t expected_key);

    /**
     * Which of `expected`'s indices a class's terminal entries cover.
     *
     * The one place the expected-index comparison lives: both the
     * snapshot-vs-live consistency verdict and the handoff report judge
     * coverage from this, so they cannot drift into two different answers
     * about the same bank. `state` is the summary the handoff report uses; a
     * caller with no expected set of its own overrides it with `Unknown`
     * rather than passing a fabricated `expected`.
     */
    struct TerminalIndexCoverage {
        HandoffCoverage state{HandoffCoverage::Unknown};
        int expected{0};
        int reported{0};
        int missing{0};
        int unexpected{0};
    };
    static TerminalIndexCoverage terminal_index_coverage(const RunTerminalClassSnapshot &cls, int expected);
    static HandoffClassReport classify_handoff(
        const RunTerminalClassSnapshot &cls, const HandoffReceipt &receipt, const TerminalIndexCoverage &coverage
    );
    HandoffReport build_handoff_report(const RunTerminalSnapshot &snapshot, size_t slot);
    void reset_collector_shards();
    void reset_host_phase_records();
    void merge_collector_shards();

    /**
     * Give the device orch-phase pool its buffers when this run's level needs
     * them and no earlier run built them.
     *
     * The pool's existence is the one thing initialize() derives from the level.
     * Since initialize() returns early while the region is held, an invocation
     * that escalates to ORCH_PHASES would otherwise publish a
     * level the pool cannot serve and the device would emit nothing — no error,
     * no reconcile gap, just an empty orch section.
     *
     * Idempotent, and a no-op below ORCH_PHASES or when the host orchestrator is
     * this run's record source (it needs no device pool at any level).
     *
     * On a collector that retains runs this builds nothing: the run is refused
     * instead, so the on-demand path stays out of a configuration whose pools
     * are capped per kind, whose drain owners are resident, and whose earlier
     * runs may still be unpublished. The level such a collector can serve is
     * the one its pools were built for on initialize()'s full path.
     */
    int ensure_device_orch_pool(ChipSwimlaneLevel chip_swimlane_level);

    // Per-buffer-kind handlers used by on_buffer_collected. `slot` names the
    // recording store the records belong to. Single-run collection uses slot 0.
    void copy_perf_buffer(const ReadyBufferInfo &info, int collector_shard, size_t slot);
    void copy_sched_phase_buffer(const ReadyBufferInfo &info, int collector_shard, size_t slot);
    void copy_orch_phase_buffer(const ReadyBufferInfo &info, int collector_shard, size_t slot);
    void copy_aicore_buffer(const ReadyBufferInfo &info, int collector_shard, size_t slot, bool attributed);

    void reset_recording_store(size_t slot, bool reset_merged_view);
    void merge_recording_store(size_t slot);
    RunExport seal_recording_store(size_t slot);
    bool run_is_tombstoned(uint64_t recording_key) const;

    /**
     * Enter `recording_key` in the late-buffer classification ring.
     *
     * Entered before admission is withdrawn, which is what makes
     * `late_after_seal` and `unknown_recording` exhaustive for a closed recording: a
     * shard reaches the ring only when `slot_for` resolved the recording to
     * nothing, and that cannot happen until it has adopted a view taken after
     * the `Closing` store this precedes. The relaxed store is published by that
     * release store, so a shard whose acquire sees `Closing` sees the tombstone
     * too. Ordering it the other way — after the reference-release ack — leaves
     * a window in which a shard has already dropped the recording from its view
     * while the ring is still empty, and an ack does not stop that shard from
     * popping a buffer that was queued before it.
     *
     * A tombstone for a still-admitting recording is unreachable rather than wrong,
     * since `slot_for` is consulted first and answers for it.
     */
    void record_run_tombstone(uint64_t recording_key);

    /**
     * Count one hand-off this collector cannot charge to a run, and say whether
     * the caller owes a sticky error for it.
     *
     * The single policy decision point. Every write to
     * `unattributable_handoffs_` goes through here, so the boundary between
     * "this collector has never retained a run" and "it has" is one place and
     * one lock rather than a condition repeated at each loss site.
     *
     * The decision is taken under `retained_mu_`, which is also what the first
     * successful retention setup holds while it clears the counter and
     * publishes the latch. A loss being counted therefore lands wholly before
     * that clear or wholly after the transition; it can neither be erased
     * halfway nor survive into the new policy uncounted.
     *
     * Returns false before the boundary: the loss is counted and the caller
     * logs it, and nothing is recorded that a later flush would report. Returns
     * true after it, and the caller records the sticky error itself -- outside
     * this lock, because `ErrorSummary` has its own and a bucket's `loss_mu` is
     * a leaf beneath neither.
     */
    bool charge_unattributable_handoff();
};
