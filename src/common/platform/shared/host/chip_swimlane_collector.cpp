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
 * @file chip_swimlane_collector.cpp
 * @brief Performance data collector implementation. The mgmt-thread + buffer-pool
 *        machinery lives in profiling_common::BufferPoolManager parameterized by
 *        ChipSwimlaneModule (host/chip_swimlane_collector.h); the poll loop lives in
 *        profiling_common::ProfilerBase. This file owns the per-buffer
 *        on_buffer_collected callback and the export logic.
 */

#include "host/chip_swimlane_collector.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>

#include <algorithm>
#include <array>
#include <cassert>
#include <cctype>
#include <chrono>
#include <cinttypes>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "common/memory_barrier.h"
#include "common/unified_log.h"
#include "host/profiling_copy.h"
#include "host/scheduler_profiling_json.h"
#include "host/raii_scope_guard.h"
#include "../../../worker/runtime_c_api.h"

#ifndef SIMPLER_RUNTIME_NAME
#error "SIMPLER_RUNTIME_NAME must be defined by RuntimeBuilder"
#endif

// =============================================================================
// ChipSwimlaneCollector Implementation
// =============================================================================

// Sched / orch phase records route through separate BufferKinds; no
// parse-time discriminator function is needed (the device-side type tag is
// the source of truth).

namespace {

class DeviceFrequency final : public simpler::dfx::SocFrequency {
public:
    using Copy = simpler::dfx::DeviceFrequencyConfig::Copy;
    DeviceFrequency(const simpler::dfx::FrequencyRing *ring, Copy copy) :
        ring_(ring),
        copy_(std::move(copy)) {}
    simpler::dfx::FrequencyWindow window(uint64_t start, uint64_t end, uint64_t resource) noexcept override try {
        if (!resource) return {};
        return simpler::dfx::read_device_frequency(
            ring_, start, end, resource, [this](void *dst, const void *src, size_t bytes) {
                const int status = copy_(dst, src, bytes);
                if (status != 0) warn_once(status);
                return status;
            }
        );
    } catch (...) {
        return {{}, {}, {}, simpler::dfx::FrequencyIssue::ReadFailed};
    }

private:
    static void warn_once(int rc) {
        static std::once_flag warned;
        std::call_once(warned, [rc] {
            LOG_WARN("ChipSwimlane: failed to read device frequency history (%d)", rc);
        });
    }

    const simpler::dfx::FrequencyRing *ring_;
    Copy copy_;
};

constexpr size_t extension_charge(size_t payload_size) { return sizeof(std::string) + payload_size + 1; }

std::string linux_boot_clock_domain_id() {
    std::ifstream boot_id_file("/proc/sys/kernel/random/boot_id");
    std::string boot_id;
    if (!(boot_id_file >> boot_id) || boot_id.empty()) return {};
    for (unsigned char ch : boot_id) {
        if (!std::isalnum(ch) && ch != '-') return {};
    }
    return "linux-boot-id:" + boot_id;
}

int owner_recycled_shard_for_core(int core_index, int thread_count) {
    int cluster_index = core_index / PLATFORM_CORES_PER_BLOCKDIM;
    return cluster_index % thread_count;
}

bool recycled_seed_capacity_is_sufficient(
    const char *label, int num_cores, int thread_count, int surplus_per_core, size_t capacity
) {
    if (surplus_per_core <= 0) return true;
    std::array<int, PLATFORM_MAX_AICPU_THREADS> per_shard{};
    for (int core = 0; core < num_cores; core++) {
        per_shard[static_cast<size_t>(owner_recycled_shard_for_core(core, thread_count))] += surplus_per_core;
    }

    bool ok = true;
    for (int shard = 0; shard < thread_count; shard++) {
        if (static_cast<size_t>(per_shard[static_cast<size_t>(shard)]) <= capacity) continue;
        LOG_ERROR(
            "%s recycled seed exceeds lane capacity: shard=%d need=%d capacity=%zu "
            "(num_cores=%d thread_count=%d)",
            label, shard, per_shard[static_cast<size_t>(shard)], capacity, num_cores, thread_count
        );
        ok = false;
    }
    return ok;
}

}  // namespace

void ChipSwimlaneCollector::stop_for_device_failure() {
    stop_run_writer();
    profiling_common::ProfilerBase<ChipSwimlaneCollector, ChipSwimlaneModule>::stop(false);
    // Publication and shard readers have joined. Keep the failure evidence and
    // backing, but let the last Host sampler join before any device reset.
    device_frequency_.reset();
    size_t held = 0;
    uint64_t first_key = 0;
    for (auto &bucket : retained_runs_) {
        bucket.pending.frequency.reset();
        const int state = bucket.state.load(std::memory_order_acquire);
        if (state == static_cast<int>(RecordingState::Free) || state == static_cast<int>(RecordingState::Quarantined))
            continue;
        if (held++ == 0) first_key = bucket.recording_key.load(std::memory_order_acquire);
    }
    if (held != 0) {
        char detail[192];
        std::snprintf(
            detail, sizeof(detail), "fatal stop left %zu unpublished run(s), first run %llu", held,
            static_cast<unsigned long long>(first_key)
        );
        publish_fatal(detail);
    }
}

void ChipSwimlaneCollector::abandon_after_device_reset() {
    abandon_memory_after_device_reset();
    device_frequency_.reset();
    perf_shared_mem_dev_ = nullptr;
}

ChipSwimlaneCollector::~ChipSwimlaneCollector() {
    stop();
    if (shm_host_ != nullptr) {
        LOG_WARN("ChipSwimlaneCollector destroyed without finalize()");
    }
}

bool ChipSwimlaneCollector::set_json_extension(
    uint64_t recording_key, ChipSwimlaneExtensionSection section, const char *json_value, size_t json_size
) {
    if (json_value == nullptr) return false;
    const std::string_view payload_view(json_value, json_size);
    if (!chip_swimlane_extension_has_expected_root(section, payload_view)) return false;
    const size_t index = static_cast<size_t>(section);
    if (!retains_runs() && !retained_ready_.load(std::memory_order_acquire)) {
        // One run reaches the device at a time on this path, and `begin_run`
        // clears these with the rest of that run's state, so the resident slot
        // is this run's by construction.
        std::string &slot = json_extensions_[index];
        if (!slot.empty()) return false;
        slot.assign(payload_view);
        return true;
    }
    // Retention admits a successor while its predecessor is still executing, so
    // there is no instant at which one resident slot belongs to one run: the
    // predecessor publishes after the successor was admitted, and the next
    // `begin_run` that would have cleared the slot has already happened. The
    // publication therefore names its run and lands in that run's own bucket.
    std::scoped_lock lk(retained_mu_);
    for (size_t slot_index = 0; slot_index < retained_runs_.size(); slot_index++) {
        RecordingBucket &bucket = retained_runs_[slot_index];
        // `Admitting` only, which is this bucket's documented readable window:
        // `run_close` hands `pending` to the writer, so a `Sealed` bucket's
        // storage is the writer's and may be released at any moment after that.
        // A publication that arrived then would be a second writer on it.
        if (bucket.state.load(std::memory_order_acquire) != static_cast<int>(RecordingState::Admitting)) continue;
        if (bucket.recording_key.load(std::memory_order_acquire) != recording_key) continue;
        if (bucket.recorded_window || bucket.host_inputs_closed) return false;
        if (section == ChipSwimlaneExtensionSection::GraphKernelIds && bucket.graph_kernel_ids_evicted) return false;
        std::string &slot = bucket.pending.json_extensions[index];
        if (!slot.empty()) {
            LOG_ERROR(
                "ChipSwimlane: run %lu publishes its %s extension twice; the first is kept",
                static_cast<unsigned long>(recording_key), chip_swimlane_extension_section_name(section)
            );
            return false;
        }
        // Charged before the copy exists, against this run's own bucket, the
        // way every other caller-sized copy is: the element object, the block a
        // copy of the payload allocates, and its terminator. Measured from the
        // caller's bytes rather than from a copy of them, so no payload-sized
        // allocation happens on a path the budget may refuse.
        //
        // The budget is taken directly rather than through `charge_run_bytes`,
        // whose refusal also withdraws record retention for the rest of the
        // recording. That is the right answer for a drain shard, which must not
        // park; a section this run cannot pay for is a metadata loss and must
        // not take that run's records with it. The charge is credited back with
        // every other byte this bucket holds when its slot is released.
        const size_t charge = extension_charge(json_size);
        if (!host_budget_.charge(charge)) {
            // This run's caller-sized metadata is not kept in full, and the
            // artifact has to say so: an absent section is otherwise read as a
            // run that produced none.
            bucket.admission_metadata_complete = false;
            LOG_ERROR(
                "ChipSwimlane: run %lu cannot publish its %s extension — %zu B would exceed the %zu B budget",
                static_cast<unsigned long>(recording_key), chip_swimlane_extension_section_name(section), charge,
                host_budget_.limit()
            );
            return false;
        }
        bucket.charged_bytes.fetch_add(charge, std::memory_order_acq_rel);
        slot.assign(payload_view);
        return true;
    }
    // A publication for a run this collector does not hold open. Refused rather
    // than stored anywhere: the only slots available are other runs', and
    // landing there is the defect this addressing exists to remove.
    LOG_ERROR(
        "ChipSwimlane: a %s extension names run %lu, which no open bucket holds",
        chip_swimlane_extension_section_name(section), static_cast<unsigned long>(recording_key)
    );
    return false;
}

int ChipSwimlaneCollector::initialize(
    int num_aicore, int aicpu_thread_num, int device_id, ChipSwimlaneLevel chip_swimlane_level,
    const ChipSwimlaneAllocCallback &alloc_cb, ChipSwimlaneRegisterCallback register_cb,
    const ChipSwimlaneFreeCallback &free_cb, ChipSwimlaneUnregisterCallback unregister_cb,
    simpler::dfx::SocFrequency::Factory frequency_factory, simpler::dfx::DeviceFrequencyConfig device_frequency
) try {
    if (register_cb != nullptr && unregister_cb == nullptr) {
        LOG_ERROR("ChipSwimlane collector registration requires an unregister callback");
        return PTO_RUNTIME_ERR_INTERNAL;
    }

    if (shm_host_ != nullptr) {
        // Already holding this run's device resources. They are not per-run,
        // with one exception: the level decides whether a device orch-phase
        // pool exists, and each invocation carries its own level, so a
        // run may ask for a level the pools were not built for.
        return ensure_device_orch_pool(chip_swimlane_level);
    }
    chip_swimlane_level_ = chip_swimlane_level;
    frequency_factory_ = frequency_factory;
    if (num_aicore <= 0 || num_aicore > PLATFORM_MAX_CORES) {
        LOG_ERROR("Invalid number of AICores: %d (max=%d)", num_aicore, PLATFORM_MAX_CORES);
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    if (aicpu_thread_num <= 0 || aicpu_thread_num > PLATFORM_MAX_AICPU_THREADS) {
        LOG_ERROR(
            "Invalid number of AICPU threads: %d (valid range: 1-%d)", aicpu_thread_num, PLATFORM_MAX_AICPU_THREADS
        );
        return PTO_RUNTIME_ERR_INTERNAL;
    }

    // register_cb may legitimately be null on simulation / non-SVM platforms;
    // alloc and free callbacks are mandatory. Matches dep_gen / pmu / scope_stats.
    if (alloc_cb == nullptr || free_cb == nullptr) {
        LOG_ERROR("ChipSwimlaneCollector::initialize: alloc_cb/free_cb must be non-null");
        return PTO_RUNTIME_ERR_INTERNAL;
    }

    LOG_INFO("Initializing performance profiling");

    // Must precede the recycled-lane seeding below: push_recycled() folds its
    // shard argument modulo the manager's shard count.
    set_aicpu_thread_num(aicpu_thread_num);

    num_aicore_ = num_aicore;
    aicpu_thread_num_ = aicpu_thread_num;
    execution_end_windows_.store(0, std::memory_order_relaxed);
    total_perf_collected_ = 0;
    total_sched_phase_collected_ = 0;
    total_orch_phase_collected_ = 0;
    total_aicore_collected_ = 0;
    aicore_skipped_unwritten_ = 0;
    aicore_skipped_overflow_ = 0;
    aicore_skipped_bad_core_ = 0;
    aicore_foreign_identity_ = 0;
    has_phase_data_ = false;
    merged_slot_ = -1;
    json_extensions_.fill({});

    // Stash the memory context on the base up-front so alloc_paired_buffer
    // sees consistent values during init. shm_host_ stays nullptr until the
    // shm allocation succeeds — the nullptr guard makes a post-failure
    // start(tf) a no-op.
    set_memory_context(
        alloc_cb, register_cb, free_cb, profiling_copy_to_device_or_null(), profiling_copy_from_device_or_null(),
        /*shm_dev=*/nullptr, /*shm_host=*/nullptr, /*shm_size=*/0, device_id, unregister_cb
    );

    // RAII rollback: shm_host_ is only set at the end of init, so finalize()
    // (which early-returns on shm_host_ == nullptr) cannot clean up a partial
    // allocation. Any early return after this point therefore releases every
    // manager-tracked device buffer + non-SVM host shadow allocated so far via
    // the guard's destructor; guard.commit() disarms it on the success path.
    // Matches dep_gen / pmu.
    profiling_common::InitRollbackGuard<decltype(manager_)> guard(
        manager_, free_cb, register_cb != nullptr ? unregister_cb : nullptr, device_id
    );

    // Step 1: Calculate shared memory size (slot arrays only, no actual
    // buffers). Host over-allocates phase pool slots to the platform max for
    // both sched and orch — AICPU picks the actual counts at init_phase time
    // and writes them into the header.
    int num_phase_threads = PLATFORM_MAX_AICPU_THREADS;
    size_t total_size = calc_perf_data_size_with_phases();

    LOG_DEBUG("Shared memory allocation plan:");
    LOG_DEBUG("  Number of cores:      %d", num_aicore);
    LOG_DEBUG("  Header size:          %zu bytes", sizeof(ChipSwimlaneDataHeader));
    LOG_DEBUG("  ChipSwimlaneAicpuTaskPool size: %zu bytes each", sizeof(ChipSwimlaneAicpuTaskPool));
    LOG_DEBUG("  ChipSwimlaneAicpuSchedPhasePool size: %zu bytes each", sizeof(ChipSwimlaneAicpuSchedPhasePool));
    LOG_DEBUG("  ChipSwimlaneAicpuOrchPhasePool size:  %zu bytes each", sizeof(ChipSwimlaneAicpuOrchPhasePool));
    LOG_DEBUG("  Total shared memory:  %zu bytes (%zu KB)", total_size, total_size / 1024);

    // Step 2: Allocate the shared-memory region (header + SPSC slot arrays)
    // via the base allocator. Non-SVM platforms do not expose device HBM as
    // host-addressable memory, so alloc_paired_buffer mallocs a host shadow and
    // seeds the device copy (the shadow path is selected by the copy_to_device
    // callback installed in set_memory_context above). The host initializes the
    // region through perf_host_ptr below, and a single profiling_copy_to_device
    // at the end of init pushes the primed state to the device. Writing
    // perf_host_ptr directly to the raw device pointer there would SIGSEGV —
    // see set_memory_context above.
    void *perf_host_ptr = nullptr;
    void *perf_dev_ptr = alloc_paired_buffer(total_size, &perf_host_ptr);
    if (perf_dev_ptr == nullptr) {
        LOG_ERROR("Failed to allocate shared memory (%zu bytes)", total_size);
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    LOG_DEBUG("Allocated shared memory: dev=%p host=%p", perf_dev_ptr, perf_host_ptr);

    // Zero the whole host shadow before initializing individual fields. Don't
    // assume the allocator hands back zeroed memory: the malloc'd-shadow path
    // of alloc_paired_buffer does memset, but the halHostRegister and
    // identity-map paths do not, and neither guarantees the inter-field
    // padding/gaps are clean. A single up-front memset makes the whole region
    // (header, pool states, and all padding) well-defined regardless of which
    // path ran; the explicit field inits below then set the meaningful values,
    // and the end-of-init profiling_copy_to_device pushes the clean region to
    // the device.
    memset(perf_host_ptr, 0, total_size);

    // Step 4: Initialize header
    ChipSwimlaneDataHeader *header = get_chip_swimlane_header(perf_host_ptr);

    for (int t = 0; t < PLATFORM_MAX_AICPU_THREADS; t++) {
        memset(header->queues[t], 0, sizeof(header->queues[t]));
        header->queue_heads[t] = 0;
        header->queue_tails[t] = 0;
    }

    header->num_cores = num_aicore;
    header->chip_swimlane_level = static_cast<uint32_t>(chip_swimlane_level_);
    // Phase metadata: must be zero-initialized here. alloc_cb returns
    // uninitialized device memory; AICPU only writes these fields when
    // phase init runs (level >= SCHED_PHASES). Without zeroing, lower
    // levels (TASK_TIMING / SCHEDULE_TIMING) leave garbage that
    // for_each_instance iterates as `num_sched_phase_threads` /
    // `num_orch_phase_threads`, walking off the end of the allocated pool
    // array → segfault. The host-side reader (read_phase_header_metadata)
    // and BufferPoolManager replenish loop both gate on these counts being
    // sane values.
    header->num_sched_phase_threads = 0;
    header->num_orch_phase_threads = 0;
    header->num_phase_cores = 0;
    memset(header->core_to_thread, -1, sizeof(header->core_to_thread));

    LOG_DEBUG("Initialized ChipSwimlaneDataHeader:");
    LOG_DEBUG("  num_cores:              %d", header->num_cores);
    LOG_DEBUG("  chip_swimlane_level: %u", header->chip_swimlane_level);
    LOG_DEBUG("  buffer_capacity:        %d", PLATFORM_PROF_BUFFER_SIZE);
    LOG_DEBUG("  queue capacity:         %d", PLATFORM_PROF_READYQUEUE_SIZE);

    // Step 5: Initialize ChipSwimlaneAicpuTaskPools. Seed as many buffers as
    // the device-side free_queue can hold; any remaining buffers stay in the
    // host recycled pool.
    constexpr int kAicpuInitialFreeCount = (PLATFORM_PROF_BUFFERS_PER_CORE < PLATFORM_PROF_SLOT_COUNT) ?
                                               PLATFORM_PROF_BUFFERS_PER_CORE :
                                               PLATFORM_PROF_SLOT_COUNT;
    constexpr int kAicpuSurplusPerCore = PLATFORM_PROF_BUFFERS_PER_CORE - kAicpuInitialFreeCount;
    if (!recycled_seed_capacity_is_sufficient(
            "ChipSwimlaneAicpuTask", num_aicore, aicpu_thread_num, kAicpuSurplusPerCore,
            decltype(manager_)::kRecycledQueueCapacity
        )) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    for (int i = 0; i < num_aicore; i++) {
        ChipSwimlaneAicpuTaskPool *state = get_perf_buffer_state(perf_host_ptr, i);
        memset(state, 0, sizeof(ChipSwimlaneAicpuTaskPool));

        state->free_queue.head = 0;
        state->free_queue.tail = 0;
        state->head.current_buf_ptr = 0;
        state->head.current_buf_seq = 0;

        const int initial_free_count = kAicpuInitialFreeCount;
        for (int s = 0; s < PLATFORM_PROF_BUFFERS_PER_CORE; s++) {
            void *host_buf_ptr = nullptr;
            void *dev_buf_ptr = alloc_paired_buffer(sizeof(ChipSwimlaneAicpuTaskBuffer), &host_buf_ptr);
            if (dev_buf_ptr == nullptr) {
                LOG_ERROR("Failed to allocate ChipSwimlaneAicpuTaskBuffer for core %d, buffer %d", i, s);
                return PTO_RUNTIME_ERR_INTERNAL;
            }
            ChipSwimlaneAicpuTaskBuffer *buf = reinterpret_cast<ChipSwimlaneAicpuTaskBuffer *>(host_buf_ptr);
            memset(buf, 0, sizeof(ChipSwimlaneAicpuTaskBuffer));
            buf->count = 0;
            // Part of this kind's paired seed, which is what the retained-run cap is
            // twice of.
            manager_.note_paired_allocation(
                static_cast<int>(ProfBufferType::AICPU_TASK), sizeof(ChipSwimlaneAicpuTaskBuffer)
            );

            if (s < initial_free_count) {
                state->free_queue.buffer_ptrs[s] = reinterpret_cast<uint64_t>(dev_buf_ptr);
            } else {
                int shard = owner_recycled_shard_for_core(i, aicpu_thread_num);
                int kind = static_cast<int>(ProfBufferType::AICPU_TASK);
                if (!manager_.push_recycled(kind, dev_buf_ptr, shard)) {
                    (void)manager_.retire_unqueued_buffer(kind, dev_buf_ptr, shard);
                }
            }
        }
        wmb();
        state->free_queue.tail = static_cast<uint32_t>(initial_free_count);
        wmb();
    }

    // Step 5b: Initialize ChipSwimlaneAicoreTaskPools — per-core AICore rotation
    // channel + buffer pool. Same SPSC pattern as the AICPU pool above.
    constexpr int kAicoreInitialFreeCount = (PLATFORM_AICORE_BUFFERS_PER_CORE < PLATFORM_PROF_SLOT_COUNT) ?
                                                PLATFORM_AICORE_BUFFERS_PER_CORE :
                                                PLATFORM_PROF_SLOT_COUNT;
    constexpr int kAicoreSurplusPerCore = PLATFORM_AICORE_BUFFERS_PER_CORE - kAicoreInitialFreeCount;
    if (!recycled_seed_capacity_is_sufficient(
            "ChipSwimlaneAicoreTask", num_aicore, aicpu_thread_num, kAicoreSurplusPerCore,
            decltype(manager_)::kRecycledQueueCapacity
        )) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    for (int i = 0; i < num_aicore; i++) {
        ChipSwimlaneAicoreTaskPool *ac_state = get_aicore_buffer_state(perf_host_ptr, i);
        memset(ac_state, 0, sizeof(ChipSwimlaneAicoreTaskPool));

        const int initial_free_count = kAicoreInitialFreeCount;
        for (int s = 0; s < PLATFORM_AICORE_BUFFERS_PER_CORE; s++) {
            void *host_buf_ptr = nullptr;
            void *dev_buf_ptr = alloc_paired_buffer(sizeof(ChipSwimlaneAicoreTaskBuffer), &host_buf_ptr);
            if (dev_buf_ptr == nullptr) {
                LOG_ERROR("Failed to allocate ChipSwimlaneAicoreTaskBuffer for core %d, buffer %d", i, s);
                return PTO_RUNTIME_ERR_INTERNAL;
            }
            ChipSwimlaneAicoreTaskBuffer *buf = reinterpret_cast<ChipSwimlaneAicoreTaskBuffer *>(host_buf_ptr);
            memset(buf, 0, sizeof(ChipSwimlaneAicoreTaskBuffer));
            buf->count = 0;
            manager_.note_paired_allocation(
                static_cast<int>(ProfBufferType::AICORE_TASK), sizeof(ChipSwimlaneAicoreTaskBuffer)
            );

            if (s < initial_free_count) {
                ac_state->free_queue.buffer_ptrs[s] = reinterpret_cast<uint64_t>(dev_buf_ptr);
            } else {
                int shard = owner_recycled_shard_for_core(i, aicpu_thread_num);
                int kind = static_cast<int>(ProfBufferType::AICORE_TASK);
                if (!manager_.push_recycled(kind, dev_buf_ptr, shard)) {
                    (void)manager_.retire_unqueued_buffer(kind, dev_buf_ptr, shard);
                }
            }
        }
        wmb();
        ac_state->free_queue.tail = static_cast<uint32_t>(initial_free_count);
        wmb();
    }
    LOG_DEBUG(
        "Initialized buffer pools: %d ChipSwimlaneAicpuTaskBuffers/core + %d ChipSwimlaneAicoreTaskBuffers/core "
        "(seeded up to PLATFORM_PROF_SLOT_COUNT free_queue slots, rest in recycled pool)",
        PLATFORM_PROF_BUFFERS_PER_CORE, PLATFORM_AICORE_BUFFERS_PER_CORE
    );

    // Step 5c: Standalone uint64_t[num_aicore] table that will hold per-core
    // ChipSwimlaneActiveHead device addresses. Host only allocates the bytes and
    // hands the device pointer to AICPU via KernelArgs::chip_swimlane_aicore_rotation_table;
    // AICPU itself fills the entries inside `chip_swimlane_aicpu_init` (it has
    // direct access to `&ac_state->head` device addresses, no
    // host-to-device translation needed). AICore reads
    // rotation_table[block_idx] at kernel entry.
    // Held in a local and published to aicore_ring_addr_table_dev_ only after
    // guard.commit() (see end of this function). The alloc registers the buffer
    // in the rollback guard, so a later init failure frees it via
    // release_all_owned; assigning the member here would leave it dangling.
    void *rotation_table_dev = nullptr;
    {
        size_t table_bytes = static_cast<size_t>(num_aicore) * sizeof(uint64_t);
        void *rotation_table_host = nullptr;
        rotation_table_dev = alloc_paired_buffer(table_bytes, &rotation_table_host);
        if (rotation_table_dev == nullptr) {
            LOG_ERROR(
                "Failed to allocate chip_swimlane_aicore_rotation_table (rotation) table (%zu bytes)", table_bytes
            );
            return PTO_RUNTIME_ERR_INTERNAL;
        }
    }

    // Step 6: Initialize per-thread phase pools — both sched and orch. Each
    // pool is sized to its own PLATFORM_PROF_{SCHED,ORCH}_BUFFERS_PER_THREAD
    // (up to PLATFORM_PROF_SLOT_COUNT in free_queue, rest in the recycled pool
    // tagged by kind). Templated on the
    // concrete TypedBuffer so the `count` zero-store uses the matching layout
    // — sched and orch buffers have DIFFERENT sizes (64B vs 32B records),
    // so a single cast type for both would land the count store past the end
    // of the orch allocation and corrupt the heap.
    // state_count pool states are zeroed (so the host's [0, PLATFORM_MAX)
    // reconcile/iteration reads count=0 for unused slots); buffers are
    // allocated only for the first buffer_count pools. For sched the two are
    // equal; orch is a single instance (pool 0), so it zeroes all slots but
    // allocates buffers for just pool 0 — no buffers wasted on unused slots.
    auto init_phase_pools = [&](auto *buffer_tag, ChipSwimlaneAicpuTaskPool *(*get_state)(void *, int), int state_count,
                                int buffer_count, int buffers_per_thread, ProfBufferType recycle_kind,
                                const char *kind_label) -> int {
        using Buffer = std::remove_pointer_t<decltype(buffer_tag)>;
        constexpr size_t buffer_bytes = sizeof(Buffer);
        for (int t = 0; t < state_count; t++) {
            auto *state = get_state(perf_host_ptr, t);
            memset(state, 0, sizeof(ChipSwimlaneAicpuTaskPool));
            if (t >= buffer_count) continue;  // zeroed state only; no buffers (unused slot)
            const int initial_free_count =
                (buffers_per_thread < PLATFORM_PROF_SLOT_COUNT) ? buffers_per_thread : PLATFORM_PROF_SLOT_COUNT;
            for (int s = 0; s < buffers_per_thread; s++) {
                void *host_buf_ptr = nullptr;
                void *dev_buf_ptr = alloc_paired_buffer(buffer_bytes, &host_buf_ptr);
                if (dev_buf_ptr == nullptr) {
                    LOG_ERROR("Failed to allocate %s phase buffer for thread %d, slot %d", kind_label, t, s);
                    return PTO_RUNTIME_ERR_INTERNAL;
                }
                // Zero only the `count` word at the buffer's tail, using the
                // matching Buffer type. The records payload is overwritten by
                // AICPU on first use.
                reinterpret_cast<Buffer *>(host_buf_ptr)->count = 0;
                manager_.note_paired_allocation(static_cast<int>(recycle_kind), buffer_bytes);
                if (s < initial_free_count) {
                    state->free_queue.buffer_ptrs[s] = reinterpret_cast<uint64_t>(dev_buf_ptr);
                } else {
                    int shard = t;
                    if (recycle_kind == ProfBufferType::AICPU_ORCH_PHASE) {
                        shard = (aicpu_thread_num > 0) ? (aicpu_thread_num - 1) : 0;
                    }
                    int kind = static_cast<int>(recycle_kind);
                    if (!manager_.push_recycled(kind, dev_buf_ptr, shard)) {
                        (void)manager_.retire_unqueued_buffer(kind, dev_buf_ptr, shard);
                    }
                }
            }
            wmb();
            state->free_queue.tail = static_cast<uint32_t>(initial_free_count);
            wmb();
        }
        return 0;
    };

    // The shm layout spans PLATFORM_MAX_AICPU_THREADS pool states (state_count)
    // because AICPU's pool-array offsets are fixed at that stride, but only the
    // first `aicpu_thread_num` of them ever get a producer — so buffers are
    // allocated for those alone. Seeding a pool at t >= aicpu_thread_num would
    // also push its surplus into recycled lane `t`, which no drain thread owns.
    // Device-orchestrated level 4 uses one orch instance (pool 0). HBG starts
    // its host capture before collector initialize(), so it needs no device
    // orch buffers at all; the fixed pool-state layout is still zeroed.
    if (init_phase_pools(
            static_cast<ChipSwimlaneAicpuSchedPhaseBuffer *>(nullptr), get_sched_phase_buffer_state,
            /*state_count=*/num_phase_threads, /*buffer_count=*/aicpu_thread_num,
            /*buffers_per_thread=*/PLATFORM_PROF_SCHED_BUFFERS_PER_THREAD, ProfBufferType::AICPU_SCHED_PHASE, "sched"
        ) != 0) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    auto orch_get_state = [](void *base, int t) {
        return get_orch_phase_buffer_state(base, t);
    };
    const int orch_buffer_count = chip_swimlane_level_ >= ChipSwimlaneLevel::ORCH_PHASES && !host_orchestrated_ ? 1 : 0;
    if (init_phase_pools(
            static_cast<ChipSwimlaneAicpuOrchPhaseBuffer *>(nullptr), orch_get_state,
            /*state_count=*/num_phase_threads, /*buffer_count=*/orch_buffer_count,
            /*buffers_per_thread=*/PLATFORM_PROF_ORCH_BUFFERS_PER_THREAD, ProfBufferType::AICPU_ORCH_PHASE, "orch"
        ) != 0) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    LOG_DEBUG(
        "Initialized %d sched (%d buf/thread) + %d orch (%d buf/thread) PhaseBufferStates", num_phase_threads,
        PLATFORM_PROF_SCHED_BUFFERS_PER_THREAD, orch_buffer_count, PLATFORM_PROF_ORCH_BUFFERS_PER_THREAD
    );

    // Set up optional sampling only after all required task buffers are ready.
    std::shared_ptr<DeviceFrequency> device_reader;
    auto **chip_ring = device_frequency.chip_ring;
    if (device_frequency.cpu >= 0 && device_frequency.copy && chip_ring) {
        using simpler::dfx::FrequencyRing;
        FrequencyRing *ring = *chip_ring;
        try {
            if (!ring) ring = static_cast<FrequencyRing *>(alloc_device_buffer(sizeof(FrequencyRing)));
            const uint64_t cursor = 0;
            if (*chip_ring || (ring && profiling_copy_to_device(&ring->cursor, &cursor, sizeof(cursor)) == 0 &&
                               profiling_copy_to_device(&ring->cpu, &device_frequency.cpu, sizeof(ring->cpu)) == 0)) {
                device_reader = std::make_shared<DeviceFrequency>(ring, std::move(device_frequency.copy));
                header->frequency_ring = reinterpret_cast<uint64_t>(ring);
            }
        } catch (const std::bad_alloc &) {
            // Host polling can still work without the ring.
        }
        if (!device_reader) {
            if (!*chip_ring) release_one_buffer(ring, nullptr, free_cb);
            LOG_WARN("ChipSwimlane: frequency ring unavailable, using Host sampling");
        }
    }

    wmb();

    // Push the host-initialized region (header + every pool's primed
    // free_queue tail/buffer_ptrs[]) down to the device. perf_host_ptr is a
    // malloc'd shadow distinct from the device HBM region, so without this the
    // device never sees the primed free queues and AICPU/AICore read zeros.
    // The mgmt-loop mirror is read-only (device→host) and never re-pushes this
    // initial state — it must land here, before start(tf) launches mgmt.
    if (int rc = profiling_copy_to_device(perf_dev_ptr, perf_host_ptr, total_size); rc != 0) return rc;

    // Step 7: Stash device pointer for the caller to publish via
    // kernel_args.chip_swimlane_data_base (read back via get_chip_swimlane_setup_device_ptr()).
    LOG_DEBUG("chip swimlane device base = 0x%lx", reinterpret_cast<uint64_t>(perf_dev_ptr));

    // Reserve the per-core / per-thread record vectors while the rollback guard
    // is still armed, so a std::bad_alloc here unwinds through the guard and
    // frees every buffer. Publication of the device pointers and the memory
    // context is deferred to after commit (below): otherwise a throw here would
    // leave perf_shared_mem_dev_ dangling and shm_host_ non-null, which would
    // make is_initialized() report true and finalize() double-free.
    reset_collector_shards();

    LOG_INFO("Performance profiling initialized (dynamic buffer mode)");
    guard.commit();
    device_frequency_ = std::move(device_reader);
    if (device_frequency_) *chip_ring = reinterpret_cast<simpler::dfx::FrequencyRing *>(header->frequency_ring);
    perf_shared_mem_dev_ = perf_dev_ptr;
    aicore_ring_addr_table_dev_ = rotation_table_dev;
    publish_shared_memory(perf_dev_ptr, perf_host_ptr, total_size);
    return 0;
} catch (const std::bad_alloc &) {
    return PTO_RUNTIME_ERR_INTERNAL;
}

// ---------------------------------------------------------------------------
// ProfilerBase callbacks
// ---------------------------------------------------------------------------

size_t ChipSwimlaneCollector::normalize_collector_shard(int collector_shard) const {
    const size_t shard_count = recording_stores_[0].counters.size();
    const bool valid_shard = collector_shard >= 0 && static_cast<size_t>(collector_shard) < shard_count;
    if (!valid_shard) {
        assert(false && "collector_shard out of range");
        return shard_count;
    }
    return static_cast<size_t>(collector_shard);
}

int ChipSwimlaneCollector::ensure_device_orch_pool(ChipSwimlaneLevel chip_swimlane_level) {
    if (shm_host_ == nullptr) return 0;
    if (chip_swimlane_level < ChipSwimlaneLevel::ORCH_PHASES || host_orchestrated_) return 0;

    // Device-orchestrated level 4 uses one orch instance (pool 0). A non-zero
    // tail is the host's own seeding mark, and nothing lowers it, so it reads
    // "an earlier run already built this pool".
    ChipSwimlaneAicpuTaskPool *state = get_orch_phase_buffer_state(shm_host_, 0);
    if (state->free_queue.tail != 0) return 0;

    // A collector that retains runs serves the level its pools were built for
    // on initialize()'s full path; this on-demand build is not available to it.
    // The allocations below are charged against no per-kind paired cap and
    // recorded as no seed, the free-queue words they publish have one runtime
    // writer — the resident drain owner of that instance — and a failure
    // partway through leaves buffers the `tail != 0` mark above cannot see.
    // Refusing here precedes all three, and precedes every predecessor's
    // records, counters and slots: the caller reports it through init and
    // unwinds on the NotStarted path.
    if (retain_across_runs_) {
        LOG_ERROR(
            "ChipSwimlane: this collector retains runs and holds no device orch-phase pool, so chip_swimlane level "
            "%d cannot be served; the pools were built for a lower level. Profile at level %d from this Worker's "
            "first collected run, or run it without collect_across_runs",
            static_cast<int>(chip_swimlane_level), static_cast<int>(chip_swimlane_level)
        );
        return PTO_RUNTIME_ERR_INTERNAL;
    }

    constexpr size_t buffer_bytes = sizeof(ChipSwimlaneAicpuOrchPhaseBuffer);
    constexpr int initial_free_count = (PLATFORM_PROF_ORCH_BUFFERS_PER_THREAD < PLATFORM_PROF_SLOT_COUNT) ?
                                           PLATFORM_PROF_ORCH_BUFFERS_PER_THREAD :
                                           PLATFORM_PROF_SLOT_COUNT;
    // The surplus goes to the lane the orch pool's drain shard owns, matching
    // where initialize() puts it when it builds this pool up front.
    const int shard = (aicpu_thread_num_ > 0) ? (aicpu_thread_num_ - 1) : 0;
    const int kind = static_cast<int>(ProfBufferType::AICPU_ORCH_PHASE);

    for (int s = 0; s < PLATFORM_PROF_ORCH_BUFFERS_PER_THREAD; s++) {
        void *host_buf_ptr = nullptr;
        void *dev_buf_ptr = alloc_paired_buffer(buffer_bytes, &host_buf_ptr);
        if (dev_buf_ptr == nullptr) {
            LOG_ERROR(
                "Failed to allocate orch phase buffer %d while raising the level to %d", s,
                static_cast<int>(chip_swimlane_level)
            );
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        reinterpret_cast<ChipSwimlaneAicpuOrchPhaseBuffer *>(host_buf_ptr)->count = 0;
        if (s < initial_free_count) {
            state->free_queue.buffer_ptrs[s] = reinterpret_cast<uint64_t>(dev_buf_ptr);
        } else if (!manager_.push_recycled(kind, dev_buf_ptr, shard)) {
            (void)manager_.retire_unqueued_buffer(kind, dev_buf_ptr, shard);
        }
    }

    // Slots before tail, and each published on its own: the region-wide push in
    // initialize() is not available here, because on a later run it would also
    // roll back every device-written field the mirror has since advanced.
    wmb();
    publish_field(
        &state->free_queue.buffer_ptrs[0], static_cast<size_t>(initial_free_count) * sizeof(uint64_t),
        "orch free_queue slots"
    );
    state->free_queue.tail = static_cast<uint32_t>(initial_free_count);
    wmb();
    publish_field(&state->free_queue.tail, sizeof(state->free_queue.tail), "orch free_queue tail");

    LOG_INFO("Built the device orch-phase pool on demand for level %d", static_cast<int>(chip_swimlane_level));
    return 0;
}

void ChipSwimlaneCollector::reset_collector_shards() { reset_recording_store(0, /*reset_merged_view=*/true); }

void ChipSwimlaneCollector::reset_recording_store(size_t slot, bool reset_merged_view) {
    const size_t shard_count = static_cast<size_t>(manager_.shard_count());

    if (reset_merged_view) {
        collected_perf_records_.assign(num_aicore_, {});
        collected_aicore_records_.assign(num_aicore_, {});
        collected_sched_phase_records_.assign(PLATFORM_MAX_AICPU_THREADS, {});
        collected_orch_phase_records_.assign(PLATFORM_MAX_AICPU_THREADS, {});
    }

    store(slot).perf.assign(shard_count, {});
    store(slot).aicore.assign(shard_count, {});
    store(slot).sched_phase.assign(shard_count, {});
    store(slot).orch_phase.assign(shard_count, {});
    for (size_t shard = 0; shard < shard_count; shard++) {
        store(slot).perf[shard].assign(num_aicore_, {});
        store(slot).aicore[shard].assign(num_aicore_, {});
        store(slot).sched_phase[shard].assign(PLATFORM_MAX_AICPU_THREADS, {});
        store(slot).orch_phase[shard].assign(PLATFORM_MAX_AICPU_THREADS, {});
    }
    store(slot).counters.assign(shard_count, {});
    if (!reset_merged_view) return;
    total_perf_collected_ = 0;
    total_sched_phase_collected_ = 0;
    total_orch_phase_collected_ = 0;
    total_aicore_collected_ = 0;
    aicore_skipped_unwritten_ = 0;
    aicore_skipped_overflow_ = 0;
    aicore_skipped_bad_core_ = 0;
    aicore_foreign_identity_ = 0;
    has_phase_data_ = false;
    for (auto &r : merged_receipt_)
        r = HandoffReceipt{};
    merged_slot_ = -1;
}

template <typename T>
static void merge_record_shards(
    const std::vector<std::vector<std::vector<T>>> &by_collector, std::vector<std::vector<T>> &merged,
    size_t instance_count
) {
    merged.assign(instance_count, {});
    for (size_t instance = 0; instance < instance_count; instance++) {
        size_t total = 0;
        for (const auto &collector_records : by_collector) {
            if (instance < collector_records.size()) {
                total += collector_records[instance].size();
            }
        }
        merged[instance].reserve(total);
        for (const auto &collector_records : by_collector) {
            if (instance < collector_records.size()) {
                const auto &records = collector_records[instance];
                merged[instance].insert(merged[instance].end(), records.begin(), records.end());
            }
        }
    }
}

void ChipSwimlaneCollector::merge_collector_shards() { merge_recording_store(0); }

void ChipSwimlaneCollector::merge_recording_store(size_t slot) {
    if (merged_slot_ == static_cast<int>(slot)) {
        return;
    }

    merge_record_shards(store(slot).perf, collected_perf_records_, static_cast<size_t>(num_aicore_));
    merge_record_shards(store(slot).aicore, collected_aicore_records_, static_cast<size_t>(num_aicore_));
    merge_record_shards(
        store(slot).sched_phase, collected_sched_phase_records_, static_cast<size_t>(PLATFORM_MAX_AICPU_THREADS)
    );
    merge_record_shards(
        store(slot).orch_phase, collected_orch_phase_records_, static_cast<size_t>(PLATFORM_MAX_AICPU_THREADS)
    );

    total_perf_collected_ = 0;
    total_sched_phase_collected_ = 0;
    total_orch_phase_collected_ = 0;
    total_aicore_collected_ = 0;
    aicore_skipped_unwritten_ = 0;
    aicore_skipped_overflow_ = 0;
    aicore_skipped_bad_core_ = 0;
    aicore_foreign_identity_ = 0;
    has_phase_data_ = false;
    for (auto &r : merged_receipt_)
        r = HandoffReceipt{};
    merged_presented_buffers_ = 0;
    merged_unroutable_buffers_ = 0;
    for (const auto &counter : store(slot).counters) {
        total_perf_collected_ += counter.total_perf_collected;
        total_sched_phase_collected_ += counter.total_sched_phase_collected;
        total_orch_phase_collected_ += counter.total_orch_phase_collected;
        total_aicore_collected_ += counter.total_aicore_collected;
        aicore_skipped_unwritten_ += counter.aicore_skipped_unwritten;
        aicore_skipped_overflow_ += counter.aicore_skipped_overflow;
        aicore_skipped_bad_core_ += counter.aicore_skipped_bad_core;
        aicore_foreign_identity_ += counter.aicore_foreign_identity;
        has_phase_data_ = has_phase_data_ || counter.has_phase_data;
        merged_presented_buffers_ += counter.buffers_presented;
        merged_unroutable_buffers_ += counter.unroutable_buffers;
        for (size_t k = 0; k < kProducerClasses; k++) {
            HandoffReceipt &dst = merged_receipt_[k];
            const HandoffReceipt &src = counter.receipt[k];
            dst.observed_buffers += src.observed_buffers;
            dst.invalid_index_buffers += src.invalid_index_buffers;
            dst.foreign_recording_buffers += src.foreign_recording_buffers;
            dst.malformed_count_buffers += src.malformed_count_buffers;
            dst.received_buffers += src.received_buffers;
            dst.received_records += src.received_records;
        }
    }
    merged_slot_ = static_cast<int>(slot);
}

void ChipSwimlaneCollector::copy_perf_buffer(const ReadyBufferInfo &info, int collector_shard, size_t slot) {
    ChipSwimlaneAicpuTaskBuffer *buf = reinterpret_cast<ChipSwimlaneAicpuTaskBuffer *>(info.host_buffer_ptr);
    rmb();
    uint32_t count = buf->count;
    if (count > PLATFORM_PROF_BUFFER_SIZE) {
        count = PLATFORM_PROF_BUFFER_SIZE;
    }
    uint32_t core_index = info.index;
    size_t shard = normalize_collector_shard(collector_shard);
    if (core_index < static_cast<uint32_t>(num_aicore_) && shard < store(slot).perf.size()) {
        auto &dst = store(slot).perf[shard][core_index];
        if (!reserve_run_records(dst, count, slot)) return;
        dst.insert(dst.end(), buf->records, buf->records + count);
        if (!simpler::dfx::runs::checked_increment(store(slot).counters[shard].total_perf_collected, count)) {
            set_fatal("aicpu-task record counter is out of headroom");
        }
    }
}

void ChipSwimlaneCollector::copy_sched_phase_buffer(const ReadyBufferInfo &info, int collector_shard, size_t slot) {
    auto *buf = reinterpret_cast<ChipSwimlaneAicpuSchedPhaseBuffer *>(info.host_buffer_ptr);
    rmb();
    uint32_t count = buf->count;
    if (count > static_cast<uint32_t>(PLATFORM_PHASE_RECORDS_PER_THREAD)) {
        count = PLATFORM_PHASE_RECORDS_PER_THREAD;
    }
    uint32_t tidx = info.index;
    size_t shard = normalize_collector_shard(collector_shard);
    if (shard < store(slot).sched_phase.size() && tidx < store(slot).sched_phase[shard].size()) {
        auto &dst = store(slot).sched_phase[shard][tidx];
        if (!reserve_run_records(dst, count, slot)) return;
        dst.insert(dst.end(), buf->records, buf->records + count);
        if (!simpler::dfx::runs::checked_increment(store(slot).counters[shard].total_sched_phase_collected, count)) {
            set_fatal("sched-phase record counter is out of headroom");
        }
        if (count > 0) {
            store(slot).counters[shard].has_phase_data = true;
        }
    }
}

void ChipSwimlaneCollector::copy_orch_phase_buffer(const ReadyBufferInfo &info, int collector_shard, size_t slot) {
    auto *buf = reinterpret_cast<ChipSwimlaneAicpuOrchPhaseBuffer *>(info.host_buffer_ptr);
    rmb();
    uint32_t count = buf->count;
    if (count > static_cast<uint32_t>(PLATFORM_PHASE_RECORDS_PER_THREAD)) {
        count = PLATFORM_PHASE_RECORDS_PER_THREAD;
    }
    uint32_t tidx = info.index;
    size_t shard = normalize_collector_shard(collector_shard);
    if (shard < store(slot).orch_phase.size() && tidx < store(slot).orch_phase[shard].size()) {
        auto &dst = store(slot).orch_phase[shard][tidx];
        if (!reserve_run_records(dst, count, slot)) return;
        dst.insert(dst.end(), buf->records, buf->records + count);
        if (!simpler::dfx::runs::checked_increment(store(slot).counters[shard].total_orch_phase_collected, count)) {
            set_fatal("orch-phase record counter is out of headroom");
        }
        if (count > 0) {
            store(slot).counters[shard].has_phase_data = true;
        }
    }
}

// AICore record buffers arrive on the ready queue in per-core rotation order
// (AICPU enqueues them at PLATFORM_AICORE_BUFFER_SIZE dispatch boundaries +
// once at flush). Within a single buffer, AICore wrote records[0..buf->count)
// in the order tasks ran on that core (completion-before-dispatch invariant
// + AICPU stamps buf->count just before enqueue). Records are stored in the
// current collector shard and later merged; downstream consumers join by
// reg_task_id / timestamp and do not require cross-shard arrival order.
//
// Defensive filter: skip records whose `start_time == 0`. AICore writes
// `get_sys_cnt_aicore()` (a free-running cycle counter, always non-zero in
// practice) at task end, so a zero start_time means the slot was never
// written by AICore while runs are retained. This handles two edge cases without
// special-casing them:
//   - Recycled buffer where AICore wrote fewer records than the count stamp
//     (e.g., the rare dispatch-boundary race for sub-microsecond kernels
//     where AICore's next record_task fires before AICPU's rotation has
//     propagated). The "missing" slot's previous contents are zero because
//     allocate_single_buffer memsets at allocation.
//   - Flush-path partial buffer whose tail wasn't reached.
void ChipSwimlaneCollector::copy_aicore_buffer(
    const ReadyBufferInfo &info, int collector_shard, size_t slot, bool attributed
) {
    const auto *buf = reinterpret_cast<const ChipSwimlaneAicoreTaskBuffer *>(info.host_buffer_ptr);
    rmb();
    const uint32_t core_index = info.index;
    const size_t shard = normalize_collector_shard(collector_shard);
    uint32_t count = buf->count;
    uint32_t overflow = 0;
    if (count > static_cast<uint32_t>(PLATFORM_AICORE_BUFFER_SIZE)) {
        overflow = count - static_cast<uint32_t>(PLATFORM_AICORE_BUFFER_SIZE);
        count = PLATFORM_AICORE_BUFFER_SIZE;
    }

    uint32_t skipped = 0;
    uint32_t accepted = 0;
    auto &dst = store(slot).aicore[shard][core_index];
    if (!reserve_run_records(dst, count, slot)) {
        // The budget declined this recording's records. The receipt for this buffer
        // is already taken, so the loss is accounted; the recording's verdict says
        // its content is incomplete.
        return;
    }
    for (uint32_t i = 0; i < count; i++) {
        const ChipSwimlaneAicoreTaskRecord &r = buf->records[i];
        if (r.start_time == 0) {
            skipped++;
            continue;
        }
        dst.push_back(r);
        accepted++;
    }

    if (attributed) {
        const bool ok =
            simpler::dfx::runs::checked_increment(store(slot).counters[shard].total_aicore_collected, accepted) &&
            simpler::dfx::runs::checked_increment(store(slot).counters[shard].aicore_skipped_unwritten, skipped) &&
            simpler::dfx::runs::checked_increment(store(slot).counters[shard].aicore_skipped_overflow, overflow);
        if (!ok) set_fatal("aicore record counter is out of headroom");
    }

    if (skipped > 0) {
        LOG_WARN(
            "Core %u: skipped %u AICore record slot(s) with start_time=0 (race-window write or "
            "recycled-buffer tail). buf seq=%u count=%u",
            core_index, skipped, info.buffer_seq, count
        );
    }
}

// Whether a ready entry's index addresses a producer this run owns. Checked
// before the index reaches any per-producer array.
bool ChipSwimlaneCollector::producer_index_in_range(ProfBufferType type, uint32_t index) const {
    switch (type) {
    case ProfBufferType::AICPU_TASK:
    case ProfBufferType::AICORE_TASK:
        return index < static_cast<uint32_t>(num_aicore_);
    case ProfBufferType::AICPU_SCHED_PHASE:
    case ProfBufferType::AICPU_ORCH_PHASE:
        return index < static_cast<uint32_t>(PLATFORM_MAX_AICPU_THREADS);
    }
    return false;
}

// The stamped identity and raw count, read through the buffer type that
// matches the kind. `count` sits after records[] in TypedBuffer, so a fixed
// cast would read the wrong offset for three of the four kinds.
bool ChipSwimlaneCollector::handoff_identity_agrees(
    const ReadyBufferInfo &info, uint64_t buffer_key, uint32_t buffer_count, uint32_t buffer_seq,
    const char **reason_out
) {
    // The caller reports a missing descriptor identity separately.
    if (info.recording_key == 0) return true;
    if (info.recording_key != buffer_key) {
        *reason_out = "entry and buffer name different runs";
        return false;
    }
    if (info.buffer_seq != buffer_seq) {
        *reason_out = "entry and buffer carry different sequence numbers";
        return false;
    }
    if (info.record_count != buffer_count) {
        *reason_out = "entry and buffer carry different record counts";
        return false;
    }
    return true;
}

bool ChipSwimlaneCollector::read_buffer_identity(
    const ReadyBufferInfo &info, uint64_t *key_out, uint32_t *count_out, uint32_t *capacity_out,
    uint32_t *local_seq_out, uint64_t *execution_sequence_out
) const {
    if (info.host_buffer_ptr == nullptr) return false;
    rmb();
    switch (info.type) {
    case ProfBufferType::AICPU_TASK: {
        auto *b = reinterpret_cast<ChipSwimlaneAicpuTaskBuffer *>(info.host_buffer_ptr);
        *key_out = b->recording_key;
        *count_out = b->count;
        *capacity_out = PLATFORM_PROF_BUFFER_SIZE;
        if (local_seq_out != nullptr) *local_seq_out = b->local_seq;
        if (execution_sequence_out != nullptr) *execution_sequence_out = b->execution_sequence;
        return true;
    }
    case ProfBufferType::AICORE_TASK: {
        auto *b = reinterpret_cast<ChipSwimlaneAicoreTaskBuffer *>(info.host_buffer_ptr);
        *key_out = b->recording_key;
        *count_out = b->count;
        *capacity_out = PLATFORM_AICORE_BUFFER_SIZE;
        if (local_seq_out != nullptr) *local_seq_out = b->local_seq;
        if (execution_sequence_out != nullptr) *execution_sequence_out = b->execution_sequence;
        return true;
    }
    case ProfBufferType::AICPU_SCHED_PHASE: {
        auto *b = reinterpret_cast<ChipSwimlaneAicpuSchedPhaseBuffer *>(info.host_buffer_ptr);
        *key_out = b->recording_key;
        *count_out = b->count;
        *capacity_out = PLATFORM_PHASE_RECORDS_PER_THREAD;
        if (local_seq_out != nullptr) *local_seq_out = b->local_seq;
        if (execution_sequence_out != nullptr) *execution_sequence_out = b->execution_sequence;
        return true;
    }
    case ProfBufferType::AICPU_ORCH_PHASE: {
        auto *b = reinterpret_cast<ChipSwimlaneAicpuOrchPhaseBuffer *>(info.host_buffer_ptr);
        *key_out = b->recording_key;
        *count_out = b->count;
        *capacity_out = PLATFORM_PHASE_RECORDS_PER_THREAD;
        if (local_seq_out != nullptr) *local_seq_out = b->local_seq;
        if (execution_sequence_out != nullptr) *execution_sequence_out = b->execution_sequence;
        return true;
    }
    }
    return false;
}

// Transport observation and run-owned receipt, before any copy decision.
//
// Order matters twice. Every buffer the poll loop hands over is counted
// globally before its kind selects a class, so a kind outside the four is
// still a buffer this collector was handed rather than a silent return. Within
// a class, `observed` is bumped before anything is checked, so a buffer the
// host declines for any reason is still accounted somewhere. Validation then
// decides whether this run's producer may also count it as received — an
// invalid index must never be used to address a per-producer figure, and a
// foreign recording must never discharge this run's handoff.
//
// This is not the whole transport boundary and does not claim to be.
// `ChipSwimlaneModule::resolve_entry` validates each ready entry's kind and
// index before delivery and retires the ones that fail, so those never arrive
// here; `drain_dropped_buffers()` is their tally and reconcile captures it into
// the report as `transport_retired_buffers`. What is counted here is what was
// presented to the collector.
bool ChipSwimlaneCollector::note_buffer_observed(
    const ReadyBufferInfo &info, int collector_shard, size_t slot, uint64_t expected_key
) {
    const size_t shard = normalize_collector_shard(collector_shard);
    if (shard >= store(slot).counters.size()) return false;
    CollectorShardCounters &counters = store(slot).counters[shard];
    counters.buffers_presented++;

    const size_t klass = static_cast<size_t>(info.type);
    if (klass >= kProducerClasses) {
        counters.unroutable_buffers++;
        return false;
    }
    HandoffReceipt &r = counters.receipt[klass];
    r.observed_buffers++;

    uint64_t buffer_key = 0;
    uint32_t raw_count = 0;
    uint32_t capacity = 0;
    if (!read_buffer_identity(info, &buffer_key, &raw_count, &capacity)) {
        r.invalid_index_buffers++;
        return false;
    }
    if (!producer_index_in_range(info.type, info.index)) {
        r.invalid_index_buffers++;
        if (info.type == ProfBufferType::AICORE_TASK) counters.aicore_skipped_bad_core += raw_count;
        return false;
    }
    if (expected_key == 0 || buffer_key != expected_key) {
        r.foreign_recording_buffers++;
        if (info.type == ProfBufferType::AICORE_TASK) counters.aicore_foreign_identity += raw_count;
        // An unarmed collector can inspect raw rows. A known owner must
        // never export another recording's rows as its own.
        return expected_key == 0;
    }
    r.received_buffers++;
    if (raw_count > capacity) {
        r.malformed_count_buffers++;
    } else {
        r.received_records += raw_count;
    }
    return true;
}

/**
 * Charge one retired hand-off to the run that produced it.
 *
 * Three populations, kept apart because they answer different questions:
 *
 *  - a descriptor that validated and named an open run: the loss is that run's,
 *    with the record count the producer published.
 *  - a descriptor that validated but named no open run -- a zero key, a recording
 *    this collector never admitted, or one whose run has already sealed. The
 *    identity cannot be acted on, so it is reported and charged to nobody.
 *  - a descriptor that did not validate at all: nothing in it is trustworthy.
 *
 * Only the first is attribution. The other two make the collector's output
 * incomplete rather than making some run's loss figure larger, which is the
 * distinction a scalar consumed at a run boundary cannot express.
 */
/**
 * Charge one retired hand-off to the run that produced it.
 *
 * The identity check, the authority check and both additions happen under the
 * bucket's `loss_mu`, which `run_begin`, the close and `release_run_slot` also
 * hold while they install, seal or retire the same fields. That is what makes
 * the charge atomic with respect to reuse, sealing and release; nothing here
 * repairs a charge afterwards, because no charge can land on the wrong run in
 * the first place.
 *
 * Nothing fallible runs under the lock: the reporting below happens after it is
 * released.
 */
void ChipSwimlaneCollector::on_handoff_retired(const profiling_common::RetiredHandoff<ChipSwimlaneModule> &retired) {
    if (!retired.identified) {
        // Logged here whether or not it becomes sticky: this branch and the
        // zero-key one below are the two that return without reaching an
        // existing log line, and a loss observed in the final drain has no
        // other way to be seen -- the flush that would have reported it has
        // already returned by then.
        LOG_ERROR(
            "ChipSwimlane: a ready entry failed to validate; the records it named are lost and belong to no known run"
        );
        if (charge_unattributable_handoff()) {
            run_errors_.record_fatal(
                "a ready entry failed to validate, so the records it named are lost with no run to charge them to"
            );
        }
        return;
    }

    const uint64_t recording_key = retired.info.recording_key;
    bool charged = false;
    bool sealed_owner = false;
    bool execution_receipt_refused = false;
    bool late = false;
    if (auto hook = pre_charge_hook()) (*hook)();
    if (recording_key != 0 && retained_ready_.load(std::memory_order_acquire)) {
        for (size_t i = 0; i < active_epoch_limit_; i++) {
            RecordingBucket &bucket = retained_runs_[i];
            std::scoped_lock lk(bucket.loss_mu);
            // Generation and authority are read as one pair: a slot that has
            // been released holds no run, so its stale identity may not be
            // matched even by the recording that once owned it.
            if (bucket.loss_state == LossState::Free || bucket.loss_key != recording_key) continue;
            if (bucket.loss_state == LossState::Sealed) {
                sealed_owner = true;
                break;
            }
            saturating_add(bucket.transport_retired, 1);
            saturating_add(bucket.transport_retired_records, retired.info.record_count);
            if (bucket.device_execution_ends) {
                auto *receipt = get_execution_receipt(i, retired.info.execution_sequence, &late);
                if (receipt == nullptr) {
                    execution_receipt_refused = true;
                } else {
                    saturating_add(receipt->retired_buffers, 1);
                    saturating_add(receipt->retired_records, retired.info.record_count);
                }
            }
            charged = true;
            break;
        }
    }
    if (late) {
        run_errors_.record(
            recording_key, simpler::dfx::runs::Verdict::WriteFailed, "late retirement after execution END"
        );
    } else if (execution_receipt_refused) {
        publish_fatal("failed to retain an execution handoff receipt");
    }
    if (charged) {
        LOG_ERROR(
            "ChipSwimlane: run %llu lost a handed-over buffer of %u record(s) in transport",
            static_cast<unsigned long long>(recording_key), retired.info.record_count
        );
        return;
    }

    if (recording_key == 0) {
        LOG_ERROR(
            "ChipSwimlane: a retired ready entry of %u record(s) carried no run identity", retired.info.record_count
        );
        if (charge_unattributable_handoff()) {
            run_errors_.record_fatal(
                "a retired ready entry carried no run identity, so its records belong to no known run"
            );
        }
        return;
    }
    LOG_ERROR(
        "ChipSwimlane: run %llu lost a handed-over buffer of %u record(s) that this collector can no longer charge",
        static_cast<unsigned long long>(recording_key), retired.info.record_count
    );
    if (!charge_unattributable_handoff()) return;
    const char *why;
    if (sealed_owner) {
        why = "a retired ready entry named a run already sealed; its published artifact understates its loss";
    } else if (run_is_tombstoned(recording_key)) {
        // Covers both ways a run finishes: a sealed run whose slot has since
        // been released, and one withdrawn before it ever launched. A tombstone
        // sharpens the message; it never exempts the receipt, because a named
        // recording does not establish that a retained run owned the records.
        why = "a retired ready entry named a run this collector has already finished; its records are outside that "
              "run's accounting";
    } else {
        why = "a retired ready entry named a run this collector does not hold; its records are unattributed";
    }
    run_errors_.record_fatal(why);
}

bool ChipSwimlaneCollector::charge_unattributable_handoff() {
    {
        std::scoped_lock lk(retained_mu_);
        if (!ever_retained_.load(std::memory_order_relaxed)) {
            // Counted under the lock the first activation also holds, so this
            // increment is either erased by that activation's clear or is not
            // yet visible to it -- never half of each.
            unattributable_handoffs_.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
    }
    // Past the boundary the counter is permanent, so it needs no lock; the lock
    // above was only ever about agreeing with the activation.
    unattributable_handoffs_.fetch_add(1, std::memory_order_relaxed);
    return true;
}

ChipSwimlaneCollector::ExecutionReceipt *
ChipSwimlaneCollector::get_execution_receipt(size_t slot, uint64_t sequence, bool *late) {
    RecordingBucket &bucket = retained_runs_[slot];
    if (sequence == 0) return nullptr;
    if (sequence <= bucket.last_published_sequence) {
        if (late) *late = true;
        return nullptr;
    }
    if (auto found = bucket.executions.find(sequence); found != bucket.executions.end()) return &found->second;
    if (!bucket.recorded_window && !bucket.executions.empty()) return nullptr;
    // A Program owns one prepaid receipt. Recorded windows pay per live execution.
    size_t charge = 0;
    if (bucket.recorded_window) {
        const size_t streams = 2 * (static_cast<size_t>(num_aicore_) + PLATFORM_MAX_AICPU_THREADS);
        charge =
            kReceiptBytes + retained_run_fixed_bytes() + streams * sizeof(std::vector<ChipSwimlaneAicoreTaskRecord>);
        if (!host_budget_.charge(charge)) return nullptr;
    }
    try {
        std::unique_ptr<RunExport> live;
        if (bucket.recorded_window) {
            live = std::make_unique<RunExport>();
            live->perf_records.resize(num_aicore_);
            live->aicore_records.resize(num_aicore_);
            live->sched_phase_records.resize(PLATFORM_MAX_AICPU_THREADS);
            live->orch_phase_records.resize(PLATFORM_MAX_AICPU_THREADS);
        }
        auto &receipt = bucket.executions.try_emplace(sequence).first->second;
        receipt.live = std::move(live);
        receipt.charged_bytes = charge;
        if (charge != 0) bucket.charged_bytes.fetch_add(charge, std::memory_order_acq_rel);
        return &receipt;
    } catch (...) {
        if (charge != 0) host_budget_.credit(charge);
        return nullptr;
    }
}

bool ChipSwimlaneCollector::accept_execution_end(const DfxExecutionEndRecord &record) {
    const int index = find_run_slot(record.recording_key);
    if (index < 0) return false;
    const size_t slot = static_cast<size_t>(index);
    RecordingBucket &bucket = retained_runs_[slot];
    std::lock_guard<std::mutex> lock(bucket.loss_mu);
    if (bucket.recorded_window || !bucket.device_execution_ends || bucket.loss_key != record.recording_key ||
        bucket.loss_state != LossState::Open) {
        return false;
    }
    auto *receipt = get_execution_receipt(slot, record.execution_sequence);
    if (receipt == nullptr) return false;
    if (receipt->end.has_value()) return receipt->end->execution_sequence == record.execution_sequence;
    receipt->end = record;
    return true;
}

void ChipSwimlaneCollector::collect_execution_rows(
    size_t slot, ExecutionReceipt &receipt, const ReadyBufferInfo &info, uint32_t count
) {
    auto append = [&](const auto *buffer, auto &streams, uint64_t &kept) {
        if (info.index >= streams.size()) return;
        auto &rows = streams[info.index];
        if (!reserve_run_records(rows, count, slot, &receipt)) return;
        for (uint32_t i = 0; i < count; ++i) {
            const auto &row = buffer->records[i];
            if constexpr (std::is_same_v<std::decay_t<decltype(row)>, ChipSwimlaneAicoreTaskRecord>) {
                if (row.start_time == 0) continue;  // An unwritten AICore slot.
            }
            rows.push_back(row);
            ++kept;
        }
    };
    RunExport &data = *receipt.live;
    switch (info.type) {
    case ProfBufferType::AICPU_TASK:
        append(
            reinterpret_cast<const ChipSwimlaneAicpuTaskBuffer *>(info.host_buffer_ptr), data.perf_records,
            data.total_perf_collected
        );
        break;
    case ProfBufferType::AICPU_SCHED_PHASE:
        append(
            reinterpret_cast<const ChipSwimlaneAicpuSchedPhaseBuffer *>(info.host_buffer_ptr), data.sched_phase_records,
            data.total_sched_phase_collected
        );
        break;
    case ProfBufferType::AICPU_ORCH_PHASE:
        append(
            reinterpret_cast<const ChipSwimlaneAicpuOrchPhaseBuffer *>(info.host_buffer_ptr), data.orch_phase_records,
            data.total_orch_phase_collected
        );
        break;
    case ProfBufferType::AICORE_TASK:
        append(
            reinterpret_cast<const ChipSwimlaneAicoreTaskBuffer *>(info.host_buffer_ptr), data.aicore_records,
            data.total_aicore_collected
        );
        break;
    }
}

void ChipSwimlaneCollector::on_buffer_collected(const ReadyBufferInfo &info, int collector_shard) {
    size_t slot = 0;
    uint64_t expected_key;
    bool retain = true;
    if (retained_ready_.load(std::memory_order_acquire)) {
        // Route by the identity the producer stamped on the buffer, using only
        // this shard's private view of the recording table. A buffer whose recording is
        // not in that view belongs to a sealed run or to none, and either way it
        // is counted and dropped — never appended, and never able to reopen a
        // slot the writer has already moved.
        uint64_t buffer_key = 0;
        uint32_t raw_count = 0;
        uint32_t capacity = 0;
        const size_t shard = normalize_collector_shard(collector_shard);
        uint32_t buffer_seq = 0;
        uint64_t execution_sequence = 0;
        if (shard >= shard_views_.size() ||
            !read_buffer_identity(info, &buffer_key, &raw_count, &capacity, &buffer_seq, &execution_sequence)) {
            no_run_slot_.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        // The descriptor and the payload each carry this hand-off's identity,
        // written by the same producer while it still owned the buffer. They
        // must agree. A disagreement means the hand-off or the buffer's reuse
        // went wrong somewhere between them, and silently preferring either
        // side would publish one run's records under the other's name — so the
        // records are declined and the collector's completeness is marked
        // instead. The descriptor's recording is only compared, never substituted:
        // routing stays on the payload, which is the side the record vectors
        // are appended from.
        if (info.recording_key == 0) {
            // Placed by the payload alone, so a payload that lies cannot be
            // contradicted. Recorded as a property of the transport and
            // published on every artifact this collector writes -- not as a
            // flush failure: the records did arrive, and a producer that
            // declares no supported schema is a deployment fact rather than a
            // run's error. The log fires once; the artifact field is permanent.
            if (!unverified_handoff_reported_.exchange(true, std::memory_order_relaxed)) {
                LOG_ERROR(
                    "ChipSwimlane: no hand-off identity on this transport; records are placed by payload alone and "
                    "cannot be cross-checked"
                );
            }
        }
        const char *disagreement = nullptr;
        const bool identity_agrees = handoff_identity_agrees(info, buffer_key, raw_count, buffer_seq, &disagreement);
        if (!identity_agrees || info.execution_sequence != execution_sequence) {
            if (disagreement == nullptr) disagreement = "entry and buffer name different executions";
            LOG_ERROR(
                "ChipSwimlane: handoff identity mismatch (%s): entry key=%llu seq=%u count=%u, buffer key=%llu seq=%u "
                "count=%u",
                disagreement, static_cast<unsigned long long>(info.recording_key), info.buffer_seq, info.record_count,
                static_cast<unsigned long long>(buffer_key), buffer_seq, raw_count
            );
            // The transport validated the ready descriptor before delivery.
            // Its execution END counts this handoff even if the payload has
            // been overwritten, just as for an unreadable buffer.
            const int owner = shard_views_[shard].slot_for(info.recording_key, &retain);
            if (owner >= 0 && retained_runs_[static_cast<size_t>(owner)].recorded_window &&
                simpler::dfx::ExecutionService::is_recording_key(info.recording_key) && info.execution_sequence != 0) {
                on_handoff_retired({true, info});
                return;
            }
            if (charge_unattributable_handoff()) {
                run_errors_.record_fatal(
                    "a ready entry and its buffer disagreed about the hand-off; it is not delivered"
                );
            }
            return;
        }
        const int resolved = shard_views_[shard].slot_for(buffer_key, &retain);
        if (resolved < 0) {
            if (run_is_tombstoned(buffer_key)) {
                late_after_seal_.fetch_add(1, std::memory_order_relaxed);
            } else {
                unknown_recording_.fetch_add(1, std::memory_order_relaxed);
            }
            return;
        }
        slot = static_cast<size_t>(resolved);
        expected_key = buffer_key;
        bool execution_receipt_refused = false;
        bool late = false;
        if (execution_sequence != 0 || execution_end_windows_.load(std::memory_order_relaxed) != 0) {
            RecordingBucket &bucket = retained_runs_[slot];
            std::lock_guard<std::mutex> lock(bucket.loss_mu);
            if (bucket.device_execution_ends) {
                const size_t kind = static_cast<size_t>(info.type);
                auto *receipt = kind < kProducerClasses && info.recording_key != 0 ?
                                    get_execution_receipt(slot, execution_sequence, &late) :
                                    nullptr;
                if (receipt == nullptr) {
                    execution_receipt_refused = true;
                } else {
                    saturating_add(receipt->received_buffers[kind], 1);
                    saturating_add(receipt->received_records[kind], raw_count);
                    if (receipt->live) {
                        // The writer tests the receipt under the same lock, so
                        // it cannot detach until the final copy has completed.
                        collect_execution_rows(slot, *receipt, info, std::min(raw_count, capacity));
                        return;
                    }
                }
            }
        }
        if (late) {
            run_errors_.record(buffer_key, simpler::dfx::runs::Verdict::WriteFailed, "late buffer after execution END");
            return;
        }
        if (execution_receipt_refused) {
            publish_fatal("failed to retain an execution handoff receipt");
            return;
        }
    } else {
        expected_key = armed_recording_key_;
    }

    if (!note_buffer_observed(info, collector_shard, slot, expected_key)) return;
    // A budget refusal declines the records, never the transport: the buffer is
    // still received, still counted and still recycled by the caller.
    if (!retain) return;
    switch (info.type) {
    case ProfBufferType::AICPU_TASK:
        copy_perf_buffer(info, collector_shard, slot);
        break;
    case ProfBufferType::AICPU_SCHED_PHASE:
        copy_sched_phase_buffer(info, collector_shard, slot);
        break;
    case ProfBufferType::AICPU_ORCH_PHASE:
        copy_orch_phase_buffer(info, collector_shard, slot);
        break;
    case ProfBufferType::AICORE_TASK:
        copy_aicore_buffer(info, collector_shard, slot, expected_key != 0);
        break;
    }
}

// ---------------------------------------------------------------------------
// reconcile_counters / read_phase_header_metadata
// ---------------------------------------------------------------------------
//
// Host never recovers records from device-side current_buf_ptr. Device flush is
// the only data path: a flush failure bumps dropped_record_count and zeroes the
// buffer's count, but the buffer stays the pool's — AICPU consumes the free
// queue and never produces into it, so reuse by the next run's init is its only
// return. Host's job here is purely accounting + sanity check.

void ChipSwimlaneCollector::reconcile_counters() {
    if (shm_host_ == nullptr) {
        return;
    }
    // Captured before the report, which consumes the counter. A buffer the
    // drain path retired never reached `on_buffer_collected`, so it is in
    // neither the per-class receipts nor the presented tally, and the handoff
    // report carries it as its own layer.
    transport_retired_buffers_ = drain_dropped_buffers();
    report_drain_drops();
    merge_collector_shards();

    // Refresh the pool states (current_buf_ptr + total/dropped counters) from
    // device before the sanity loop so leftovers reflect post-stop() device
    // state. Per-buffer contents are pulled individually inside reconcile_one —
    // an un-flushed active buffer was never enqueued, so the mgmt loop's
    // process_entry never copied its contents into the shadow.
    //
    // `mirror_ok` records whether these bytes actually arrived. The existing
    // reconcile logging is unchanged by a failure — it reports whatever the
    // shadow holds, as it always has — but the terminal-snapshot comparison
    // refuses to call a stale mirror agreement.
    live_counters_.mirror_ok = true;
    if (manager_.shared_mem_dev() != nullptr && shm_size_ > 0) {
        int mirror_rc = profiling_copy_from_device(shm_host_, manager_.shared_mem_dev(), shm_size_);
        if (mirror_rc != 0) {
            live_counters_.mirror_ok = false;
            LOG_WARN("ChipSwimlane reconcile: shared-memory mirror refresh failed (rc=%d)", mirror_rc);
        }
    }
    rmb();

    // Two-bucket invariant (post-AICore-as-producer): every commit attempt
    // bumps total_record_count; capacity-driven drops (no free buffer /
    // queue full / flush failure) bump dropped_record_count.
    //   silent_loss = device_total - (collected + dropped)
    // and any non-zero silent loss flags an unaccounted gap on top of the
    // already-classified dropped losses.
    //
    // Sanity sub-check: after stop(), a retained buffer must hold no records.
    // Two outcomes leave `current_buf_ptr` set, and both are legitimate: a run
    // with nothing to publish, and one whose enqueue failed (which charges
    // `dropped` and zeroes `count` first). Either way the count is 0 and the
    // next run's init reuses the buffer in place. A non-zero pointer with a
    // non-zero count is the bug: those records were neither delivered nor
    // charged to `dropped`.
    //
    // This check covers the PERF and PHASE pools. The AICore task pool is not
    // reconciled here at all, so it says nothing about that pool either way.
    // `live_out` is non-null only for the PERF class, whose device sums the
    // terminal-snapshot comparison reads back. Set at the point the sums are
    // complete, before the early return below can skip the logging.
    auto reconcile_one = [&](const char *kind, const char *unit_name, int unit_count, auto get_state,
                             auto read_buf_count, size_t buf_size, uint64_t collected, bool optional,
                             LiveTaskCounters *live_out) {
        int leftover_active = 0;
        for (int i = 0; i < unit_count; i++) {
            ChipSwimlaneAicpuTaskPool *state = get_state(i);
            uint64_t buf_ptr = state->head.current_buf_ptr;
            if (buf_ptr == 0) continue;
            void *host_ptr = manager_.resolve_host_ptr(reinterpret_cast<void *>(buf_ptr));
            if (host_ptr == nullptr) continue;
            // This buffer was never enqueued (it's the still-active head), so
            // process_entry never pulled its contents into the shadow. Refresh
            // it from device before reading count.
            profiling_copy_from_device(host_ptr, reinterpret_cast<void *>(buf_ptr), buf_size);
            uint32_t count = read_buf_count(host_ptr);
            if (count == 0) continue;
            LOG_ERROR(
                "ChipSwimlane reconcile: %s %d has un-flushed %s buffer (current_buf_ptr=0x%lx, count=%u) "
                "after stop() — device flush failed",
                unit_name, i, kind, static_cast<unsigned long>(buf_ptr), count
            );
            leftover_active++;
        }

        uint64_t total_device = 0;
        uint64_t dropped_device = 0;
        for (int i = 0; i < unit_count; i++) {
            ChipSwimlaneAicpuTaskPool *state = get_state(i);
            total_device += state->head.total_record_count;
            dropped_device += state->head.dropped_record_count;
        }
        if (live_out != nullptr) {
            live_out->aicpu_task_total = total_device;
            live_out->aicpu_task_dropped = dropped_device;
            live_out->live_ok = true;
        }

        // PHASE counters are populated only by runtimes that actually emit
        // phase records; skip the comparison entirely when nothing happened.
        if (optional && total_device == 0 && collected == 0 && dropped_device == 0) {
            return;
        }

        if (dropped_device > 0) {
            LOG_WARN(
                "ChipSwimlane reconcile: %lu %s records dropped on device side.",
                static_cast<unsigned long>(dropped_device), kind
            );
        }
        uint64_t accounted = collected + dropped_device;
        if (accounted != total_device) {
            LOG_WARN(
                "ChipSwimlane reconcile: %s count mismatch (collected=%lu + dropped=%lu != "
                "device_total=%lu, silent_loss=%ld)",
                kind, static_cast<unsigned long>(collected), static_cast<unsigned long>(dropped_device),
                static_cast<unsigned long>(total_device), static_cast<long>(total_device) - static_cast<long>(accounted)
            );
        } else {
            LOG_INFO(
                "ChipSwimlane reconcile: %s counts match (collected=%lu, dropped=%lu, device_total=%lu)", kind,
                static_cast<unsigned long>(collected), static_cast<unsigned long>(dropped_device),
                static_cast<unsigned long>(total_device)
            );
        }

        if (leftover_active > 0) {
            LOG_ERROR(
                "ChipSwimlane reconcile: %d %s(s) had un-cleared %s current_buf_ptr — see prior errors",
                leftover_active, unit_name, kind
            );
        }
    };

    reconcile_one(
        "PERF", "core", num_aicore_,
        [this](int core_index) {
            return get_perf_buffer_state(shm_host_, core_index);
        },
        [](void *host_ptr) {
            return reinterpret_cast<ChipSwimlaneAicpuTaskBuffer *>(host_ptr)->count;
        },
        sizeof(ChipSwimlaneAicpuTaskBuffer), total_perf_collected_, /*optional=*/false, &live_counters_
    );

    reconcile_one(
        "SCHED_PHASE", "thread", PLATFORM_MAX_AICPU_THREADS,
        [this](int thread_index) {
            return get_sched_phase_buffer_state(shm_host_, thread_index);
        },
        [](void *host_ptr) {
            return reinterpret_cast<ChipSwimlaneAicpuSchedPhaseBuffer *>(host_ptr)->count;
        },
        sizeof(ChipSwimlaneAicpuSchedPhaseBuffer), total_sched_phase_collected_, /*optional=*/true, nullptr
    );

    reconcile_one(
        "ORCH_PHASE", "thread", PLATFORM_MAX_AICPU_THREADS,
        [this](int thread_index) {
            return get_orch_phase_buffer_state(shm_host_, thread_index);
        },
        [](void *host_ptr) {
            return reinterpret_cast<ChipSwimlaneAicpuOrchPhaseBuffer *>(host_ptr)->count;
        },
        sizeof(ChipSwimlaneAicpuOrchPhaseBuffer), total_orch_phase_collected_, /*optional=*/true, nullptr
    );

    reconcile_aicore_counters();
}

// The AICore pool has no `reconcile_one` form: that helper's leftover check
// reads the active buffer's settled `count` through a per-buffer
// `profiling_copy_from_device`, and the AICore active buffer has no such count
// — `live_record_count` is the device's running tally, settled into `dropped`
// or `published` by `take_aicore_live_count` at rotation or flush. This
// reconciles from the mirror the caller already refreshed and adds no transfer.
//
//   device_total   — the pool's `total_record_count`, one per dispatch
//   device_dropped — the pool's `dropped_record_count`
//   host_collected — records carrying THIS run's identity that the host accepted
//
// `host_collected` is not "records the device handed over". Slots the host
// declines (unwritten, over-capacity, unowned core, unowned shard) are counted
// separately, and records carrying another run's identity are counted apart
// from both: folding either into `device_dropped` would relabel it as a
// device-side loss, and folding a foreign record into `host_skipped` would let
// it balance away as though this run had accounted for it.
void ChipSwimlaneCollector::reconcile_aicore_counters() {
    if (shm_host_ == nullptr) return;

    // Without a trustworthy mirror the device figures are last run's or
    // uninitialised, and a comparison against them establishes nothing.
    if (!live_counters_.mirror_ok) {
        LOG_INFO("ChipSwimlane reconcile: AICORE accounting unknown — the device mirror did not refresh this run");
        aicore_accounting_.known = false;
        return;
    }

    uint64_t total_device = 0;
    uint64_t dropped_device = 0;
    for (int i = 0; i < num_aicore_; i++) {
        const ChipSwimlaneAicoreTaskPool *state = get_aicore_buffer_state(shm_host_, i);
        total_device += state->head.total_record_count;
        dropped_device += state->head.dropped_record_count;
    }

    const uint64_t host_skipped = aicore_skipped_unwritten_ + aicore_skipped_overflow_ + aicore_skipped_bad_core_;
    aicore_accounting_.known = true;
    // An expected identity has to exist before a population can be said to
    // match it. With none, `identity_ok` is false however few records
    // arrived — zero records under no expected identity is unknown, not a
    // clean run.
    aicore_accounting_.identity_ok = armed_recording_key_ != 0 && aicore_foreign_identity_ == 0;
    aicore_accounting_.device_total = total_device;
    aicore_accounting_.device_dropped = dropped_device;
    aicore_accounting_.host_collected = total_aicore_collected_;
    aicore_accounting_.host_skipped = host_skipped;
    aicore_accounting_.foreign_identity = aicore_foreign_identity_;

    if (armed_recording_key_ == 0) {
        // No expected identity: nothing here can be attributed to a run, so the
        // figures are recorded but carry no verdict.
        LOG_WARN(
            "ChipSwimlane reconcile: AICORE accounting has no expected run identity — "
            "not evidence about any run (collected=%lu, device_total=%lu)",
            static_cast<unsigned long>(total_aicore_collected_), static_cast<unsigned long>(total_device)
        );
        return;
    }

    if (total_device == 0 && total_aicore_collected_ == 0 && dropped_device == 0 && host_skipped == 0 &&
        aicore_foreign_identity_ == 0) {
        return;  // nothing happened on this pool; say nothing
    }

    if (aicore_foreign_identity_ > 0) {
        // A record produced under another run reached this host. The
        // conservation figures cover only records carrying this run's identity,
        // so they cannot establish that this run balanced — whatever they sum to.
        LOG_ERROR(
            "ChipSwimlane reconcile: %lu AICORE record(s) carried an identity other than this run's "
            "(expected recording=%lu) — AICORE accounting is not evidence about this run",
            static_cast<unsigned long>(aicore_foreign_identity_), static_cast<unsigned long>(armed_recording_key_)
        );
    }

    if (dropped_device > 0) {
        LOG_WARN(
            "ChipSwimlane reconcile: %lu AICORE records dropped on device side.",
            static_cast<unsigned long>(dropped_device)
        );
    }
    if (host_skipped > 0) {
        // Host-side, and reported as such: these were delivered and then
        // declined here, so they are not device drops.
        LOG_WARN(
            "ChipSwimlane reconcile: host declined %lu AICORE record slot(s) "
            "(unwritten=%lu over-capacity=%lu bad-core=%lu)",
            static_cast<unsigned long>(host_skipped), static_cast<unsigned long>(aicore_skipped_unwritten_),
            static_cast<unsigned long>(aicore_skipped_overflow_), static_cast<unsigned long>(aicore_skipped_bad_core_)
        );
    }

    const uint64_t accounted = total_aicore_collected_ + dropped_device + host_skipped;
    if (!aicore_accounting_.identity_ok) {
        // Neither a match nor a mismatch: with part of the population excluded
        // on identity grounds, neither verdict would be about this run.
        LOG_WARN(
            "ChipSwimlane reconcile: AICORE conservation not evaluated (collected=%lu, dropped=%lu, "
            "host_skipped=%lu, foreign=%lu, device_total=%lu)",
            static_cast<unsigned long>(total_aicore_collected_), static_cast<unsigned long>(dropped_device),
            static_cast<unsigned long>(host_skipped), static_cast<unsigned long>(aicore_foreign_identity_),
            static_cast<unsigned long>(total_device)
        );
    } else if (accounted != total_device) {
        LOG_WARN(
            "ChipSwimlane reconcile: AICORE count mismatch (collected=%lu + dropped=%lu + host_skipped=%lu != "
            "device_total=%lu, silent_loss=%ld)",
            static_cast<unsigned long>(total_aicore_collected_), static_cast<unsigned long>(dropped_device),
            static_cast<unsigned long>(host_skipped), static_cast<unsigned long>(total_device),
            static_cast<long>(total_device) - static_cast<long>(accounted)
        );
    } else {
        LOG_INFO(
            "ChipSwimlane reconcile: AICORE counts match (collected=%lu, dropped=%lu, host_skipped=%lu, "
            "device_total=%lu)",
            static_cast<unsigned long>(total_aicore_collected_), static_cast<unsigned long>(dropped_device),
            static_cast<unsigned long>(host_skipped), static_cast<unsigned long>(total_device)
        );
    }
}

// ---------------------------------------------------------------------------
// Retained per-run terminal snapshots
// ---------------------------------------------------------------------------
//
// The producer's own init zeroes every pool head before it starts recording, so
// a run's record totals do not survive into its successor. A producer's last
// flush copies its settled total/dropped into this run's bank, which the host
// arms per run from the run's actual pipeline slot and reads back only after
// that run's completion has been established. The bank is retained storage:
// nothing clears it between runs, so the previous occupant's snapshot stays
// readable until this run's producers overwrite their own entries.

int ChipSwimlaneCollector::acquire_run_terminal_bank(uint64_t recording_key) {
    if (recording_key == 0) return -1;
    for (int bank = 0; bank < PLATFORM_RUN_TERMINAL_BANKS; ++bank) {
        if (bank_key_[bank] == recording_key) return bank;
    }
    for (int bank = 0; bank < PLATFORM_RUN_TERMINAL_BANKS; ++bank) {
        if (bank_key_[bank] == 0 && !bank_quarantined_[bank]) {
            bank_key_[bank] = recording_key;
            return bank;
        }
    }
    return -1;
}

void ChipSwimlaneCollector::quarantine_run_terminal_bank(uint64_t recording_key) {
    if (recording_key == 0) return;
    for (int bank = 0; bank < PLATFORM_RUN_TERMINAL_BANKS; ++bank) {
        if (bank_key_[bank] != recording_key) continue;
        bank_quarantined_[bank] = true;
        bank_key_[bank] = 0;
        LOG_WARN(
            "ChipSwimlane terminal: bank %d is withdrawn — recording %lu could not prove its device work finished, so "
            "a "
            "producer may still be writing into it",
            bank, static_cast<unsigned long>(recording_key)
        );
    }
}

int ChipSwimlaneCollector::quarantined_run_terminal_banks() const {
    int withdrawn = 0;
    for (int bank = 0; bank < PLATFORM_RUN_TERMINAL_BANKS; ++bank) {
        if (bank_quarantined_[bank]) ++withdrawn;
    }
    return withdrawn;
}

int ChipSwimlaneCollector::run_terminal_bank_of(uint64_t recording_key) const {
    if (recording_key == 0) return -1;
    for (int bank = 0; bank < PLATFORM_RUN_TERMINAL_BANKS; ++bank) {
        if (bank_key_[bank] == recording_key) return bank;
    }
    return -1;
}

bool ChipSwimlaneCollector::can_take_run_terminal_bank(uint64_t recording_key) const {
    return recording_key != 0 && (run_terminal_bank_of(recording_key) >= 0 || has_free_run_terminal_bank());
}

bool ChipSwimlaneCollector::has_free_run_terminal_bank() const {
    for (int bank = 0; bank < PLATFORM_RUN_TERMINAL_BANKS; ++bank) {
        if (bank_key_[bank] == 0 && !bank_quarantined_[bank]) return true;
    }
    return false;
}

void ChipSwimlaneCollector::release_run_terminal_bank(uint64_t recording_key) {
    if (recording_key == 0) return;
    for (int bank = 0; bank < PLATFORM_RUN_TERMINAL_BANKS; ++bank) {
        if (bank_key_[bank] == recording_key) bank_key_[bank] = 0;
    }
}

void ChipSwimlaneCollector::discard_run_terminal_bank(uint64_t recording_key) {
    if (recording_key == 0) return;
    for (int bank = 0; bank < PLATFORM_RUN_TERMINAL_BANKS; ++bank) {
        if (bank_key_[bank] != recording_key) continue;
        bank_key_[bank] = 0;
        LOG_INFO(
            "ChipSwimlane terminal: bank %d returns unread — recording %lu failed with every producer proved stopped, "
            "so "
            "its entries are discarded rather than withdrawn",
            bank, static_cast<unsigned long>(recording_key)
        );
    }
}

void *ChipSwimlaneCollector::arm_run_terminal_bank(uint32_t bank_index, uint64_t recording_key) {
    // Any outcome other than a successful arm leaves this collector with no
    // expected identity. Keeping the previous run's would make the next run's
    // records look like they matched, and would make an unarmed collector claim
    // an identity it was never given.
    armed_recording_key_ = 0;
    if (shm_host_ == nullptr || perf_shared_mem_dev_ == nullptr) return nullptr;
    if (bank_index >= static_cast<uint32_t>(PLATFORM_RUN_TERMINAL_BANKS)) {
        LOG_ERROR(
            "ChipSwimlane terminal: bank %u exceeds the %d retained banks — no snapshot armed", bank_index,
            PLATFORM_RUN_TERMINAL_BANKS
        );
        return nullptr;
    }
    // Zero is the entries' "no snapshot" state, so it cannot also be a run's
    // identity; a run without one publishes no bank rather than claiming this
    // one.
    if (recording_key == 0) return nullptr;

    // The run this collector is arming for. On the default path it is also the
    // identity each arriving record's stamp is compared against, so a record
    // produced under another run cannot count toward this one's accounting.
    // Arming precedes `begin_run` in every runner, so this is the only point in
    // the existing host flow where the recording is in hand before records arrive.
    // With a retained run the comparison uses the recording that owns the buffer's
    // slot instead: this field names the newest armed run, which is not the
    // owner of a predecessor's late buffer.
    armed_recording_key_ = recording_key;

    return get_run_terminal_bank(perf_shared_mem_dev_, static_cast<int>(bank_index));
}

ChipSwimlaneCollector::RunTerminalSnapshot
ChipSwimlaneCollector::read_run_terminal_snapshot(uint32_t bank_index, uint64_t recording_key) {
    RunTerminalSnapshot snapshot;
    snapshot.recording_key = recording_key;

    if (shm_host_ == nullptr) return snapshot;
    if (bank_index >= static_cast<uint32_t>(PLATFORM_RUN_TERMINAL_BANKS)) return snapshot;
    if (recording_key == 0) return snapshot;

    ChipSwimlaneRunTerminal *host_bank = get_run_terminal_bank(shm_host_, static_cast<int>(bank_index));
    // Narrow and checked, rather than relying on the bulk mirror reconcile does:
    // this is the only read of these bytes, and an unchecked copy would turn a
    // failed transfer into a snapshot of whatever the shadow happened to hold.
    //
    // A platform whose host and device share the region installs no copy hook,
    // so `perf_shared_mem_dev_` aliases `shm_host_` and there is nothing to
    // transfer. That is a successful read of bytes already in place, not a
    // skipped one: `transport_ok` is true either way, and it stays false only
    // when a copy was attempted and failed.
    if (perf_shared_mem_dev_ != nullptr && perf_shared_mem_dev_ != shm_host_) {
        ChipSwimlaneRunTerminal *dev_bank = get_run_terminal_bank(perf_shared_mem_dev_, static_cast<int>(bank_index));
        int rc = profiling_copy_from_device(host_bank, dev_bank, calc_run_terminal_bank_size());
        if (rc != 0) {
            LOG_WARN(
                "ChipSwimlane terminal: bank %u copy-from-device failed (rc=%d) — snapshot unknown for recording %lu",
                bank_index, rc, static_cast<unsigned long>(recording_key)
            );
            return snapshot;
        }
    }
    snapshot.transport_ok = true;
    rmb();

    auto accumulate = [&](RunTerminalClassSnapshot &cls, int base, int count) {
        for (int i = 0; i < count; i++) {
            const ChipSwimlaneRunTerminal *entry = get_run_terminal(host_bank, base + i);
            uint64_t entry_key = entry->recording_key;
            if (entry_key == 0) continue;  // producer never closed into this entry
            if (entry_key != recording_key) {
                snapshot.foreign_entries++;
                continue;
            }
            cls.producers++;
            // Which index reported, not merely how many: a class whose count
            // matches can still have an unexpected index standing in for a
            // missing expected one.
            cls.reported_indices.push_back(i);
            cls.total += entry->total;
            cls.dropped += entry->dropped;
            cls.published_records += entry->published_records;
            cls.published_buffers += entry->published_buffers;
            cls.live_at_close += entry->live_at_close;
            if (base == PLATFORM_RUN_TERMINAL_SCHED_PHASE_BASE) {
                snapshot.scheduler_dropped_records[static_cast<size_t>(i)] = entry->dropped;
            }
            // UINT32_MAX is the device's saturation sentinel: past that point
            // the producer stopped counting rather than wrapping, so no exact
            // figure can be derived from this entry.
            if (entry->total == UINT32_MAX || entry->dropped == UINT32_MAX || entry->published_records == UINT32_MAX ||
                entry->published_buffers == UINT32_MAX) {
                cls.saturated = true;
            }
        }
    };
    accumulate(snapshot.aicpu_task, PLATFORM_RUN_TERMINAL_AICPU_TASK_BASE, PLATFORM_MAX_CORES);
    accumulate(snapshot.aicore_task, PLATFORM_RUN_TERMINAL_AICORE_TASK_BASE, PLATFORM_MAX_CORES);
    accumulate(snapshot.sched_phase, PLATFORM_RUN_TERMINAL_SCHED_PHASE_BASE, PLATFORM_MAX_AICPU_THREADS);
    accumulate(snapshot.orch_phase, PLATFORM_RUN_TERMINAL_ORCH_PHASE_BASE, PLATFORM_MAX_AICPU_THREADS);

    snapshot.valid = snapshot.aicpu_task.producers > 0 || snapshot.aicore_task.producers > 0 ||
                     snapshot.sched_phase.producers > 0 || snapshot.orch_phase.producers > 0;
    return snapshot;
}

namespace {

const char *handoff_verdict_name(ChipSwimlaneCollector::HandoffVerdict v) {
    switch (v) {
    case ChipSwimlaneCollector::HandoffVerdict::Unknown:
        return "unknown";
    case ChipSwimlaneCollector::HandoffVerdict::NotApplicable:
        return "n/a";
    case ChipSwimlaneCollector::HandoffVerdict::Incomplete:
        return "incomplete";
    case ChipSwimlaneCollector::HandoffVerdict::Saturated:
        return "saturated";
    case ChipSwimlaneCollector::HandoffVerdict::Unsettled:
        return "unsettled";
    case ChipSwimlaneCollector::HandoffVerdict::Inconsistent:
        return "inconsistent";
    case ChipSwimlaneCollector::HandoffVerdict::RecordsUntrusted:
        return "records_untrusted";
    case ChipSwimlaneCollector::HandoffVerdict::Shortfall:
        return "shortfall";
    case ChipSwimlaneCollector::HandoffVerdict::Overrun:
        return "overrun";
    case ChipSwimlaneCollector::HandoffVerdict::RecordMismatch:
        return "record_mismatch";
    case ChipSwimlaneCollector::HandoffVerdict::Match:
        return "match";
    }
    return "unknown";
}

const char *handoff_coverage_name(ChipSwimlaneCollector::HandoffCoverage c) {
    switch (c) {
    case ChipSwimlaneCollector::HandoffCoverage::Unknown:
        return "unknown";
    case ChipSwimlaneCollector::HandoffCoverage::NotApplicable:
        return "n/a";
    case ChipSwimlaneCollector::HandoffCoverage::Incomplete:
        return "incomplete";
    case ChipSwimlaneCollector::HandoffCoverage::Complete:
        return "complete";
    }
    return "unknown";
}

const char *run_terminal_verdict_name(ChipSwimlaneCollector::RunTerminalVerdict v) {
    switch (v) {
    case ChipSwimlaneCollector::RunTerminalVerdict::Unknown:
        return "unknown";
    case ChipSwimlaneCollector::RunTerminalVerdict::NotApplicable:
        return "n/a";
    case ChipSwimlaneCollector::RunTerminalVerdict::Unexpected:
        return "unexpected";
    case ChipSwimlaneCollector::RunTerminalVerdict::Partial:
        return "partial";
    case ChipSwimlaneCollector::RunTerminalVerdict::Disagree:
        return "disagree";
    case ChipSwimlaneCollector::RunTerminalVerdict::Agree:
        return "agree";
    }
    return "unknown";
}

}  // namespace

// The expected-index comparison, in one place. `expected` is always a
// host-known denominator; a class without one does not call this.
ChipSwimlaneCollector::TerminalIndexCoverage
ChipSwimlaneCollector::terminal_index_coverage(const RunTerminalClassSnapshot &cls, int expected) {
    TerminalIndexCoverage cov;
    cov.expected = expected;
    cov.reported = cls.producers;
    for (int index : cls.reported_indices) {
        if (index >= expected) cov.unexpected++;
    }
    cov.missing = expected - (cls.producers - cov.unexpected);

    if (cov.unexpected > 0 || cov.missing > 0) {
        cov.state = HandoffCoverage::Incomplete;
    } else if (expected == 0) {
        cov.state = HandoffCoverage::NotApplicable;
    } else {
        cov.state = HandoffCoverage::Complete;
    }
    return cov;
}

ChipSwimlaneCollector::RunTerminalConsistency
ChipSwimlaneCollector::run_terminal_consistency(const RunTerminalSnapshot &snapshot) const {
    RunTerminalConsistency result;

    // The phase classes stay Unknown, which is their default. Their producer
    // counts live in the shared header as untagged device observations that no
    // per-run reset clears, so a successful read cannot tell this run's counts
    // from a previous run's — there is no independent denominator to compare
    // against, and claiming coverage from that would be claiming more than the
    // data supports.

    // A failed transfer means the bytes examined below are not this run's.
    if (!snapshot.transport_ok) return result;

    // The expected index set for both task classes is [0, num_aicore_): the
    // host passed that count to initialize(), so it does not depend on anything
    // the device reports back.
    const int expected = num_aicore_;

    auto classify = [&](const RunTerminalClassSnapshot &cls, bool have_live, uint64_t live_total,
                        uint64_t live_dropped) {
        const TerminalIndexCoverage cov = terminal_index_coverage(cls, expected);
        RunTerminalClassConsistency out;
        out.expected_count = cov.expected;
        out.reported_count = cov.reported;
        out.unexpected_count = cov.unexpected;
        out.missing_count = cov.missing;

        if (out.unexpected_count > 0) {
            // Ranked above a gap and above a sum difference, and reported even
            // when the expected set is empty or the cardinality happens to
            // match: an entry at an index no producer of this run owns says the
            // identity mapping is wrong, which subsumes either of the others.
            out.verdict = RunTerminalVerdict::Unexpected;
            return out;
        }
        if (expected == 0) {
            out.verdict = RunTerminalVerdict::NotApplicable;
            return out;
        }
        if (out.missing_count > 0) {
            out.verdict = RunTerminalVerdict::Partial;
            return out;
        }
        if (!have_live) {
            // Every expected producer reported, but there is nothing sound to
            // compare the sums against.
            out.verdict = RunTerminalVerdict::Unknown;
            return out;
        }
        out.verdict = (cls.total == live_total && cls.dropped == live_dropped) ? RunTerminalVerdict::Agree :
                                                                                 RunTerminalVerdict::Disagree;
        return out;
    };

    const bool live_usable = live_counters_.live_ok && live_counters_.mirror_ok;
    result.aicpu_task =
        classify(snapshot.aicpu_task, live_usable, live_counters_.aicpu_task_total, live_counters_.aicpu_task_dropped);
    // The AICore class compares against the device figures
    // `reconcile_aicore_counters` summed from the same refreshed mirror.
    //
    // With no expected run identity there is nothing to attribute a record to,
    // so the class reports unknown outright rather than a coverage verdict: a
    // snapshot's entries cannot be called present-or-missing for a run this
    // collector was never armed for. An accounting whose population included
    // another run's records is likewise not a live side for this one.
    if (aicore_accounting_.identity_ok) {
        result.aicore_task = classify(
            snapshot.aicore_task, aicore_accounting_.known, aicore_accounting_.device_total,
            aicore_accounting_.device_dropped
        );
    }
    return result;
}

void ChipSwimlaneCollector::report_run_terminal_snapshot(uint32_t bank_index, uint64_t recording_key) {
    if (shm_host_ == nullptr) return;

    RunTerminalSnapshot snapshot = read_run_terminal_snapshot(bank_index, recording_key);
    // Retained before the readability branch: an unreadable bank is itself this
    // run's terminal fact, and the default verdict for it is Unknown.
    terminal_snapshot_ = snapshot;
    terminal_consistency_ = RunTerminalConsistency{};
    terminal_reported_ = true;

    // Built before the readability branch too, and for the same reason from the
    // other side: what the transport presented to this host is known whatever
    // the bank says, and it is exactly the run where the bank is unreadable
    // that a reader needs it. `build_handoff_report` keeps every class Unknown
    // when the snapshot did not arrive, so nothing device-side is invented.
    handoff_report_ = build_handoff_report(snapshot, 0);
    if (handoff_report_.unroutable_buffers > 0 || handoff_report_.transport_retired_buffers > 0) {
        LOG_WARN(
            "ChipSwimlane handoff: recording %lu transport presented %lu buffer(s), %lu of an unroutable kind; a "
            "further "
            "%lu were retired by the drain path and never presented",
            static_cast<unsigned long>(recording_key), static_cast<unsigned long>(handoff_report_.presented_buffers),
            static_cast<unsigned long>(handoff_report_.unroutable_buffers),
            static_cast<unsigned long>(handoff_report_.transport_retired_buffers)
        );
    }

    if (!snapshot.transport_ok) {
        LOG_INFO(
            "ChipSwimlane terminal: bank %u unreadable for recording %lu — no snapshot and no consistency verdict",
            bank_index, static_cast<unsigned long>(recording_key)
        );
        return;
    }

    auto log_class = [&](const char *kind, const RunTerminalClassSnapshot &cls) {
        if (cls.producers == 0) return;
        LOG_INFO(
            "ChipSwimlane terminal: recording %lu %s retained total=%lu dropped=%lu across %d producer(s)",
            static_cast<unsigned long>(recording_key), kind, static_cast<unsigned long>(cls.total),
            static_cast<unsigned long>(cls.dropped), cls.producers
        );
    };
    log_class("PERF", snapshot.aicpu_task);
    log_class("AICORE", snapshot.aicore_task);
    log_class("SCHED_PHASE", snapshot.sched_phase);
    log_class("ORCH_PHASE", snapshot.orch_phase);

    if (snapshot.foreign_entries > 0) {
        // Expected on a reused bank: entries the previous occupant closed that
        // this run's producers did not overwrite. Counted rather than summed,
        // because they belong to another run's accounting.
        LOG_INFO(
            "ChipSwimlane terminal: bank %u holds %d entr(ies) from an earlier run", bank_index,
            snapshot.foreign_entries
        );
    }

    // Snapshot-vs-live consistency for this run only. It says whether the
    // retained copy matches the live counters reconcile summed; it is not a
    // statement that the run's accounting is complete, that no records were
    // lost, or that the mechanism is sound under overlapping runs.
    RunTerminalConsistency consistency = run_terminal_consistency(snapshot);
    terminal_consistency_ = consistency;
    auto log_verdict = [&](const char *kind, const RunTerminalClassConsistency &c) {
        LOG_INFO(
            "ChipSwimlane terminal: recording %lu %s snapshot-vs-live %s "
            "(expected=%d reported=%d missing=%d unexpected=%d)",
            static_cast<unsigned long>(recording_key), kind, run_terminal_verdict_name(c.verdict), c.expected_count,
            c.reported_count, c.missing_count, c.unexpected_count
        );
    };
    log_verdict("PERF", consistency.aicpu_task);
    log_verdict("AICORE", consistency.aicore_task);

    auto log_handoff = [&](const char *kind, const ChipSwimlaneCollector::HandoffClassReport &r) {
        if (r.verdict == HandoffVerdict::NotApplicable) return;
        // A class with no entry, no denominator and no traffic has nothing to
        // state; anything else does, including an incomplete one.
        if (r.verdict == HandoffVerdict::Unknown && r.reported_producers == 0 && r.observed_buffers == 0) return;
        LOG_INFO(
            "ChipSwimlane handoff: recording %lu %s %s (coverage %s expected=%d reported=%d missing=%d unexpected=%d; "
            "published buffers=%lu records=%lu; received buffers=%lu records=%lu %s; observed=%lu invalid_index=%lu "
            "foreign_recording=%lu malformed=%lu live_at_close=%lu)",
            static_cast<unsigned long>(recording_key), kind, handoff_verdict_name(r.verdict),
            handoff_coverage_name(r.coverage), r.expected_producers, r.reported_producers, r.missing_producers,
            r.unexpected_producers, static_cast<unsigned long>(r.published_buffers),
            static_cast<unsigned long>(r.published_records), static_cast<unsigned long>(r.received_buffers),
            static_cast<unsigned long>(r.received_records), r.records_trusted ? "trusted" : "untrusted",
            static_cast<unsigned long>(r.observed_buffers), static_cast<unsigned long>(r.invalid_index_buffers),
            static_cast<unsigned long>(r.foreign_recording_buffers),
            static_cast<unsigned long>(r.malformed_count_buffers), static_cast<unsigned long>(r.live_at_close)
        );
        if (r.silent_loss_known && r.silent_loss > 0) {
            LOG_WARN(
                "ChipSwimlane handoff: recording %lu %s %lu record(s) the device never handed over",
                static_cast<unsigned long>(recording_key), kind, static_cast<unsigned long>(r.silent_loss)
            );
        }
    };
    log_handoff("PERF", handoff_report_.aicpu_task);
    log_handoff("AICORE", handoff_report_.aicore_task);
    log_handoff("SCHED_PHASE", handoff_report_.sched_phase);
    log_handoff("ORCH_PHASE", handoff_report_.orch_phase);
}

// Classify one class. Order matters: every state that makes the inputs
// something other than a closed set is decided before any comparison, so a
// bound is never reported as a count, an unfinished producer is never reported
// as loss, and a partial set of terminal entries is never summed as if it were
// the whole class.
ChipSwimlaneCollector::HandoffClassReport ChipSwimlaneCollector::classify_handoff(
    const RunTerminalClassSnapshot &cls, const HandoffReceipt &receipt, const TerminalIndexCoverage &coverage
) {
    HandoffClassReport out;
    out.published_buffers = cls.published_buffers;
    out.published_records = cls.published_records;
    out.received_buffers = receipt.received_buffers;
    out.received_records = receipt.received_records;
    out.observed_buffers = receipt.observed_buffers;
    out.invalid_index_buffers = receipt.invalid_index_buffers;
    out.foreign_recording_buffers = receipt.foreign_recording_buffers;
    out.malformed_count_buffers = receipt.malformed_count_buffers;
    out.live_at_close = cls.live_at_close;
    out.coverage = coverage.state;
    out.expected_producers = coverage.expected;
    out.reported_producers = coverage.reported;
    out.missing_producers = coverage.missing;
    out.unexpected_producers = coverage.unexpected;
    // Retained whatever the verdict turns out to be: record trust is a
    // property of the buffers the host received, not of the comparison.
    out.records_trusted = (receipt.malformed_count_buffers == 0);

    if (coverage.state == HandoffCoverage::NotApplicable) {
        out.verdict = HandoffVerdict::NotApplicable;
        return out;
    }
    if (coverage.state == HandoffCoverage::Unknown && cls.producers == 0) {
        // Absence without a denominator. It may be a class with no producer or
        // a class whose producers all failed to close, and nothing here can
        // tell those apart, so it is not reported as either.
        out.verdict = HandoffVerdict::Unknown;
        return out;
    }
    if (cls.saturated) {
        out.verdict = HandoffVerdict::Saturated;
        return out;
    }
    if (cls.live_at_close != 0) {
        out.verdict = HandoffVerdict::Unsettled;
        return out;
    }
    if (cls.dropped + cls.published_records > cls.total) {
        out.verdict = HandoffVerdict::Inconsistent;
        return out;
    }
    if (coverage.state == HandoffCoverage::Complete) {
        out.silent_loss = cls.total - cls.dropped - cls.published_records;
        out.silent_loss_known = true;
    }

    // A producer that published no terminal entry can only understate
    // `published_*`, so a receipt below it is a shortfall however incomplete
    // the coverage is. An entry at an unexpected index can overstate it, which
    // is why that case carries no comparison at all.
    if (coverage.unexpected == 0 && receipt.received_buffers < cls.published_buffers) {
        out.verdict = HandoffVerdict::Shortfall;
        return out;
    }
    if (coverage.state != HandoffCoverage::Complete) {
        // Equality and overrun are both reachable purely from the missing
        // entries, so neither is evidence of anything about this class.
        out.verdict =
            (coverage.state == HandoffCoverage::Incomplete) ? HandoffVerdict::Incomplete : HandoffVerdict::Unknown;
        return out;
    }
    if (receipt.received_buffers > cls.published_buffers) {
        out.verdict = HandoffVerdict::Overrun;
        return out;
    }
    if (!out.records_trusted) {
        // The buffers line up, but one of them carried an out-of-range count,
        // so `received_records` is not a figure the record comparison below
        // may be run on.
        out.verdict = HandoffVerdict::RecordsUntrusted;
        return out;
    }
    if (receipt.received_records != cls.published_records) {
        // Equal buffer totals say nothing about the records inside them.
        out.verdict = HandoffVerdict::RecordMismatch;
        return out;
    }
    out.verdict = HandoffVerdict::Match;
    return out;
}

ChipSwimlaneCollector::HandoffReport
ChipSwimlaneCollector::build_handoff_report(const RunTerminalSnapshot &snapshot, size_t slot) {
    merge_recording_store(slot);
    HandoffReport report;
    report.presented_buffers = merged_presented_buffers_;
    report.unroutable_buffers = merged_unroutable_buffers_;
    report.transport_retired_buffers = transport_retired_buffers_;
    if (!snapshot.transport_ok) {
        return report;  // every class stays Unknown; no target to compare against
    }

    // The task classes are judged against the host's own index set; the phase
    // classes have no host-side denominator, so their coverage stays Unknown
    // rather than being invented from what the device happened to report.
    const auto task_coverage = [&](const RunTerminalClassSnapshot &cls) {
        return terminal_index_coverage(cls, num_aicore_);
    };
    const TerminalIndexCoverage phase_coverage{};

    report.aicpu_task = classify_handoff(
        snapshot.aicpu_task, merged_receipt_[static_cast<size_t>(ProfBufferType::AICPU_TASK)],
        task_coverage(snapshot.aicpu_task)
    );
    report.aicore_task = classify_handoff(
        snapshot.aicore_task, merged_receipt_[static_cast<size_t>(ProfBufferType::AICORE_TASK)],
        task_coverage(snapshot.aicore_task)
    );
    report.sched_phase = classify_handoff(
        snapshot.sched_phase, merged_receipt_[static_cast<size_t>(ProfBufferType::AICPU_SCHED_PHASE)], phase_coverage
    );
    report.orch_phase = classify_handoff(
        snapshot.orch_phase, merged_receipt_[static_cast<size_t>(ProfBufferType::AICPU_ORCH_PHASE)], phase_coverage
    );
    return report;
}

void ChipSwimlaneCollector::validate_run_pool() {
    // Pool validation is meaningful only after initialization.
    if (shm_host_ == nullptr) return;

    // A level the device orch pool cannot serve produces an empty orch section
    // and nothing else: the run completes, no buffer is lost, and reconcile
    // balances, so there is no other signal that the level did not take effect.
    // initialize() builds the pool on demand for exactly this case, so reaching
    // here unstocked means a caller armed the run without it.
    if (chip_swimlane_level_ >= ChipSwimlaneLevel::ORCH_PHASES && !host_orchestrated_ &&
        get_orch_phase_buffer_state(shm_host_, 0)->free_queue.tail == 0) {
        LOG_ERROR(
            "ChipSwimlane: requested level %d with no device orch-phase pool; the device will emit no orchestrator "
            "phases this run",
            static_cast<int>(chip_swimlane_level_)
        );
    }

    // The pools' record counters are cleared by the producer itself, in
    // `chip_swimlane_aicpu_init`, before it acquires a buffer and before the
    // handshake that releases its producer threads. They are deliberately not
    // cleared here: a host write at this point lands while a predecessor may
    // still be producing into those heads, which is exactly the race an early
    // successor creates.
}

void ChipSwimlaneCollector::read_phase_header_metadata() {
    if (shm_host_ == nullptr) {
        return;
    }
    merge_collector_shards();

    // First post-stop() reader of the device-written header (phase thread
    // counts + core_to_thread). Pull the shm region into the shadow so these
    // reads don't depend on the timing of mgmt's final mirror.
    if (manager_.shared_mem_dev() != nullptr && shm_size_ > 0) {
        profiling_copy_from_device(shm_host_, manager_.shared_mem_dev(), shm_size_);
    }
    rmb();

    ChipSwimlaneDataHeader *header = get_chip_swimlane_header(shm_host_);

    int num_sched = static_cast<int>(header->num_sched_phase_threads);
    int num_orch = static_cast<int>(header->num_orch_phase_threads);
    if (num_sched == 0 && num_orch == 0) {
        LOG_INFO("No phase profiling data found (sched/orch phase thread counts both 0; phase init never ran)");
        return;
    }
    if (num_sched > PLATFORM_MAX_AICPU_THREADS || num_orch > PLATFORM_MAX_AICPU_THREADS) {
        LOG_ERROR(
            "Invalid phase thread counts from shared memory (sched=%d, orch=%d, max=%d)", num_sched, num_orch,
            PLATFORM_MAX_AICPU_THREADS
        );
        return;
    }
    // Scheduler threads occupy AICPU threads [0, num_sched); the dedicated
    // orchestrator runs on the last AICPU thread (aicpu_thread_num_ - 1). The
    // orch-phase pool is a single instance, so its pool index does not encode
    // the AICPU thread — derive the thread number from aicpu_thread_num_.
    // aicpu_thread_num_ is >= 1 (device-runner enqueue validates
    // launch_aicpu_num in [1, PLATFORM_MAX_AICPU_THREADS] before initialize()),
    // so the subtraction can't go negative. This is a log-only display value,
    // never an index.
    const int orch_thread = aicpu_thread_num_ - 1;
    LOG_INFO("Collecting phase metadata: scheduler threads 0-%d, orchestrator thread %d", num_sched - 1, orch_thread);

    for (size_t t = 0; t < collected_sched_phase_records_.size(); t++) {
        if (!collected_sched_phase_records_[t].empty()) {
            LOG_INFO("  Sched thread %zu: %zu records", t, collected_sched_phase_records_[t].size());
        }
    }
    for (size_t t = 0; t < collected_orch_phase_records_.size(); t++) {
        if (!collected_orch_phase_records_[t].empty()) {
            LOG_INFO("  Orch thread %d: %zu records", orch_thread, collected_orch_phase_records_[t].size());
        }
    }

    // has_phase_data_ is set by copy_sched_phase_buffer / copy_orch_phase_buffer
    // during the drain — every push goes through those call sites and toggles
    // the flag. No re-scan needed here.

    // Core-to-thread mapping (header-resident; not buffered).
    int num_phase_cores = static_cast<int>(header->num_phase_cores);
    if (num_phase_cores > 0 && num_phase_cores <= PLATFORM_MAX_CORES) {
        core_to_thread_.assign(header->core_to_thread, header->core_to_thread + num_phase_cores);
        LOG_INFO("  Core-to-thread mapping: %d cores", num_phase_cores);
    }

    LOG_INFO("Phase metadata collection complete: has_phase_data=%s", has_phase_data_ ? "yes" : "no");
}

void ChipSwimlaneCollector::set_core_types(const CoreType *types, int n) {
    if (types == nullptr || n <= 0) {
        core_types_.clear();
        return;
    }
    core_types_.assign(types, types + n);
}

void ChipSwimlaneCollector::set_host_phase_records(
    std::vector<HostPhaseRecord> submit_records, std::vector<HostPhaseRecord> upload_records, uint64_t submitted_tasks,
    uint64_t total_records, uint64_t dropped_records
) {
    host_submit_records_ = std::move(submit_records);
    host_upload_records_ = std::move(upload_records);
    host_phase_submitted_tasks_ = submitted_tasks;
    host_phase_total_records_ = total_records;
    host_phase_dropped_records_ = dropped_records;
    host_phase_records_present_ = true;
}

bool ChipSwimlaneCollector::set_host_phase_records_for_run(
    uint64_t key, const simpler::dfx::HostPhaseRecordStore &records
) {
    if (!records.finished()) return true;
    std::lock_guard<std::mutex> lock(retained_mu_);
    const int found = find_run_slot(key);
    if (found < 0) return false;
    const size_t slot = static_cast<size_t>(found);
    RecordingBucket &bucket = retained_runs_[slot];
    if (bucket.state.load(std::memory_order_acquire) != static_cast<int>(RecordingState::Admitting) ||
        bucket.host_inputs_closed || bucket.recorded_window) {
        return false;
    }
    RunExport &data = bucket.pending;
    if (data.host_phase_records_present) return true;
    size_t submits = 0;
    size_t uploads = 0;
    uint64_t stored = 0;
    records.for_each_finished_record([&](const HostPhaseRecord &record) {
        ++stored;
        const auto kind = static_cast<HostPhaseKind>(record.kind);
        if (host_phase_kind_submits_task(kind)) ++submits;
        if (host_phase_kind_is_device_upload(kind)) ++uploads;
    });
    size_t bytes = 0;
    if (submits > SIZE_MAX - uploads ||
        !simpler::dfx::runs::checked_bytes(submits + uploads, sizeof(HostPhaseRecord), &bytes) ||
        !host_budget_.charge(bytes)) {
        bucket.admission_metadata_complete = false;
        return false;
    }
    bucket.charged_bytes.fetch_add(bytes, std::memory_order_acq_rel);
    try {
        std::vector<HostPhaseRecord> submit_records;
        std::vector<HostPhaseRecord> upload_records;
        submit_records.reserve(submits);
        upload_records.reserve(uploads);
        records.for_each_finished_record([&](const HostPhaseRecord &record) {
            const auto kind = static_cast<HostPhaseKind>(record.kind);
            if (host_phase_kind_submits_task(kind)) submit_records.push_back(record);
            if (host_phase_kind_is_device_upload(kind)) upload_records.push_back(record);
        });
        const auto earlier = [](const HostPhaseRecord &left, const HostPhaseRecord &right) {
            return left.start_ns < right.start_ns;
        };
        std::sort(submit_records.begin(), submit_records.end(), earlier);
        std::sort(upload_records.begin(), upload_records.end(), earlier);
        data.host_submit_records = std::move(submit_records);
        data.host_upload_records = std::move(upload_records);
    } catch (const std::bad_alloc &) {
        credit_run_bytes(slot, bytes);
        bucket.admission_metadata_complete = false;
        return false;
    }
    data.host_phase_submitted_tasks = records.submitted_tasks();
    data.host_phase_dropped_records = records.dropped_records();
    data.host_phase_total_records = stored;
    saturating_add(data.host_phase_total_records, data.host_phase_dropped_records);
    data.host_phase_records_present = true;
    if (data.host_phase_dropped_records != 0 || submits != data.host_phase_submitted_tasks) {
        bucket.admission_metadata_complete = false;
    }
    return true;
}

void ChipSwimlaneCollector::reset_host_phase_records() {
    host_submit_records_.clear();
    host_upload_records_.clear();
    host_phase_records_present_ = false;
    host_phase_submitted_tasks_ = 0;
    host_phase_total_records_ = 0;
    host_phase_dropped_records_ = 0;
}

ChipSwimlaneCollector::RunExport ChipSwimlaneCollector::seal_run_export() { return seal_recording_store(0); }

ChipSwimlaneCollector::RunExport ChipSwimlaneCollector::seal_recording_store(size_t slot) {
    RunExport data;

    merge_recording_store(slot);

    data.output_prefix = output_prefix_;
    data.level = chip_swimlane_level_;
    data.json_extensions = json_extensions_;

    data.perf_records = std::move(collected_perf_records_);
    data.aicore_records = std::move(collected_aicore_records_);
    data.sched_phase_records = std::move(collected_sched_phase_records_);
    data.orch_phase_records = std::move(collected_orch_phase_records_);
    // A moved-from vector's state is valid but unspecified. Clearing makes the
    // collector's own view of this run's records definite: empty.
    collected_perf_records_.clear();
    collected_aicore_records_.clear();
    collected_sched_phase_records_.clear();
    collected_orch_phase_records_.clear();
    // `merge_record_shards` copies rather than moves, so the per-shard vectors
    // still hold a second copy of every record now owned by `data`. Releasing
    // them here is what makes "the collector holds none of this run's records"
    // true, and it needs no precondition the merge above did not already need:
    // both touch these vectors from the calling thread while the collector
    // threads are quiesced. The shard and instance extents stay, so the
    // per-shard accessors remain in range and simply report empty.
    auto release_shard_copies = [](auto &by_collector) {
        for (auto &shard : by_collector) {
            for (auto &instance : shard) {
                instance.clear();
                instance.shrink_to_fit();
            }
        }
    };
    release_shard_copies(store(slot).perf);
    release_shard_copies(store(slot).aicore);
    release_shard_copies(store(slot).sched_phase);
    release_shard_copies(store(slot).orch_phase);

    data.num_aicore = num_aicore_;
    data.core_types = core_types_;
    data.core_to_thread = core_to_thread_;

    data.host_orchestrated = host_orchestrated_;
    data.host_phase_records_present = host_phase_records_present_;
    data.host_submit_records = host_submit_records_;
    data.host_upload_records = host_upload_records_;
    data.host_phase_submitted_tasks = host_phase_submitted_tasks_;
    data.host_phase_total_records = host_phase_total_records_;
    data.host_phase_dropped_records = host_phase_dropped_records_;

    // The header fields the writer used to read mid-serialization. Reading them
    // here is what removes the writer's last dependency on the region.
    data.sched_phase_dropped_records.assign(data.sched_phase_records.size(), 0);
    if (shm_host_ != nullptr) {
        for (size_t t = 0; t < data.sched_phase_records.size(); t++) {
            data.sched_phase_dropped_records[t] =
                get_sched_phase_buffer_state(shm_host_, static_cast<int>(t))->head.dropped_record_count;
        }
        data.num_orch_phase_threads = get_chip_swimlane_header(shm_host_)->num_orch_phase_threads;
    }

    data.total_perf_collected = total_perf_collected_;
    data.total_sched_phase_collected = total_sched_phase_collected_;
    data.total_orch_phase_collected = total_orch_phase_collected_;
    data.total_aicore_collected = total_aicore_collected_;
    data.aicore_accounting = {aicore_accounting_.known,          aicore_accounting_.identity_ok,
                              aicore_accounting_.device_total,   aicore_accounting_.device_dropped,
                              aicore_accounting_.host_collected, aicore_accounting_.host_skipped,
                              aicore_skipped_unwritten_,         aicore_skipped_overflow_,
                              aicore_skipped_bad_core_,          aicore_foreign_identity_};
    data.has_phase_data = has_phase_data_;
    data.armed_recording_key = armed_recording_key_;
    data.terminal_reported = terminal_reported_;
    data.terminal_snapshot = terminal_snapshot_;
    data.terminal_consistency = terminal_consistency_;

    return data;
}

int ChipSwimlaneCollector::export_swimlane_json() {
    if (shm_host_ == nullptr) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    return write_swimlane_json(seal_run_export());
}

// JSON v2 emit: the host now dumps raw cycle-domain per-stream records plus
// metadata, and `swimlane_converter.py` performs the join (AICore↔Scheduler on
// reg_task_id, base_time normalization, cycles→µs conversion, sort, core_type
// lookup, func_id resolution against deps.json). Moving the join into Python
// makes the schema easy to evolve without round-tripping through C++ + a
// rebuild, and shrinks this file to a pure dump.
int ChipSwimlaneCollector::write_swimlane_json(const RunExport &data, FrequencyExport *sampling) {
    auto extension = [&data](ChipSwimlaneExtensionSection section) -> const std::string * {
        const std::string &value = data.json_extensions[static_cast<size_t>(section)];
        return value.empty() ? nullptr : &value;
    };
    const std::string *scheduler_extension = extension(ChipSwimlaneExtensionSection::SchedulerRecords);
    const std::string *aicore_tasks_extension = extension(ChipSwimlaneExtensionSection::AicoreTasks);
    const std::string *scheduler_tasks_extension = extension(ChipSwimlaneExtensionSection::SchedulerTasks);
    const std::string *aicpu_lifecycle_extension = extension(ChipSwimlaneExtensionSection::AicpuLifecycleRecords);
    constexpr std::string_view platform{SIMPLER_PLATFORM_NAME};
    constexpr bool calendar = std::string_view{SIMPLER_RUNTIME_NAME} == "host_build_graph" &&
                              (platform == "a5" || platform == "a5sim" || platform == "a6");

    // Every stream is independently useful for DFX. In particular, a legal
    // HBG can contain only host-side dummy/hidden-allocation records and no
    // AICore dispatch at all.
    bool has_any_records = !data.host_submit_records.empty() || !data.host_upload_records.empty() ||
                           std::any_of(data.json_extensions.begin(), data.json_extensions.end(), [](const auto &value) {
                               return !value.empty();
                           });
    for (const auto &core_records : data.perf_records) {
        if (!core_records.empty()) {
            has_any_records = true;
            break;
        }
    }
    if (!has_any_records) {
        for (const auto &ac_records : data.aicore_records) {
            if (!ac_records.empty()) {
                has_any_records = true;
                break;
            }
        }
    }
    auto any_phase_records = [](const auto &per_thread_records) {
        for (const auto &records : per_thread_records) {
            if (!records.empty()) return true;
        }
        return false;
    };
    const bool has_aicpu_orch_phases = any_phase_records(data.orch_phase_records);
    const bool has_aicore_tasks = any_phase_records(data.aicore_records);
    const bool has_platform_scheduler_tasks = any_phase_records(data.perf_records);
    if ((aicore_tasks_extension != nullptr && has_aicore_tasks) ||
        (scheduler_tasks_extension != nullptr && has_platform_scheduler_tasks)) {
        LOG_ERROR("Both runtime and platform task records are present; refusing ambiguous export");
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    has_any_records = has_any_records || any_phase_records(data.sched_phase_records) || has_aicpu_orch_phases;
    if (!has_any_records && !data.collection.present) {
        LOG_WARN("Warning: No performance data to export.");
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    if (!has_any_records) {
        // A retained run has already promised this file exists, and its `collection`
        // object is what reports why the run carries no records — a refused
        // budget, an evicted recording, a run that produced nothing. Refusing to
        // write would turn an accounted emptiness into a missing artifact.
        if (data.execution_end) {
            LOG_INFO(
                "ChipSwimlane: execution %lu has no records; publishing its end alone",
                static_cast<unsigned long>(data.execution_end->execution_sequence)
            );
        } else {
            LOG_WARN(
                "ChipSwimlane: recording %lu has no records; publishing its verdict alone",
                static_cast<unsigned long>(data.recording_ordinal)
            );
        }
    }
    if (has_aicpu_orch_phases && data.host_orchestrated) {
        LOG_ERROR("Both host and AICPU orchestrator records are present; refusing mixed clock-domain export");
        return PTO_RUNTIME_ERR_INTERNAL;
    }

    std::error_code ec;
    std::filesystem::create_directories(data.output_prefix, ec);
    if (ec) {
        LOG_ERROR("Error: Failed to create output directory %s: %s", data.output_prefix.c_str(), ec.message().c_str());
        return PTO_RUNTIME_ERR_INTERNAL;
    }

    // A retained run names its own file inside the directory it reserved.
    std::string filepath =
        data.artifact_path.empty() ? data.output_prefix + "/chip_swimlane_records.json" : data.artifact_path;
    std::ofstream outfile(filepath);
    if (!outfile.is_open()) {
        LOG_ERROR("Error: Failed to open file: %s", filepath.c_str());
        return PTO_RUNTIME_ERR_INTERNAL;
    }

    int chip_swimlane_level = static_cast<int>(data.level);

    outfile << "{\n";
    outfile << "  \"chip_swimlane_level\": " << chip_swimlane_level << ",\n";

    // metadata: everything python needs that isn't in a per-record stream.
    // clock_freq_hz drives the cycles→µs conversion (a2a3 = 50 MHz, a5 =
    // 1 GHz — must come from the host, not be hardcoded in python).
    outfile << "  \"metadata\": {\n";
    // The runtime selects the task_id layout. A6 metadata distinguishes 1C1V
    // from 1C2V when both platforms use the calendar scheduler.
    outfile << "    \"runtime\": \"" << SIMPLER_RUNTIME_NAME << "\",\n";
    if constexpr (platform == "a6") outfile << "    \"platform\": \"a6\",\n";
    if constexpr (calendar) outfile << "    \"scheduler_model\": \"calendar\",\n";
    if (data.collection.present) {
        outfile << "    \"collection\": {\n";
        if (data.execution_end.has_value()) {
            const auto &end = *data.execution_end;
            outfile << "      \"execution_end\": {\"sequence\": " << end.execution_sequence
                    << ", \"recording_key\": " << data.recording_ordinal << ", \"start_cycle\": " << end.start_cycle
                    << ", \"end_cycle\": " << end.end_cycle << ", \"status\": "
                    << (end.status != 0 ? end.status : dfx_feature_end(end, DfxExecutionFeature::ChipSwimlane).status)
                    << ", \"published_buffers\": "
                    << dfx_feature_end(end, DfxExecutionFeature::ChipSwimlane).published_buffers
                    << ", \"dropped_records\": "
                    << dfx_feature_end(end, DfxExecutionFeature::ChipSwimlane).dropped_records << "},\n";
        } else {
            // A Host preparation or a collection without an execution END.
            outfile << "      \"recording_key\": " << data.recording_ordinal << ",\n";
        }
        if (data.recorded_window) {
            outfile << "      \"recorded_window\": true,\n";
            outfile << "      \"counts_unknown\": true,\n";
            outfile << "      \"device_total\": null,\n";
            outfile << "      \"device_dropped\": null,\n";
            outfile << "      \"fatal\": null,\n";
            outfile << "      \"reconciliation\": null,\n";
            outfile << "      \"host_receipts\": {";
            const std::array<const HandoffClassReport *, 4> reports = {
                &data.handoff.aicpu_task, &data.handoff.aicore_task, &data.handoff.sched_phase, &data.handoff.orch_phase
            };
            const std::array<const char *, 4> names = {
                "scheduler_tasks", "aicore_tasks", "scheduler_records", "aicpu_orchestrator_phases"
            };
            const std::array<uint64_t, 4> retained = {
                data.total_perf_collected, data.total_aicore_collected, data.total_sched_phase_collected,
                data.total_orch_phase_collected
            };
            for (size_t i = 0; i < reports.size(); ++i) {
                if (i != 0) outfile << ", ";
                outfile << "\"" << names[i] << "\": {\"received_records\": " << reports[i]->received_records
                        << ", \"retained_records\": " << retained[i]
                        << ", \"received_buffers\": " << reports[i]->received_buffers
                        << ", \"observed_buffers\": " << reports[i]->observed_buffers
                        << ", \"invalid_index_buffers\": " << reports[i]->invalid_index_buffers
                        << ", \"foreign_recording_buffers\": " << reports[i]->foreign_recording_buffers
                        << ", \"malformed_count_buffers\": " << reports[i]->malformed_count_buffers << "}";
            }
            outfile << "},\n";
        }
        if (data.host_invocation.pid != 0 && data.host_invocation.inv != 0) {
            outfile << "      \"host_invocation\": {\"pid\": " << data.host_invocation.pid
                    << ", \"inv\": " << data.host_invocation.inv << "},\n";
        }
        outfile << "      \"session_id\": " << data.collection.session_id << ",\n";
        outfile << "      \"processing_complete\": " << (data.collection.processing_complete ? "true" : "false")
                << ",\n";
        outfile << "      \"metadata_complete\": " << (data.collection.metadata_complete ? "true" : "false") << ",\n";
        if (data.recorded_window) {
            outfile << "      \"not_received_buffers\": null,\n";
            outfile << "      \"unpublished_loss\": null,\n";
        } else {
            outfile << "      \"not_received_buffers\": " << data.collection.not_received_buffers << ",\n";
            outfile << "      \"unpublished_loss\": " << data.collection.unpublished_loss << ",\n";
        }
        outfile << "      \"transport_retired\": " << data.collection.transport_retired << ",\n";
        // Both stay numeric, including when they are zero: a reader that sees
        // `transport_retired: 0` and `unattributable_handoffs: 0` is being told
        // this run lost nothing in transport and nothing unattributable
        // happened while it was open — which is a stronger statement than a
        // field that could not decide, and is why neither becomes null.
        outfile << "      \"transport_retired_records\": " << data.collection.transport_retired_records << ",\n";
        outfile << "      \"unattributable_handoffs\": " << data.collection.unattributable_handoffs << ",\n";
        outfile << "      \"handoff_identity_verified\": "
                << (data.collection.handoff_identity_verified ? "true" : "false") << ",\n";
        outfile << "      \"cut_failed_queues\": " << data.collection.cut_failed_queues << ",\n";
        outfile << "      \"verdict\": \"" << simpler::dfx::runs::verdict_name(data.collection.verdict) << "\",\n";
        // The submission this run's records belong to. `status` is the only
        // field a reader may branch on: an all-zero nonce means the admitting
        // caller stated nothing, and the identity fields are then null rather
        // than zero, because zero is not an identity anywhere in this subsystem.
        const NativeRunArtifactIdentity &who = data.artifact_identity;
        bool stated = false;
        for (unsigned char byte : who.owner_instance_id) {
            if (byte != 0) {
                stated = true;
                break;
            }
        }
        outfile << "      \"dispatch\": {\n";
        outfile << "        \"status\": \"" << (stated ? "identified" : "unidentified") << "\",\n";
        if (stated) {
            outfile << "        \"owner_instance_id\": \"";
            for (unsigned char byte : who.owner_instance_id) {
                outfile << std::hex << std::setw(2) << std::setfill('0') << static_cast<unsigned>(byte);
            }
            outfile << std::dec << std::setfill(' ') << "\",\n";
            outfile << "        \"chip_rank\": " << who.chip_rank << ",\n";
            outfile << "        \"capture_index\": " << who.capture_index << ",\n";
            outfile << "        \"run_id\": " << who.run_id << ",\n";
            outfile << "        \"endpoint_dispatch_id\": " << who.dispatch_id << ",\n";
            outfile << "        \"task_slot\": " << who.task_slot << ",\n";
            outfile << "        \"group_index\": " << who.group_index << ",\n";
            outfile << "        \"group_size\": " << who.group_size << ",\n";
        } else {
            outfile << "        \"owner_instance_id\": null,\n";
            outfile << "        \"chip_rank\": null,\n";
            outfile << "        \"capture_index\": null,\n";
            outfile << "        \"run_id\": null,\n";
            outfile << "        \"endpoint_dispatch_id\": null,\n";
            outfile << "        \"task_slot\": null,\n";
            outfile << "        \"group_index\": null,\n";
            outfile << "        \"group_size\": null,\n";
        }
        // Published whatever the status: a resource position is a fact about the
        // run even when nobody said which submission produced it. Necessary for
        // diagnostics and deliberately not part of any matching key, because a
        // slot and a lease generation repeat.
        outfile << "        \"pipeline_slot\": " << who.pipeline_slot << ",\n";
        outfile << "        \"pipeline_generation\": " << who.generation << "\n";
        outfile << "      }\n";
        outfile << "    },\n";
    }
    if (data.recorded_window) {
        outfile << "    \"clock_alignment\": {\"status\": \"unavailable\", \"reason\": \"recorded window has no "
                   "replay-local Host anchors\"},\n";
    }
    if (data.has_host_preparation_file) outfile << "    \"host_preparation_file\": \"../host_preparation.json\",\n";
    outfile << "    \"clock_freq_hz\": " << PLATFORM_PROF_SYS_CNT_FREQ << ",\n";
    outfile << "    \"num_cores\": " << data.num_aicore << ",\n";
    outfile << "    \"core_types\": [";
    for (int i = 0; i < data.num_aicore; i++) {
        CoreType ct = (i < static_cast<int>(data.core_types.size())) ? data.core_types[i] : CoreType::AIV;
        if (i > 0) outfile << ", ";
        outfile << "\"" << ((ct == CoreType::AIC) ? "aic" : "aiv") << "\"";
    }
    outfile << "]";
    if (data.host_phase_records_present) {
        // Earliest of both projections: an upload segment can start before the
        // first submit, and a negative offset from the origin is not renderable.
        uint64_t host_origin_ns = 0;
        for (const auto *population : {&data.host_submit_records, &data.host_upload_records}) {
            for (const auto &record : *population) {
                if (host_origin_ns == 0 || record.start_ns < host_origin_ns) host_origin_ns = record.start_ns;
            }
        }
        outfile << ",\n    \"orchestrator_source\": \"host\"";
        outfile << ",\n    \"orchestrator_clock_domain\": \"host_monotonic_ns\"";
        outfile << ",\n    \"device_clock_domain\": \"device_syscnt_cycles\"";
        // The producer stamps records straight from the host monotonic clock, so
        // a record's resolution is the clock's nanosecond and nothing is
        // quantized away on top of it.
        outfile << ",\n    \"host_timestamp_resolution_ns\": 1";
        outfile << ",\n    \"host_timestamp_quantization_ns\": 0";
        outfile << ",\n    \"host_orchestration_origin_ns\": " << host_origin_ns;
        outfile << ",\n    \"timeline_relation\": \"host_orchestration_precedes_device\"";
        // Completeness is per kind, not per record: the pool holds every timed
        // host operation, of which the task-submitting kinds are the projection
        // this file carries. Comparing the pool's total against total_tasks would
        // count the sub-operations of a submit as if each were a submit.
        const bool host_record_count_matches = data.host_submit_records.size() == data.host_phase_submitted_tasks;
        const bool host_capture_complete = data.host_phase_dropped_records == 0 && host_record_count_matches;
        const char *host_capture_status = host_capture_complete               ? "complete" :
                                          data.host_phase_dropped_records > 0 ? "dropped" :
                                                                                "incomplete";
        outfile << ",\n    \"host_capture\": {\"status\": \"" << host_capture_status
                << "\", \"expected_records\": " << data.host_phase_submitted_tasks
                << ", \"recorded_records\": " << data.host_submit_records.size()
                << ", \"pool_records\": " << data.host_phase_total_records
                << ", \"dropped_records\": " << data.host_phase_dropped_records << ", \"error\": ";
        if (host_capture_complete) {
            outfile << "null}";
        } else if (data.host_phase_dropped_records > 0) {
            outfile << "\"pool_overflow\"}";
        } else {
            outfile << "\"record_count_mismatch\"}";
        }
    }
    if (data.host_phase_records_present) {
        const std::string host_clock_domain_id = linux_boot_clock_domain_id();
        if (!host_clock_domain_id.empty()) {
            outfile << ",\n    \"host_clock_domain_id\": \"" << host_clock_domain_id << "\"";
        }
    }
    if (!data.core_to_thread.empty()) {
        outfile << ",\n    \"core_to_thread\": [";
        for (size_t i = 0; i < data.core_to_thread.size(); i++) {
            if (i > 0) outfile << ", ";
            outfile << static_cast<int>(data.core_to_thread[i]);
        }
        outfile << "]";
    }
    outfile << "\n  },\n";

    constexpr size_t window_bytes = simpler::dfx::frequency::kWindowBytes;
    const bool requested = data.frequency && data.execution_end;
    if (requested && sampling && !sampling->budget.charge(window_bytes)) {
        ++sampling->refused;
    } else if (requested) {
        auto refund = RAIIScopeGuard([&] {
            if (sampling) sampling->budget.credit(window_bytes);
        });
        const auto &end = *data.execution_end;
        const auto window = data.frequency->window(
            end.start_cycle, end.end_cycle, dfx_feature_end(end, DfxExecutionFeature::ChipSwimlane).resource
        );
        if (sampling && window.aicore.empty() && window.aicpu.empty() && window.hbm.empty()) {
            if (window.issue == simpler::dfx::FrequencyIssue::Overwritten) ++sampling->overwritten;
            else if (window.issue == simpler::dfx::FrequencyIssue::ReadFailed) ++sampling->failed;
            else ++sampling->empty;
        }
        auto write_series = [&outfile](const char *key, const std::vector<simpler::dfx::FrequencyPoint> &points) {
            outfile << ", \"" << key << "\": [";
            for (size_t i = 0; i < points.size(); ++i) {
                if (i) outfile << ", ";
                outfile << "[" << points[i].cycle << ", " << points[i].mhz << "]";
            }
            outfile << "]";
        };
        outfile << "  \"soc_frequency\": {\"period_ns\": " << simpler::dfx::SocFrequency::kPeriodNs
                << ", \"slow_period_ns\": " << simpler::dfx::SocFrequency::kSlowPeriodNs;
        write_series("aicore_mhz", window.aicore);
        write_series("aicpu_mhz", window.aicpu);
        write_series("hbm_mhz", window.hbm);
        outfile << "},\n";
    }

    // A file owns one execution. Within it (core_id, reg_task_id) joins
    // the compact task rows. Calendar appends block index and block count.
    {
        // copy_aicore_buffer already drops r.start_time == 0 slots when
        // collecting from the device side, so no defensive filter here.
        outfile << "  \"" << chip_swimlane_extension_section_name(ChipSwimlaneExtensionSection::AicoreTasks) << "\": ";
        if (aicore_tasks_extension != nullptr) {
            outfile << *aicore_tasks_extension;
        } else {
            outfile << "[";
            bool first = true;
            size_t total = 0;
            for (size_t core_idx = 0; core_idx < data.aicore_records.size(); core_idx++) {
                for (const auto &r : data.aicore_records[core_idx]) {
                    if (!first) outfile << ",";
                    outfile << "\n    [" << core_idx << ", " << TaskId::to_uint64(r.task_token) << ", " << r.reg_task_id
                            << ", " << r.start_time << ", " << r.end_time << ", ";
                    if constexpr (calendar) {
                        outfile << "0, " << (r.percounter_block_shape & 0xffffU) << ", "
                                << (r.percounter_block_shape >> 16);
                    } else {
                        outfile << r.receive_to_start_cycles;
                    }
                    outfile << "]";
                    first = false;
                    total++;
                }
            }
            if (!first) outfile << "\n  ";
            outfile << "]";
            LOG_INFO("  aicore_tasks: %zu records", total);
        }
    }
    if (const auto *graphs = extension(ChipSwimlaneExtensionSection::GraphInstances))
        outfile << ",\n  \"graph_instances\": " << *graphs;
    if (const auto *tables = extension(ChipSwimlaneExtensionSection::GraphKernelIds))
        outfile << ",\n  \"graph_kernel_ids\": " << *tables;
    if (const auto *ranges = extension(ChipSwimlaneExtensionSection::CalendarTaskIdRanges)) {
        outfile << ",\n  \"" << chip_swimlane_extension_section_name(ChipSwimlaneExtensionSection::CalendarTaskIdRanges)
                << "\": " << *ranges;
    }
    if (const auto *task_events = extension(ChipSwimlaneExtensionSection::CalendarTaskEvents)) {
        outfile << ",\n  \"" << chip_swimlane_extension_section_name(ChipSwimlaneExtensionSection::CalendarTaskEvents)
                << "\": " << *task_events;
    }
    if (data.level >= ChipSwimlaneLevel::SCHEDULE_TIMING) {
        outfile << ",\n  \"" << chip_swimlane_extension_section_name(ChipSwimlaneExtensionSection::SchedulerTasks)
                << "\": ";
        if (scheduler_tasks_extension != nullptr) {
            outfile << *scheduler_tasks_extension;
        } else {
            outfile << "{\n    \"producer\": \"aicpu\",\n    \"records\": [";
            bool first = true;
            size_t total = 0;
            for (size_t core_idx = 0; core_idx < data.perf_records.size(); core_idx++) {
                for (const auto &r : data.perf_records[core_idx]) {
                    if (!first) outfile << ",";
                    outfile << "\n    [" << core_idx << ", " << r.reg_task_id << ", " << r.dispatch_time << ", "
                            << r.finish_time << "]";
                    first = false;
                    total++;
                }
            }
            if (!first) outfile << "\n    ";
            outfile << "]\n  }";
            LOG_INFO("  scheduler_tasks: %zu AICPU records", total);
        }
    }

    if (data.level >= ChipSwimlaneLevel::SCHED_PHASES) {
        outfile << ",\n  \"" << chip_swimlane_extension_section_name(ChipSwimlaneExtensionSection::SchedulerRecords)
                << "\": ";
        chip_swimlane_write_scheduler_records(
            outfile, data.sched_phase_records, data.sched_phase_dropped_records, data.recorded_window,
            scheduler_extension
        );

        if (has_aicpu_orch_phases) {
            size_t orch_lanes = static_cast<size_t>(data.num_orch_phase_threads);
            if (orch_lanes == 0 || orch_lanes > data.orch_phase_records.size()) {
                orch_lanes = data.orch_phase_records.size();
            }
            outfile << ",\n  \"aicpu_orchestrator_phases\": [\n";
            for (size_t t = 0; t < orch_lanes; t++) {
                outfile << "    [";
                bool first = true;
                for (const auto &pr : data.orch_phase_records[t]) {
                    if (!first) outfile << ",";
                    outfile << "\n      {\"submit_idx\": " << pr.submit_idx
                            << ", \"task_id\": " << TaskId::to_uint64(pr.task_id)
                            << ", \"start_cycles\": " << pr.start_time << ", \"end_cycles\": " << pr.end_time << "}";
                    first = false;
                }
                if (!first) outfile << "\n    ";
                outfile << "]";
                if (t < orch_lanes - 1) outfile << ",";
                outfile << "\n";
            }
            outfile << "  ]";
        }
    }
    if (data.level >= ChipSwimlaneLevel::SCHED_PHASES ||
        (data.device_execution_ends && data.host_phase_records_present)) {
        if (!data.host_submit_records.empty()) {
            outfile << ",\n  \"host_orchestrator_phases\": [[";
            bool first = true;
            for (const auto &record : data.host_submit_records) {
                if (!first) outfile << ",";
                outfile << "\n      {\"submit_idx\": " << record.index << ", \"task_id\": " << record.payload
                        << ", \"start_host_ns\": " << record.start_ns << ", \"end_host_ns\": " << record.end_ns << "}";
                first = false;
            }
            if (!first) outfile << "\n    ";
            outfile << "]]";
        }
        if (!data.host_upload_records.empty()) {
            outfile << ",\n  \"host_device_uploads\": [";
            bool first = true;
            for (const auto &record : data.host_upload_records) {
                if (!first) outfile << ",";
                outfile << "\n      {\"phase\": \"" << host_phase_kind_name(static_cast<HostPhaseKind>(record.kind))
                        << "\", \"start_host_ns\": " << record.start_ns << ", \"end_host_ns\": " << record.end_ns
                        << ", \"detail\": " << record.payload << "}";
                first = false;
            }
            if (!first) outfile << "\n    ";
            outfile << "]";
        }
    }

    if (aicpu_lifecycle_extension != nullptr) {
        outfile << ",\n  \""
                << chip_swimlane_extension_section_name(ChipSwimlaneExtensionSection::AicpuLifecycleRecords)
                << "\": " << *aicpu_lifecycle_extension;
    }

    outfile << "\n}\n";
    outfile.close();

    if (!outfile) {
        LOG_ERROR("Failed to write JSON file (stream error): %s", filepath.c_str());
        return PTO_RUNTIME_ERR_INTERNAL;
    }

    LOG_INFO("=== JSON Export Complete ===");
    LOG_INFO("File: %s", filepath.c_str());

    return 0;
}

int ChipSwimlaneCollector::finalize(
    ChipSwimlaneUnregisterCallback unregister_cb, const ChipSwimlaneFreeCallback &free_cb
) {
    if (shm_host_ == nullptr) {
        return 0;
    }

    // Publish whatever the writer can still publish, for a caller that never
    // reached `finish_retained_runs()`. Idempotent.
    finish_retained_runs();

    // Joins the writer and then the mgmt + collector threads, in that order,
    // if the caller didn't already (idempotent).
    stop();

    // Only now: the readers whose storage this releases are joined.
    release_retained_run_resources();

    // `stop()` has joined every drain owner and every collector shard, so
    // storage a close could not prove safe to touch is now unreachable by any
    // reader. This is the only point at which that is true: the production
    // close path runs before this, and joining the publisher says nothing about
    // the readers.
    release_deferred_run_storage();

    LOG_DEBUG("Cleaning up performance profiling resources");

    // Every release site below goes through release_one_buffer so an
    // optional halHostRegister unregister and the free stay an inseparable
    // pair — each dev_ptr a register_cb mapped is unregistered before its
    // device memory is freed. On non-SVM platforms register_cb is null, so the
    // unregister branch is a no-op and only the device free runs; the paired
    // host shadows are reclaimed separately by clear_mappings() below.
    // The pairing matters on a2a3, where leaking HAL registrations across
    // init_chip_swimlane() invocations makes back-to-back tests on a reused
    // Worker fail at rc=8 from halHostRegister.

    if (!validate_release_callbacks(unregister_cb, free_cb)) return PTO_RUNTIME_ERR_INTERNAL;

    // Free standalone chip_swimlane_aicore_rotation_table table
    release_one_buffer(aicore_ring_addr_table_dev_, unregister_cb, free_cb);
    aicore_ring_addr_table_dev_ = nullptr;

    // Release framework-owned buffers (recycled pools, done_queue, ready_queue).
    manager_.release_owned_buffers([this, unregister_cb, free_cb](void *p) {
        release_one_buffer(p, unregister_cb, free_cb);
    });

    // Per-core: current buffer + free_queue slots — these were owned by
    // the AICPU side, not the framework. Same drain pattern for both the
    // ChipSwimlaneAicpuTaskBuffer pool and the ChipSwimlaneAicoreTaskBuffer pool.
    auto drain_free_queue = [&](ChipSwimlaneFreeQueue &fq) {
        rmb();
        uint32_t head = fq.head;
        uint32_t tail = fq.tail;
        uint32_t queued = tail - head;
        if (queued > PLATFORM_PROF_SLOT_COUNT) {
            queued = PLATFORM_PROF_SLOT_COUNT;
        }
        for (uint32_t k = 0; k < queued; k++) {
            uint32_t slot = (head + k) % PLATFORM_PROF_SLOT_COUNT;
            release_one_buffer(reinterpret_cast<void *>(fq.buffer_ptrs[slot]), unregister_cb, free_cb);
            fq.buffer_ptrs[slot] = 0;
        }
        fq.head = tail;
    };

    for (int i = 0; i < num_aicore_; i++) {
        ChipSwimlaneAicpuTaskPool *state = get_perf_buffer_state(shm_host_, i);
        release_one_buffer(reinterpret_cast<void *>(state->head.current_buf_ptr), unregister_cb, free_cb);
        state->head.current_buf_ptr = 0;
        drain_free_queue(state->free_queue);

        ChipSwimlaneAicoreTaskPool *ac_state = get_aicore_buffer_state(shm_host_, i);
        release_one_buffer(reinterpret_cast<void *>(ac_state->head.current_buf_ptr), unregister_cb, free_cb);
        ac_state->head.current_buf_ptr = 0;
        drain_free_queue(ac_state->free_queue);
    }

    auto release_phase_pool = [&](ChipSwimlaneAicpuTaskPool *state) {
        release_one_buffer(reinterpret_cast<void *>(state->head.current_buf_ptr), unregister_cb, free_cb);
        state->head.current_buf_ptr = 0;

        rmb();
        uint32_t head = state->free_queue.head;
        uint32_t tail = state->free_queue.tail;
        uint32_t queued = tail - head;
        if (queued > PLATFORM_PROF_SLOT_COUNT) {
            queued = PLATFORM_PROF_SLOT_COUNT;
        }
        for (uint32_t k = 0; k < queued; k++) {
            uint32_t slot = (head + k) % PLATFORM_PROF_SLOT_COUNT;
            release_one_buffer(reinterpret_cast<void *>(state->free_queue.buffer_ptrs[slot]), unregister_cb, free_cb);
            state->free_queue.buffer_ptrs[slot] = 0;
        }
        state->free_queue.head = tail;
    };
    int num_phase_threads = PLATFORM_MAX_AICPU_THREADS;
    for (int t = 0; t < num_phase_threads; t++) {
        release_phase_pool(get_sched_phase_buffer_state(shm_host_, t));
    }
    for (int t = 0; t < num_phase_threads; t++) {
        release_phase_pool(get_orch_phase_buffer_state(shm_host_, t));
    }

    // Main shm: unregister + free as a pair, same as every other buffer.
    // ProfilerBase's set_memory_context handed register_cb == nullptr iff the
    // caller doesn't intend to register, so checking unregister_cb inside
    // release_one_buffer is sufficient — no separate ``was_registered_`` flag.
    device_frequency_.reset();
    release_one_buffer(perf_shared_mem_dev_, unregister_cb, free_cb);
    LOG_DEBUG("Main shm released");

    perf_shared_mem_dev_ = nullptr;
    // Free any malloc'd host shadows still tracked in the manager's
    // malloc_shadows_ — the shm region, rotation table, and per-pool buffers
    // were freed above via release_one_buffer (device pointer only), so their
    // paired shadows (allocated by alloc_paired_buffer on the non-SVM path)
    // never went through release_owned_buffers. clear_mappings() std::free's
    // them. No-op on SVM (host_ptr == dev_ptr, nothing in malloc_shadows_).
    // Matches PMU / DepGen finalize.
    manager_.clear_mappings();
    // shm_host_ aliases freed device/host memory now; null it so is_initialized()
    // reports false, the dtor's "destroyed without finalize()" warning stays
    // quiet, and a re-entrant finalize() / re-init hits the early-out instead of
    // walking freed buffer state. Mirrors PMU/DepGen/ArgsDump collectors.
    shm_host_ = nullptr;
    collected_perf_records_.clear();
    collected_aicore_records_.clear();
    collected_sched_phase_records_.clear();
    collected_orch_phase_records_.clear();
    reset_host_phase_records();
    for (RecordingStore &slot_store : recording_stores_) {
        slot_store.perf.clear();
        slot_store.aicore.clear();
        slot_store.sched_phase.clear();
        slot_store.orch_phase.clear();
        slot_store.counters.clear();
    }
    core_to_thread_.clear();
    has_phase_data_ = false;
    total_perf_collected_ = 0;
    total_sched_phase_collected_ = 0;
    total_orch_phase_collected_ = 0;
    total_aicore_collected_ = 0;
    aicore_skipped_unwritten_ = 0;
    aicore_skipped_overflow_ = 0;
    aicore_skipped_bad_core_ = 0;
    aicore_foreign_identity_ = 0;
    // The region this identity was armed against is gone.
    armed_recording_key_ = 0;
    // And so is every bank inside it, including the ones withdrawn from service:
    // what made a quarantined bank unsafe was a producer writing into storage
    // that no longer exists, so a reinitialized collector starts with all of
    // them again rather than inheriting a permanently narrowed capacity.
    for (int bank = 0; bank < PLATFORM_RUN_TERMINAL_BANKS; ++bank) {
        bank_key_[bank] = 0;
        bank_quarantined_[bank] = false;
    }
    // Read out of the same region, so it goes with it.
    terminal_reported_ = false;
    terminal_snapshot_ = RunTerminalSnapshot{};
    terminal_consistency_ = RunTerminalConsistency{};
    merged_slot_ = -1;
    host_orchestrated_ = false;
    json_extensions_.fill({});
    clear_memory_context();

    LOG_DEBUG("Performance profiling cleanup complete");
    return 0;
}

// ---------------------------------------------------------------------------
// Cross-run collection
// ---------------------------------------------------------------------------
//
// One run's receipt, sealing and file write continue on this host while the
// next run executes on the device. Device execution stays serial and the run
// boundary keeps its completion fence, its terminal read and its execution
// claim. The boundary drains no pipeline and wipes no record store, so a
// predecessor's buffers keep arriving into a store of its own.
//
// Threads: the runtime thread opens and closes recordings, the drain owners
// capture the per-queue cut, the collector shards copy into the recording their
// buffer names, and one writer seals and publishes. The writer
// never waits on a caller, which is what keeps the capacity backstop free of a
// cycle.

namespace {

// Bounded, monotonic artifact-directory identity. A service-local sequence repeats
// across processes, so the directory reservation below is what actually makes
// an artifact path unique; this only labels the file's contents.
std::atomic<uint64_t> g_artifact_dir_seq{0};

}  // namespace

size_t ChipSwimlaneCollector::retained_run_fixed_bytes() const {
    // Everything an admitted recording holds whose size a platform maximum already
    // bounds, plus an allowance for the three paths a run, its reserved
    // directory and its writer keep. Reserved rather than charged, so a recording
    // that has been admitted can never be refused the storage its own artifact
    // needs — a refusal there could only answer by omitting metadata the file is
    // not readable without.
    //
    // `sizeof(RunExport)` already covers the published identity the export
    // carries inline; it is not added a second time here.
    //
    // The terminal snapshot's per-class index vectors are owned storage the
    // `RunExport` shell does not cover: the shell holds the vector objects, not
    // the blocks they allocate. One entry per producer that reported, so two
    // classes bounded by the core count and two by the thread count.
    const size_t terminal_indices =
        (2 * static_cast<size_t>(PLATFORM_MAX_CORES) + 2 * static_cast<size_t>(PLATFORM_MAX_AICPU_THREADS)) *
        sizeof(int);
    return sizeof(RunExport) + static_cast<size_t>(PLATFORM_MAX_CORES) * sizeof(int8_t) +
           static_cast<size_t>(PLATFORM_MAX_CORES) * sizeof(CoreType) +
           static_cast<size_t>(PLATFORM_MAX_AICPU_THREADS) * sizeof(uint32_t) + terminal_indices +
           3 * simpler::dfx::runs::kPathAllowanceBytes;
}

size_t ChipSwimlaneCollector::retained_fixed_overhead() const {
    const size_t shards = static_cast<size_t>(manager_.shard_count() > 0 ? manager_.shard_count() : 1);
    const size_t instances = static_cast<size_t>(num_aicore_) + static_cast<size_t>(PLATFORM_MAX_AICPU_THREADS);
    // Two record classes per instance group, one vector header each, in every
    // slot; plus the per-shard counters, the per-shard recording views (a shard
    // holds its current view and, across one refresh, the new one), the
    // permanent error summary, each slot's bounded run metadata, and the
    // writer's scratch.
    //
    // Four of these scale with how many runs this collector may hold, so a
    // collector left at the default reserves what it always did. `views` does
    // not: `ShardRecordingView` carries its entry array inline, sized to the module
    // ceiling, so its figure rises by one entry per shard view whatever the
    // active limit is. The remaining three are constants.
    const size_t recordings = active_epoch_limit_;
    const size_t skeleton = recordings * shards * 2 * instances * sizeof(std::vector<ChipSwimlaneAicoreTaskRecord>);
    const size_t counters = recordings * shards * sizeof(CollectorShardCounters);
    const size_t views = (2 * shards + 1) * sizeof(ShardRecordingView);
    const size_t buckets = recordings * sizeof(RecordingBucket);
    const size_t tombstones = simpler::dfx::runs::kMaxTombstones * sizeof(uint64_t);
    const size_t recording_metadata = recordings * retained_run_fixed_bytes();
    // Each collector reserves one history, even if a peer currently shares its sampler.
    // This keeps ownership independent when either collector closes first.
    const size_t history = frequency_factory_ && !device_frequency_ ? simpler::dfx::frequency::kHistoryBytes : 0;
    return history + skeleton + counters + views + buckets + tombstones + recording_metadata + sizeof(run_errors_) +
           sizeof(frequency_export_) + simpler::dfx::runs::kWriterScratchBytes;
}

bool ChipSwimlaneCollector::reserve_artifact_directory(const std::string &output_root, std::string *reserved_dir) {
    // Atomic reservation: `mkdir` fails EEXIST without a window, so two
    // processes sharing a prefix take different directories by construction and
    // no identity is derived from a pid, which repeats.
    //
    // Reported rather than stored: the caller publishes it only once every
    // other step has succeeded, so a failure after this cannot leave a
    // directory that reads as ready.
    std::error_code ec;
    std::filesystem::create_directories(output_root, ec);
    if (ec) {
        LOG_ERROR("ChipSwimlane: cannot create output root %s: %s", output_root.c_str(), ec.message().c_str());
        return false;
    }
    for (int k = 0; k < 4096; k++) {
        std::string candidate = output_root + "/swimlane-" + std::to_string(k);
        if (::mkdir(candidate.c_str(), 0755) == 0) {
            *reserved_dir = candidate;
            return true;
        }
        if (errno != EEXIST) {
            LOG_ERROR("ChipSwimlane: cannot reserve %s: %s", candidate.c_str(), std::strerror(errno));
            return false;
        }
    }
    LOG_ERROR("ChipSwimlane: no free artifact directory under %s", output_root.c_str());
    return false;
}

void ChipSwimlaneCollector::configure_retained_runs(bool retain_across_runs, size_t budget_bytes) {
    retain_across_runs_ = retain_across_runs;
    retained_budget_bytes_ = budget_bytes;
}

bool ChipSwimlaneCollector::set_retained_epoch_limit(size_t limit) {
    // Every condition is tested before the single write below, so a refusal
    // leaves this collector byte-for-byte as it was. The caller reaches here
    // through an exported C entry and is not trusted to call it at the right
    // moment: the checks are what establish the moment, not a convention.
    if (limit < simpler::dfx::runs::kMaxOpenEpochs || limit > ChipSwimlaneModule::kMaxOpenEpochs) {
        LOG_ERROR(
            "ChipSwimlane: retained recording limit %zu is outside [%zu, %zu]", limit,
            simpler::dfx::runs::kMaxOpenEpochs, ChipSwimlaneModule::kMaxOpenEpochs
        );
        return false;
    }
    // Sized storage, live readers, a live writer and prepared retention each
    // mean somebody is already reading the table this would resize.
    if (is_initialized() || collector_threads_started() || writer_thread_.joinable() ||
        retained_ready_.load(std::memory_order_acquire)) {
        LOG_ERROR("ChipSwimlane: retained recording limit cannot change once the collector is in use");
        return false;
    }
    {
        // Nothing may be held even if the three tests above were somehow
        // passed by a collector torn down out of order: a slot that is not
        // Free owns records, an identity and possibly a cut.
        std::scoped_lock lk(retained_mu_);
        for (const auto &bucket : retained_runs_) {
            if (bucket.state.load(std::memory_order_acquire) != static_cast<int>(RecordingState::Free)) {
                LOG_ERROR("ChipSwimlane: retained recording limit cannot change while a run is held");
                return false;
            }
        }
        active_epoch_limit_ = limit;
    }
    LOG_INFO("ChipSwimlane: retaining up to %zu runs at once", limit);
    return true;
}

bool ChipSwimlaneCollector::ensure_retained_runs_ready() {
    if (retained_ready_.load(std::memory_order_acquire)) return true;
    if (shm_host_ == nullptr) {
        LOG_ERROR("ChipSwimlane: collector is not initialized, so it can retain no runs");
        return false;
    }
    // The device-side bound is a byte figure, and a release that did not
    // report success leaves bytes this pool may still hold. The release
    // surface reports a status per pointer and no size, so there is no honest
    // figure to carry forward — retention is refused rather than admitted
    // against an occupancy that cannot be stated.
    if (manager_.release_unproven()) {
        LOG_ERROR(
            "ChipSwimlane: refused to retain runs, an earlier buffer release did not report success and its paired "
            "occupancy cannot be established"
        );
        return false;
    }
    size_t fixed = retained_fixed_overhead();
    if (frequency_factory_ && !device_frequency_ &&
        retained_budget_bytes_ < fixed + simpler::dfx::runs::kMinWorkingSetBytes) {
        // Optional history must never prevent opening a task-only collector.
        LOG_INFO("ChipSwimlane: Host frequency history would consume the minimum task working set");
        frequency_factory_ = nullptr;
        fixed = retained_fixed_overhead();
    }
    if (!host_budget_.open(retained_budget_bytes_, fixed)) return false;

    // Twice the paired bytes `init()` seeded, per kind: one replenishment
    // generation beyond the seed is admitted and the rest refused. The seed is
    // a figure growth does not enter, so a pool that grew and one prepared
    // after it get the same cap; the live total that admissions are compared
    // against does include that growth, so a pool already holding more than
    // twice its seed admits nothing further.
    //
    // A kind whose seed is zero has no instance in this run's configuration and
    // so never asks for a block. It takes a small floor rather than zero, which
    // this manager reads as uncapped: the floor is unreachable for such a kind,
    // and "uncapped" would not be. The doubling is clamped, because a wrapped
    // cap would refuse every allocation rather than bound it.
    constexpr size_t kMinPairedCapBytes = sizeof(ChipSwimlaneAicoreTaskBuffer);
    for (int kind = 0; kind < ChipSwimlaneModule::kBufferKinds; kind++) {
        const size_t seeded = manager_.paired_initial(kind);
        const size_t baseline = seeded > kMinPairedCapBytes ? seeded : kMinPairedCapBytes;
        const size_t cap = baseline > SIZE_MAX / 2 ? SIZE_MAX : baseline * 2;
        manager_.set_paired_cap(kind, cap);
    }

    artifact_dir_index_ = g_artifact_dir_seq.fetch_add(1, std::memory_order_relaxed) + 1;
    fatal_.store(false, std::memory_order_release);
    fatal_reason_.clear();
    release_deferred_.store(false, std::memory_order_release);
    retained_aicore_collected_.store(0, std::memory_order_relaxed);
    retained_aicore_foreign_.store(0, std::memory_order_relaxed);
    close_watermark_.store(0, std::memory_order_release);
    for (auto &t : tombstones_)
        t.store(0, std::memory_order_relaxed);
    for (size_t slot = 0; slot < active_epoch_limit_; slot++) {
        retained_runs_[slot].state.store(static_cast<int>(RecordingState::Free), std::memory_order_relaxed);
        retained_runs_[slot].recording_key.store(0, std::memory_order_relaxed);
        retained_runs_[slot].charged_bytes.store(0, std::memory_order_relaxed);
        reset_recording_store(slot, /*reset_merged_view=*/slot == 0);
    }
    set_drain_quantum(simpler::dfx::runs::kDrainQuantum);
    // Armed before the first run is admitted, not at the first cut: a target is
    // captured from the same counters, so they have to have been counting for
    // the whole span the target covers.
    set_run_counters(true);
    // Published last, and it is the whole readiness condition. Every step above
    // either succeeded or undid itself, so no half-prepared collector can be
    // mistaken for a prepared one. No directory is taken here: each run reserves
    // its own under its own prefix, in `run_begin`.
    retained_ready_.store(true, std::memory_order_release);
    try {
        // The writer is part of being prepared: without it a retained run is
        // admitted and never sealed. So a spawn that fails takes the whole
        // preparation back down and reports the failure it was given, leaving a
        // later run free to prepare again.
        start_run_writer();
    } catch (...) {
        release_retained_run_resources();
        throw;
    }
    {
        // The reporting policy moves here, once, and never moves back. It is
        // after the writer because a spawn that throws leaves this collector
        // having retained nothing, and a policy that had already changed could
        // not be taken back down with the rest of the preparation.
        //
        // The clear is what keeps a default run's anonymous losses from
        // downgrading the artifacts of runs retained afterwards: before this
        // point those losses were already answered by their own run's own
        // output, so carrying them across the boundary would report them twice
        // and against runs that never saw them. It happens exactly once -- the
        // latch guards it -- so no later disable and re-enable can erase a loss
        // recorded under retention.
        std::scoped_lock lk(retained_mu_);
        if (!ever_retained_.load(std::memory_order_relaxed)) {
            unattributable_handoffs_.store(0, std::memory_order_relaxed);
            ever_retained_.store(true, std::memory_order_release);
        }
    }
    LOG_INFO("ChipSwimlane: retaining runs, budget %zu B (fixed %zu B)", retained_budget_bytes_, fixed);
    return true;
}

void ChipSwimlaneCollector::start_run_writer() {
    // Nothing to seal until a run can be retained, and the preparation that
    // makes that true is the only caller, so this is both lazy and idempotent.
    // The first retained run closes after its own launch, which is after this —
    // so the writer exists before it can have anything to do.
    if (!retained_ready_.load(std::memory_order_acquire)) return;
    // Joinability, not the flag: it is what `stop_run_writer` tests, so a flag
    // left set by a throwing construction could otherwise claim a writer that
    // does not exist and can never be replaced.
    if (writer_thread_.joinable()) return;
    // The new thread's loop reads this, and its construction is the
    // synchronization point, so it has to be set first.
    writer_running_.store(true, std::memory_order_release);
    try {
        if (writer_thread_factory_) {
            writer_thread_ = writer_thread_factory_([this]() {
                writer_main();
            });
        } else {
            writer_thread_ = std::thread(&ChipSwimlaneCollector::writer_main, this);
        }
    } catch (...) {
        writer_running_.store(false, std::memory_order_release);
        throw;
    }
}

void ChipSwimlaneCollector::stop_run_writer() {
    if (!writer_thread_.joinable()) return;
    {
        std::scoped_lock lk(retained_mu_);
        writer_running_.store(false, std::memory_order_release);
        progress_++;
    }
    retained_cv_.notify_all();
    if (credit_notifier_) credit_notifier_();
    writer_thread_.join();
}

void ChipSwimlaneCollector::finish_retained_runs() {
    if (!retained_ready_.load(std::memory_order_acquire)) return;
    // Stop admitting, then let the writer publish everything up to here. The
    // writer is not joined and nothing is freed: a seal waits on the reader
    // shards' acknowledgement, and those are still running. `stop()` joins the
    // writer; `finalize()` frees.
    {
        std::scoped_lock lk(retained_mu_);
        close_watermark_.store(UINT64_MAX, std::memory_order_release);
        progress_++;
    }
    retained_cv_.notify_all();
    if (credit_notifier_) credit_notifier_();
    std::string ignored;
    (void)flush_retained_runs(simpler::dfx::runs::kCutAckBudgetMs * 8, &ignored);
}

// Teardown scans the whole array rather than the active limit: nothing can
// ever occupy a slot past the limit, so the extra iterations find Free and cost
// nothing — and a collector torn down after an out-of-order reconfiguration
// still reports and releases everything it holds.
void ChipSwimlaneCollector::release_retained_run_resources() {
    if (!retained_ready_.exchange(false, std::memory_order_acq_rel)) return;
    // Reached from `finalize()`, after `stop()` joined the writer and every
    // reader shard. Idempotent through the exchange above, so a second
    // finalize on the same collector releases nothing twice.
    set_drain_quantum(0);
    set_run_counters(false);
    // The pools go back to uncapped, which is what a collector that retains no
    // run has.
    for (int kind = 0; kind < ChipSwimlaneModule::kBufferKinds; kind++) {
        manager_.set_paired_cap(kind, 0);
    }

    // Whatever is still occupied here is storage a *collector shard* was
    // writing. `release_deferred_run_storage()` is the only place that may
    // touch it, and it runs from the same `finalize()` after the joins.
    for (size_t slot = 0; slot < retained_runs_.size(); slot++) {
        if (retained_runs_[slot].state.load(std::memory_order_acquire) == static_cast<int>(RecordingState::Free)) {
            continue;
        }
        release_deferred_.store(true, std::memory_order_release);
        LOG_WARN(
            "ChipSwimlane: run %lu storage is held until the collector threads are joined",
            static_cast<unsigned long>(retained_runs_[slot].recording_key.load(std::memory_order_acquire))
        );
    }
    const auto refused = frequency_export_.refused.exchange(0);
    const auto empty = frequency_export_.empty.exchange(0);
    const auto failed = frequency_export_.failed.exchange(0);
    const auto overwritten = frequency_export_.overwritten.exchange(0);
    if (refused || empty || failed || overwritten) {
        LOG_INFO(
            "ChipSwimlane: frequency windows on device %d: budget=%zu no_samples=%zu read_failed=%zu overwritten=%zu",
            device_id_, refused, empty, failed, overwritten
        );
    }
    host_budget_.close();
    LOG_INFO("ChipSwimlane: retained runs released: %s", run_errors_.report().c_str());
}

// Whole array, for the reason given above `release_retained_run_resources`.
void ChipSwimlaneCollector::release_deferred_run_storage() {
    if (!release_deferred_.exchange(false, std::memory_order_acq_rel)) return;
    for (size_t slot = 0; slot < retained_runs_.size(); slot++) {
        if (retained_runs_[slot].state.load(std::memory_order_acquire) == static_cast<int>(RecordingState::Free)) {
            continue;
        }
        reset_recording_store(slot, /*reset_merged_view=*/false);
        release_run_slot(slot);
    }
}

void ChipSwimlaneCollector::note_host_state_incomplete() {
    if (!retained_ready_.load(std::memory_order_acquire)) return;
    host_state_incomplete_ = true;
}

void ChipSwimlaneCollector::note_host_state_incomplete(uint64_t key) {
    std::lock_guard<std::mutex> lock(retained_mu_);
    const int found = find_run_slot(key);
    if (found < 0) return;
    auto &bucket = retained_runs_[static_cast<size_t>(found)];
    if (bucket.state.load(std::memory_order_acquire) == static_cast<int>(RecordingState::Admitting) &&
        !bucket.host_inputs_closed) {
        bucket.admission_metadata_complete = false;
    }
}

void ChipSwimlaneCollector::publish_fatal(const char *reason) {
    if (reason == nullptr) reason = "unnamed";
    bool first = false;
    {
        // The flag is published under the same mutex a capacity or flush waiter
        // holds across its check and its wait, so a fatal cannot land in the
        // window between them and leave that waiter asleep for good.
        std::scoped_lock lk(retained_mu_);
        if (!fatal_.load(std::memory_order_relaxed)) {
            fatal_.store(true, std::memory_order_release);
            first = true;
            // A display value, and the first thing here that can throw. A
            // reason that cannot be stored leaves the fatal set and unnamed;
            // the flag above, the summary's own copy and the wakeup below do
            // not depend on it.
            try {
                fatal_reason_ = reason;
            } catch (...) {}
        }
        progress_++;
    }
    // Recorded in the permanent summary, not only in the flag: a writer that
    // died before sealing anything leaves no recording-scoped verdict, and a flush
    // that tested only those rows would call that a clean collector. The
    // summary writes through snprintf into its own fixed buffer, so it needs
    // nothing this path may be out of.
    if (first) run_errors_.record_fatal(reason);
    // Ahead of the log line, because the log line is not a non-throwing call:
    // with no writer bound the host logger takes its synchronous path, which
    // constructs the process file sink and assigns its directory string. Every
    // caller that could otherwise wait for a count no one will reach — a
    // capacity wait, a flush barrier — is released before that can matter, and
    // a diagnostic that throws cannot replace the failure that brought us
    // here.
    retained_cv_.notify_all();
    if (credit_notifier_) credit_notifier_();
    if (first) {
        try {
            LOG_ERROR("ChipSwimlane fatal: %s", reason);
        } catch (...) {}
    }
}

void ChipSwimlaneCollector::note_boundary_close_failed() {
    // A fixed reason, not a composed one: the caller reaches here from a
    // publication that already failed, so nothing a waiter reads may depend on
    // building a string.
    static constexpr const char *kReason = "a run boundary could not close its recording";
    publish_fatal(kReason);
}

void ChipSwimlaneCollector::set_fatal(const std::string &reason) { publish_fatal(reason.c_str()); }

void ChipSwimlaneCollector::note_transport_progress() {
    if (!retained_ready_.load(std::memory_order_acquire)) return;
    {
        std::scoped_lock lk(retained_mu_);
        progress_++;
    }
    retained_cv_.notify_all();
    if (credit_notifier_) credit_notifier_();
}

bool ChipSwimlaneCollector::reclaim_graph_kernel_ids(size_t slot, size_t bytes) {
    // Serialize with extension publication and other late shards. The writer
    // cannot move pending until all shards have released their references.
    std::scoped_lock lock(retained_mu_);
    auto &bucket = retained_runs_[slot];
    auto &ids = bucket.pending.json_extensions[static_cast<size_t>(ChipSwimlaneExtensionSection::GraphKernelIds)];
    if (ids.empty() && !bucket.graph_kernel_ids_evicted) return false;

    // Transfer the table's charge directly. Crediting it first would let a
    // different recording take the space before the waiting row can use it.
    const size_t held = ids.empty() ? 0 : extension_charge(ids.size());
    if (bytes > held) {
        if (!host_budget_.charge(bytes - held)) return false;
        bucket.charged_bytes.fetch_add(bytes - held, std::memory_order_acq_rel);
    }
    std::string{}.swap(ids);
    bucket.graph_kernel_ids_evicted = true;
    if (held > bytes) credit_run_bytes(slot, held - bytes);
    return true;
}

bool ChipSwimlaneCollector::charge_run_bytes(size_t slot, size_t bytes, bool record_storage) {
    if (!retained_ready_.load(std::memory_order_acquire)) return true;
    if (bytes == 0) return true;
    if (slot >= retained_runs_.size()) return false;
    if (!host_budget_.charge(bytes)) {
        RecordingBucket &bucket = retained_runs_[slot];
        if (record_storage && bucket.pending.level == ChipSwimlaneLevel::TASK_TIMING &&
            reclaim_graph_kernel_ids(slot, bytes)) {
            return true;
        }
        // Withdraw retention for the rest of this recording rather than blocking
        // this shard: a shard parked here is a shard that cannot acknowledge a
        // reference release, which is exactly what the publisher is waiting
        // for. Receipts keep counting and the verdict reports the loss.
        if (bucket.retain.exchange(false, std::memory_order_acq_rel)) {
            LOG_WARN(
                "ChipSwimlane: run %lu stops retaining records — %zu B would exceed the %zu B budget",
                static_cast<unsigned long>(bucket.recording_key.load(std::memory_order_acquire)), bytes,
                host_budget_.limit()
            );
        }
        return false;
    }
    retained_runs_[slot].charged_bytes.fetch_add(bytes, std::memory_order_acq_rel);
    return true;
}

void ChipSwimlaneCollector::credit_run_bytes(size_t slot, size_t bytes) {
    if (bytes == 0 || slot >= retained_runs_.size()) return;
    host_budget_.credit(bytes);
    RecordingBucket &bucket = retained_runs_[slot];
    size_t held = bucket.charged_bytes.load(std::memory_order_acquire);
    while (true) {
        const size_t next = bytes > held ? 0 : held - bytes;
        if (bucket.charged_bytes.compare_exchange_weak(held, next, std::memory_order_acq_rel)) return;
    }
}

bool ChipSwimlaneCollector::admit_run_metadata(size_t slot) {
    // Measured at the sources, before any copy exists, and conservatively: the
    // charge counts what a copy can allocate, never only what it shows.
    size_t total = 0;
    auto add = [&total](size_t bytes) {
        if (bytes > SIZE_MAX - total) return false;
        total += bytes;
        return true;
    };

    // Extensions are not a term here. Each is charged against its own run's
    // bucket by `set_json_extension` at the moment it is published, which is
    // the only point at which the run that produced it is known; charging the
    // resident copy at a close would charge whichever run last filled it, and
    // would charge this run twice for a section it already paid for.

    // Capacity and not size, for the same reason: charging the source's reserve
    // is the direction that cannot come out short.
    size_t submit_bytes = 0;
    size_t upload_bytes = 0;
    if (!simpler::dfx::runs::checked_bytes(host_submit_records_.capacity(), sizeof(HostPhaseRecord), &submit_bytes)) {
        return false;
    }
    if (!simpler::dfx::runs::checked_bytes(host_upload_records_.capacity(), sizeof(HostPhaseRecord), &upload_bytes)) {
        return false;
    }
    if (!add(submit_bytes) || !add(upload_bytes)) return false;
    return charge_run_bytes(slot, total);
}

bool ChipSwimlaneCollector::read_shm_field(const volatile void *host_field, void *dst, size_t size) {
    if (dst == nullptr || host_field == nullptr || shm_host_ == nullptr || size == 0) return false;
    const auto base = reinterpret_cast<uintptr_t>(shm_host_);
    const auto field = reinterpret_cast<uintptr_t>(host_field);
    if (field < base || size > shm_size_ || field - base > shm_size_ - size) {
        LOG_ERROR("ChipSwimlane: a field of %zu bytes lies outside the shared region", size);
        return false;
    }
    void *dev = manager_.shared_mem_dev();
    if (dev == nullptr || dev == shm_host_) {
        // Host and device share the region, so the bytes are already in place
        // and a transfer would be the shadow write this exists to avoid.
        std::memcpy(dst, const_cast<const void *>(host_field), size);
        return true;
    }
    void *dev_field = static_cast<char *>(dev) + (field - base);
    return profiling_copy_from_device(dst, dev_field, size) == 0;
}

int ChipSwimlaneCollector::find_run_slot(uint64_t recording_key) const {
    for (size_t slot = 0; slot < active_epoch_limit_; slot++) {
        if (retained_runs_[slot].state.load(std::memory_order_acquire) == static_cast<int>(RecordingState::Free)) {
            continue;
        }
        if (retained_runs_[slot].recording_key.load(std::memory_order_acquire) == recording_key)
            return static_cast<int>(slot);
    }
    return -1;
}

bool ChipSwimlaneCollector::run_is_tombstoned(uint64_t recording_key) const {
    for (const auto &t : tombstones_) {
        if (t.load(std::memory_order_relaxed) == recording_key) return true;
    }
    return false;
}

void ChipSwimlaneCollector::record_run_tombstone(uint64_t recording_key) {
    const size_t cursor = tombstone_cursor_.fetch_add(1, std::memory_order_relaxed);
    tombstones_[cursor % tombstones_.size()].store(recording_key, std::memory_order_relaxed);
}

void ChipSwimlaneCollector::bump_control_view() {
    // Publish the table, then make every shard adopt it before returning. A
    // shard reads the control epoch before refreshing, so an ack can never
    // describe a view taken before this change.
    if (!request_run_reference_release(simpler::dfx::runs::kControlAckBudgetMs)) {
        set_fatal("a collector shard did not acknowledge the recording table in time");
    }
}

bool ChipSwimlaneCollector::run_begin(
    uint64_t recording_key, const std::string &output_prefix, ChipSwimlaneLevel level, const CoreType *core_types,
    int core_type_count, bool host_orchestrated, const NativeRunArtifactIdentity *artifact_identity,
    simpler::dfx::runs::AdmissionRefusal *why
) {
    if (!retain_across_runs_ && !retained_ready_.load(std::memory_order_acquire)) return false;
    return begin_run_window(
        recording_key, output_prefix, level, core_types, core_type_count, host_orchestrated, artifact_identity, why,
        nullptr
    );
}

bool ChipSwimlaneCollector::run_begin_execution(
    uint64_t key, const std::string &output_prefix, ChipSwimlaneLevel level, const CoreType *core_types,
    int core_type_count, bool host_orchestrated, const NativeRunArtifactIdentity *artifact_identity,
    simpler::dfx::runs::AdmissionRefusal *why, simpler::dfx::HostInvocation host_invocation
) {
    if (why != nullptr) *why = simpler::dfx::runs::AdmissionRefusal::Fatal;
    if (!simpler::dfx::ExecutionService::is_recording_key(key)) return false;
    return begin_run_window(
        key, output_prefix, level, core_types, core_type_count, host_orchestrated, artifact_identity, why, nullptr,
        nullptr, host_invocation
    );
}

bool ChipSwimlaneCollector::begin_recorded_window(
    uint64_t recording_key, const RunExport &metadata, const CoreType *core_types, int core_type_count,
    const simpler::dfx::HostPhaseRecordStore *host_records, simpler::dfx::runs::AdmissionRefusal *why,
    simpler::dfx::RecordingOutput output
) {
    if (why != nullptr) *why = simpler::dfx::runs::AdmissionRefusal::Fatal;
    if (metadata.num_aicore < 0 || metadata.num_aicore > num_aicore_ ||
        metadata.core_types.size() > static_cast<size_t>(num_aicore_) ||
        metadata.core_to_thread.size() > static_cast<size_t>(PLATFORM_MAX_CORES) ||
        metadata.level < ChipSwimlaneLevel::TASK_TIMING || metadata.level > ChipSwimlaneLevel::ORCH_PHASES)
        return false;
    if (!metadata.perf_records.empty() || !metadata.aicore_records.empty() || !metadata.sched_phase_records.empty() ||
        !metadata.orch_phase_records.empty() ||
        std::any_of(metadata.json_extensions.begin(), metadata.json_extensions.end(), [](const auto &extension) {
            return !extension.empty();
        }))
        return false;
    if (core_types == nullptr) {
        core_types = metadata.core_types.data();
        core_type_count = static_cast<int>(metadata.core_types.size());
    }
    if (core_type_count < 0 || core_type_count > num_aicore_) return false;
    return begin_run_window(
        recording_key, metadata.output_prefix, metadata.level, core_types, core_type_count, metadata.host_orchestrated,
        &metadata.artifact_identity, why, &metadata, host_records, {}, std::move(output)
    );
}

bool ChipSwimlaneCollector::begin_run_window(
    uint64_t recording_key, const std::string &output_prefix, ChipSwimlaneLevel level, const CoreType *core_types,
    int core_type_count, bool host_orchestrated, const NativeRunArtifactIdentity *artifact_identity,
    simpler::dfx::runs::AdmissionRefusal *why, const RunExport *recorded_metadata,
    const simpler::dfx::HostPhaseRecordStore *host_records, simpler::dfx::HostInvocation host_invocation,
    simpler::dfx::RecordingOutput output
) {
    if (why != nullptr) *why = simpler::dfx::runs::AdmissionRefusal::Fatal;
    const bool device_execution_ends = simpler::dfx::ExecutionService::is_recording_key(recording_key);
    if (recorded_metadata != nullptr && recorded_metadata->device_execution_ends != device_execution_ends) {
        return false;
    }
    std::error_code path_error;
    const auto absolute_root = std::filesystem::absolute(output_prefix, path_error);
    if (path_error) return false;
    const auto resolved_root = std::filesystem::weakly_canonical(absolute_root, path_error);
    if (path_error) return false;
    const std::string frozen_prefix = resolved_root.string();
    // The fixed per-run budget includes the longest temporary file path.
    constexpr size_t digits = std::numeric_limits<uint64_t>::digits10 + 1;
    constexpr size_t execution_suffix = sizeof("/execution_/chip_swimlane_records.json.tmp") + digits;
    constexpr size_t recording_suffix = sizeof("/recording_") - 1 + digits;
    const size_t suffix = device_execution_ends ? execution_suffix + (recorded_metadata ? recording_suffix : 0) :
                                                  sizeof("/swimlane-4095/records_e.json.tmp") + digits;
    if (frozen_prefix.size() + suffix > simpler::dfx::runs::kPathAllowanceBytes) {
        LOG_ERROR(
            "ChipSwimlane: run %lu refused, its output prefix of %zu bytes exceeds the %zu byte allowance",
            static_cast<unsigned long>(recording_key), frozen_prefix.size(), simpler::dfx::runs::kPathAllowanceBytes
        );
        return false;
    }
    if (!ensure_retained_runs_ready()) return false;
    // A shared recording directory belongs to the DFX service. Only the
    // collector's own reservation may be removed on admission failure.
    std::string reserved_dir;
    if (!device_execution_ends) {
        if (!reserve_artifact_directory(frozen_prefix, &reserved_dir)) return false;
    } else if (recorded_metadata && !output) {
        output = simpler::dfx::RecordingOutput(resolved_root);
    }
    const bool direct_destination = !device_execution_ends && !retain_across_runs_ && !recorded_metadata;
    // Given back by `rmdir` alone, never recursively and never by unlinking a
    // file: nothing has published into it yet, and anything that has is not
    // this reservation's to remove.
    auto discard_reservation = [&reserved_dir]() {
        if (reserved_dir.empty()) return;
        if (::rmdir(reserved_dir.c_str()) != 0) {
            LOG_WARN("ChipSwimlane: %s is kept; it could not be removed", reserved_dir.c_str());
        }
        reserved_dir.clear();
    };
    auto reservation_guard = RAIIScopeGuard([&] {
        if (!reserved_dir.empty()) (void)::rmdir(reserved_dir.c_str());
    });
    // Driver initialization and the last release must run outside the admission lock.
    std::shared_ptr<simpler::dfx::SocFrequency> frequency;
    if (device_execution_ends && level >= ChipSwimlaneLevel::TASK_TIMING && (device_frequency_ || frequency_factory_)) {
        frequency = device_frequency_ ? device_frequency_ : frequency_factory_(device_id_);
        if (!frequency) {
            static std::once_flag warned;
            std::call_once(warned, [this] {
                LOG_WARN("ChipSwimlane: SoC frequency unavailable for device %d", device_id_);
            });
        }
    }
    size_t slot = 0;
    {
        std::unique_lock<std::mutex> lk(retained_mu_);
        // No capacity wait. This runs under the caller's lane mutex and, on
        // the serial route, under the GIL, so parking here stops every other
        // waiter on that lane — including the retirement that would free the
        // slot being waited for. Capacity is instead decided before the lane
        // commits to this run, and a run that reaches here has already been
        // granted a slot by that decision; a refusal is reported so the caller
        // can park outside both locks and re-attempt.
        if (fatal_.load(std::memory_order_acquire)) {
            LOG_ERROR(
                "ChipSwimlane: run %lu refused, the collector is fatal", static_cast<unsigned long>(recording_key)
            );
            discard_reservation();
            return false;
        }
        if (device_execution_ends && find_run_slot(recording_key) >= 0) return false;
        if (direct_destination) {
            for (const auto &existing : retained_runs_) {
                if (existing.state.load(std::memory_order_acquire) == static_cast<int>(RecordingState::Free)) continue;
                if (existing.pending.direct_destination && existing.pending.output_prefix == frozen_prefix) {
                    if (why != nullptr) *why = simpler::dfx::runs::AdmissionRefusal::Capacity;
                    discard_reservation();
                    return false;
                }
            }
        }
        bool found = false;
        for (size_t i = 0; i < active_epoch_limit_; i++) {
            if (retained_runs_[i].state.load(std::memory_order_acquire) == static_cast<int>(RecordingState::Free)) {
                slot = i;
                found = true;
                break;
            }
        }
        if (!found) {
            if (why != nullptr) *why = simpler::dfx::runs::AdmissionRefusal::Capacity;
            LOG_ERROR(
                "ChipSwimlane: run %lu refused, every retained bucket is still unpublished",
                static_cast<unsigned long>(recording_key)
            );
            discard_reservation();
            return false;
        }

        RecordingBucket &bucket = retained_runs_[slot];
        auto admission_guard = RAIIScopeGuard([&] {
            bucket.pending = RunExport{};
            bucket.output = {};
            if (!bucket.artifact_dir.empty()) (void)::rmdir(bucket.artifact_dir.c_str());
            bucket.artifact_dir.clear();
            host_budget_.credit(bucket.charged_bytes.exchange(0, std::memory_order_acq_rel));
            bucket.recording_key.store(0, std::memory_order_release);
            std::scoped_lock loss_lock(bucket.loss_mu);
            bucket.loss_state = LossState::Free;
            bucket.loss_key = 0;
            bucket.device_execution_ends = false;
        });
        {
            // The identity this bucket's loss is charged against moves to the
            // new run in the same critical section that zeroes its counters and
            // reopens them, so a drain shard holding `loss_mu` either charges
            // the predecessor before the reset or fails the identity check
            // after it. There is no state in which it can add to the
            // successor's figures.
            std::scoped_lock loss_lk(bucket.loss_mu);
            bucket.loss_key = recording_key;
            bucket.loss_state = LossState::Open;
            bucket.transport_retired = 0;
            bucket.transport_retired_records = 0;
            bucket.last_published_sequence = 0;
            bucket.recorded_window = recorded_metadata != nullptr;
            bucket.device_execution_ends = device_execution_ends;
        }
        bucket.recording_key.store(recording_key, std::memory_order_release);
        bucket.retain.store(true, std::memory_order_relaxed);
        bucket.target_installed = false;
        bucket.cut_slot = -1;
        bucket.cut_request = 0;
        bucket.pending = RunExport{};
        bucket.pending.output_prefix = frozen_prefix;
        bucket.pending.level = level;
        bucket.pending.frequency = frequency;
        bucket.pending.armed_recording_key = recording_key;
        bucket.pending.recorded_window = recorded_metadata != nullptr;
        bucket.pending.device_execution_ends = bucket.device_execution_ends;
        bucket.pending.host_invocation = host_invocation;
        bucket.host_inputs_closed = false;
        bucket.graph_kernel_ids_evicted = false;
        bucket.pending.direct_destination = direct_destination;
        // The submission this run's records belong to, owned by the export the
        // writer publishes from. A caller with none to state leaves the
        // all-zero nonce, which is the only value a reader may not match on.
        if (artifact_identity != nullptr) {
            bucket.pending.artifact_identity = *artifact_identity;
        }
        // The directory becomes the bucket's here, under the same lock that
        // installs the identity, so no exit after this point can leave it owned
        // by nobody.
        bucket.output = std::move(output);
        bucket.artifact_dir = std::move(reserved_dir);
        reserved_dir.clear();
        bucket.terminal_ok = false;
        bucket.charged_bytes.store(0, std::memory_order_relaxed);
        bucket.verdict = simpler::dfx::runs::CollectionVerdict{};
        // A Program needs both its one END receipt and its own lane types.
        // Without the latter the converter could select a different kernel.
        const bool program = device_execution_ends && !recorded_metadata;
        const size_t core_type_bytes =
            core_types && core_type_count > 0 ? static_cast<size_t>(core_type_count) * sizeof(CoreType) : 0;
        if (program && !charge_run_bytes(slot, kReceiptBytes + core_type_bytes)) {
            if (why != nullptr) *why = simpler::dfx::runs::AdmissionRefusal::Capacity;
            return false;
        }
        // After the charge ledger is zeroed and the verdict is initialized, or
        // this recording's first charge would be erased by its own reset and a
        // refusal recorded here would be overwritten a line later.
        //
        // This run's own metadata, from its own prepared runtime: the resident
        // copies belong to whichever run launched last, so a close that read
        // them while a successor had already armed would publish the
        // successor's core types as this run's.
        //
        // Charged before the copy, like every other caller-sized thing this
        // collector keeps. A refusal keeps no bytes the budget said it could
        // not pay for -- the vector stays empty -- and is remembered on the
        // bucket, because the close's own charge is a different allocation that
        // a sibling's publication can make succeed in between.
        bucket.pending.core_types.clear();
        bucket.pending.host_orchestrated = host_orchestrated;
        bucket.admission_metadata_complete = true;
        if (core_type_bytes != 0) {
            if (program || charge_run_bytes(slot, core_type_bytes)) {
                bucket.pending.core_types.assign(core_types, core_types + core_type_count);
            } else {
                bucket.admission_metadata_complete = false;
                LOG_ERROR(
                    "ChipSwimlane: run %lu publishes without its core types -- the %zu B budget cannot admit %zu B",
                    static_cast<unsigned long>(recording_key), host_budget_.limit(), core_type_bytes
                );
            }
        }
        if (recorded_metadata != nullptr) {
            // The snapshot owns preparation-only metadata. No delayed shared
            // header, terminal or resident Host publication can replace it.
            const auto &source = *recorded_metadata;
            const auto &submit = source.host_submit_records;
            const auto &upload = source.host_upload_records;
            size_t submit_count = submit.size();
            size_t upload_count = upload.size();
            if (host_records != nullptr) {
                submit_count = 0;
                upload_count = 0;
                host_records->for_each_finished_record([&](const HostPhaseRecord &record) {
                    const auto kind = static_cast<HostPhaseKind>(record.kind);
                    if (host_phase_kind_submits_task(kind)) ++submit_count;
                    if (host_phase_kind_is_device_upload(kind)) ++upload_count;
                });
            }
            size_t bytes = 0;
            auto add = [&bytes](size_t count, size_t size) {
                size_t term = 0;
                if (!simpler::dfx::runs::checked_bytes(count, size, &term) || term > SIZE_MAX - bytes) return false;
                bytes += term;
                return true;
            };
            bool fits = add(source.core_to_thread.capacity(), sizeof(int8_t)) &&
                        add(host_records ? submit_count : submit.capacity(), sizeof(HostPhaseRecord)) &&
                        add(host_records ? upload_count : upload.capacity(), sizeof(HostPhaseRecord));
            if (fits && charge_run_bytes(slot, bytes)) {
                bucket.pending.num_aicore = source.num_aicore;
                bucket.pending.num_orch_phase_threads = source.num_orch_phase_threads;
                bucket.pending.core_to_thread = source.core_to_thread;
                bucket.pending.host_phase_records_present = source.host_phase_records_present;
                if (host_records != nullptr) {
                    auto &saved_submit = bucket.pending.host_submit_records;
                    auto &saved_upload = bucket.pending.host_upload_records;
                    saved_submit.reserve(submit_count);
                    saved_upload.reserve(upload_count);
                    host_records->for_each_finished_record([&](const HostPhaseRecord &record) {
                        const auto kind = static_cast<HostPhaseKind>(record.kind);
                        if (host_phase_kind_submits_task(kind)) saved_submit.push_back(record);
                        if (host_phase_kind_is_device_upload(kind)) saved_upload.push_back(record);
                    });
                    // In-place sorting has no payload-sized temporary allocation.
                    auto earlier = [](const HostPhaseRecord &a, const HostPhaseRecord &b) {
                        return a.start_ns < b.start_ns;
                    };
                    std::sort(saved_submit.begin(), saved_submit.end(), earlier);
                    std::sort(saved_upload.begin(), saved_upload.end(), earlier);
                } else {
                    bucket.pending.host_submit_records = submit;
                    bucket.pending.host_upload_records = upload;
                }
                bucket.pending.host_phase_submitted_tasks = source.host_phase_submitted_tasks;
                bucket.pending.host_phase_total_records = source.host_phase_total_records;
                bucket.pending.host_phase_dropped_records = source.host_phase_dropped_records;
            } else {
                bucket.admission_metadata_complete = false;
            }
            if (source.host_phase_records_present &&
                (source.host_phase_dropped_records != 0 || submit_count != source.host_phase_submitted_tasks))
                bucket.admission_metadata_complete = false;
            bucket.verdict.metadata_complete = bucket.admission_metadata_complete;
        }
        reset_recording_store(slot, /*reset_merged_view=*/false);

        // The per-run collector state a producer and an exporter both read.
        // Deliberately not `begin_run`: that clears the one record store, which
        // is exactly what a predecessor's still-arriving buffers need to keep.
        output_prefix_ = frozen_prefix;
        chip_swimlane_level_ = level;
        json_extensions_.fill({});
        // Host-side per-run state, cleared for the same reason the extensions
        // are. `run_close` copies whatever the collector holds into
        // this recording's metadata, and the collector holds one copy across every
        // run it serves, so a run that produces none of it carries none rather
        // than its predecessor's. The vectors keep their capacity: the
        // metadata charge is taken from capacity and is conservative by
        // design, so carrying it forward can only over-charge.
        reset_host_phase_records();
        host_state_incomplete_ = false;
        bucket.state.store(static_cast<int>(RecordingState::Admitting), std::memory_order_release);
        if (bucket.pending.device_execution_ends) execution_end_windows_.fetch_add(1, std::memory_order_release);
        admission_guard.dismiss();
    }
    validate_run_pool();
    // Every shard must see this recording before the device can publish into it,
    // or its first buffers would be classified as belonging to no bucket.
    bump_control_view();
    return !fatal_.load(std::memory_order_acquire);
}

void ChipSwimlaneCollector::run_close(
    uint64_t recording_key, bool device_execution_complete, bool device_producers_stopped
) {
    if (!retained_ready_.load(std::memory_order_acquire)) return;
    const int found = find_run_slot(recording_key);
    if (found < 0) return;
    const size_t slot = static_cast<size_t>(found);
    RecordingBucket &bucket = retained_runs_[slot];

    // Device-side capture, on the teardown thread, past this run's device
    // completion. A successor may already have launched and be producing into
    // the same ready queues; the cut's target stays sound because those queues
    // are FIFO and every entry this run will publish was queued before any of
    // the successor's. The terminal bank is this run's either way — a bank is
    // held by the recording that acquired it and is settled only by that recording's
    // own close, so a successor cannot be holding the one resolved below.
    //
    // Every read below lands in this bucket's own storage. Nothing is written
    // into the host shadow: the drain owners keep refreshing their queue
    // cursors and pool metadata there for as long as they run, and a bulk — or
    // even a narrow — write from this thread would put a second writer on words
    // that have exactly one.
    // No scalar is taken here. The collector-wide counter has no identity and
    // the drain thread may retire a predecessor's hand-off long after that run
    // closed, so reading it at a run boundary charges whichever run happens to
    // be closing. This recording's own figure was accumulated by
    // `on_handoff_retired`, from the identity each descriptor published.
    bool reads_ok = true;
    uint64_t total_device = 0;
    uint64_t dropped_device = 0;
    for (int i = 0; i < num_aicore_; i++) {
        ChipSwimlaneActiveHead head{};
        ChipSwimlaneAicpuTaskPool *state = get_perf_buffer_state(shm_host_, i);
        if (!read_shm_field(&state->head, &head, sizeof(head))) {
            reads_ok = false;
            break;
        }
        total_device += head.total_record_count;
        dropped_device += head.dropped_record_count;
    }
    bucket.live.mirror_ok = reads_ok;
    bucket.live.aicpu_task_total = total_device;
    bucket.live.aicpu_task_dropped = dropped_device;
    bucket.live.live_ok = reads_ok;

    // Caller-sized metadata is admitted before a byte of it is copied. A
    // refusal after the copy could only answer by keeping storage the budget
    // said it could not pay for, or by freeing records whose readers have not
    // been released yet — neither of which the hard total bound survives.
    const bool metadata_admitted = bucket.device_execution_ends || admit_run_metadata(slot);
    // Three ways this recording's metadata can fall short of its run: a budget that
    // could not admit the caller-sized part at admission, one that could not
    // admit it at close, and a host-side publication that did not complete.
    // They settle the same way — the artifact carries what there is and says so
    // — so a run whose publication failed can never be read as one that had
    // nothing to publish. The admission term is remembered rather than
    // recomputed: a sibling bucket publishing in between can credit enough for
    // the close's own charge to succeed, which would otherwise make this flag
    // claim completeness for a run whose core types were dropped.
    {
        std::lock_guard<std::mutex> lock(retained_mu_);
        bucket.host_inputs_closed = true;
        bucket.verdict.metadata_complete = bucket.admission_metadata_complete && metadata_admitted &&
                                           (bucket.device_execution_ends || !host_state_incomplete_);
    }

    ChipSwimlaneDataHeader *header = get_chip_swimlane_header(shm_host_);
    uint32_t num_orch_phase_threads = 0;
    if (read_shm_field(&header->num_orch_phase_threads, &num_orch_phase_threads, sizeof(uint32_t))) {
        bucket.pending.num_orch_phase_threads = num_orch_phase_threads;
    }
    std::array<int8_t, PLATFORM_MAX_CORES> core_to_thread{};
    if (read_shm_field(header->core_to_thread, core_to_thread.data(), core_to_thread.size())) {
        bucket.pending.core_to_thread.assign(core_to_thread.begin(), core_to_thread.end());
    } else {
        bucket.pending.core_to_thread.assign(static_cast<size_t>(PLATFORM_MAX_CORES), -1);
    }
    bucket.pending.num_aicore = num_aicore_;
    // `core_types` and `host_orchestrated` are deliberately not read here. The
    // collector holds one resident copy of each, written by whichever run
    // launched last, so under an early-enqueued successor this close would
    // publish the successor's values as this run's. `run_begin` captured this
    // run's own at admission.
    if (!bucket.device_execution_ends && metadata_admitted) {
        // `json_extensions` is deliberately not copied from the collector here.
        // A retained run's sections were charged and stored into this bucket by
        // `set_json_extension` under this run's own recording, because a publication
        // lands before the close and after a successor's admission; reading the
        // resident copy would publish whichever run last filled it.
        bucket.pending.host_submit_records = host_submit_records_;
        bucket.pending.host_upload_records = host_upload_records_;
        // The publication's own figures travel with its records. The writer's
        // host-capture status compares the two, so deriving presence from an
        // empty vector and leaving the counts at zero would report every
        // retained run's capture as a count mismatch.
        bucket.pending.host_phase_records_present = host_phase_records_present_;
        bucket.pending.host_phase_submitted_tasks = host_phase_submitted_tasks_;
        bucket.pending.host_phase_total_records = host_phase_total_records_;
        bucket.pending.host_phase_dropped_records = host_phase_dropped_records_;
    } else if (!metadata_admitted) {
        // Reported in the artifact rather than left to be inferred from a
        // missing section. The records this recording already holds are untouched:
        // nothing may be freed before its readers are proved released.
        LOG_ERROR(
            "ChipSwimlane: run %lu publishes without its caller-sized metadata — the %zu B budget "
            "cannot admit it",
            static_cast<unsigned long>(recording_key), host_budget_.limit()
        );
    }
    bucket.pending.sched_phase_dropped_records.assign(static_cast<size_t>(PLATFORM_MAX_AICPU_THREADS), 0);
    for (int t = 0; !bucket.device_execution_ends && t < PLATFORM_MAX_AICPU_THREADS; t++) {
        ChipSwimlaneAicpuSchedPhasePool *state = get_sched_phase_buffer_state(shm_host_, t);
        uint32_t dropped = 0;
        if (!read_shm_field(&state->head.dropped_record_count, &dropped, sizeof(dropped))) {
            bucket.live.mirror_ok = false;
            break;
        }
        bucket.pending.sched_phase_dropped_records[static_cast<size_t>(t)] = dropped;
    }

    // The bank this run holds, by recording. A retained run's snapshot is consumed
    // into its own bucket rather than reported, and the bucket outlives the
    // bank — so that copy is this path's consumer proof and the bank is handed
    // on straight after it. A run that did not complete reads nothing, and then
    // the question is only whether anything can still be writing there: with
    // every producer proved stopped the bank is free and its contents are
    // discarded unread, and without that proof it is withdrawn, because a
    // producer may still be writing into it.
    const int held_bank = run_terminal_bank_of(recording_key);
    if (device_execution_complete) {
        if (held_bank >= 0) {
            bucket.terminal = read_run_terminal_snapshot(static_cast<uint32_t>(held_bank), recording_key);
            bucket.terminal_ok = bucket.terminal.transport_ok;
            if (bucket.device_execution_ends && bucket.terminal_ok) {
                const auto &dropped = bucket.terminal.scheduler_dropped_records;
                bucket.pending.sched_phase_dropped_records.assign(dropped.begin(), dropped.end());
            }
            release_run_terminal_bank(recording_key);
        }
    } else if (held_bank >= 0) {
        if (device_producers_stopped) {
            discard_run_terminal_bank(recording_key);
        } else {
            quarantine_run_terminal_bank(recording_key);
        }
    }

    install_run_cut(slot);
}

void ChipSwimlaneCollector::install_run_cut(size_t slot) {
    RecordingBucket &bucket = retained_runs_[slot];
    const uint64_t recording_key = bucket.recording_key.load(std::memory_order_acquire);
    // Arm the per-queue cut. Every buffer this run will ever publish is already
    // in a device ready queue at this instant, so each queue's target is finite
    // and a successor's later traffic cannot discharge it.
    uint64_t request = 0;
    bucket.cut_slot = cut_arm(&request);
    bucket.cut_request = request;
    if (bucket.cut_slot < 0) {
        LOG_WARN("ChipSwimlane: no cut slot for recording %lu", static_cast<unsigned long>(recording_key));
    } else if (!cut_wait_for_ack(request, simpler::dfx::runs::kCutAckBudgetMs)) {
        LOG_WARN(
            "ChipSwimlane: recording %lu cut capture did not complete in %d ms",
            static_cast<unsigned long>(recording_key), simpler::dfx::runs::kCutAckBudgetMs
        );
    }

    {
        std::scoped_lock lk(retained_mu_);
        bucket.target_installed = true;
        bucket.closed_at = std::chrono::steady_clock::now();
        uint64_t watermark = close_watermark_.load(std::memory_order_acquire);
        if (watermark != UINT64_MAX && recording_key > watermark) {
            close_watermark_.store(recording_key, std::memory_order_release);
        }
        progress_++;
    }
    retained_cv_.notify_all();
    if (credit_notifier_) credit_notifier_();
}

bool ChipSwimlaneCollector::recorded_window_open(uint64_t recording_key) const {
    std::scoped_lock lock(retained_mu_);
    const int slot = find_run_slot(recording_key);
    return slot >= 0 && retained_runs_[static_cast<size_t>(slot)].recorded_window;
}

bool ChipSwimlaneCollector::close_recorded_window(uint64_t recording_key, int timeout_ms) {
    if (timeout_ms < 0) return false;
    std::unique_lock<std::mutex> lock(retained_mu_);
    const int found = find_run_slot(recording_key);
    if (found < 0) return true;
    const size_t slot = static_cast<size_t>(found);
    RecordingBucket &bucket = retained_runs_[slot];
    if (!bucket.recorded_window) return true;
    const auto state = static_cast<RecordingState>(bucket.state.load(std::memory_order_acquire));
    if (state == RecordingState::Sealed) return true;
    if (fatal_.load(std::memory_order_acquire)) {
        release_deferred_.store(true, std::memory_order_release);
        return false;
    }
    if (state != RecordingState::Admitting || cut_counters_exhausted()) return false;
    if (bucket.cut_slot < 0) {
        lock.unlock();
        install_run_cut(slot);
        lock.lock();
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (true) {
        int failed = 0;
        if (bucket.cut_slot < 0 || cut_counters_exhausted() ||
            !cut_failed_queues(bucket.cut_slot, bucket.cut_request, &failed))
            return false;
        if (failed != 0) {
            // Only an acknowledged capture can establish failure. An
            // unacknowledged or still draining cut keeps its slot on retry.
            lock.unlock();
            if (!cut_release(bucket.cut_slot, simpler::dfx::runs::kCutAckBudgetMs)) {
                release_deferred_.store(true, std::memory_order_release);
                publish_fatal("a failed recorded window cut could not retire its readers");
                return false;
            }
            lock.lock();
            bucket.cut_slot = -1;
            bucket.cut_request = 0;
            return false;
        }
        if (cut_stage2_done(bucket.cut_slot)) break;
        if (retained_cv_.wait_until(lock, deadline) == std::cv_status::timeout && !cut_stage2_done(bucket.cut_slot))
            return false;
    }
    lock.unlock();
    // File publication never owns this phase: another model can detach while
    // the publisher is blocked on a predecessor's filesystem operation.
    try {
        return seal_run_for_export(slot, simpler::dfx::runs::Verdict::Published);
    } catch (...) {
        // Caller-side sealing failures retain the window and publish a
        // permanent error before waking waiters, using a fixed reason.
        release_deferred_.store(true, std::memory_order_release);
        publish_fatal("recorded window sealing failed");
        return false;
    }
}

bool ChipSwimlaneCollector::abandon_run(uint64_t recording_key) { return withdraw_admitted_run(recording_key, false); }

bool ChipSwimlaneCollector::withdraw_never_started_run(uint64_t recording_key, const ProducerNeverStartedProof &proof) {
    if (recording_key == 0 || proof.recording_key() != recording_key) return false;
    return withdraw_admitted_run(recording_key, true);
}

bool ChipSwimlaneCollector::withdraw_admitted_run(uint64_t recording_key, bool require_admission) {
    // Ordinary NotStarted rollback keeps its existing bank-return contract.
    // Submitted-but-CANCELLED wrappers require a matching live admission and
    // retain the bank until the reader acknowledgement below also succeeds.
    if (!require_admission) release_run_terminal_bank(recording_key);
    if (!retained_ready_.load(std::memory_order_acquire)) return !require_admission;
    size_t slot = 0;
    {
        std::scoped_lock lk(retained_mu_);
        const int found = find_run_slot(recording_key);
        // No slot under this identity: the admission never happened, so there
        // is nothing of this run's to withdraw and nothing of anyone else's
        // that this may touch.
        if (found < 0) return !require_admission;
        slot = static_cast<size_t>(found);
        const RecordingBucket &bucket = retained_runs_[slot];
        if (bucket.state.load(std::memory_order_acquire) != static_cast<int>(RecordingState::Admitting))
            return !require_admission;
        // A target makes the run the writer's; only an unclosed one is still
        // this thread's to withdraw.
        if (bucket.target_installed) return false;
    }
    // A fatal collector cannot prove anything released, and its remaining
    // storage is already the reader-join teardown's to free. Asking again would
    // spend the whole acknowledgement budget to reach the same answer.
    if (fatal_.load(std::memory_order_acquire)) {
        release_deferred_.store(true, std::memory_order_release);
        return false;
    }
    RecordingBucket &bucket = retained_runs_[slot];
    // Withdraw admission, then wait for every shard to drop its reference —
    // the sequence a seal uses, minus publication: no producer entered, so it produced no records to seal and promised
    // no file.
    record_run_tombstone(recording_key);
    bucket.state.store(static_cast<int>(RecordingState::Closing), std::memory_order_release);
    bool released = false;
    try {
        released = request_run_reference_release(simpler::dfx::runs::kControlAckBudgetMs);
    } catch (...) {
        // An acknowledgement that could not even be asked for is not a proof of
        // release, so it settles the same way a timeout does. Nothing may
        // escape past here with the bucket still `Closing`.
        released = false;
    }
    if (!released) {
        bucket.state.store(static_cast<int>(RecordingState::Quarantined), std::memory_order_release);
        finish_retained_run(
            slot, simpler::dfx::runs::Verdict::Quarantined,
            "a collector shard still holds an unlaunched run's reference"
        );
        return false;
    }
    // The acknowledgement is the licence to release, so the release is what
    // happens next and nothing that can throw comes between them. A throw here
    // would leave a targetless `Closing` bucket: the writer services only
    // admitting runs with a target, a flush waits only for those, and nothing
    // else ever frees it — so the collector would lose that slot for good with
    // no fatal and no wakeup to say so.
    //
    // Both remaining steps can throw. `reset_recording_store` assigns its
    // per-shard vectors, and the host logger is not a non-throwing call: with
    // no writer bound it writes synchronously through a file sink it
    // constructs on first use. So the reset is attempted first and its failure
    // is bounded — the next claim on this slot resets its store itself, which
    // costs memory until then and nothing else — and the log line comes after
    // the slot is already back.
    try {
        reset_recording_store(slot, /*reset_merged_view=*/false);
    } catch (...) {}
    // This run promised no file, and the directory it reserved is its own and
    // still empty, so removing it releases nothing anybody holds. Attempted
    // only on this proved-released path, never on the quarantine above, and by
    // `rmdir` alone, so one that somehow holds a file stays. The result cannot
    // change the withdrawal's outcome — the slot goes back either way.
    try {
        if (!bucket.artifact_dir.empty() && ::rmdir(bucket.artifact_dir.c_str()) != 0) {
            LOG_WARN("ChipSwimlane: %s is kept; it could not be removed", bucket.artifact_dir.c_str());
        }
    } catch (...) {}
    // No verdict is recorded: a run that submitted nothing owes no file, so
    // reporting one would make a rolled-back launch read as a lost artifact and
    // fail every later flush.
    if (require_admission) release_run_terminal_bank(recording_key);
    release_run_slot(slot);
    try {
        LOG_WARN(
            "ChipSwimlane: run %lu was admitted without a producer; its slot is released without an artifact",
            static_cast<unsigned long>(recording_key)
        );
    } catch (...) {}
    return true;
}

void ChipSwimlaneCollector::refresh_retained_run_view(int collector_shard) {
    if (collector_shard < 0 || static_cast<size_t>(collector_shard) >= shard_views_.size()) return;
    ShardRecordingView view;
    {
        std::scoped_lock lk(retained_mu_);
        for (size_t slot = 0; slot < active_epoch_limit_; slot++) {
            const int state = retained_runs_[slot].state.load(std::memory_order_acquire);
            if (state != static_cast<int>(RecordingState::Admitting)) continue;
            view.entries[view.count].recording_key = retained_runs_[slot].recording_key.load(std::memory_order_acquire);
            view.entries[view.count].slot = static_cast<int>(slot);
            view.entries[view.count].retain = retained_runs_[slot].retain.load(std::memory_order_acquire);
            view.count++;
        }
    }
    shard_views_[static_cast<size_t>(collector_shard)] = view;
}

void ChipSwimlaneCollector::release_run_slot(size_t slot) {
    RecordingBucket &bucket = retained_runs_[slot];
    bucket.pending.frequency.reset();
    // Direct output lives outside this reservation. The owning close/publisher
    // keeps the slot non-Free during this empty-directory removal.
    if (bucket.pending.direct_destination && !bucket.artifact_dir.empty()) (void)::rmdir(bucket.artifact_dir.c_str());
    {
        // Accounting authority is retired before anything else, and under the
        // same lock a charge takes: every path back to `Free` passes here, so
        // from this point a descriptor naming this run names a run the
        // collector does not hold, whether it was sealed and published or
        // withdrawn before it ever launched. Taken in its own scope so the
        // leaf lock is never held while `retained_mu_` is acquired below.
        std::scoped_lock loss_lk(bucket.loss_mu);
        bucket.loss_state = LossState::Free;
        bucket.loss_key = 0;
        bucket.transport_retired = 0;
        bucket.transport_retired_records = 0;
        bucket.executions.clear();
        bucket.last_published_sequence = 0;
        bucket.device_execution_ends = false;
    }
    {
        // Admission inspects destination metadata under this mutex. Retire the
        // same metadata and publish Free atomically with respect to that scan.
        // Destruction only frees detached Host containers; no reader ACK, file
        // operation or callback occurs while the table is locked.
        std::scoped_lock lk(retained_mu_);
        // Published retained artifacts remain in their reserved directory.
        bucket.artifact_dir.clear();
        bucket.output = {};
        if (bucket.pending.device_execution_ends) execution_end_windows_.fetch_sub(1, std::memory_order_release);
        bucket.pending = RunExport{};
        // Credit follows actual deallocation, so a new admission never spends
        // headroom still occupied by its predecessor.
        const size_t charged = bucket.charged_bytes.exchange(0, std::memory_order_acq_rel);
        if (charged > 0) host_budget_.credit(charged);
        bucket.state.store(static_cast<int>(RecordingState::Free), std::memory_order_release);
        progress_++;
    }
    retained_cv_.notify_all();
    if (credit_notifier_) credit_notifier_();
}

int ChipSwimlaneCollector::publish_run_file(RunExport &data, const std::string &path) {
    if (data.direct_destination) {
        data.artifact_path = path;
        return write_swimlane_json(data, &frequency_export_);
    }

    const std::string tmp = path + ".tmp";
    // Exclusive create: no other writer can share this temp file, and a stale
    // one from an earlier crash is an error rather than a silent reuse.
    int fd = ::open(tmp.c_str(), O_CREAT | O_EXCL | O_WRONLY, 0644);
    if (fd < 0) {
        LOG_ERROR("ChipSwimlane: cannot create %s: %s", tmp.c_str(), std::strerror(errno));
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    ::close(fd);
    // The writer fills the temp file, never the published path: the final name
    // must come into existence only through the link below, or a reader could
    // see a half-written artifact under the name that means "complete".
    data.artifact_path = tmp;
    const int rc = write_swimlane_json(data, &frequency_export_);
    if (rc != 0) {
        ::unlink(tmp.c_str());
        return rc;
    }
    // Publication that cannot replace: `link` fails EEXIST atomically, so a
    // second recording targeting an occupied path reports a collision instead of
    // overwriting somebody's artifact. No fsync — this is crash atomicity
    // against process death, not durability.
    if (::link(tmp.c_str(), path.c_str()) != 0) {
        LOG_ERROR("ChipSwimlane: cannot publish %s: %s", path.c_str(), std::strerror(errno));
        ::unlink(tmp.c_str());
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    ::unlink(tmp.c_str());
    return 0;
}

bool ChipSwimlaneCollector::seal_run_for_export(size_t slot, simpler::dfx::runs::Verdict verdict) {
    std::scoped_lock seal_lock(seal_mutex_);
    RecordingBucket &bucket = retained_runs_[slot];
    const uint64_t recording_key = bucket.recording_key.load(std::memory_order_acquire);

    // Withdraw admission, then wait for every shard to drop its reference.
    // Nothing is moved or freed before the last ack; a timeout quarantines.
    record_run_tombstone(recording_key);
    bucket.state.store(static_cast<int>(RecordingState::Closing), std::memory_order_release);
    if (!request_run_reference_release(simpler::dfx::runs::kControlAckBudgetMs)) {
        bucket.state.store(static_cast<int>(RecordingState::Quarantined), std::memory_order_release);
        finish_retained_run(
            slot, simpler::dfx::runs::Verdict::Quarantined, "a collector shard still holds a reference"
        );
        return false;
    }

    if (bucket.pending.recorded_window && bucket.cut_slot >= 0) {
        if (!cut_release(bucket.cut_slot, simpler::dfx::runs::kCutAckBudgetMs)) {
            bucket.state.store(static_cast<int>(RecordingState::Quarantined), std::memory_order_release);
            finish_retained_run(
                slot, simpler::dfx::runs::Verdict::Quarantined, "a drain owner still holds the recorded window cut"
            );
            return false;
        }
        bucket.cut_slot = -1;
        bucket.cut_request = 0;
    }

    // The merged copy every record needs here was charged when the record was
    // retained, so this cannot run out of budget and cannot answer by dropping
    // records it has already accepted.
    merge_recording_store(slot);
    RunExport &data = bucket.pending;
    data.perf_records = std::move(collected_perf_records_);
    data.aicore_records = std::move(collected_aicore_records_);
    data.sched_phase_records = std::move(collected_sched_phase_records_);
    data.orch_phase_records = std::move(collected_orch_phase_records_);
    collected_perf_records_.clear();
    collected_aicore_records_.clear();
    collected_sched_phase_records_.clear();
    collected_orch_phase_records_.clear();
    for (auto &shard : store(slot).perf)
        for (auto &instance : shard) {
            instance.clear();
            instance.shrink_to_fit();
        }
    for (auto &shard : store(slot).aicore)
        for (auto &instance : shard) {
            instance.clear();
            instance.shrink_to_fit();
        }
    for (auto &shard : store(slot).sched_phase)
        for (auto &instance : shard) {
            instance.clear();
            instance.shrink_to_fit();
        }
    for (auto &shard : store(slot).orch_phase)
        for (auto &instance : shard) {
            instance.clear();
            instance.shrink_to_fit();
        }
    data.total_perf_collected = total_perf_collected_;
    data.total_sched_phase_collected = total_sched_phase_collected_;
    data.total_orch_phase_collected = total_orch_phase_collected_;
    data.total_aicore_collected = total_aicore_collected_;
    // The merged view is this recording's, so these are its figures. Accumulated
    // because the artifact carries the AICore rows and not the count behind
    // them, so this is where that count is observable.
    retained_aicore_collected_.fetch_add(total_aicore_collected_, std::memory_order_relaxed);
    retained_aicore_foreign_.fetch_add(aicore_foreign_identity_, std::memory_order_relaxed);
    data.has_phase_data = has_phase_data_;
    data.terminal_snapshot = bucket.terminal;
    data.terminal_reported = bucket.terminal_ok;
    const HandoffReport report = build_handoff_report(bucket.terminal, slot);
    data.handoff = report;
    if (data.recorded_window) {
        // Receipts are Host facts even when the window has no device terminal
        // denominator. The single-invocation report intentionally leaves its
        // classes Unknown without that denominator.
        auto received = [this](ProfBufferType kind) {
            const auto &receipt = merged_receipt_[static_cast<size_t>(kind)];
            HandoffClassReport result;
            result.received_buffers = receipt.received_buffers;
            result.received_records = receipt.received_records;
            result.observed_buffers = receipt.observed_buffers;
            result.invalid_index_buffers = receipt.invalid_index_buffers;
            result.foreign_recording_buffers = receipt.foreign_recording_buffers;
            result.malformed_count_buffers = receipt.malformed_count_buffers;
            return result;
        };
        data.handoff.aicpu_task = received(ProfBufferType::AICPU_TASK);
        data.handoff.aicore_task = received(ProfBufferType::AICORE_TASK);
        data.handoff.sched_phase = received(ProfBufferType::AICPU_SCHED_PHASE);
        data.handoff.orch_phase = received(ProfBufferType::AICPU_ORCH_PHASE);
    }
    // The merged view's records have been moved out, so it describes no slot.
    // The next recording's merge tests this, and a stale slot number would make it
    // short-circuit and seal an empty artifact.
    merged_slot_ = -1;
    data.collection.present = true;
    data.recording_ordinal = simpler::dfx::ExecutionService::recording_ordinal(recording_key);
    data.collection.session_id = artifact_dir_index_;
    data.collection.processing_complete =
        verdict == simpler::dfx::runs::Verdict::Published || verdict == simpler::dfx::runs::Verdict::PartialSafe;
    {
        // Snapshot and seal in one critical section: a charge that already holds
        // `loss_mu` is included in these figures, and one that arrives after is
        // refused rather than changing a run whose artifact is being written.
        std::scoped_lock loss_lk(bucket.loss_mu);
        data.collection.transport_retired = bucket.transport_retired;
        data.collection.transport_retired_records = bucket.transport_retired_records;
        bucket.loss_state = LossState::Sealed;
    }
    data.collection.unattributable_handoffs = unattributable_handoffs_.load(std::memory_order_relaxed);
    data.collection.handoff_identity_verified = !unverified_handoff_reported_.load(std::memory_order_relaxed);
    data.collection.metadata_complete = bucket.verdict.metadata_complete && !bucket.graph_kernel_ids_evicted;
    // Decided when this recording was serviced, against that cut's own request. A
    // second reading here could find a count the retirement below has already
    // made meaningless.
    data.collection.cut_failed_queues = bucket.verdict.cut_failed_queues;
    data.collection.unpublished_loss = report.aicore_task.silent_loss_known ? report.aicore_task.silent_loss : 0;
    data.collection.not_received_buffers =
        report.aicore_task.published_buffers > report.aicore_task.received_buffers ?
            report.aicore_task.published_buffers - report.aicore_task.received_buffers :
            0;
    bool recorded_host_loss = false;
    if (data.recorded_window) {
        const std::array<const HandoffClassReport *, 4> classes = {
            &data.handoff.aicpu_task, &data.handoff.aicore_task, &data.handoff.sched_phase, &data.handoff.orch_phase
        };
        const std::array<uint64_t, 4> kept = {
            data.total_perf_collected, data.total_aicore_collected, data.total_sched_phase_collected,
            data.total_orch_phase_collected
        };
        for (size_t i = 0; i < classes.size(); ++i) {
            const auto &receipt = *classes[i];
            recorded_host_loss = recorded_host_loss || receipt.invalid_index_buffers != 0 ||
                                 receipt.foreign_recording_buffers != 0 || receipt.malformed_count_buffers != 0 ||
                                 receipt.received_records != kept[i];
        }
    }
    if (verdict == simpler::dfx::runs::Verdict::Published &&
        (recorded_host_loss || data.collection.transport_retired != 0 || data.collection.not_received_buffers != 0 ||
         data.collection.unattributable_handoffs != 0 || data.collection.unpublished_loss != 0 ||
         !data.collection.metadata_complete || !bucket.retain.load(std::memory_order_acquire))) {
        verdict = simpler::dfx::runs::Verdict::PartialSafe;
    }
    data.collection.verdict = verdict;

    {
        std::scoped_lock lock(retained_mu_);
        bucket.state.store(static_cast<int>(RecordingState::Sealed), std::memory_order_release);
        ++progress_;
    }
    retained_cv_.notify_all();

    // A verdict that leaves no artifact still has to come through here: the
    // records were only safe to move because the handshake above proved every
    // shard had dropped its reference, and the slot has to be handed back
    // either way.
    if (!simpler::dfx::runs::verdict_publishes(verdict)) {
        finish_retained_run(slot, verdict, "no artifact is written for this verdict");
        return false;
    }

    return true;
}

bool ChipSwimlaneCollector::publish_sealed_run(size_t slot) {
    RecordingBucket &bucket = retained_runs_[slot];
    RunExport &data = bucket.pending;
    const uint64_t recording_key = bucket.recording_key.load(std::memory_order_acquire);
    auto verdict = data.collection.verdict;
    if (data.device_execution_ends && data.recorded_window) {
        // Live ENDs were drained before close. Only one-time Host data from
        // an unreplayed recording can still need a file here.
        const int rc = publish_host_preparation(bucket);
        const bool complete = rc == 0 && bucket.executions.empty();
        finish_retained_run(
            slot, complete ? verdict : simpler::dfx::runs::Verdict::WriteFailed,
            complete ? nullptr : "recorded execution archive was not completed"
        );
        return complete;
    }
    std::string path;
    if (data.device_execution_ends) {
        const auto execution = bucket.executions.begin();
        const auto end = bucket.executions.size() == 1 ? execution->second.end : std::nullopt;
        if (!end || !execution_receipt_settled(execution->first, execution->second)) {
            finish_retained_run(slot, simpler::dfx::runs::Verdict::WriteFailed, "one device execution was not settled");
            return false;
        }
        data.execution_end = end;
        const auto directory = simpler::dfx::execution_directory(data.output_prefix, end->execution_sequence);
        if (directory.empty()) {
            finish_retained_run(slot, simpler::dfx::runs::Verdict::WriteFailed, "cannot create execution directory");
            return false;
        }
        path = (directory / "chip_swimlane_records.json").string();
        const std::array<uint64_t, kProducerClasses> rows{
            data.total_perf_collected, data.total_sched_phase_collected, data.total_orch_phase_collected,
            data.total_aicore_collected
        };
        const auto &counts = dfx_feature_end(*end, DfxExecutionFeature::ChipSwimlane);
        if (verdict == simpler::dfx::runs::Verdict::Published &&
            (end->status != 0 || counts.status != 0 || counts.dropped_records != 0 ||
             rows != execution->second.received_records)) {
            verdict = simpler::dfx::runs::Verdict::PartialSafe;
            data.collection.verdict = verdict;
        }
    } else if (data.direct_destination) {
        path = data.output_prefix + "/chip_swimlane_records.json";
    } else {
        path = bucket.artifact_dir + "/records_e" + std::to_string(recording_key) + ".json";
    }
    const int rc = publish_run_file(data, path);
    if (rc != 0) {
        finish_retained_run(slot, simpler::dfx::runs::Verdict::WriteFailed, path.c_str());
        return false;
    }
    finish_retained_run(slot, verdict, nullptr);
    return true;
}

uint64_t ChipSwimlaneCollector::ExecutionReceipt::settled_buffers() const {
    uint64_t settled = retired_buffers;
    for (const uint64_t count : received_buffers)
        saturating_add(settled, count);
    return settled;
}

bool ChipSwimlaneCollector::execution_receipt_settled(uint64_t sequence, const ExecutionReceipt &receipt) {
    const uint64_t settled = receipt.settled_buffers();
    if (receipt.end.has_value() &&
        dfx_feature_end(*receipt.end, DfxExecutionFeature::ChipSwimlane).published_buffers == settled)
        return true;
    LOG_ERROR(
        "ChipSwimlane: execution %llu has %llu settled buffers and an absent or inconsistent end",
        static_cast<unsigned long long>(sequence), static_cast<unsigned long long>(settled)
    );
    return false;
}

int ChipSwimlaneCollector::publish_host_preparation(RecordingBucket &bucket) {
    RunExport &data = bucket.pending;
    if (!data.host_phase_records_present) return 0;
    if (data.host_submit_records.empty() && data.host_upload_records.empty() && data.host_phase_total_records == 0 &&
        data.host_phase_submitted_tasks == 0 && data.host_phase_dropped_records == 0)
        return 0;
    const auto directory = bucket.output.directory();
    if (directory.empty()) return PTO_RUNTIME_ERR_INTERNAL;
    const int rc = publish_run_file(data, (directory / "host_preparation.json").string());
    data.host_phase_records_present = false;
    data.has_host_preparation_file = rc == 0;
    data.host_submit_records.clear();
    data.host_upload_records.clear();
    return rc;
}

simpler::dfx::PublishResult ChipSwimlaneCollector::publish_execution(const DfxExecutionEndRecord &end) {
    using simpler::dfx::PublishResult;
    using simpler::dfx::runs::Verdict;
    const int index = find_run_slot(end.recording_key);
    if (index < 0 || !(end.enabled_features & dfx_feature_bit(DfxExecutionFeature::ChipSwimlane))) {
        return PublishResult::Failed;
    }
    const size_t slot = static_cast<size_t>(index);
    RecordingBucket &bucket = retained_runs_[slot];
    const auto &counts = dfx_feature_end(end, DfxExecutionFeature::ChipSwimlane);
    decltype(bucket.executions)::node_type detached;
    auto release = RAIIScopeGuard([&] {
        if (detached.empty()) return;
        const size_t bytes = detached.mapped().charged_bytes;
        detached = {};
        credit_run_bytes(slot, bytes);
    });
    {
        std::lock_guard<std::mutex> lock(bucket.loss_mu);
        if (!bucket.recorded_window || !bucket.device_execution_ends || bucket.loss_key != end.recording_key ||
            bucket.loss_state != LossState::Open || end.execution_sequence <= bucket.last_published_sequence)
            return PublishResult::Failed;

        // ENDs and ready buffers have independent readers. Wait for all
        // buffers, including those retired without any deliverable rows.
        const auto found = bucket.executions.find(end.execution_sequence);
        const auto settled = found == bucket.executions.end() ? 0 : found->second.settled_buffers();
        if (settled < counts.published_buffers)
            return fatal_.load(std::memory_order_acquire) ? PublishResult::Failed : PublishResult::Pending;
        if (found == bucket.executions.end() && !get_execution_receipt(slot, end.execution_sequence))
            return PublishResult::Failed;
        bucket.last_published_sequence = end.execution_sequence;
        detached = bucket.executions.extract(end.execution_sequence);
    }
    // The service serializes ENDs for this recording and drains them before
    // close. The readers can now ingest the next execution throughout I/O.
    auto &receipt = detached.mapped();
    if (receipt.settled_buffers() != counts.published_buffers) {
        run_errors_.record(end.recording_key, Verdict::WriteFailed, "more buffers received than published");
        return PublishResult::Failed;
    }
    RunExport &prepared = bucket.pending;
    prepared.recording_ordinal = simpler::dfx::ExecutionService::recording_ordinal(end.recording_key);
    auto &collection = prepared.collection;
    collection.present = true;
    collection.processing_complete = true;
    collection.metadata_complete = bucket.verdict.metadata_complete;
    collection.session_id = artifact_dir_index_;
    collection.handoff_identity_verified = !unverified_handoff_reported_.load(std::memory_order_relaxed);
    collection.unattributable_handoffs = unattributable_handoffs_.load(std::memory_order_relaxed);
    collection.verdict = collection.metadata_complete && collection.unattributable_handoffs == 0 ? Verdict::Published :
                                                                                                   Verdict::PartialSafe;
    if (publish_host_preparation(bucket) != 0) {
        run_errors_.record(end.recording_key, Verdict::WriteFailed, "host_preparation.json");
        return PublishResult::Failed;
    }

    RunExport &data = *receipt.live;
    data.output_prefix = prepared.output_prefix;
    data.level = prepared.level;
    data.frequency = prepared.frequency;
    data.num_aicore = prepared.num_aicore;
    data.core_types = prepared.core_types;
    data.core_to_thread = prepared.core_to_thread;
    data.host_orchestrated = prepared.host_orchestrated;
    data.num_orch_phase_threads = prepared.num_orch_phase_threads;
    data.has_phase_data = data.total_sched_phase_collected > 0 || data.total_orch_phase_collected > 0;
    data.recorded_window = true;
    data.device_execution_ends = true;
    data.recording_ordinal = prepared.recording_ordinal;
    data.has_host_preparation_file = prepared.has_host_preparation_file;
    data.execution_end = end;
    data.collection = collection;
    data.collection.transport_retired = receipt.retired_buffers;
    data.collection.transport_retired_records = receipt.retired_records;
    const std::array<HandoffClassReport *, kProducerClasses> reports = {
        &data.handoff.aicpu_task, &data.handoff.sched_phase, &data.handoff.orch_phase, &data.handoff.aicore_task
    };
    const std::array<uint64_t, kProducerClasses> rows = {
        data.total_perf_collected, data.total_sched_phase_collected, data.total_orch_phase_collected,
        data.total_aicore_collected
    };
    for (size_t i = 0; i < reports.size(); ++i) {
        reports[i]->received_buffers = receipt.received_buffers[i];
        reports[i]->observed_buffers = receipt.received_buffers[i];
        reports[i]->received_records = receipt.received_records[i];
    }
    if (receipt.retired_buffers != 0 || end.status != 0 || counts.status != 0 || counts.dropped_records != 0 ||
        rows != receipt.received_records) {
        data.collection.verdict = Verdict::PartialSafe;
    }
    retained_aicore_collected_.fetch_add(data.total_aicore_collected, std::memory_order_relaxed);
    const auto directory = bucket.output.execution(end.execution_sequence);
    if (directory.empty()) {
        run_errors_.record(end.recording_key, Verdict::WriteFailed, "cannot create execution directory");
        return PublishResult::Failed;
    }
    const auto path = (directory / "chip_swimlane_records.json").string();
    if (publish_run_file(data, path) != 0) {
        run_errors_.record(end.recording_key, Verdict::WriteFailed, path.c_str());
        return PublishResult::Failed;
    }
    if (data.collection.verdict == Verdict::PartialSafe) {
        run_errors_.record(end.recording_key, Verdict::PartialSafe, path.c_str(), true);
        return PublishResult::Failed;
    }
    return PublishResult::Published;
}

void ChipSwimlaneCollector::finish_retained_run(size_t slot, simpler::dfx::runs::Verdict verdict, const char *detail) {
    RecordingBucket &bucket = retained_runs_[slot];
    const uint64_t recording_key = bucket.recording_key.load(std::memory_order_acquire);
    // Recorded windows cannot infer complete device totals, but known Host
    // loss still fails diagnostic quality without holding reader resources.
    // Ordinary published-partial accounting keeps its existing policy.
    run_errors_.record(recording_key, verdict, detail, bucket.recorded_window);
    if (bucket.cut_slot >= 0) {
        // Retiring waits for every drain owner to prove it is out of this
        // slot's arrays. A failure leaves the slot retired for good rather than
        // handing a live reader's memory to the next arm.
        if (!cut_release(bucket.cut_slot, simpler::dfx::runs::kCutAckBudgetMs)) {
            set_fatal("cut slot " + std::to_string(bucket.cut_slot) + " was not retired by every drain owner");
        }
        bucket.cut_slot = -1;
        bucket.cut_request = 0;
    }
    if (verdict == simpler::dfx::runs::Verdict::Quarantined) {
        // No release: the references were never proved gone. The slot stays
        // occupied, admission fails from here on, and only the reader-join
        // teardown in `release_deferred_run_storage()` may touch this
        // storage. The flag is raised here, where the deferral is decided,
        // rather than at teardown, so "some slot's storage is held pending a
        // reader join" is true from the moment it becomes true.
        release_deferred_.store(true, std::memory_order_release);
        // A fixed reason, and the whole fatal state goes out through it: this
        // recording and the detail the caller gave are already in the summary row
        // recorded above, so naming them again in the display value would put
        // a string nobody needs ahead of the flag and the wakeup a capacity
        // claim or a flush barrier is waiting for.
        static constexpr const char *kReason = "a retained run was quarantined; its storage is held";
        publish_fatal(kReason);
        return;
    }
    if (verdict == simpler::dfx::runs::Verdict::WriteFailed ||
        verdict == simpler::dfx::runs::Verdict::CounterExhausted) {
        // Sealed already moved the records out of the shards, so the memory is
        // this thread's to release even though no file exists.
        LOG_ERROR(
            "ChipSwimlane: recording %lu ended %s (%s)", static_cast<unsigned long>(recording_key),
            simpler::dfx::runs::verdict_name(verdict), detail != nullptr ? detail : ""
        );
    } else {
        LOG_INFO(
            "ChipSwimlane: recording %lu %s", static_cast<unsigned long>(recording_key),
            simpler::dfx::runs::verdict_name(verdict)
        );
    }
    reset_recording_store(slot, /*reset_merged_view=*/false);
    release_run_slot(slot);
}

void ChipSwimlaneCollector::service_retained_runs() {
    for (size_t slot = 0; slot < active_epoch_limit_; slot++) {
        RecordingBucket &bucket = retained_runs_[slot];
        RecordingState state;
        {
            std::scoped_lock lk(retained_mu_);
            state = static_cast<RecordingState>(bucket.state.load(std::memory_order_acquire));
            if (state != RecordingState::Sealed &&
                (state != RecordingState::Admitting || bucket.recorded_window || !bucket.target_installed))
                continue;
            // A closed ordinary run cannot be abandoned or reused. A sealed
            // run belongs exclusively to this publisher until retirement.
        }
        if (state == RecordingState::Sealed) {
            (void)publish_sealed_run(slot);
            continue;
        }

        // Every terminal input acts, not only a pass: a cut that can never
        // settle still has to release its slot, or two failed recordings would
        // strand the capacity for good.
        simpler::dfx::runs::Verdict verdict = simpler::dfx::runs::Verdict::Published;
        int failed = 0;
        const bool cut_known = bucket.cut_slot >= 0 && cut_failed_queues(bucket.cut_slot, bucket.cut_request, &failed);
        bucket.verdict.cut_failed_queues = static_cast<uint64_t>(failed);
        if (cut_counters_exhausted()) {
            // A counter within its wrap margin makes every target comparison
            // meaningless, so no cut after it can be justified.
            verdict = simpler::dfx::runs::Verdict::CounterExhausted;
        } else if (!cut_known || failed != 0) {
            verdict = simpler::dfx::runs::Verdict::CutUnknown;
        } else if (!cut_stage2_done(bucket.cut_slot)) {
            const auto waited = std::chrono::steady_clock::now() - bucket.closed_at;
            if (waited < std::chrono::milliseconds(simpler::dfx::runs::kCutAckBudgetMs * 4)) continue;
            verdict = simpler::dfx::runs::Verdict::CutUnknown;
        }
        if (!bucket.recorded_window && !bucket.terminal_ok && verdict == simpler::dfx::runs::Verdict::Published) {
            verdict = simpler::dfx::runs::Verdict::CutUnknown;
        }
        if (seal_run_for_export(slot, verdict)) (void)publish_sealed_run(slot);
    }
}

std::optional<std::chrono::steady_clock::time_point> ChipSwimlaneCollector::next_writer_wakeup() const {
    // The only thing this thread ever needs a clock for: a recording whose cut has
    // not settled gives up after a bounded wait, and that expiry is not an
    // event anybody can signal. Everything else — a target landing, stage 1
    // publishing, a shard reaching its watermark, a fatal, a close — bumps
    // `progress_` and wakes this thread on the spot.
    std::optional<std::chrono::steady_clock::time_point> earliest;
    for (size_t slot = 0; slot < active_epoch_limit_; slot++) {
        const RecordingBucket &bucket = retained_runs_[slot];
        if (bucket.state.load(std::memory_order_acquire) != static_cast<int>(RecordingState::Admitting)) continue;
        if (bucket.recorded_window || !bucket.target_installed) continue;
        const auto expiry = bucket.closed_at + std::chrono::milliseconds(simpler::dfx::runs::kCutAckBudgetMs * 4);
        if (!earliest.has_value() || expiry < earliest.value()) earliest = expiry;
    }
    return earliest;
}

void ChipSwimlaneCollector::writer_main() {
    while (writer_running_.load(std::memory_order_acquire)) {
        uint64_t seen = 0;
        {
            std::scoped_lock lk(retained_mu_);
            seen = progress_;
        }
        try {
            service_retained_runs();
        } catch (const std::exception &e) {
            // A background writer that dies silently strands every waiter, so
            // the fatal is published and broadcast before anything else.
            set_fatal(std::string("writer failed: ") + e.what());
        } catch (...) {
            set_fatal("writer failed with an unknown exception");
        }
        std::unique_lock<std::mutex> lk(retained_mu_);
        if (!writer_running_.load(std::memory_order_acquire)) break;
        // Progress that landed while this pass was running is not a missed
        // wakeup: the counter says so, and the next pass picks it up.
        if (progress_ != seen) continue;
        const auto deadline = next_writer_wakeup();
        if (deadline.has_value()) {
            retained_cv_.wait_until(lk, deadline.value());
        } else {
            retained_cv_.wait(lk);
        }
    }
}

bool ChipSwimlaneCollector::flush_retained_runs(int timeout_ms, std::string *error, uint64_t recording_key) {
    // Readiness gates the wait and nothing else: a collector whose retention
    // was reconfigured off, or whose resources a rebuild already released, has
    // no recording to wait for but may still hold a failure recorded while it did.
    // The permanent policy latch is what decides whether the summary is
    // consulted at all, so a collector that never retained keeps answering
    // success for the losses its own runs already reported.
    if (retained_ready_.load(std::memory_order_acquire)) {
        const uint64_t watermark = close_watermark_.load(std::memory_order_acquire);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        while (true) {
            bool pending = false;
            {
                std::unique_lock<std::mutex> lk(retained_mu_);
                for (size_t slot = 0; slot < active_epoch_limit_; slot++) {
                    const int state = retained_runs_[slot].state.load(std::memory_order_acquire);
                    if (state == static_cast<int>(RecordingState::Free)) continue;
                    if (state == static_cast<int>(RecordingState::Quarantined)) continue;  // terminal, reported below
                    const uint64_t held_key = retained_runs_[slot].recording_key.load(std::memory_order_acquire);
                    if (recording_key != 0 && held_key != recording_key) continue;
                    if (held_key <= watermark && retained_runs_[slot].target_installed) pending = true;
                }
                if (!pending) break;
                if (fatal_.load(std::memory_order_acquire)) break;
                if (retained_cv_.wait_until(lk, deadline) == std::cv_status::timeout &&
                    std::chrono::steady_clock::now() >= deadline) {
                    if (error != nullptr) {
                        *error =
                            "chip swimlane flush timed out with recordings still unpublished; " + run_errors_.report();
                    }
                    return false;
                }
            }
        }
    }
    if (!ever_retained_.load(std::memory_order_acquire)) return true;
    // A fatal is a failure of the collector itself and is reported as one even
    // when no recording has a verdict yet: a writer that died before sealing
    // anything leaves no per-recording row, and a promised file does not exist.
    if (fatal_.load(std::memory_order_acquire)) {
        if (error != nullptr) {
            std::scoped_lock lk(retained_mu_);
            *error = "chip swimlane collector is fatal: " + fatal_reason_ + "; " + run_errors_.report();
        }
        return false;
    }
    // A published partial is a verdict, not a failure; anything that left no
    // file is reported, and the permanent summary is what remembers a failure
    // from more than `kMaxTombstones` recordings ago. This read is the observation
    // point: an error committed before it fails this flush and every later one,
    // and one committed after it belongs to the next.
    if (run_errors_.has_error()) {
        if (error != nullptr) *error = "chip swimlane collector reported failures: " + run_errors_.report();
        return false;
    }
    return true;
}

bool ChipSwimlaneCollector::can_admit_retained_run() const {
    // Configuration first: a plain read, owned by the lane that serializes
    // every reconfiguration and rebuild.
    if (!retain_across_runs_ && !retained_ready_.load(std::memory_order_acquire)) return false;
    // Readiness, fatality and capacity are read together under the one mutex
    // that moves them, so the answer describes a state this collector was
    // actually in. A free bucket alone proves neither of the other two, and a
    // fatal collector refuses admission however much capacity it has.
    std::scoped_lock lk(retained_mu_);
    if (!retained_ready_.load(std::memory_order_acquire)) return false;
    if (fatal_.load(std::memory_order_acquire)) return false;
    for (size_t slot = 0; slot < active_epoch_limit_; slot++) {
        if (retained_runs_[slot].state.load(std::memory_order_acquire) == static_cast<int>(RecordingState::Free)) {
            return true;
        }
    }
    return false;
}

ChipSwimlaneCollector::RetainedRunStats ChipSwimlaneCollector::retained_run_stats_for_test() const {
    RetainedRunStats stats;
    stats.ready = retained_ready_.load(std::memory_order_acquire);
    stats.fatal = fatal_.load(std::memory_order_acquire);
    stats.late_after_seal = late_after_seal_.load(std::memory_order_relaxed);
    stats.unknown_recording = unknown_recording_.load(std::memory_order_relaxed);
    stats.no_bucket = no_run_slot_.load(std::memory_order_relaxed);
    stats.aicore_collected = retained_aicore_collected_.load(std::memory_order_relaxed);
    stats.aicore_foreign = retained_aicore_foreign_.load(std::memory_order_relaxed);
    stats.host_charged = host_budget_.charged();
    stats.budget_refusals = host_budget_.refusals();
    stats.release_deferred = release_deferred_.load(std::memory_order_acquire);
    for (size_t slot = 0; slot < active_epoch_limit_; slot++) {
        if (retained_runs_[slot].state.load(std::memory_order_acquire) != static_cast<int>(RecordingState::Free)) {
            stats.open_slots++;
        }
    }
    // One locked read, so the per-verdict rows and the aggregate cannot
    // disagree. `published` is every recording that left a readable artifact:
    // settled, content-partial and cut-unknown together.
    const auto counts = run_errors_.counts();
    stats.partial = counts.partial;
    stats.cut_unknown = counts.cut_unknown;
    stats.write_failed = counts.write_failed;
    stats.quarantined = counts.quarantined;
    stats.counter_exhausted = counts.counter_exhausted;
    stats.published = counts.published + counts.partial + counts.cut_unknown;
    return stats;
}

bool ChipSwimlaneCollector::retained_runs_idle() const {
    if (!retained_ready_.load(std::memory_order_acquire)) return true;
    std::scoped_lock lk(retained_mu_);
    for (size_t slot = 0; slot < active_epoch_limit_; slot++) {
        if (retained_runs_[slot].state.load(std::memory_order_acquire) != static_cast<int>(RecordingState::Free)) {
            return false;
        }
    }
    return true;
}
