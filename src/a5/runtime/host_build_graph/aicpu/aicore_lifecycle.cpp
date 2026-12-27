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

#include "common/runtime_phase.h"
#include "aicore_lifecycle.h"
#include "profiling_config.h"
#if SIMPLER_DFX
#include "calendar_pmu.h"
#include "scheduler/profiling_types.h"
#endif

#include "scheduler/scheduler_watchdog.h"
#include "scheduler/scheduler_types.h"
#include "scheduler_timeout.h"

#include <algorithm>
#include <cinttypes>
#include <cstring>

#include "aicpu/args_dump_aicpu.h"
#include "aicpu/cache_maintenance.h"
#include "aicpu/chip_swimlane_collector_aicpu.h"
#include "aicpu/device_phase_aicpu.h"
#include "aicpu/device_time.h"
#include "aicpu/dfx_execution_aicpu.h"
#include "aicpu/platform_regs.h"
#include "aicpu/pmu_collector_aicpu.h"
#include "common/core_swimlane_profiling.h"
#include "common/memory_barrier.h"
#include "common/unified_log.h"
#include "runtime.h"
#include "host_build_graph/runtime_status.h"
#include "task_image_status.h"
#include "spin_hint.h"

namespace {

// One AICPU thread consolidates diagnostics for all cores after retirement.
constexpr int32_t kDiagnosticDumpLane = 0;

#if SIMPLER_DFX
// The staging buffers belong to one execution. Publish before the next replay overwrites them.
bool publish_calendar_swimlane(Runtime *runtime, int32_t worker_count) {
    using simpler::percounter::PERCOUNTER_ORDER_BLOCK_IDX_SHIFT;
    using simpler::percounter::PercounterControl;
    using simpler::percounter::PercounterL2TaskTiming;
    using simpler::percounter::PercounterProfileBuffer;
    using simpler::percounter::PercounterTaskTiming;
    const auto *control =
        reinterpret_cast<const PercounterControl *>(runtime->dev.scheduler_bootstrap.worker_context_base);
    if (control == nullptr || worker_count <= 0 || worker_count > PLATFORM_MAX_CORES) return false;
    cache_invalidate_range(control, sizeof(*control));
    rmb();
    const auto *image = reinterpret_cast<const uint8_t *>(control->profiling_address);
    if (image == nullptr) return false;
    const auto fits = [bytes = control->profiling_bytes](uint64_t offset, uint64_t size) {
        return offset <= bytes && size <= bytes - offset;
    };
    const uint64_t offset = control->profile_buffers_offset;
    const uint64_t profiles_bytes = static_cast<uint64_t>(worker_count) * sizeof(PercounterProfileBuffer);
    if (offset % alignof(PercounterProfileBuffer) != 0 || !fits(offset, profiles_bytes)) return false;
    const auto *profiles = reinterpret_cast<const PercounterProfileBuffer *>(image + offset);
    cache_invalidate_range(profiles, profiles_bytes);
    rmb();

    bool complete = true;
    int core_ids[PLATFORM_MAX_CORES];
    for (int32_t worker = 0; worker < worker_count; ++worker) {
        core_ids[worker] = worker;
        const auto &profile = profiles[worker];
        const uint32_t count = profile.task_committed;
        const uint32_t limits = runtime->dev.scheduler_bootstrap.calendar_worker_limits;
        const uint32_t limit =
            worker < static_cast<int32_t>(control->cluster_count) ? static_cast<uint16_t>(limits) : limits >> 16;
        // Only a retired worker beyond the verified range directory can lack a profile header.
        if (limits != 0 && static_cast<uint32_t>(worker) >= limit && profile.physical_core_id == -1 && count == 0 &&
            profile.task_dropped == 0 && profile.event_committed == 0 && profile.event_dropped == 0)
            continue;
        const uint64_t bytes =
            uint64_t{count} * simpler::percounter::percounter_task_record_bytes(control->profiling_level);
        if (profile.worker_id != static_cast<uint32_t>(worker) || profile.physical_core_id < 0 ||
            count > profile.task_capacity || profile.task_records_offset % alignof(PercounterTaskTiming) != 0 ||
            !fits(profile.task_records_offset, bytes)) {
            complete = false;
            continue;
        }
        if (profile.task_dropped != 0) complete = false;
        if (count == 0) continue;
        const auto *tasks = image + profile.task_records_offset;
        cache_invalidate_range(tasks, bytes);
        rmb();
        for (uint32_t i = 0; i < count; ++i) {
            const auto &task = control->profiling_level == 2 ?
                                   reinterpret_cast<const PercounterL2TaskTiming *>(tasks)[i].timing :
                                   reinterpret_cast<const PercounterTaskTiming *>(tasks)[i];
            const uint64_t finish = task.scheduler_finish(control->profiling_level);
            if (!task.task_token.is_valid() || task.dispatch == 0 || task.start < task.dispatch ||
                task.kernel_end < task.start || finish < task.kernel_end) {
                complete = false;
                continue;
            }
            ChipSwimlaneAicoreTaskRecord record{task.start, task.kernel_end, task.task_token, i + 1, {0}};
            record.percounter_block_shape = static_cast<uint32_t>(task.entry >> PERCOUNTER_ORDER_BLOCK_IDX_SHIFT);
            if (!chip_swimlane_aicpu_record_staged_task(worker, kDiagnosticDumpLane, record, task.dispatch, finish))
                complete = false;
        }
    }
    chip_swimlane_aicpu_flush_staged(kDiagnosticDumpLane, core_ids, worker_count);
    return complete;
}
#endif

bool regs_table_nonzero_injective(uint64_t regs_base, uint32_t count) {
    const auto *regs = reinterpret_cast<const uint64_t *>(regs_base);
    constexpr uint32_t kHashSize = 256;
    constexpr uint32_t kPhysicalSlots = DAV_3510::PLATFORM_MAX_PHYSICAL_CORES * PLATFORM_CORES_PER_BLOCKDIM;
    static_assert(kPhysicalSlots < kHashSize && (kHashSize & (kHashSize - 1U)) == 0);
    static_assert(kPhysicalSlots <= 128, "Partition discovery uses two 64-bit physical ID masks");
    uint64_t table[kHashSize]{};
    for (uint32_t i = 0; i < count; ++i) {
        const uint64_t addr = regs[i];
        if (addr == 0) continue;
        uint32_t slot = static_cast<uint32_t>((addr >> 12) ^ (addr >> 19)) & (kHashSize - 1U);
        while (table[slot] != 0) {
            if (table[slot] == addr) return false;
            slot = (slot + 1U) & (kHashSize - 1U);
        }
        table[slot] = addr;
    }
    return true;
}

inline int32_t partition_lo(int32_t tidx, int32_t core_count, int32_t nthreads) {
    return static_cast<int32_t>((static_cast<int64_t>(tidx) * core_count) / nthreads);
}

}  // namespace

void AicoreLifecycle::begin_native_entry_reset() {
    if (teardown_gate_history_state_ == TeardownGateHistoryState::kRetained) {
        teardown_gate_history_state_ = TeardownGateHistoryState::kArmedForCurrentEntry;
    } else {
        reset_teardown_gate_history();
    }
}

void AicoreLifecycle::reset_teardown_gate_history() {
    teardown_gate_history_state_ = TeardownGateHistoryState::kEmpty;
    last_lifecycle_notify_ = nullptr;
    last_teardown_gates_ = nullptr;
    last_shared_state_generation_ = 0;
    last_teardown_core_count_ = 0;
    last_expected_prior_ = 0;
}

bool AicoreLifecycle::has_valid_topology_summary() const {
    if (core_count_ <= 0 || aicpu_thread_num_ <= 0 || aicpu_thread_num_ > PLATFORM_MAX_AICPU_THREADS ||
        handshake_failed_.load(std::memory_order_acquire))
        return false;
    for (int32_t t = 0; t < aicpu_thread_num_; ++t) {
        const auto &summary = partition_summaries_[t];
        if (!summary.populated || !summary.discovery_valid || !summary.topology_valid ||
            summary.lo != partition_lo(t, core_count_, aicpu_thread_num_) ||
            summary.hi != partition_lo(t + 1, core_count_, aicpu_thread_num_))
            return false;
    }
    return true;
}

int32_t AicoreLifecycle::pre_handshake_init(Runtime *runtime, int32_t aicpu_thread_num, uint64_t regs_base) {
    core_count_ = 0;
    aicpu_thread_num_ = aicpu_thread_num;
    regs_base_ = regs_base;
    regs_injective_ = false;
    pmu_initialized_ = false;
    teardown_gates_ = nullptr;
    clear_teardown_gates_ = true;
    shared_state_generation_ = 0;
    for (auto &summary : partition_summaries_)
        summary.populated = false;
    handshake_failed_.store(false, std::memory_order_release);
    oneshot_abort_claimed_.store(false, std::memory_order_relaxed);
    oneshot_teardown_deadline_.store(0, std::memory_order_relaxed);
    started_.store(false, std::memory_order_relaxed);
    lifecycle_publish_state_.store(static_cast<uint8_t>(LifecyclePublishState::kNone), std::memory_order_relaxed);
    retired_core_count_.store(0, std::memory_order_release);
    if (runtime == nullptr || runtime->dev.worker_count <= 0 || runtime->dev.worker_count > kMaxWorkers) {
        reset_teardown_gate_history();
        LOG_ERROR("Invalid AICore lifecycle worker count");
        return -1;
    }

    std::memset(cores_, 0, sizeof(cores_));
    std::memset(physical_core_ids_, 0, sizeof(physical_core_ids_));
    for (auto &window : thread_work_windows_)
        window = {};
    core_count_ = runtime->dev.worker_count;
    teardown_gates_ = runtime->get_teardown_gates();
    shared_state_generation_ = runtime->dev.scheduler_bootstrap.shared_state_generation;
    lifecycle_notify_ =
        reinterpret_cast<volatile uint32_t *>(runtime->dev.scheduler_bootstrap.lifecycle_notify_address);
    rejected_exit_ = reinterpret_cast<uint32_t *>(runtime->dev.scheduler_bootstrap.rejected_exit_address);
    if (lifecycle_notify_ != nullptr) {
        const uint32_t prior = __atomic_load_n(lifecycle_notify_, __ATOMIC_RELAXED);
        lifecycle_start_ = aicore_lifecycle_next_start(prior);
        const bool monotonic_calendar =
            teardown_gate_history_state_ != TeardownGateHistoryState::kEmpty && teardown_gates_ != nullptr &&
            shared_state_generation_ != 0 && shared_state_generation_ == last_shared_state_generation_ &&
            lifecycle_notify_ == last_lifecycle_notify_ && teardown_gates_ == last_teardown_gates_ &&
            core_count_ <= last_teardown_core_count_ && prior == last_expected_prior_ && lifecycle_start_ != 0;
        clear_teardown_gates_ = !monotonic_calendar;
        reset_teardown_gate_history();
    } else {
        reset_teardown_gate_history();
    }
    if (regs_base_ != 0) {
        regs_injective_ = regs_table_nonzero_injective(regs_base_, platform_get_physical_cores_count());
    }
    // The descriptor's gate tail is device-owned and is not copied from the host.
    // Clear the leader partition here and peer partitions at handshake entry unless
    // monotonic calendar generations distinguish this launch from prior releases.
    if (clear_teardown_gates_) {
        const int32_t leader_hi =
            aicpu_thread_num > 1 ? static_cast<int32_t>(core_count_ / aicpu_thread_num) : core_count_;
        std::memset(teardown_gates_, 0, sizeof(AicoreTeardownControl) * leader_hi);
        wmb();
    }

    const bool chip_swimlane_enabled = is_chip_swimlane_enabled();
    if (is_dump_args_enabled()) {
        if (get_platform_dump_base() == 0) {
            reset_teardown_gate_history();
            return -1;
        }
        dump_args_init(aicpu_thread_num, static_cast<DumpArgsLevel>(runtime->dev.dump_args_level));
    }
    if (chip_swimlane_enabled) {
        chip_swimlane_aicpu_init(core_count_, static_cast<ChipSwimlaneLevel>(runtime->dev.chip_swimlane_level));
    }
    return 0;
}

void AicoreLifecycle::handshake_partition(
    Runtime *runtime, int32_t tidx, int32_t nthreads, HandshakeIdleCallback idle_step, void *idle_context
) {
    const int32_t lo = partition_lo(tidx, core_count_, nthreads);
    const int32_t hi = partition_lo(tidx + 1, core_count_, nthreads);
    if (clear_teardown_gates_ && tidx > 0 && hi > lo) {
        std::memset(runtime->get_teardown_gates() + lo, 0, sizeof(AicoreTeardownControl) * (hi - lo));
        wmb();
    }
    if (regs_base_ == 0) {
        handshake_failed_.store(true, std::memory_order_release);
        return;
    }
    Handshake *handshakes = runtime->get_workers();
    const uint32_t physical_core_count = platform_get_physical_cores_count();
    const uint32_t clusters = static_cast<uint32_t>(core_count_ / PLATFORM_CORES_PER_BLOCKDIM);
    uint64_t *regs = reinterpret_cast<uint64_t *>(regs_base_);

    bool observed[kMaxWorkers]{};
    uint64_t seen_phys_lo = 0;
    uint64_t seen_phys_hi = 0;
    uint64_t mismatched_protocol = 0;
    uint32_t active_die_mask[PLATFORM_NUM_DIES]{};
    uint8_t worker_clusters[kMaxWorkers]{};
    int32_t local_aic_count = 0;
    int32_t local_aiv_count = 0;
    int32_t mismatched_protocol_worker = -1;
    bool discovery_valid = true;
    bool topology_valid = true;
    bool barrier_topology_ordered = true;

    const uint64_t wait_start = get_sys_cnt_aicpu();
    const uint64_t timeout_cycles = scheduler_timeout_cycles();

    for (int32_t remaining = hi - lo; remaining > 0;) {
        int32_t ready_batch[kMaxWorkers];
        int32_t batch_count = 0;
        for (int32_t i = lo; i < hi; ++i) {
            if (observed[i]) continue;
            if (aicore_report_accepted(&handshakes[i])) {
                observed[i] = true;
                ready_batch[batch_count++] = i;
            }
        }
        if (batch_count > 0) {
            // Acquire each report's publication and drain device reads once for
            // the wave before loading the independent identity fields.
            rmb();
            for (int32_t b = 0; b < batch_count; ++b) {
                const int32_t i = ready_batch[b];
                Handshake *handshake = &handshakes[i];
                const uint32_t physical_core_id = handshake->physical_core_id;
                if (physical_core_id >= physical_core_count) {
                    LOG_ERROR(
                        "Core %d reported invalid physical_core_id=%u (platform max=%u)", i, physical_core_id,
                        physical_core_count
                    );
                    handshake_failed_.store(true, std::memory_order_release);
                    discovery_valid = false;
                    topology_valid = false;
                    continue;
                }
                const CoreType reported_type = handshake->core_type;
                const uint64_t reported_protocol = handshake->task;
                const uint64_t addr = regs[physical_core_id];
                // Discovery also owns failure cleanup, even if a peer never reports.
                cores_[i] = {addr, reported_protocol, physical_core_id, reported_type};
                physical_core_ids_[i] = physical_core_id;

                if (reported_protocol != SCHEDULER_CALENDAR_BOOTSTRAP_PROTOCOL && mismatched_protocol_worker < 0) {
                    mismatched_protocol_worker = i;
                    mismatched_protocol = reported_protocol;
                }

                if (addr == 0) {
                    discovery_valid = false;
                } else if (physical_core_id < 64U) {
                    const uint64_t bit = uint64_t{1} << physical_core_id;
                    if ((seen_phys_lo & bit) != 0) discovery_valid = false;
                    seen_phys_lo |= bit;
                } else {
                    const uint64_t bit = uint64_t{1} << (physical_core_id - 64U);
                    if ((seen_phys_hi & bit) != 0) discovery_valid = false;
                    seen_phys_hi |= bit;
                }

                const uint32_t cluster = platform_cluster_from_core_id(physical_core_id, clusters);
                if (cluster >= PLATFORM_NUM_DIES * PLATFORM_AICORE_PER_DIE) {
                    topology_valid = false;
                } else {
                    worker_clusters[i - lo] = static_cast<uint8_t>(cluster);
                    active_die_mask[cluster / PLATFORM_AICORE_PER_DIE] |= 1U << (cluster % PLATFORM_AICORE_PER_DIE);
                    const CoreType expected_type = static_cast<uint32_t>(i) < clusters ? CoreType::AIC : CoreType::AIV;
                    if (reported_type != expected_type) barrier_topology_ordered = false;
                    if (reported_type == CoreType::AIC) ++local_aic_count;
                    else if (reported_type == CoreType::AIV) ++local_aiv_count;
                    else topology_valid = false;
                }
            }
            remaining -= batch_count;
        }
        if (remaining == 0) break;
        if (batch_count == 0 && (idle_step == nullptr || !idle_step(idle_context, runtime, tidx, nthreads))) {
            SPIN_WAIT_HINT();
        }
        if (scheduler_watchdog_expired(wait_start, get_sys_cnt_aicpu(), timeout_cycles)) {
            LOG_ERROR("A5 HBG AICore Scheduler handshake timeout thread=%d remaining=%d", tidx, remaining);
            if (runtime != nullptr) latch_task_image_error(runtime->get_gm_sm_ptr(), SchedulerGraphResult::TIMEOUT);
            handshake_failed_.store(true, std::memory_order_release);
            return;
        }
    }
    if (tidx >= 0 && tidx < PLATFORM_MAX_AICPU_THREADS) {
        auto &summary = partition_summaries_[tidx];
        summary.seen_phys_lo = seen_phys_lo;
        summary.seen_phys_hi = seen_phys_hi;
        summary.mismatched_protocol = mismatched_protocol;
        for (uint32_t die = 0; die < PLATFORM_NUM_DIES; ++die)
            summary.active_die_mask[die] = active_die_mask[die];
        summary.lo = lo;
        summary.hi = hi;
        summary.aic_count = local_aic_count;
        summary.aiv_count = local_aiv_count;
        summary.mismatched_protocol_worker = mismatched_protocol_worker;
        summary.discovery_valid = discovery_valid;
        summary.topology_valid = topology_valid;
        summary.barrier_topology_ordered = barrier_topology_ordered;
        if (hi > lo) std::memcpy(summary.worker_clusters, worker_clusters, static_cast<size_t>(hi - lo));
        summary.populated = true;
    }
}

int32_t AicoreLifecycle::validate_discovery() {
    static_assert(kMaxWorkers <= INT16_MAX);
    bool valid = core_count_ > 0 && !handshake_failed_.load(std::memory_order_acquire);
    if (valid && regs_base_ != 0 && regs_injective_ && aicpu_thread_num_ > 0 &&
        aicpu_thread_num_ <= PLATFORM_MAX_AICPU_THREADS) {
        uint64_t combined_lo = 0;
        uint64_t combined_hi = 0;
        bool fast_ok = true;
        for (int32_t t = 0; t < aicpu_thread_num_; ++t) {
            const auto &summary = partition_summaries_[t];
            if (!summary.populated || !summary.discovery_valid ||
                summary.lo != partition_lo(t, core_count_, aicpu_thread_num_) ||
                summary.hi != partition_lo(t + 1, core_count_, aicpu_thread_num_) ||
                (combined_lo & summary.seen_phys_lo) != 0 || (combined_hi & summary.seen_phys_hi) != 0) {
                fast_ok = false;
                break;
            }
            combined_lo |= summary.seen_phys_lo;
            combined_hi |= summary.seen_phys_hi;
        }
        if (fast_ok) return 0;
    }
    int16_t buckets[128];
    std::memset(buckets, -1, sizeof(buckets));
    int16_t chain[kMaxWorkers];
    for (int32_t i = 0; i < core_count_; ++i) {
        const uint64_t addr = cores_[i].reg_addr;
        if (addr == 0) {
            valid = false;
            continue;
        }
        const uint32_t slot = static_cast<uint32_t>((addr >> 12) ^ (addr >> 19)) & 127U;
        int32_t duplicate_of = -1;
        for (int16_t previous = buckets[slot]; previous >= 0; previous = chain[previous]) {
            if (cores_[previous].reg_addr == addr) {
                duplicate_of = previous;
                break;
            }
        }
        if (duplicate_of >= 0) {
            // A register window has one retirement owner. The duplicate report
            // remains unacknowledged and cannot contribute retirement proof.
            LOG_ERROR("Duplicate AICore register window reported by workers %d and %d", duplicate_of, i);
            cores_[i].reg_addr = 0;
            valid = false;
            continue;
        }
        chain[i] = buckets[slot];
        buckets[slot] = static_cast<int16_t>(i);
    }
    if (!valid) {
        // Discovery has joined. These workers have no register window and will
        // never participate in handshake retirement. Publish their request before broadcast EXIT.
        if (rejected_exit_ != nullptr) {
            for (int32_t i = 0; i < core_count_; ++i) {
                if (!core_reported(i))
                    __atomic_store_n(
                        &rejected_exit_[i], lifecycle_start_ | AICORE_LIFECYCLE_EXIT_BIT, __ATOMIC_RELEASE
                    );
            }
            cache_flush_range(rejected_exit_, core_count_ * sizeof(*rejected_exit_));
            wmb();
        }
        handshake_failed_.store(true, std::memory_order_release);
    }
    return valid ? 0 : -SIMPLER_ERROR_INVALID_ARGS;
}

int32_t AicoreLifecycle::initialize_pmu(Runtime *runtime) {
    if (!is_pmu_enabled()) return 0;
    if (get_platform_pmu_base() == 0) return -SIMPLER_ERROR_INVALID_ARGS;
    pmu_aicpu_init(physical_core_ids_, core_count_, static_cast<PmuEventType>(runtime->dev.pmu_event_type));
    pmu_initialized_ = true;
    return 0;
}

// The calendar leader publishes this after validating all reports and making
// the topology and reset dependency counters visible. Only this leader writes START.
void AicoreLifecycle::publish_lifecycle_start() {
    if (is_core_swimlane_enabled()) {
        for (int32_t i = 0; i < core_count_; ++i) {
            const auto &core = cores_[i];
            core_swimlane_note_worker(core.physical_core_id, i, core.core_type == CoreType::AIC);
            core_swimlane_task_start(core.physical_core_id);
        }
    }
    if (lifecycle_notify_ != nullptr) {
        if (auto *phases = aicpu_phase_records(get_platform_phase_base(), 0); phases != nullptr)
            phases[static_cast<int>(device_phase::Calendar)].start_cycle = get_sys_cnt_aicpu();
    }
    started_.store(true, std::memory_order_release);
    publish_aicore_lifecycle_word(lifecycle_notify_, lifecycle_start_);
    lifecycle_publish_state_.store(static_cast<uint8_t>(LifecyclePublishState::kStart), std::memory_order_relaxed);
}

void AicoreLifecycle::checkpoint_core_swimlane_partition(int32_t thread_idx) const {
    const int32_t lo = (thread_idx * core_count_) / aicpu_thread_num_;
    const int32_t hi = ((thread_idx + 1) * core_count_) / aicpu_thread_num_;
    for (int32_t i = lo; i < hi; ++i)
        checkpoint_core_swimlane_capture(cores_[i].physical_core_id);
}

int32_t AicoreLifecycle::release_partition(Runtime *runtime, int32_t thread_idx, bool start_execution) {
    if (core_count_ <= 0 || aicpu_thread_num_ <= 0) return -SIMPLER_ERROR_INVALID_ARGS;
    if (!start_execution) {
        if (lifecycle_notify_ != nullptr) signal_shutdown_partition(thread_idx);
        return finish_shutdown_partition(thread_idx, runtime);
    }
    if (lifecycle_notify_ != nullptr) return 0;
    const int32_t lo = static_cast<int32_t>((static_cast<int64_t>(thread_idx) * core_count_) / aicpu_thread_num_);
    const int32_t hi = static_cast<int32_t>((static_cast<int64_t>(thread_idx + 1) * core_count_) / aicpu_thread_num_);
    wmb();
    for (int32_t i = lo; i < hi; ++i) {
        if (cores_[i].reg_addr != 0) platform_init_aicore_regs(cores_[i].reg_addr);
    }
    return 0;
}

void AicoreLifecycle::signal_shutdown_partition(int32_t thread_idx) {
    const int32_t lo = static_cast<int32_t>((static_cast<int64_t>(thread_idx) * core_count_) / aicpu_thread_num_);
    const int32_t hi = static_cast<int32_t>((static_cast<int64_t>(thread_idx + 1) * core_count_) / aicpu_thread_num_);
    if (lifecycle_notify_ != nullptr) {
        publish_aicore_lifecycle_word(lifecycle_notify_, lifecycle_start_ | AICORE_LIFECYCLE_EXIT_BIT);
        lifecycle_publish_state_.store(static_cast<uint8_t>(LifecyclePublishState::kExit), std::memory_order_relaxed);
    } else {
        for (int32_t i = lo; i < hi; ++i) {
            if (cores_[i].reg_addr != 0) platform_signal_aicore_exit(cores_[i].reg_addr);
        }
    }
    wmb();
}

void AicoreLifecycle::complete_oneshot_abort() {
    if (lifecycle_notify_ != nullptr) {
        publish_aicore_lifecycle_word(lifecycle_notify_, lifecycle_start_ | AICORE_LIFECYCLE_EXIT_BIT);
        lifecycle_publish_state_.store(static_cast<uint8_t>(LifecyclePublishState::kExit), std::memory_order_relaxed);
        wmb();
    }
    const uint64_t deadline = platform_aicore_exit_deadline();
    oneshot_teardown_deadline_.store(deadline != 0 ? deadline : uint64_t{1}, std::memory_order_release);
}

int32_t AicoreLifecycle::finish_shutdown_partition(
    int32_t thread_idx, Runtime *runtime, RetirePollCallback poll_fn, void *poll_context
) {
    if (core_count_ <= 0 || aicpu_thread_num_ <= 0 || thread_idx < 0 || thread_idx >= aicpu_thread_num_ ||
        thread_idx >= PLATFORM_MAX_AICPU_THREADS)
        return -SIMPLER_ERROR_INVALID_ARGS;
    const int32_t lo = static_cast<int32_t>((static_cast<int64_t>(thread_idx) * core_count_) / aicpu_thread_num_);
    const int32_t hi = static_cast<int32_t>((static_cast<int64_t>(thread_idx + 1) * core_count_) / aicpu_thread_num_);
    int32_t core_ids[kMaxWorkers];
    size_t count = 0;
    for (int32_t i = lo; i < hi; ++i) {
        if (cores_[i].reg_addr == 0) continue;
        core_ids[count++] = i;
    }
    bool released[kMaxWorkers]{};
    int32_t rc = 0;
    if (count != 0) {
        const uint64_t shared_deadline = oneshot_teardown_deadline_.load(std::memory_order_acquire);
        const uint64_t deadline = shared_deadline != 0 ?
                                      shared_deadline :
                                      (poll_fn != nullptr ? UINT64_MAX : platform_aicore_exit_deadline());
        if (lifecycle_notify_ != nullptr) {
            AicoreHandshakeExitTarget hs_targets[kMaxWorkers];
            for (size_t i = 0; i < count; ++i) {
                const int32_t core_id = core_ids[i];
                hs_targets[i] = {
                    &runtime->get_workers()[core_id].retired_lifecycle, &runtime->get_teardown_gates()[core_id]
                };
            }
            auto *last_ack_cycle = get_platform_phase_base() != 0 && started_.load(std::memory_order_acquire) ?
                                       &thread_work_windows_[thread_idx].retirement_cycle :
                                       nullptr;
            rc = platform_retire_calendar_handshake_group(
                hs_targets, count, lifecycle_start_ | AICORE_LIFECYCLE_EXIT_BIT, deadline, released, poll_fn,
                poll_context, last_ack_cycle
            );
            // A timeout is still an error. After START the RTS packet must
            // outlive even a late descriptor read. Keep this callback alive
            // until those lanes acknowledge EXIT or the device stops the job.
            if (rc != 0 && runtime->dev.image_section.bytes && runtime->dev.host_total_tasks > 0 &&
                started_.load(std::memory_order_acquire)) {
                size_t pending = 0;
                for (size_t i = 0; i < count; ++i)
                    if (!released[i]) hs_targets[pending++] = hs_targets[i];
                if (pending) {
                    LOG_ERROR("AICore retirement: retaining launch arguments for %zu pending readers", pending);
                    latch_task_image_error(runtime->get_gm_sm_ptr(), SchedulerGraphResult::TIMEOUT);
                    if (platform_retire_calendar_handshake_group(
                            hs_targets, pending, lifecycle_start_ | AICORE_LIFECYCLE_EXIT_BIT, UINT64_MAX, nullptr,
                            nullptr, nullptr, last_ack_cycle
                        ) == 0)
                        std::fill_n(released, count, true);
                }
            }
        } else {
            AicoreExitTarget targets[kMaxWorkers];
            for (size_t i = 0; i < count; ++i) {
                const int32_t core_id = core_ids[i];
                targets[i] = {cores_[core_id].reg_addr, &runtime->get_teardown_gates()[core_id]};
            }
            rc = platform_retire_aicore_group(targets, count, platform_aicore_exit_deadline(), released);
        }
    }
    // A missing report cannot prove that its launched core stopped polling GM.
    // Each core contributes retirement only after its own acknowledged release.
    int32_t proved = 0;
    AicoreWorkWindowAccumulator work_window;
    if (count != static_cast<size_t>(hi - lo) && rc == 0) {
        if (runtime != nullptr) latch_task_image_error(runtime->get_gm_sm_ptr(), SchedulerGraphResult::TIMEOUT);
        rc = -SIMPLER_ERROR_SCHEDULER_TIMEOUT;
    }
    if (count != 0) rmb();
    for (size_t i = 0; i < count; ++i) {
        if (released[i]) {
            Handshake *report = &runtime->get_workers()[core_ids[i]];
            cache_invalidate_range(report, sizeof(*report));
            // This line is already needed for retirement. Save its endpoints
            // here so the finalizer does not fetch every report a second time.
            work_window.add(report->work_start_cycle, report->work_end_cycle);
            if (aicore_retired_report_needs_invalidation(report)) {
                aicore_invalidate_retired_report(report);
                cache_flush_range(report, sizeof(*report));
            }
            ++proved;
        } else {
            LOG_ERROR("AICore retirement: core %d not released", core_ids[i]);
            if (rc == 0) rc = -SIMPLER_ERROR_SCHEDULER_TIMEOUT;
        }
    }
    thread_work_windows_[thread_idx].summary = work_window;
    wmb();
    retired_core_count_.fetch_add(proved, std::memory_order_acq_rel);

    if (is_chip_swimlane_enabled()) {
        int32_t partition_core_ids[kMaxWorkers];
        int32_t partition_count = 0;
        if (is_chip_swimlane_recorded_window()) {
            for (size_t i = 0; i < count; ++i)
                if (released[i]) partition_core_ids[partition_count++] = core_ids[i];
        } else {
            for (int32_t i = lo; i < hi; ++i)
                partition_core_ids[partition_count++] = i;
        }
        chip_swimlane_aicpu_flush(thread_idx, partition_core_ids, partition_count);
    }
    return rc;
}

bool AicoreLifecycle::retired_work_window(AicoreWorkWindow &out, bool allow_idle) const {
    out = {};
    if (!cores_retired() || aicpu_thread_num_ <= 0 || aicpu_thread_num_ > PLATFORM_MAX_AICPU_THREADS) return false;
    AicoreWorkWindowAccumulator summary;
    for (int32_t thread = 0; thread < aicpu_thread_num_; ++thread)
        summary.merge(thread_work_windows_[thread].summary);
    return summary.finish(out, allow_idle);
}

bool AicoreLifecycle::settle_run_diagnostics(Runtime *runtime, bool graph_completed) {
    // Arrival at the completion gate says every participant returned from its
    // shutdown partition, not that every partition succeeded: a partition whose
    // retirement helper reported an unreleased core returns that
    // failure and still arrives. A core that has not acknowledged exit may
    // still be executing, so nothing below may read what it writes or restore
    // the registers it is counting with. The run's accounting then stays
    // unsettled, which is what the host reads as unknown and withholds for.
    const int32_t retired = retired_core_count_.load(std::memory_order_acquire);
    if (!cores_retired()) {
        LOG_ERROR(
            "A5 HBG AICore Scheduler: %d of %d cores proved retirement; this run's diagnostics are left unsettled "
            "rather than read against a core that may still be executing",
            retired, core_count_
        );
        return false;
    }
    // Only the completion owner can prove that every partition retired.
    // Use the last ACK observation, excluding the join and diagnostic flush.
    if (auto *phases = aicpu_phase_records(get_platform_phase_base(), 0); phases != nullptr) {
        auto &calendar = phases[static_cast<int>(device_phase::Calendar)];
        if (calendar.start_cycle != kPhaseUnset) {
            for (int32_t t = 0; t < aicpu_thread_num_; ++t) {
                const auto ack = thread_work_windows_[t].retirement_cycle;
                if (ack > calendar.end_cycle) calendar.end_cycle = ack;
            }
        }
    }
    if (is_core_swimlane_enabled()) simpler_aicpu_core_swimlane_snapshot();
    if (is_dump_args_enabled()) {
        for (int32_t thread = 0; thread < aicpu_thread_num_; ++thread) {
            dump_args_flush(thread);
            if (graph_completed) dump_args_close_run(thread);
        }
    }
#if SIMPLER_DFX
    if (graph_completed && is_chip_swimlane_recorded_window() &&
        get_chip_swimlane_level() >= ChipSwimlaneLevel::SCHEDULE_TIMING &&
        !publish_calendar_swimlane(runtime, core_count_)) {
        LOG_ERROR("A5 HBG recorded Swimlane task publication was incomplete");
        chip_swimlane_aicpu_note_execution_status(-1);
    }
#endif
    if (!is_pmu_enabled()) return true;
    if (!pmu_initialized_) {
        simpler::dfx::device_execution::note_feature_status(DfxExecutionFeature::Pmu, -1);
        return true;
    }

    // Every core, from the one participant that reaches here: the records are
    // written against each executing core's own buffer, so the publication and
    // the settlement cover the whole run rather than one thread's slice of it.
    int32_t core_ids[kMaxWorkers];
    for (int32_t i = 0; i < core_count_; ++i)
        core_ids[i] = i;

    uint64_t missing = 0;
    bool complete = false;
#if SIMPLER_DFX
    complete = simpler::percounter::collect_calendar_pmu_records(runtime, kDiagnosticDumpLane, &missing);
#else
    (void)runtime;
#endif
    // Records still in a core's active buffer are published before any
    // accounting is settled: without this they would be counted as live at
    // close and lost with the buffer.
    pmu_aicpu_flush_buffers(kDiagnosticDumpLane, core_ids, core_count_);

    // Settling is a claim that what this run published is all of it, and that
    // is a question about the data. A run that did not complete its graph
    // cannot say which subtasks were owed a measurement, and a completed one
    // short of a staged cell lost that measurement — in both cases the
    // producers stay unsettled and the host reports this run's PMU accounting
    // unknown rather than publishing the smaller set that did arrive.
    const bool settled = graph_completed && complete;
    if (settled) {
        pmu_aicpu_close_run_cores(core_ids, core_count_);
    } else {
        LOG_ERROR(
            "PMU: run left unsettled (graph completed=%d, missing staged subtask measurements=%llu); its accounting "
            "is reported unknown rather than published short",
            graph_completed ? 1 : 0, static_cast<unsigned long long>(missing)
        );
    }

    // The register restore is a separate obligation from the accounting, and it
    // is reached on either answer. Its gate is the stop proof above and nothing
    // else: a stopped core's counters must be put back whatever this run could
    // say about its data, or the next run inherits a programmed PMU it never
    // asked for. A core that did not prove it stopped is never restored — that
    // return is above, before anything touches a register.
    pmu_aicpu_finalize(core_ids, core_count_);
    if (!settled) simpler::dfx::device_execution::note_feature_status(DfxExecutionFeature::Pmu, -1);
    return true;
}

void AicoreLifecycle::deinit() {
    const auto publish_state =
        static_cast<LifecyclePublishState>(lifecycle_publish_state_.load(std::memory_order_relaxed));
    if (lifecycle_notify_ != nullptr && teardown_gates_ != nullptr && cores_retired() &&
        publish_state != LifecyclePublishState::kNone) {
        teardown_gate_history_state_ = TeardownGateHistoryState::kRetained;
        last_lifecycle_notify_ = lifecycle_notify_;
        last_teardown_gates_ = teardown_gates_;
        last_shared_state_generation_ = shared_state_generation_;
        last_teardown_core_count_ = core_count_;
        last_expected_prior_ = (publish_state == LifecyclePublishState::kExit) ?
                                   (lifecycle_start_ | AICORE_LIFECYCLE_EXIT_BIT) :
                                   lifecycle_start_;
    } else {
        reset_teardown_gate_history();
    }
    for (auto &summary : partition_summaries_)
        summary.populated = false;
    pmu_initialized_ = false;
    std::memset(physical_core_ids_, 0, sizeof(physical_core_ids_));
    handshake_failed_.store(false, std::memory_order_relaxed);
    oneshot_abort_claimed_.store(false, std::memory_order_relaxed);
    oneshot_teardown_deadline_.store(0, std::memory_order_relaxed);
    lifecycle_publish_state_.store(static_cast<uint8_t>(LifecyclePublishState::kNone), std::memory_order_relaxed);
    core_count_ = 0;
    aicpu_thread_num_ = 0;
    regs_base_ = 0;
    regs_injective_ = false;
    lifecycle_notify_ = nullptr;
    rejected_exit_ = nullptr;
    teardown_gates_ = nullptr;
    clear_teardown_gates_ = true;
    shared_state_generation_ = 0;
    retired_core_count_.store(0, std::memory_order_release);
}
