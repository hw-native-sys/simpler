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
#include <cstddef>
#include <cstdint>

#include "common/core_type.h"
#include "common/device_phase.h"
#include "common/platform_config.h"

class Runtime;
class AicoreLifecycleTestPeer;
struct AicoreTeardownControl;

class AicoreLifecycle {
public:
    static constexpr int32_t kMaxWorkers = PLATFORM_MAX_CORES;
    static constexpr uint32_t kPhysicalWords = (PLATFORM_PHYSICAL_CORE_IDS + 63) / 64;

    struct alignas(64) PartitionDiscoverySummary {
        uint64_t seen_phys[kPhysicalWords]{};
        uint64_t active_die_mask[PLATFORM_NUM_DIES]{};
        uint64_t mismatched_protocol{0};
        int32_t lo{0};
        int32_t hi{0};
        int32_t aic_count{0};
        int32_t aiv_count{0};
        int32_t mismatched_protocol_worker{-1};
        bool populated{false};
        bool discovery_valid{false};
        bool topology_valid{false};
        bool barrier_topology_ordered{false};
        uint8_t worker_clusters[kMaxWorkers]{};
    };

    using HandshakeIdleCallback = bool (*)(void *context, Runtime *runtime, int32_t tidx, int32_t nthreads);
    using RetirePollCallback = uint64_t (*)(void *context, size_t remaining, uint64_t current_deadline);

    int32_t pre_handshake_init(Runtime *runtime, int32_t aicpu_thread_num, uint64_t regs_base);
    void handshake_partition(
        Runtime *runtime, int32_t tidx, int32_t nthreads, HandshakeIdleCallback idle_step = nullptr,
        void *idle_context = nullptr
    );
    int32_t validate_discovery();
    int32_t initialize_pmu(Runtime *runtime);
    void publish_lifecycle_start();
    int32_t release_partition(Runtime *runtime, int32_t thread_idx, bool start_execution);
    bool uses_lifecycle_broadcast() const { return lifecycle_notify_ != nullptr; }
    void signal_shutdown_partition(int32_t thread_idx);
    // A one-shot monitor stops polling at the final ACK or timeout, before any late-reader retry.
    int32_t finish_shutdown_partition(
        int32_t thread_idx, Runtime *runtime, RetirePollCallback poll_fn = nullptr, void *poll_context = nullptr,
        uint64_t *poll_end_cycle = nullptr
    );
    int32_t retired_core_count() const { return retired_core_count_.load(std::memory_order_acquire); }
    uint64_t oneshot_teardown_deadline() const { return oneshot_teardown_deadline_.load(std::memory_order_acquire); }
    bool claim_oneshot_abort() {
        // The owner may wait for Graph publication before arming the teardown deadline.
        if (oneshot_abort_claimed_.load(std::memory_order_acquire)) return false;
        bool expected = false;
        return oneshot_abort_claimed_.compare_exchange_strong(expected, true, std::memory_order_acq_rel);
    }
    void complete_oneshot_abort();
    /**
     * Settle every enabled owner's run data, once, if this run proved its cores
     * stopped.
     *
     * Called by the participant that closes this run's completion gate. That
     * arrival says every participant returned from its shutdown partition, not
     * that every partition succeeded, so the proof this reads is the count of
     * cores that acknowledged exit — a run short of it settles nothing and
     * reports unknown.
     *
     * Returns whether this run's owners were settled. False is not an error:
     * it is the run saying its accounting is unknown, which the host reads
     * from the unsettled producers themselves.
     */
    bool settle_run_diagnostics(Runtime *runtime, bool graph_completed);
    /**
     * Whether every core this run brought up has acknowledged exit.
     *
     * The one fact that licenses reading what a core wrote or writing the
     * registers it counts with. Arrival at the run's completion gate does not
     * establish it: a partition whose retirement helper reported
     * an unreleased core returns that failure and still arrives.
     */
    bool cores_retired() const {
        return core_count_ > 0 && retired_core_count_.load(std::memory_order_acquire) == core_count_;
    }
    // Called after all shutdown partitions arrive; consumes their saved reports.
    bool retired_work_window(AicoreWorkWindow &out, bool allow_idle) const;
    // This run's discovered cores, for a scheduler mode that configures them
    // itself. Valid once every thread has finished handshake_partition.
    int32_t core_count() const { return core_count_; }
    int32_t aicpu_thread_num() const { return aicpu_thread_num_; }
    CoreType core_type(int32_t worker) const { return cores_[worker].core_type; }
    // Whether `worker` reported to this run: only an accepted report fills its
    // register address, so a silent worker must not be told READY.
    bool core_reported(int32_t worker) const { return cores_[worker].reg_addr != 0; }
    uint64_t reported_protocol(int32_t worker) const { return cores_[worker].reported_protocol; }
    uint32_t physical_core_id(int32_t worker) const { return physical_core_ids_[worker]; }
    const PartitionDiscoverySummary &partition_summary(int32_t thread_idx) const {
        return partition_summaries_[thread_idx];
    }
    bool has_valid_topology_summary() const;
    void begin_native_entry_reset();
    void reset_teardown_gate_history();
    void deinit();

private:
    friend class AicoreLifecycleTestPeer;

    struct CoreState {
        uint64_t reg_addr;
        uint64_t reported_protocol;
        uint32_t physical_core_id;
        CoreType core_type;
    };

    struct alignas(64) ThreadWorkWindow {
        AicoreWorkWindowAccumulator summary;
    };

    CoreState cores_[kMaxWorkers]{};
    uint32_t physical_core_ids_[kMaxWorkers]{};
    ThreadWorkWindow thread_work_windows_[PLATFORM_MAX_AICPU_THREADS]{};
    PartitionDiscoverySummary partition_summaries_[PLATFORM_MAX_AICPU_THREADS]{};
    std::atomic<bool> handshake_failed_{false};
    std::atomic<bool> oneshot_abort_claimed_{false};
    std::atomic<uint64_t> oneshot_teardown_deadline_{0};
    // Cores this run proved are no longer executing, counted only after their
    // acknowledged release. A missing startup report supplies no such proof.
    std::atomic<int32_t> retired_core_count_{0};
    bool pmu_initialized_{false};
    int32_t core_count_{0};
    int32_t aicpu_thread_num_{0};
    uint64_t regs_base_{0};
    bool regs_injective_{false};
    volatile uint32_t *lifecycle_notify_{nullptr};
    uint32_t lifecycle_start_{0};
    uint32_t *rejected_exit_{nullptr};
    AicoreTeardownControl *teardown_gates_{nullptr};
    bool clear_teardown_gates_{true};
    uint64_t shared_state_generation_{0};
    enum class TeardownGateHistoryState : uint8_t {
        kEmpty = 0,
        kRetained = 1,
        kArmedForCurrentEntry = 2,
    };
    TeardownGateHistoryState teardown_gate_history_state_{TeardownGateHistoryState::kEmpty};
    enum class LifecyclePublishState : uint8_t {
        kNone = 0,
        kStart = 1,
        kExit = 2,
    };
    std::atomic<bool> started_{false};
    std::atomic<uint8_t> lifecycle_publish_state_{static_cast<uint8_t>(LifecyclePublishState::kNone)};
    const volatile uint32_t *last_lifecycle_notify_{nullptr};
    const AicoreTeardownControl *last_teardown_gates_{nullptr};
    uint64_t last_shared_state_generation_{0};
    int32_t last_teardown_core_count_{0};
    uint32_t last_expected_prior_{0};
};
