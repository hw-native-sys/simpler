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

#include <array>
#include <condition_variable>
#include <thread>
#include <unordered_map>

#include "common/dfx_execution.h"

#include "host/core_swimlane_collector.h"

// A retained sampler changes one half of each physical core's live GM base.
class CoreSwimlaneRingPairLayout {
public:
    using Banks = std::array<std::vector<void *>, 2>;
    CoreSwimlaneRingPairLayout(CoreSwimlaneRingSize size, int core_count);
    uint64_t bytes() const { return bytes_; }
    bool place(uintptr_t base, Banks &rings) const;

private:
    uint64_t capacity_;
    int core_count_;
    uint64_t stride_{0};  // zero places adjacent pairs sharing the high word
    uint64_t bytes_{0};
};

// A slot owns its GM rings until the last D2H and
// file publication. The device execution claim orders the sampler reconfiguration.
class CoreSwimlaneRetainedRuns {
public:
    ~CoreSwimlaneRetainedRuns();
    int initialize(
        bool retain, int device_id, int core_count, uint64_t register_table, CoreSwimlaneCollector::Alloc alloc,
        CoreSwimlaneCollector::Free free, std::function<int()> bind_thread, std::function<void()> notify_credit,
        std::function<int(void *)> stop_live = {}
    );
    bool can_admit() const;
    int validate_ring_size(uint32_t requested_mib) const;
    int
    run_begin(uint64_t recording_key, const std::string &output_prefix, uint32_t requested_mib, uint64_t *control_addr);
    int submit_warmup(const std::function<int(uint64_t)> &submit, bool &submitted);
    int run_close(uint64_t recording_key, bool device_execution_complete, const DfxExecutionEndRecord *end);
    bool withdraw(uint64_t recording_key);
    bool flush(int timeout_ms, std::string *error);
    int finish();
    // Fault reporting can run from a configuration callback under mutex_.
    void request_stop_for_device_failure() noexcept;
    void stop_for_device_failure();
    void abandon_after_device_reset();
    bool poisoned() const { return poisoned_.load(std::memory_order_acquire); }

private:
    friend class CoreSwimlaneReaderTestPeer;
    enum class Phase { Free, Queued, Writing };
    struct Slot {
        std::optional<CoreSwimlaneCollector> collector;
        uint64_t recording_key{0};
        uint64_t execution_sequence{0};
        std::string output_prefix;
        Phase phase{Phase::Free};
        uint64_t close_sequence{0};
    };

    int reserve_slots(CoreSwimlaneRingSize size);

    void pause_idle_readers();
    void stop_workers(std::unique_lock<std::mutex> &lock);
    void release_backing(bool abandon = false);
    void discard_backing();
    void clear_session();
    Slot *next_job();
    void writer_loop();
    int publish(Slot &slot);
    void release(Slot &slot);
    int return_credit(Slot &slot);

    mutable std::mutex mutex_;
    std::mutex finish_mutex_;
    std::condition_variable changed_;
    std::array<Slot, 2> slots_;
    std::optional<CoreSwimlaneChannels> channels_;
    int device_id_{-1};
    int core_count_{0};
    std::atomic<uint32_t> ring_size_mib_{0};
    uint64_t register_table_{0};
    void *ring_pair_arena_{nullptr};
    CoreSwimlaneExecutionControl *control_{nullptr};
    std::unordered_map<uint64_t, std::string> pending_;
    std::function<int(void *)> stop_live_;
    CoreSwimlaneCollector::Alloc alloc_;
    CoreSwimlaneCollector::Free free_;
    std::function<int()> bind_thread_;
    std::function<void()> notify_credit_;
    bool retained_{false};
    bool warmup_submitted_{false};

    std::atomic<bool> enabled_{false};
    bool stopping_{false};
    std::atomic<bool> poisoned_{false};
    uint64_t close_sequence_{0};
    uint64_t failed_sequence_{0};
    int publish_error_{0};
    std::thread writer_;
};
