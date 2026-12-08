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

#include "host/l0_capture_collector.h"

// A retained sampler changes one half of each physical core's live GM base.
class L0RingPairLayout {
public:
    using Banks = std::array<std::vector<void *>, 2>;
    L0RingPairLayout(L0RingSize size, int core_count);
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
class L0RetainedRuns {
public:
    ~L0RetainedRuns();
    int initialize(
        bool retain, int device_id, int core_count, uint64_t register_table, L0CaptureCollector::Alloc alloc,
        L0CaptureCollector::Free free, std::function<int()> bind_thread, std::function<void()> notify_credit,
        std::function<int(void *)> stop_live = {}
    );
    bool can_admit() const;
    int validate_ring_size(uint32_t requested_mib) const;
    int run_begin(const NativeRunIdentity &identity, const std::string &output_prefix, uint32_t requested_mib = 0);
    // Before AICore submission, defer a retained successor to the business exec.
    // Only the callback that submits work may commit the slot and advance the GM pair.
    int configure_run(
        const NativeRunIdentity &identity, const std::function<int(L0ConfigArgs &)> &launch,
        bool *handoff_on_exec = nullptr
    );
    int run_close(const NativeRunIdentity &identity, bool device_execution_complete);
    bool withdraw(uint64_t epoch);
    bool flush(int timeout_ms, std::string *error);
    int finish();
    // Fault reporting can run from a configuration callback under mutex_.
    void request_stop_for_device_failure() noexcept;
    void stop_for_device_failure();
    void abandon_after_device_reset();
    bool poisoned() const { return poisoned_.load(std::memory_order_acquire); }

private:
    enum class Phase { Free, Admitted, Queued, Writing };
    struct Slot {
        std::optional<L0CaptureCollector> collector;
        NativeRunIdentity identity{};
        Phase phase{Phase::Free};
        bool configured{false};
        uint64_t close_sequence{0};
    };

    int reserve_slots(L0RingSize size);

    void stop_writer(std::unique_lock<std::mutex> &lock);
    void release_backing(bool abandon = false);
    void discard_backing();
    void clear_session();
    Slot *find(uint64_t epoch);
    Slot *next_job();
    void writer_loop();
    int publish(Slot &slot);
    void release(Slot &slot);
    int withdraw(Slot &slot);

    mutable std::mutex mutex_;
    std::mutex finish_mutex_;
    std::condition_variable changed_;
    std::array<Slot, 2> slots_;
    std::optional<L0CaptureChannels> channels_;
    int device_id_{-1};
    int core_count_{0};
    std::atomic<uint32_t> ring_size_mib_{0};
    uint64_t register_table_{0};
    void *ring_pair_arena_{nullptr};
    void *stop_ack_{nullptr};
    size_t next_gm_slot_{0};
    std::function<int(void *)> stop_live_;
    L0CaptureCollector::Alloc alloc_;
    L0CaptureCollector::Free free_;
    std::function<int()> bind_thread_;
    std::function<void()> notify_credit_;
    bool retained_{false};
    bool configured_layout_{false};
    bool session_stop_required_{false};
    std::atomic<bool> enabled_{false};
    bool stopping_{false};
    std::atomic<bool> poisoned_{false};
    uint64_t close_sequence_{0};
    uint64_t failed_epoch_{0};
    int publish_error_{0};
    std::thread writer_;
};
