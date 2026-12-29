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

#include <chrono>
#include <cstdint>
#include <exception>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <functional>
#include <utility>
#include <vector>

#include "../task_interface/call_config.h"
#include "../task_interface/task_args.h"
#include "chip_run_args.h"
#include "run_resource_arena.h"

class ChipWorker;
struct ChipRunLaneState;
struct ChipRunState;

// The lane observed a peer cancellation before launch. Callers must still
// verify retirement before acknowledging the command.
class ChipRunCancelledBeforeLaunch : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// A leased submission failed to allocate before the FIFO acquired it. No device borrow or preparation began.
class UnadmittedAllocationError : public std::bad_alloc {
public:
    const char *what() const noexcept override { return "chip run admission allocation failed before device borrow"; }
};

enum class ChipRunPreparationDisposition : int32_t {
    VALIDATED_ONLY = 1,
    NATIVE_PREPARED = 2,
};

enum class ChipRunOwner { Lane, FrameworkObserver, Caller };

struct ChipRunCancelFlag {
    int32_t requested{0};

    void request() { __atomic_store_n(&requested, 1, __ATOMIC_RELEASE); }
};

class ChipRun {
public:
    using Clock = std::chrono::steady_clock;
    using Deadline = Clock::time_point;

    ChipRun() = default;

    struct MailboxItem;
    // One child supplies its in-flight submissions in dispatch order. A pass
    // polls a given executing head at most once and snapshots every member.
    static void progress_mailbox(std::vector<MailboxItem> &batch);

    bool done();
    // Local mailbox owner: poll the executing prefix under a sticky completion
    // budget, without entering an unbounded wait while the device is healthy.
    bool progress_observation();
    bool retire_framework(bool wait_for_own_completion, Deadline deadline = Deadline::max());
    bool framework_transferred() const;
    // A finite successor wait cannot perform a predecessor's blocking observation
    // or failure cleanup. Its owner or an unbounded waiter must drive that step.
    bool wait_until(Deadline deadline);
    void prepare_front();
    // Submit behind a device gate without granting execution. Only activation can release it.
    bool enqueue_held();
    void activate();
    void abandon();
    // Release a caller-owned submission after its last possible execution.
    // Keep the handle for a checked retry if finalization fails.
    void finalize_after_last_use();
    void bind_peer_cancel(const int32_t *request);

    bool launched() const;
    // Physical END awaiting result observation, distinct from cached TERMINAL.
    bool execution_ended() const;
    /// Snapshot of this submission's native storage, or zero when unavailable.
    uint64_t runtime_buffer_addr() const;

    /**
     * This run's diagnostic admission deadline, or a default-constructed
     * time point when it has none.
     *
     * The deadline is fixed at the first capacity refusal of a run at the
     * front and never renewed; reading it is the only way a case can show
     * that a later round left it where the first one put it.
     */
    Deadline credit_deadline_for_test() const;

    /** Bring this run's admission deadline forward, so a case need not wait. */
    void expire_credit_deadline_for_test();
    bool lane_poisoned() const;
    bool owner_recovery_required() const;
    ChipRunPreparationDisposition preparation_disposition() const;

private:
    friend class ChipRunLane;
    friend class ChipWorker;
    friend class NativeSubmissionState;
    bool carrier_retired_for_submission() const;
    ChipRun(std::shared_ptr<ChipRunLaneState> lane, std::shared_ptr<ChipRunState> run);

    std::shared_ptr<ChipRunLaneState> lane_;
    std::shared_ptr<ChipRunState> run_;
};

struct ChipRun::MailboxItem {
    ChipRun handle;
    bool observation_requested;
    bool launch_published;
    bool native_prepared{false};
    bool launched{false};
    bool ended{false};
    bool terminal{false};
    // A successful inline finalization includes the capacity measured after release.
    std::optional<uint32_t> completed_capacity{};
};

class ChipRunLane {
public:
    using Clock = ChipRun::Clock;
    using Deadline = ChipRun::Deadline;

    explicit ChipRunLane(ChipWorker &worker);
    ~ChipRunLane();

    ChipRunLane(const ChipRunLane &) = delete;
    ChipRunLane &operator=(const ChipRunLane &) = delete;

    ChipRun submit(
        int32_t callable_id, ChipArgsView args, const CallConfig &config, const PipelineSlotLease &lease,
        uint64_t run_id, uint64_t dispatch_id, volatile int32_t *accepted_state = nullptr, int32_t accepted_value = 0,
        bool activated = true, NativeRunProvenance provenance = {}
    );
    // A non-null caller stream requires actual enqueue before a successful
    // return. Stream work appended after that return is ordered after both kernels.
    ChipRun submit(
        int32_t callable_id, ChipArgsView args, const CallConfig &config, volatile int32_t *accepted_state = nullptr,
        int32_t accepted_value = 0, void *caller_stream = nullptr, ChipRun *prepared_out = nullptr,
        ChipRunOwner owner = ChipRunOwner::Lane, std::shared_ptr<ChipRunCancelFlag> peer_cancel = nullptr,
        bool defer_launch = false, uint64_t dispatch_id = 0
    );

    void drain();

    /**
     * Stop admitting runs, and finish every run that has not yet launched
     * without launching it.
     *
     * For a caller that has established nothing further may reach the device —
     * unknown device-resource ownership, say. The ordinary `close` cannot serve
     * that: it drains, and a drain launches before it waits, so an activated
     * prepared successor would be put on the device on the way out. Runs
     * already launched keep their own outcomes and their own drains, which is
     * what retires the device work, events and resources they own.
     *
     * Idempotent, and non-throwing: a failure finishing an unlaunched run
     * poisons the lane so `close` reports it, rather than unwinding a caller
     * that is already on a failure path.
     */
    void stop_admission() noexcept;

    /// Stop admission and progress while retaining every run and borrowed span.
    /// Cleanup releases this fence only after the required peers have stopped.
    void fence_admission() noexcept;

    // A completed close can return its recorded run error. Incomplete
    // cleanup always throws and leaves the lane responsible for retry.
    std::exception_ptr close(bool report_run_error = true);
    bool poisoned() const;

private:
    friend class ChipWorker;
    void release_terminal_fence() noexcept;
    int32_t with_callable_addition(const std::function<int32_t()> &operation);
    void stop_admission_for_close();
    void detach_after_failed_teardown(std::exception_ptr error) noexcept;
    std::shared_ptr<ChipRunLaneState> state_;
};
