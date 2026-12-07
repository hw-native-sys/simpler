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

#include "chip_run_lane.h"

#include "chip_worker.h"
#include "credit_call_gate.h"

#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <exception>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "host/chip_swimlane_runs.h"
#include "common/strace.h"

struct ChipRunState {
    enum class Phase : uint8_t { QUEUED, PREPARED, LAUNCHED, ENDED, CALLER_SUBMITTED, TERMINAL };
    enum class StoppedProbe : uint8_t { Idle, Pending, Running, Finished };
    enum class ErrorOrigin : int {
        GenericPoll = -2,
        Operation = -1,
        None = SIMPLER_RUN_VERDICT_NONE,
        Diagnostics = SIMPLER_RUN_VERDICT_DIAGNOSTICS,
        OffchipEngine = SIMPLER_RUN_VERDICT_OFFCHIP_ENGINE,
        ExecutionStream = SIMPLER_RUN_VERDICT_EXECUTION_STREAM
    };

    int32_t callable_id{0};
    ChipStorageTaskArgs args{};
    CallConfig config{};
    PipelineSlotLease lease{};
    uint64_t run_id{0};
    uint64_t dispatch_id{0};
    // Where the submission came from, for diagnostic attribution only. Stored
    // because a queued run prepares at the front, long after its submit.
    NativeRunProvenance provenance{};
    volatile int32_t *accepted_state{nullptr};
    const int32_t *peer_cancel_request{nullptr};
    std::shared_ptr<ChipRunCancelFlag> owned_peer_cancel;
    ChipRunCancelFlag inline_peer_cancel{};
    int32_t accepted_value{0};
    ChipWorkerNativeRun native_run{};
    void *caller_stream{nullptr};
    Phase phase{Phase::QUEUED};
    ChipRunPreparationDisposition disposition{ChipRunPreparationDisposition::VALIDATED_ONLY};
    bool pipeline_leased{true};
    bool activated{false};
    bool crossed_launch_fence{false};
    bool depth_one_fallback{false};
    // Its prepare asked to wait: the device resources it needs are held by a
    // consumer this worker will finish, and its saved plan is what the next
    // attempt continues from. Unlike `depth_one_fallback` this is retried every
    // round, because what clears it is another run's retirement rather than
    // this run reaching the front. A run carrying it owns resources an
    // unprepared run does not, so every abandonment path gives them back.
    bool resource_wait{false};
    // The backend declined to order this run behind the run ahead of it. Kept
    // per run because the pair cannot change while both are live: the run ahead
    // stays ahead until it retires, and this one then reaches the front and
    // launches ordinarily. Without it the declined attempt would be re-issued
    // on every progress round for the rest of the predecessor's execution.
    bool joined_launch_declined{false};
    /**
     * This run was refused admission because some enabled diagnostic owner's
     * capacity is still held by a run ahead.
     *
     * `credit_blocked_generation` is what the refusal read *before* asking any
     * owner, so a waiter parking on it cannot miss a release that landed in
     * between. `credit_deadline_set` fixes one steady-clock deadline at the
     * first such refusal **while this run is at the front**: a successor's
     * decline starts nothing, polls do not renew it, and a later refusal of
     * the same run does not move it. On expiry only this un-launched run
     * fails; every run ahead keeps its own outcome.
     */
    bool credit_blocked{false};
    const char *credit_blocked_owner{nullptr};
    uint64_t credit_blocked_generation{0};
    bool credit_deadline_set{false};
    std::chrono::steady_clock::time_point credit_deadline{};
    // The requested observer of the executing head stays active until
    // retirement. The runtime owns the actual synchronization deadlines.
    bool observation_started{false};
    StoppedProbe stopped_probe{StoppedProbe::Idle};
    bool chip_stopped{false};
    bool stream_verdict_settled{false};
    // Every device span this run names is covered by a caller allocation of
    // this device context, and this run holds the borrow over each. Set once at
    // admission and cleared at release, so it answers "may this run join".
    // False can still mean partial lifetime references; caller_references_live
    // tracks the release obligation independently of full coverage.
    bool device_spans_borrowed{false};
    // This run's identity may still name something in the caller-buffer table: the borrow it took
    // at admission, or the declaration of what it produces that its own bind made later. Set for
    // every admitted run rather than only for one that borrowed, because the declaration is the
    // runtime's to make. Incomplete span coverage can also leave a partial borrow that still
    // needs releasing. Cleared when the release discharges both.
    bool caller_references_live{false};
    // An observer error can quarantine caller last use even when finalization
    // destroys its carrier; physical END can precede carrier cleanup instead.
    bool caller_last_use_proven{false};
    bool native_context_destroyed{false};
    bool error_finish_deferred{false};
    bool retryable_finalize_retained{false};
    bool finalize_in_progress{false};
    bool ended_error_observe_in_progress{false};
    ErrorOrigin error_origin{ErrorOrigin::None};
    uint32_t consecutive_generic_poll_errors{0};
    uint32_t consecutive_generic_verdict_errors{0};
    ChipRunOwner owner{ChipRunOwner::Lane};
    bool framework_transferred{false};
    std::exception_ptr error;
    std::exception_ptr poison_error;
};

/**
 * The borrow identity for one run: its pipeline slot, offset so that it is
 * never zero.
 *
 * The slot rather than a counter of the lane's own, because this identity has
 * to be one the *runtime* can also name. A host-side orchestrator asks whether
 * a device span it is about to read is held by a run other than its own, and
 * the slot is what its HostApi binding already carries. It identifies the live
 * Host carrier. Caller-owned submission releases the slot identity;
 * the original run holds the same spans under its own identity.
 */
static uint64_t borrow_identity(const ChipRunState &run) { return static_cast<uint64_t>(run.lease.slot_id) + 1; }

struct ChipRunLaneState {
    explicit ChipRunLaneState(ChipWorker &worker) :
        worker(&worker),
        generations(worker.pipeline_depth(), 0) {
        // Captured once, here, while the worker is demonstrably alive. Every
        // later call reads them from the gate: this state holds the worker as
        // a raw pointer, and a parked waiter is exactly the thing that can
        // outlive it.
        credit_gate.entries = worker.credit_entries();
    }

    std::pair<int, bool> observe_framework() {
        worker->validate_execution_context();
        if (worker->observe_framework_submissions_fn_ == nullptr)
            throw UnsupportedRuntimeOperation("runtime has no framework observer");
        int all_observed = 0;
        const int rc = worker->observe_framework_submissions_fn_(worker->device_ctx_, &all_observed);
        return {rc, all_observed != 0};
    }

    bool in_current_process() const noexcept { return process_id == getpid(); }

    void validate_process() const {
        if (!in_current_process()) throw ExecutionContextRefused("chip run lane belongs to another process");
    }

    /** The right to be inside a runtime credit entry. Outlives the worker. */
    CreditCallGate credit_gate;

    /**
     * Read the credit generation, or 0 when there is nothing to read.
     *
     * Safe under this lane's mutex: it holds the gate lock only for the few
     * instructions that copy the targets, and the entry itself is
     * non-blocking. A 0 is "no progress information", never progress.
     */
    uint64_t credit_generation() {
        CreditCall call(credit_gate, Admit::Ordinary);
        if (!call || call.entries().generation == nullptr || call.entries().ctx == nullptr) return 0;
        return call.entries().generation(call.entries().ctx);
    }

    /**
     * Park until the credit generation leaves `seen`, or the budget elapses.
     *
     * Must be called with this lane's mutex released: the threads that advance
     * the generation are the collectors' writers, and a waiter holding the
     * lane mutex would block every other caller on this lane — including the
     * retirement that frees the capacity being waited for.
     *
     * Returns whether a wait was actually taken. False means there was
     * nothing to park on — the gate refused the call, or this runtime exports
     * no wait entry — which the caller must tell apart from a wait that
     * elapsed, because retrying the first is a spin and retrying the second
     * is progress.
     */
    bool wait_for_credit(uint64_t seen, int timeout_ms) {
        CreditCall call(credit_gate, Admit::Ordinary);
        if (!call || call.entries().wait == nullptr || call.entries().ctx == nullptr) return false;
        (void)call.entries().wait(call.entries().ctx, seen, timeout_ms);
        return true;
    }

    /** How the lane states its poisoned condition, for a caller reading one message. */
    static std::string poisoned_text(const std::exception_ptr &error) {
        try {
            std::rethrow_exception(error);
        } catch (const std::exception &e) {
            return std::string("chip run lane is poisoned: ") + e.what();
        } catch (...) {
            return "chip run lane is poisoned by an unknown native failure";
        }
    }

    static std::string cause_text(const std::exception_ptr &error) {
        try {
            std::rethrow_exception(error);
        } catch (const std::exception &e) {
            return e.what();
        } catch (...) {
            return "an unknown native failure";
        }
    }

    [[noreturn]] static void rethrow_as_poisoned(const std::exception_ptr &error) {
        throw std::runtime_error(poisoned_text(error));
    }

    void require_usable() const {
        if (closed || worker_detaching) throw std::runtime_error("chip run lane is closed");
        if (admission_stopped) throw std::runtime_error("chip run lane has stopped admitting runs");
        if (poison != nullptr) rethrow_as_poisoned(poison);
        worker->validate_execution_context();
    }

    void require_reclamation_allowed() const {
        if (retention_fenced)
            throw std::runtime_error("chip run resources are retained until terminal peer stop is confirmed");
    }

    // Caller-owned runs remain in fifo for lifetime tracking;
    // a submitted run no longer occupies an execution slot.
    static bool external_only(const ChipRunState &run) { return run.phase == ChipRunState::Phase::CALLER_SUBMITTED; }

    size_t execution_size() const {
        return static_cast<size_t>(std::count_if(fifo.begin(), fifo.end(), [](const auto &run) {
            return !external_only(*run);
        }));
    }

    std::shared_ptr<ChipRunState> execution_at(size_t index) const {
        for (const auto &run : fifo) {
            if (external_only(*run)) continue;
            if (index == 0) return run;
            --index;
        }
        return nullptr;
    }

    std::shared_ptr<ChipRunState> execution_back() const {
        for (auto it = fifo.rbegin(); it != fifo.rend(); ++it)
            if (!external_only(**it)) return *it;
        return nullptr;
    }

    std::shared_ptr<ChipRunState> execution_predecessor(const std::shared_ptr<ChipRunState> &target) const {
        std::shared_ptr<ChipRunState> previous;
        for (const auto &run : fifo) {
            if (run == target) return previous;
            if (!external_only(*run)) previous = run;
        }
        return nullptr;
    }

    void erase_from_fifo(const std::shared_ptr<ChipRunState> &run) {
        const auto position = std::find(fifo.begin(), fifo.end(), run);
        if (position != fifo.end()) fifo.erase(position);
    }

    void require_eager_admission() const {
        bool retained = false;
        for (const auto &run : fifo) {
            if (run->owner != ChipRunOwner::Caller) continue;
            if (!external_only(*run))
                throw RunPreparationRefused("eager admission requires the pending caller-owned submission to finish");
            retained = true;
        }
        // Only live Host carriers occupy execution grants. Do not drain ordinary
        // work to manufacture a grant while retained models are present.
        if (retained && execution_size() >= generations.size())
            throw RunPreparationRefused("eager admission has no free granted lane slot beside retained models");
    }

    /**
     * Finish every run that has not crossed the launch boundary, without
     * launching it.
     *
     * The shape `ChipRun::abandon` uses for one run, applied to all of them: a
     * prepared run hands its native preparation back, a queued one holds none,
     * and neither reaches the device. Launched runs are left alone — they own
     * device work, events and resources that only their own drain can retire.
     *
     * Runs first rather than last, because an ordinary drain launches before it
     * waits: `drain_front` calls `launch_ready_prefix`, so draining a lane that
     * still held an activated prepared successor would put it on the device on
     * the way out.
     */
    void abandon_unlaunched() noexcept {
        for (auto it = fifo.begin(); it != fifo.end();) {
            const auto run = *it;
            if (run->owner == ChipRunOwner::Caller) {
                ++it;
                continue;
            }
            if (run->phase == ChipRunState::Phase::LAUNCHED) {
                ++it;
                continue;
            }
            if (run->phase == ChipRunState::Phase::PREPARED) {
                bool finalized = true;
                try {
                    worker->finalize_native_run(run->native_run);
                } catch (...) {
                    finalized = false;
                    const std::exception_ptr finalize_error = std::current_exception();
                    if (run->error == nullptr) run->error = finalize_error;
                    poison_with(run, finalize_error);
                }
                run->native_context_destroyed = finalized;
                release_device_spans(run, finalized);
            } else {
                // Queued: it never crossed the launch boundary, so no device
                // work of this run's can name a borrowed address and the
                // reference is simply given back.
                const bool plan_released = release_run_plan(run);
                run->native_context_destroyed = plan_released;
                release_device_spans(run, plan_released);
            }
            run->phase = ChipRunState::Phase::TERMINAL;
            it = fifo.erase(it);
        }
    }

    void rethrow_run_error(const std::shared_ptr<ChipRunState> &run) const {
        if (run->error == nullptr) return;
        // A run whose failure *is* the poison carries the same exception in
        // both, and reports as poisoned alone.
        if (run->poison_error != nullptr && run->poison_error == run->error) {
            rethrow_as_poisoned(run->poison_error);
        }
        // Two independent facts when the exceptions differ, and the caller is
        // owed both: why *this* run did not run, and that the lane is poisoned
        // by something else — a cleanup that failed after the run had already
        // failed does not correct the first, and leaving it out would hide
        // that no further run can be admitted. The run's own cause leads,
        // because it is the one the caller asked about.
        if (run->poison_error != nullptr) {
            throw std::runtime_error(cause_text(run->error) + "; " + poisoned_text(run->poison_error));
        }
        std::rethrow_exception(run->error);
    }

    /**
     * Whether the predecessor at the FIFO head can carry a prepared successor.
     *
     * A diagnostics config is no longer disqualifying on its own: the collector
     * pools and per-run state a preparation would otherwise have armed are built
     * and reset under the execution claim.
     *
     * The successor's own configuration does not enter, at any level: a bind's
     * host-orchestration phase state is held per pipeline slot, and everything
     * it hands to the resident collector is published under this claim.
     *
     * When preparation can inspect application DEVICE values, every predecessor
     * span needs a borrow so its pending writes can be tracked. A backend that
     * only binds their addresses can prepare behind the same FIFO head.
     */
    bool permits_native_successor(const ChipRunState &predecessor) const {
        if (predecessor.phase != ChipRunState::Phase::LAUNCHED) return false;
        const int mode = worker->native_prepare_mode();
        if (mode <= PTO_NATIVE_PREPARE_UNAVAILABLE) return false;
        return mode == PTO_NATIVE_PREPARE_DEVICE_ADDRESS_ONLY || joinable_shape(predecessor);
    }

    void prepare(const std::shared_ptr<ChipRunState> &run) {
        run->native_run = worker->prepare_native_run_for_lane(
            run->callable_id, &run->args, run->config, run->lease, run->run_id, run->dispatch_id, run->accepted_state,
            run->accepted_value, run->pipeline_leased, run->provenance,
            run->owner == ChipRunOwner::Caller ? worker->prepare_caller_run_fn_ : worker->prepare_run_fn_
        );
        run->phase = ChipRunState::Phase::PREPARED;
        run->disposition = ChipRunPreparationDisposition::NATIVE_PREPARED;
        if (run->peer_cancel_request != nullptr) worker->bind_peer_cancel(run->native_run, run->peer_cancel_request);
    }

    void poison_with(const std::shared_ptr<ChipRunState> &run, std::exception_ptr error) {
        if (run->poison_error == nullptr) run->poison_error = error;
        if (poison == nullptr) poison = error;
    }

    /**
     * Take this run's borrow over every caller allocation its device tensors name.
     *
     * Allocates, so it can throw, and both callers run it inside their admission unwind: a throw
     * here has to remove the queued entry rather than leave it behind, and `release_device_spans`
     * discharges whatever this identity did establish, which after a throw here is nothing.
     *
     * No direction is recorded — `ChipStorageTaskArgs` carries no tag — so the borrow says only
     * that this run may reach those bytes, which is what a release has to respect either way.
     * Incomplete coverage preserves the borrows on known allocations and prevents joined launch.
     * The caller owns the lifetime of external storage. An address-only backend can prepare a
     * successor while such a predecessor is running.
     *
     * The span is the tensor's `nbytes()`, while the runtime's bind names `buffer.size` for the
     * same tensor. Both resolve to the containing allocation, so they agree on every question
     * either asks; they differ only for a tensor whose shape is empty while its buffer is not,
     * which takes no borrow here and is still declared there — over-declaration, and the safe
     * direction, since such a tensor produces no bytes.
     */
    void borrow_device_spans(const std::shared_ptr<ChipRunState> &run) {
        std::vector<ChipWorker::CallerDeviceSpan> spans;
        for (int32_t i = 0; i < run->args.tensor_count(); ++i) {
            const auto tensor = run->args.tensor(i);
            if (!tensor.is_device_memory()) continue;
            const uint64_t bytes = static_cast<uint64_t>(tensor.nbytes());
            if (bytes == 0) continue;
            spans.push_back(ChipWorker::CallerDeviceSpan{tensor.buffer.addr, bytes});
        }
        if (!spans.empty()) {
            run->device_spans_borrowed =
                worker->borrow_caller_device_spans(borrow_identity(*run), spans.data(), spans.size());
        }
        // Last, and whether or not a borrow was taken: reaching here is what admits the run, and
        // an admitted run's identity may name something in the table from here on — the borrow
        // above where it was taken, and the declaration its own bind makes later either way. A
        // throw above acquired nothing, so the identity stays absent and there is nothing to
        // discharge.
        run->caller_references_live = true;
    }

    /**
     * Give back what a run that never reached the device still holds.
     *
     * Only a waiting run holds anything here: its prepare saved a plan, kept a
     * reference on its slot's input staging and may still hold this context's
     * growth permission. Called before the span release on every path that
     * abandons a queued run, and it refuses when the run could still have
     * reached the device — which the caller turns into the run's failure rather
     * than handing its borrows back.
     */
    bool release_run_plan(const std::shared_ptr<ChipRunState> &run) noexcept {
        if (!run->resource_wait) return true;
        run->resource_wait = false;
        if (worker == nullptr) return true;
        int rc = 0;
        try {
            // Zero epoch: a run whose prepare asked to wait never received a
            // native-run identity, and the slot holds exactly one plan, so the
            // slot alone names what has to be given back.
            rc = worker->abort_run_plan(run->lease.slot_id, 0);
        } catch (...) {
            rc = -1;
        }
        if (rc != 0) {
            const auto failure = std::make_exception_ptr(
                std::runtime_error("chip run lane could not give back a waiting run's device resources")
            );
            if (run->error == nullptr) run->error = failure;
            poison_with(run, failure);
            return false;
        }
        return true;
    }

    /**
     * Discharge this run's caller references, or keep them when its last consumer is unproven.
     *
     * Both of them: the borrow over the allocations its arguments name, and the declaration of
     * which of them it produces that its own bind made. One call because they share this run's
     * identity and its lifetime — and it runs for every admitted run, not only one that borrowed,
     * since incomplete coverage can leave partial borrows as well as declarations.
     *
     * `proven_done` means physical last-use proof or a clean no-submission rollback.
     * Physical retirement can establish that proof before explicit observation or finalize.
     * Without it, the caller's release stays refused and the bytes this run declared stay
     * unreadable. A later semantic or finalize error does not by itself establish that device
     * readers are still live or revoke an existing last-use proof.
     */
    void release_device_spans(const std::shared_ptr<ChipRunState> &run, bool proven_done) noexcept {
        if (proven_done) run->caller_last_use_proven = true;
        if (!run->caller_references_live) return;
        worker->release_caller_device_borrow(borrow_identity(*run), !proven_done);
        try {
            if (SIMPLER_HOST_STRACE && unified_log_host_span_enabled()) {
                char attrs[SIMPLER_HOST_SPAN_ATTRIBUTES_CAPACITY];
                const int size = std::snprintf(
                    attrs, sizeof(attrs),
                    "ctx=%p borrow=%llu ep=%llu gen=%llu disp=%llu slot=%u run=%llu proof=%d keep=%d",
                    worker->device_ctx_, static_cast<unsigned long long>(borrow_identity(*run)),
                    static_cast<unsigned long long>(run->native_run.run_epoch),
                    static_cast<unsigned long long>(run->lease.generation),
                    static_cast<unsigned long long>(run->dispatch_id), run->lease.slot_id,
                    static_cast<unsigned long long>(run->run_id), proven_done ? 1 : 0, proven_done ? 0 : 1
                );
                if (size < 0 || static_cast<size_t>(size) >= sizeof(attrs)) {
                    STRACE_HOST_SPAN_AT_A("chip.run.borrow_release.invalid", STRACE_NOW_NS(), 0, 1, "truncated=1");
                } else {
                    STRACE_HOST_SPAN_AT_A("chip.run.borrow_release", STRACE_NOW_NS(), 0, 1, attrs);
                }
            }
        } catch (...) {}
        run->caller_references_live = false;
        run->device_spans_borrowed = false;
    }

    void retire_execution(const std::shared_ptr<ChipRunState> &run) {
        // The execution queue ends here. The live handle still owns semantic
        // observation and Program IO; neither is a prerequisite of a successor.
        completed.push_back(run);
        release_device_spans(run, true);
        run->phase = ChipRunState::Phase::ENDED;
        const auto it = std::find(fifo.begin(), fifo.end(), run);
        if (it != fifo.end()) fifo.erase(it);
    }

    void wait_for_execution(const std::shared_ptr<ChipRunState> &run) {
        worker->wait_native_run_completion(run->native_run);
        retire_execution(run);
    }

    bool transfer_framework(const std::shared_ptr<ChipRunState> &run) {
        if (run->owner != ChipRunOwner::FrameworkObserver)
            throw std::logic_error("run has no framework observation owner");
        if (run->framework_transferred) return true;
        if (run->phase != ChipRunState::Phase::ENDED) return false;
        bool destroyed = false;
        bool transferred = false;
        std::exception_ptr failure;
        try {
            transferred = worker->transfer_native_run(run->native_run, &destroyed);
        } catch (...) {
            failure = std::current_exception();
        }
        // A returned error can follow actual destruction. Publish that fact
        // before raising so later source cleanup cannot re-enter stale storage.
        if (destroyed) {
            run->native_context_destroyed = true;
            run->framework_transferred = true;
            release_device_spans(run, true);
            const auto it = std::find(completed.begin(), completed.end(), run);
            if (it != completed.end()) completed.erase(it);
        }
        if (failure) {
            if (run->error == nullptr) run->error = failure;
            poison_with(run, run->error);
            std::rethrow_exception(run->error);
        }
        if (run->error != nullptr) std::rethrow_exception(run->error);
        return transferred && destroyed;
    }

    void update_run_error(const std::shared_ptr<ChipRunState> &run, const std::exception_ptr &failure) noexcept {
        auto origin = ChipRunState::ErrorOrigin::Operation;
        try {
            std::rethrow_exception(failure);
        } catch (const NativeRunVerdictError &verdict) {
            origin = static_cast<ChipRunState::ErrorOrigin>(verdict.origin);
        } catch (const NativeRunObservationPollError &) {
            origin = ChipRunState::ErrorOrigin::GenericPoll;
        } catch (const NativeRunWaitIncomplete &) {
            if (run->error != nullptr) return;
        } catch (...) {}
        const auto prior = run->error;
        if (prior && (run->error_origin == ChipRunState::ErrorOrigin::None || origin <= run->error_origin)) return;
        run->error = failure;
        run->error_origin = origin;
        if (prior != nullptr && poison == prior) poison = failure;
        if (prior != nullptr && run->poison_error == prior) run->poison_error = failure;
    }

    void finish_complete_locked(
        const std::shared_ptr<ChipRunState> &run, const std::exception_ptr &prior_poison,
        const std::exception_ptr &joined_failure, bool finalized, bool no_submission_released, bool last_use_proved,
        bool retryable_incomplete, const std::exception_ptr &finalize_error
    ) noexcept {
        if (finalize_error != nullptr) {
            update_run_error(run, finalize_error);
            if (!finalized) poison_with(run, joined_failure != nullptr ? joined_failure : finalize_error);
        }
        if (joined_failure != nullptr && !no_submission_released) poison_with(run, joined_failure);
        if (prior_poison != nullptr && run->error == nullptr) run->error = prior_poison;
        if (no_submission_released && run->error != nullptr) {
            // A proven-unsubmitted run carries its original error through the
            // clean refusal classification after its inputs are released.
            try {
                std::rethrow_exception(run->error);
            } catch (const std::exception &error) {
                try {
                    throw RunPreparationRefused(error.what());
                } catch (...) {
                    run->error = std::current_exception();
                }
            } catch (...) {}
        }
        // After the finalize, never before: that call drains the device work,
        // delivers or withholds this run's outputs and releases its bindings,
        // ending the last consumer of a borrowed address.
        const bool had_live_caller_refs = run->caller_references_live;
        if (had_live_caller_refs && !finalized && !last_use_proved && !run->native_context_destroyed &&
            run->native_run.run_epoch != 0 && worker != nullptr && worker->has_retryable_caller_buffer_retention() &&
            worker->attach_native_run_borrow(run->native_run.run_epoch, borrow_identity(*run))) {
            worker->retain_retryable_caller_device_borrow(borrow_identity(*run), run->native_run.run_epoch);
            run->caller_references_live = false;
            run->device_spans_borrowed = false;
        } else {
            release_device_spans(run, finalized || last_use_proved);
        }
        run->retryable_finalize_retained = retryable_incomplete && !run->native_context_destroyed;
        run->phase = ChipRunState::Phase::TERMINAL;
        // By identity rather than from the front. Ordinarily the front is what
        // finishes first — the device executes the launched runs in order — but
        // a run that fails its own launch or is abandoned finishes wherever it
        // sits, and leaving it in the queue would make it the front of a FIFO
        // whose front is supposed to be the oldest live run.
        auto it = std::find(fifo.begin(), fifo.end(), run);
        if (it != fifo.end()) fifo.erase(it);
        const auto observed = std::find(completed.begin(), completed.end(), run);
        if (observed != completed.end()) completed.erase(observed);
    }

    struct FinalizeResult {
        bool destroyed{false};
        bool no_submission_released{false};
        bool last_use_proved{false};
        bool retryable_incomplete{false};
        bool deadline_expired{false};
        bool context_refused{false};
        std::exception_ptr error;

        bool finalized() const noexcept { return error == nullptr || no_submission_released; }
    };

    static FinalizeResult finish_locked_common(
        ChipWorker &worker, const ChipWorkerNativeRun &token, bool deliver_outputs,
        std::optional<ChipRun::Deadline> deadline = std::nullopt, bool retry_cleanup = false
    ) noexcept {
        FinalizeResult result;
        try {
            worker.finalize_native_run_impl(
                token, &result.no_submission_released, deliver_outputs, &result.destroyed, &result.last_use_proved,
                deadline, retry_cleanup, &result.deadline_expired
            );
        } catch (const ExecutionContextRefused &) {
            result.context_refused = true;
            result.error = std::current_exception();
        } catch (const NativeRunWaitIncomplete &) {
            result.retryable_incomplete = true;
            result.error = std::current_exception();
        } catch (...) {
            result.error = std::current_exception();
        }
        return result;
    }

    void finish(const std::shared_ptr<ChipRunState> &run, std::exception_ptr joined_failure = {}) {
        // A later successful cleanup cannot establish a healthy result after
        // this lane already observed failure. Withhold Program HOST delivery
        // before finalization while preserving mandatory cleanup and this run's own error.
        const std::exception_ptr prior_poison = poison;
        const bool had_prior_error = run->error != nullptr || prior_poison != nullptr || joined_failure != nullptr;
        if (prior_poison != nullptr && run->poison_error == nullptr) run->poison_error = prior_poison;
        const auto result = finish_locked_common(*worker, run->native_run, !had_prior_error);
        run->native_context_destroyed |= result.destroyed;
        if (result.context_refused && !had_prior_error) std::rethrow_exception(result.error);
        finish_complete_locked(
            run, prior_poison, joined_failure, result.finalized(), result.no_submission_released,
            result.last_use_proved, result.retryable_incomplete, result.context_refused ? nullptr : result.error
        );
    }

    bool finish_unlocked(
        std::unique_lock<std::mutex> &lk, const std::shared_ptr<ChipRunState> &run, ChipRun::Deadline deadline,
        std::exception_ptr *retryable_incomplete_error = nullptr, bool retry_cleanup = false
    ) {
        const bool terminal = run->phase == ChipRunState::Phase::TERMINAL;
        if (terminal && (!retry_cleanup || run->native_context_destroyed || run->native_run.run_epoch == 0))
            return true;
        if (run->finalize_in_progress || run->ended_error_observe_in_progress) {
            const auto idle = [&] {
                return (!run->finalize_in_progress && !run->ended_error_observe_in_progress) ||
                       run->phase == ChipRunState::Phase::TERMINAL;
            };
            if (deadline == ChipRun::Deadline::max()) {
                resource_changed.wait(lk, idle);
                return run->phase == ChipRunState::Phase::TERMINAL;
            }
            return resource_changed.wait_until(lk, deadline, idle) && run->phase == ChipRunState::Phase::TERMINAL;
        }
        // A closed lane can still have a terminal carrier owned by this live
        // worker. The terminal mailbox sweep may retry it after close returns.
        if (worker == nullptr || (worker_detaching && !closed) || (closed && !terminal)) return false;
        const std::exception_ptr prior_poison = poison;
        const bool had_prior_error = run->error != nullptr || prior_poison != nullptr;
        if (prior_poison != nullptr && run->poison_error == nullptr) run->poison_error = prior_poison;
        ChipWorker *const target_worker = worker;
        const ChipWorkerNativeRun token = run->native_run;
        run->finalize_in_progress = true;
        ++active_unlocked_worker_ops;
        lk.unlock();

        const auto result = finish_locked_common(
            *target_worker, token, !had_prior_error && !retry_cleanup,
            deadline != ChipRun::Deadline::max() ? std::optional(deadline) : std::nullopt, retry_cleanup
        );

        lk.lock();
        run->finalize_in_progress = false;
        if (active_unlocked_worker_ops > 0) --active_unlocked_worker_ops;
        if (active_unlocked_worker_ops == 0) unlocked_worker_ops_done.notify_all();
        if (result.context_refused) {
            if (run->error != nullptr && !terminal) run->error_finish_deferred = true;
            resource_changed.notify_all();
            std::rethrow_exception(result.error);
        }
        run->native_context_destroyed |= result.destroyed;
        if (terminal) {
            if (result.error != nullptr && !result.retryable_incomplete) update_run_error(run, result.error);
            if (result.destroyed && (result.no_submission_released || result.last_use_proved)) {
                run->caller_last_use_proven = true;
            }
            run->retryable_finalize_retained = result.retryable_incomplete && !result.destroyed;
        } else if (result.deadline_expired && !retry_cleanup && !result.destroyed && !result.no_submission_released) {
            resource_changed.notify_all();
            return false;
        } else if (result.retryable_incomplete && !result.destroyed && !result.no_submission_released &&
                   (retry_cleanup || (!had_prior_error && poison == nullptr && run->error == nullptr &&
                                      retryable_incomplete_error != nullptr))) {
            if (retryable_incomplete_error != nullptr) *retryable_incomplete_error = result.error;
            resource_changed.notify_all();
            return true;
        } else {
            run->error_finish_deferred = false;
            finish_complete_locked(
                run, prior_poison, {}, result.finalized(), result.no_submission_released, result.last_use_proved,
                result.retryable_incomplete, result.error
            );
        }
        resource_changed.notify_all();
        return true;
    }

    void fail_prepare(const std::shared_ptr<ChipRunState> &run) noexcept {
        run->error = std::current_exception();
        if (run->phase == ChipRunState::Phase::PREPARED) {
            retire_unlaunched(run);
            return;
        }
        bool inputs_released = false;
        try {
            std::rethrow_exception(run->error);
        } catch (const RunPreparationRefused &) {
            inputs_released = true;
        } catch (...) {}
        const bool plan_released = release_run_plan(run);
        release_device_spans(run, inputs_released && plan_released);
        run->native_context_destroyed = inputs_released && plan_released;
        // No launch does not prove host bindings were released. An unknown
        // rollback keeps its borrows and prevents a new occupant of this slot.
        if (!inputs_released) poison_with(run, run->error);
        run->phase = ChipRunState::Phase::TERMINAL;
        const auto position = std::find(fifo.begin(), fifo.end(), run);
        if (position != fifo.end()) fifo.erase(position);
    }

    bool cancel_before_launch(const std::shared_ptr<ChipRunState> &run) noexcept {
        if (run->peer_cancel_request == nullptr || __atomic_load_n(run->peer_cancel_request, __ATOMIC_ACQUIRE) == 0)
            return false;
        try {
            throw std::runtime_error("peer failed in the same run before launch");
        } catch (...) {
            run->error = std::current_exception();
        }
        retire_unlaunched(run);
        return true;
    }

    void fail_launch(const std::shared_ptr<ChipRunState> &run) noexcept {
        run->error = std::current_exception();
        if (run->owner == ChipRunOwner::FrameworkObserver) poison_with(run, run->error);
        else finish(run);
    }

    void launch_front() noexcept {
        if (admission_stopped) return;
        const auto run = execution_at(0);
        if (!run || run->owner == ChipRunOwner::Caller) return;
        if (run->owner == ChipRunOwner::FrameworkObserver && run->error != nullptr) return;
        if (poison != nullptr) {
            if (run->phase == ChipRunState::Phase::PREPARED) {
                run->error = poison;
                run->poison_error = poison;
                finish(run);
            } else if (run->phase == ChipRunState::Phase::QUEUED) {
                run->error = poison;
                run->poison_error = poison;
                const bool plan_released = release_run_plan(run);
                run->native_context_destroyed = plan_released;
                release_device_spans(run, plan_released);
                run->phase = ChipRunState::Phase::TERMINAL;
                erase_from_fifo(run);
            }
            return;
        }
        if (!run->activated || run->phase == ChipRunState::Phase::LAUNCHED ||
            run->phase == ChipRunState::Phase::TERMINAL) {
            return;
        }
        if (run->phase == ChipRunState::Phase::QUEUED) {
            try {
                prepare(run);
            } catch (const ChipWorker::PreparedRunResourceWait &) {
                // Its resources are held by a consumer this worker will finish,
                // and its saved plan is what the next attempt continues from.
                // It keeps its slot, its lease and its borrow, and this returns
                // without launching: the run ahead of it is what frees those
                // resources, and the progress that retires it is the same
                // progress that brings this run back here.
                run->resource_wait = true;
                return;
            } catch (...) {
                fail_prepare(run);
                return;
            }
            run->resource_wait = false;
        }
        // Read before the attempt, so a release landing between the two cannot
        // be missed by a waiter that parks on it.
        const uint64_t generation_before = credit_generation();
        try {
            if (cancel_before_launch(run)) return;
            if (worker->launch_native_run(run->native_run, run->caller_stream) ==
                ChipWorker::NativeLaunch::DiagnosticCreditFull) {
                note_credit_blocked(run, generation_before, /*at_front=*/true);
                return;
            }
            run->credit_blocked = false;
            run->phase = ChipRunState::Phase::LAUNCHED;
            run->crossed_launch_fence = true;
        } catch (...) {
            fail_launch(run);
        }
    }

    /**
     * Record that this run could not be admitted for want of diagnostic
     * credit, and start its deadline the first time that happens at the front.
     *
     * The deadline is fixed once and never renewed: a later refusal of the
     * same run, another poll, or a successor's decline all leave it where the
     * first front refusal put it. Only a run that reaches the front gets one,
     * because only there is nothing else it could be waiting for.
     */
    void note_credit_blocked(const std::shared_ptr<ChipRunState> &run, uint64_t generation, bool at_front) noexcept {
        run->credit_blocked = true;
        run->credit_blocked_generation = generation;
        if (!at_front || run->credit_deadline_set) return;
        run->credit_deadline_set = true;
        run->credit_deadline =
            std::chrono::steady_clock::now() + std::chrono::milliseconds(simpler::dfx::runs::kCreditWaitBudgetMs);
    }

    /**
     * Fail a front run whose credit never came back inside its budget.
     *
     * Only this run, and only while it is still un-launched: every run ahead
     * keeps its own outcome and its own drain, and nothing device-side has
     * been submitted for this one, so there is no device failure to invent and
     * no reason to poison the lane. Returns true when the run was failed.
     */
    bool fail_if_credit_deadline_passed(const std::shared_ptr<ChipRunState> &run) noexcept {
        if (!run->credit_blocked || !run->credit_deadline_set) return false;
        if (run->phase == ChipRunState::Phase::LAUNCHED || run->phase == ChipRunState::Phase::TERMINAL) return false;
        if (std::chrono::steady_clock::now() < run->credit_deadline) return false;
        try {
            const std::string owner = run->credit_blocked_owner != nullptr ? run->credit_blocked_owner : "a collector";
            run->error = std::make_exception_ptr(
                std::runtime_error(
                    "chip run was not admitted within " + std::to_string(simpler::dfx::runs::kCreditWaitBudgetMs) +
                    " ms: " + owner + " had no diagnostic capacity free"
                )
            );
        } catch (...) {
            run->error = std::current_exception();
        }
        retire_unlaunched(run);
        return true;
    }

    void retire_unlaunched(const std::shared_ptr<ChipRunState> &run) noexcept {
        // The carrier is retired before anything is called released. A run
        // that reached PREPARED owns a native run on the worker — the
        // runtime's own prepared state, its bindings and its entry in
        // `native_runs_` — and only `finalize_native_run` destroys it.
        // Marking the run terminal without that leaves the carrier live for
        // the worker's whole life and makes the slot's reuse a claim rather
        // than a fact. A QUEUED run never crossed that boundary and owns no
        // carrier, but may still own a waiting plan.
        bool finalized = true;
        if (run->phase == ChipRunState::Phase::PREPARED) {
            try {
                worker->finalize_native_run(run->native_run);
            } catch (...) {
                // The admission failure is this run's first cause and is kept:
                // a cleanup that then failed is a second fact about the lane,
                // not a replacement for why the run never launched. It
                // poisons the lane on the existing terms, because an
                // un-retired carrier is exactly what a later run must not
                // prepare over.
                finalized = false;
                poison_with(run, std::current_exception());
            }
        } else {
            finalized = release_run_plan(run);
        }
        run->native_context_destroyed = finalized;
        // After the finalize, never before, for the reason `finish` gives: it
        // is the call that releases this run's bindings, so it is the point at
        // which the last consumer of a borrowed address is done. A finalize
        // that failed cannot prove that, and the reference is kept.
        release_device_spans(run, finalized);
        run->phase = ChipRunState::Phase::TERMINAL;
        auto it = std::find(fifo.begin(), fifo.end(), run);
        if (it != fifo.end()) fifo.erase(it);
    }

    /** How many runs in the queue have crossed the launch boundary. */
    size_t launched_count() const {
        size_t count = 0;
        for (const auto &candidate : fifo) {
            if (candidate->phase == ChipRunState::Phase::LAUNCHED) ++count;
        }
        return count;
    }

    /**
     * Whether a run's own shape keeps it inside the joined-launch scope.
     *
     * A host tensor is copied into the runner-owned staging the run retains for
     * its whole lifetime, which is what makes a run that fails while another is
     * queued behind it safe to abandon without freeing anything the device may
     * still read.
     *
     * A device tensor is the caller's address, and its lifetime is the
     * caller's. What brings it inside the scope is the borrow: a run holds one
     * over the caller allocation covering every device span it names, so the
     * caller's release is refused for as long as the device may still reach
     * those bytes. Joined launch requires full coverage for each run.
     * The caller guarantees the lifetime of unresolved spans, and known
     * allocations remain borrowed when coverage is incomplete.
     */
    static bool joinable_shape(const ChipRunState &run) {
        for (int32_t i = 0; i < run.args.tensor_count(); ++i) {
            if (!run.args.tensor(i).is_device_memory()) continue;
            if (!run.device_spans_borrowed) return false;
        }
        return true;
    }

    /**
     * Whether `successor` may reach the device while `predecessor` executes.
     *
     * The backend answers the part about itself, and it answers per moment
     * rather than once: a code publication can leave it unable to order two
     * runs even where it normally can. A successor its own preparation pushed
     * back to depth one is excluded here too, since it holds no native
     * preparation to launch.
     *
     * Both runs are checked for shape, not just the joining one: the ordering
     * makes them share a device generation that either one's failure can end.
     * A live communication resource disqualifies every run on the worker, for
     * the same reason — the child releases those before its reset.
     *
     * Every device diagnostic owner can hold two runs open: each stamps the
     * run that produced a record onto it, and each run's accounting is
     * published into a terminal bank its own identity reserved. What a pair
     * must still agree on is the *settings* — one shared word per owner that
     * the device latches once — and whether every enabled owner has capacity
     * for one more. `permits_joined_diagnostic_launch` decides the first here,
     * and asks the backend the second.
     */
    bool permits_joined_launch(const ChipRunState &predecessor, const ChipRunState &successor) const {
        if (predecessor.phase != ChipRunState::Phase::LAUNCHED) return false;
        // A stream-wide verdict must not wait for or observe work queued by a
        // successor. The joined launch also takes the predecessor's native lease.
        if (predecessor.stopped_probe == ChipRunState::StoppedProbe::Pending ||
            predecessor.stopped_probe == ChipRunState::StoppedProbe::Running)
            return false;
        if (!worker->supports_joined_native_launch()) return false;
        if (successor.phase != ChipRunState::Phase::PREPARED) return false;
        if (!successor.activated || successor.depth_one_fallback || successor.error != nullptr) return false;
        if (successor.joined_launch_declined) return false;
        if (!joinable_shape(predecessor) || !joinable_shape(successor)) return false;
        if (worker->holds_live_comm_resources()) return false;
        if (predecessor.config.diagnostics_any() || successor.config.diagnostics_any()) {
            return permits_joined_diagnostic_launch(predecessor, successor);
        }
        return true;
    }

    /**
     * Whether two diagnostic runs may be ordered on the device together.
     *
     * The five device owners' settings must be *equal* on both runs: each
     * owner's producers stamp their own run's identity onto what they publish,
     * so two open runs are told apart by that, but a level or an event mode is
     * one shared word the device latches once. Everything else about an owner
     * — whether its retention is on, whether its collector can hold two runs
     * open, whether a bank is free — is the backend's to answer, because it is
     * the backend that owns the collector. What is decided here is only what
     * the lane can see for itself.
     *
     * Re-asked every round and never remembered. A decline here is a statement
     * about right now — capacity comes back, and a run declined this round can
     * join the next — which is exactly what `joined_launch_declined` must not
     * be set for: that flag means the backend refused an attempt.
     */
    bool permits_joined_diagnostic_launch(const ChipRunState &predecessor, const ChipRunState &successor) const {
        const CallConfig &pred = predecessor.config;
        const CallConfig &succ = successor.config;
        if (pred.enable_chip_swimlane != succ.enable_chip_swimlane) return false;
        if (pred.enable_dump_args != succ.enable_dump_args) return false;
        if (pred.enable_pmu != succ.enable_pmu) return false;
        if (pred.enable_dep_gen != succ.enable_dep_gen) return false;
        if (pred.enable_scope_stats != succ.enable_scope_stats) return false;
        return worker->supports_joined_diagnostic_launch(successor.native_run, predecessor.native_run);
    }

    /**
     * Launch the front, then every activated run behind it that may follow it
     * onto the device, up to the configured launch depth.
     *
     * The launched runs are a prefix of the queue: only the front is launched
     * on its own, and each further one is ordered behind the newest launched
     * run, so the front is the *oldest* launched run rather than the only one.
     *
     * A backend that declines a join leaves that run prepared, to launch
     * ordinarily once it reaches the front. Whether the decline is remembered
     * depends on what could change it. For a pair with no diagnostics the
     * reasons cannot change while the run ahead executes, so re-asking would
     * issue a device call per progress round and get the same answer — that
     * one is latched. For a diagnostic pair the reason may be a bank or an
     * admission taken between the capacity pre-check and the attempt, and the
     * next round may well find one free, so it is re-asked. Whether the *lane*
     * would permit a join is re-tested every round either way.
     *
     * A failed join is the successor's own error. It stops the lane unless
     * finalization proves that this successor submitted no execution-visible
     * work and released its bindings. An ambiguous or partial failure may
     * still hold the stream pair the predecessor is executing on. Its launch
     * error remains primary if finalization also fails.
     */
    void launch_ready_prefix() noexcept {
        if (admission_stopped) return;
        launch_front();
        if (poison != nullptr) return;
        size_t launched = launched_count();
        while (launched != 0 && launched < static_cast<size_t>(worker->launch_depth())) {
            const auto predecessor = execution_at(launched - 1);
            const auto successor = execution_at(launched);
            if (!predecessor || !successor) return;
            if (!permits_joined_launch(*predecessor, *successor)) return;
            bool joined = false;
            const uint64_t generation_before = credit_generation();
            try {
                if (cancel_before_launch(successor)) return;
                joined = worker->launch_native_run_joined(
                    successor->native_run, predecessor->native_run, successor->caller_stream
                );
            } catch (...) {
                successor->error = std::current_exception();
                if (successor->owner == ChipRunOwner::FrameworkObserver) poison_with(successor, successor->error);
                else finish(successor, successor->error);
                return;
            }
            if (!joined) {
                // A non-diagnostic pair's reasons cannot change while the run
                // ahead executes, so the decline is remembered and the backend
                // is not asked again. A diagnostic pair's can: the pre-check
                // above already passed its capacity terms, so a refusal here is
                // a bank or an admission taken between the two, and the next
                // round may well find one. Remembering it would deny this run
                // the join for the rest of its predecessor's execution over a
                // lost race.
                if (!predecessor->config.diagnostics_any() && !successor->config.diagnostics_any()) {
                    successor->joined_launch_declined = true;
                } else {
                    // No deadline: a successor is not at the front, and what
                    // it waits for is also the run ahead of it retiring. It
                    // gets its own deadline if it is still blocked when it
                    // reaches the front.
                    note_credit_blocked(successor, generation_before, /*at_front=*/false);
                }
                return;
            }
            successor->phase = ChipRunState::Phase::LAUNCHED;
            successor->crossed_launch_fence = true;
            ++launched;
        }
    }

    /**
     * Prepare a queued run while the runs ahead of it execute, if it may be.
     *
     * A backend that reports this run cannot be prepared beside the active one leaves it queued:
     * it keeps its slot, its borrow and whatever its aborted bind declared, nothing of the run
     * ahead is touched, and it prepares again once it reaches the front. That is also the answer
     * when its graph build needs bytes the run ahead has not finished producing — the value it
     * waits for exists by the time it is at the front, which is the behaviour the same program had
     * before a device argument could be enqueued early. One attempt only: the reasons cannot
     * change while the run ahead is still executing.
     *
     * The predecessor is the run immediately ahead in the FIFO, whatever the lane's capacity: each
     * run is prepared beside the one it will be ordered behind, so a third run is judged against
     * the second rather than against the front.
     */
    void prepare_successor_if_eligible(const std::shared_ptr<ChipRunState> &run) {
        const auto predecessor = execution_predecessor(run);
        if (!predecessor) return;
        if (run->phase != ChipRunState::Phase::QUEUED || run->depth_one_fallback) return;
        if (!permits_native_successor(*predecessor)) return;
        try {
            prepare(run);
        } catch (const ChipWorker::PreparedRunIncompatible &) {
            run->depth_one_fallback = true;
            return;
        } catch (const ChipWorker::PreparedRunResourceWait &) {
            // Same treatment as at the front: it keeps everything it holds and
            // is offered again, because what it waits for is another run's
            // retirement rather than its own position in the queue.
            run->resource_wait = true;
            return;
        } catch (...) {
            fail_prepare(run);
        }
    }

    /**
     * Offer every queued run behind the launched prefix its one preparation attempt.
     *
     * Front to back, because a run's eligibility is decided by the run ahead of it: preparing the
     * second is what can make the third eligible in the same round. A run that declines keeps its
     * place, and the walk stops at the first one that cannot be prepared — nothing behind it can
     * be judged against a predecessor that is still queued.
     */
    void prepare_queued_successors() {
        size_t index = 1;
        while (const auto candidate = execution_at(index)) {
            if (candidate->phase == ChipRunState::Phase::QUEUED) {
                prepare_successor_if_eligible(candidate);
                if (candidate->phase == ChipRunState::Phase::QUEUED) return;
                if (candidate->phase == ChipRunState::Phase::TERMINAL) continue;
            }
            ++index;
        }
    }

    void record_poll_failure(
        const std::shared_ptr<ChipRunState> &target, const std::exception_ptr &poll_error, bool defer_error_finish,
        bool rethrow_framework_observer = true
    ) {
        try {
            std::rethrow_exception(poll_error);
        } catch (const ExecutionContextRefused &) {
            throw;
        } catch (...) {}
        update_run_error(target, poll_error);
        poison_with(target, target->error);
        if (target->owner == ChipRunOwner::FrameworkObserver && rethrow_framework_observer) {
            std::rethrow_exception(target->error);
        }
        if (defer_error_finish) {
            target->error_finish_deferred = true;
            return;
        }
        finish(target);
    }

    bool progress(
        const std::shared_ptr<ChipRunState> &target, bool observation_requested = false,
        bool defer_error_finish = false, bool finite_wait = false
    ) {
        if (target->owner == ChipRunOwner::FrameworkObserver && target->error != nullptr)
            std::rethrow_exception(target->error);
        if (target->finalize_in_progress) return false;
        if (target->phase == ChipRunState::Phase::TERMINAL || target->phase == ChipRunState::Phase::ENDED) return true;
        if (target->error_finish_deferred) return true;
        if (retention_fenced) return false;
        if (closed || worker == nullptr) throw std::runtime_error("chip run lane is closed");
        worker->validate_execution_context();
        const auto front = execution_at(0);
        if (!front) throw std::runtime_error("chip run lane lost a nonterminal execution");
        if (front->finalize_in_progress) return false;
        if (front != target) {
            (void)progress(front, observation_requested, defer_error_finish, finite_wait);
            if (target->phase == ChipRunState::Phase::TERMINAL || target->phase == ChipRunState::Phase::ENDED)
                return true;
            if (target->error_finish_deferred) return true;
            if (execution_at(0) != target) return false;
        }

        launch_ready_prefix();
        // Enforced here rather than around a wait, so it applies to every
        // caller: the local L3 child progresses with `done()` and takes no
        // credit wait at all, and a credit-starved run on that path would
        // otherwise never fail. It is a timestamp comparison — no blocking,
        // no signal — and it fails only the run whose own deadline passed.
        if (fail_if_credit_deadline_passed(target)) {
            launch_ready_prefix();
            return true;
        }
        // Whatever the target is: a launch just now may have made the run behind the newly
        // launched one eligible, and that run is judged against its own predecessor rather than
        // against the front.
        prepare_queued_successors();
        if (target->phase == ChipRunState::Phase::TERMINAL) {
            launch_ready_prefix();
            return true;
        }
        if (target->phase != ChipRunState::Phase::LAUNCHED ||
            target->stopped_probe == ChipRunState::StoppedProbe::Running)
            return false;

        target->observation_started = target->observation_started || observation_requested;
        bool complete = false;
        SimplerNativeRunState state{};
        bool schedule_probe = false;
        try {
            complete = worker->poll_native_run_impl(
                target->native_run, target->observation_started, finite_wait || observation_requested ? &state : nullptr
            );
            if (complete && observation_requested && !finite_wait && native_run_diagnostics_await_stream(state) &&
                worker->has_collect_run_verdict() && launched_count() == 1) {
                // Physical retirement can publish diagnostics before either stream has a verdict.
                // Let the mailbox's existing observer collect that verdict off the progress thread.
                schedule_probe = true;
                complete = false;
            }
            target->consecutive_generic_poll_errors = 0;
        } catch (const ExecutionContextRefused &) {
            throw;
        } catch (const NativeRunWaitIncomplete &incomplete) {
            target->consecutive_generic_poll_errors = 0;
            schedule_probe = incomplete.chip_stopped();
        } catch (const NativeRunObservationPollError &) {
            if (defer_error_finish && target->owner == ChipRunOwner::Lane &&
                ++target->consecutive_generic_poll_errors < 3) {
                return false;
            }
            record_poll_failure(target, std::current_exception(), defer_error_finish);
            if (!defer_error_finish) launch_ready_prefix();
            return true;
        } catch (...) {
            record_poll_failure(target, std::current_exception(), defer_error_finish);
            if (!defer_error_finish) launch_ready_prefix();
            return true;
        }
        target->chip_stopped |= complete || state.chip_stopped || schedule_probe;
        target->stream_verdict_settled |= state.stream_settled != 0;
        if (!complete) {
            if (schedule_probe && !target->stream_verdict_settled &&
                target->stopped_probe == ChipRunState::StoppedProbe::Idle && worker->has_collect_run_verdict() &&
                launched_count() == 1)
                target->stopped_probe = ChipRunState::StoppedProbe::Pending;
            return false;
        }
        retire_execution(target);
        launch_ready_prefix();
        return true;
    }

    /**
     * What one drain attempt did, for a caller that loops on it.
     *
     * `CreditBlocked` is the one outcome the caller must not retry under this
     * lane's mutex: the front is activated and prepared but was refused
     * admission, and the capacity that would release it is freed by a
     * collector's writer, which cannot make progress a caller observes while
     * that caller holds the lane. Looping on it is exactly the spin this
     * reports instead of performing.
     */
    bool wait_until_run_idle_for_locked_op(
        std::unique_lock<std::mutex> &lk, const std::shared_ptr<ChipRunState> &run, bool allow_detaching = false
    ) {
        while (run->phase != ChipRunState::Phase::TERMINAL &&
               (run->finalize_in_progress || run->ended_error_observe_in_progress ||
                run->stopped_probe == ChipRunState::StoppedProbe::Running)) {
            resource_changed.wait(lk, [&] {
                return run->phase == ChipRunState::Phase::TERMINAL ||
                       (!run->finalize_in_progress && !run->ended_error_observe_in_progress &&
                        run->stopped_probe != ChipRunState::StoppedProbe::Running);
            });
        }
        return run->phase != ChipRunState::Phase::TERMINAL && !closed && (allow_detaching || !worker_detaching) &&
               worker != nullptr;
    }

    enum class DrainOutcome : int { Progressed, CreditBlocked };

    DrainOutcome drain_front(std::unique_lock<std::mutex> &lk, bool observe = false, bool allow_detaching = false) {
        const auto run = execution_at(0);
        if (!run) return DrainOutcome::Progressed;
        if (run->owner == ChipRunOwner::FrameworkObserver && run->error != nullptr) {
            if (!observe) std::rethrow_exception(run->error);
            if (!wait_until_run_idle_for_locked_op(lk, run, allow_detaching)) return DrainOutcome::Progressed;
            if (execution_at(0) != run) return DrainOutcome::Progressed;
            finish(run);
            return DrainOutcome::Progressed;
        }
        if (poison != nullptr && run->phase == ChipRunState::Phase::QUEUED) {
            run->error = poison;
            run->poison_error = poison;
            const bool plan_released = release_run_plan(run);
            run->native_context_destroyed = plan_released;
            release_device_spans(run, plan_released);
            run->phase = ChipRunState::Phase::TERMINAL;
            erase_from_fifo(run);
            return DrainOutcome::Progressed;
        }
        if (run->phase == ChipRunState::Phase::QUEUED && !run->activated) {
            const bool plan_released = release_run_plan(run);
            run->native_context_destroyed = plan_released;
            release_device_spans(run, plan_released);
            run->phase = ChipRunState::Phase::TERMINAL;
            erase_from_fifo(run);
            return DrainOutcome::Progressed;
        }
        launch_ready_prefix();
        if (run->phase == ChipRunState::Phase::TERMINAL) return DrainOutcome::Progressed;
        // Its own deadline may already have passed, in which case the run
        // fails here rather than being reported as blocked forever.
        if (fail_if_credit_deadline_passed(run)) return DrainOutcome::Progressed;
        if (run->phase == ChipRunState::Phase::PREPARED && (!run->activated || poison != nullptr)) {
            if (!wait_until_run_idle_for_locked_op(lk, run, allow_detaching)) return DrainOutcome::Progressed;
            if (execution_at(0) != run || run->phase != ChipRunState::Phase::PREPARED) return DrainOutcome::Progressed;
            if (poison != nullptr && run->error == nullptr) {
                run->error = poison;
                run->poison_error = poison;
            }
            finish(run);
            return DrainOutcome::Progressed;
        }
        if (run->phase == ChipRunState::Phase::LAUNCHED) {
            if (!wait_until_run_idle_for_locked_op(lk, run, allow_detaching)) return DrainOutcome::Progressed;
            if (execution_at(0) != run || run->phase != ChipRunState::Phase::LAUNCHED) return DrainOutcome::Progressed;
            if (run->error_finish_deferred) {
                if (!observe) std::rethrow_exception(run->error);
                run->error_finish_deferred = false;
                finish(run);
                return DrainOutcome::Progressed;
            }
            try {
                wait_for_execution(run);
            } catch (const NativeRunWaitIncomplete &) {
                if (!observe || run->owner != ChipRunOwner::Lane) throw;
                try {
                    if (worker->collect_native_run_verdict(run->native_run) != NativeRunVerdictProbe::Complete) throw;
                } catch (const NativeRunWaitIncomplete &) {
                    throw;
                } catch (...) {
                    record_poll_failure(run, std::current_exception(), false, false);
                }
            } catch (...) {
                record_poll_failure(run, std::current_exception(), !observe, !observe);
                if (!observe) std::rethrow_exception(run->error);
            }
            return DrainOutcome::Progressed;
        }
        if (run->resource_wait && !completed.empty()) {
            // Actual workspace pressure may require delivery of an old call's
            // retained host outputs. Poll/progress never takes this path.
            const auto previous = completed.front();
            if (previous->owner == ChipRunOwner::FrameworkObserver && !observe) {
                if (!transfer_framework(previous)) throw std::runtime_error("framework transfer is busy");
            } else {
                if (!wait_until_run_idle_for_locked_op(lk, previous, allow_detaching)) return DrainOutcome::Progressed;
                if (!run->resource_wait || completed.empty() || completed.front() != previous)
                    return DrainOutcome::Progressed;
                finish(previous);
            }
            return DrainOutcome::Progressed;
        }
        // Activated, prepared, and still not launched: the launch above
        // refused it for credit. Nothing this call can do moves it.
        if (run->credit_blocked && run->activated && run->phase == ChipRunState::Phase::PREPARED) {
            return DrainOutcome::CreditBlocked;
        }
        return DrainOutcome::Progressed;
    }

    /**
     * Bring this run's admission deadline to now.
     *
     * Used when nothing further can admit it — the lane is closing and the
     * credit gate is already detached, so no release can reach a waiter. The
     * next drain fails the run with its own credit reason, which is the same
     * outcome the deadline would have produced, reached without spending the
     * budget waiting for capacity that cannot arrive.
     */
    void expire_credit_deadline(const std::shared_ptr<ChipRunState> &run) noexcept {
        run->credit_deadline_set = true;
        run->credit_deadline = std::chrono::steady_clock::now();
    }

    /**
     * How long this run may still wait before its own deadline fails it.
     *
     * Zero when the deadline has passed, and the whole budget when the run has
     * not been refused at the front yet — a successor blocked behind another
     * run has no deadline of its own to bound the wait by.
     */
    /**
     * Park until diagnostic credit moves, with this lane's mutex released.
     *
     * `lk` owns this lane's mutex on entry and owns it again on return. In
     * between it is released, because the threads that free capacity are the
     * collectors' writers and a waiter holding the lane would block the very
     * retirement it waits for — and, on the serial route, the interpreter.
     *
     * Nothing is carried across the unlock but values: the run by
     * `shared_ptr`, the generation and the budget by copy. No FIFO iterator
     * and no native carrier survives it, and the runtime entry is reached
     * through the gate rather than through `worker`, which this state holds
     * as a raw pointer a parked waiter can outlive.
     *
     * The budget is the smaller of what this run has left before its own
     * admission deadline and what the caller has left before its own: the
     * first ends the run, the second ends only the wait, and conflating them
     * would let a patient caller outlive a run's deadline or an impatient one
     * shorten it.
     *
     * A runtime that exports no credit entry, or a gate that has refused this
     * call, leaves nothing to park on. Retrying then would be a spin against
     * a signal nobody will raise, so the run's deadline is brought forward
     * and the next attempt fails it — which is what a backend without these
     * entries did before them: a capacity refusal ended the run.
     *
     * @return true when the caller should re-attempt under the re-acquired
     *         lock, false when it must not — the lane closed, was poisoned,
     *         stopped admitting, lost its worker, or this run is no longer the
     *         front it was waiting as.
     */
    bool
    park_for_credit(std::unique_lock<std::mutex> &lk, const std::shared_ptr<ChipRunState> &run, int caller_budget_ms) {
        const uint64_t seen = run->credit_blocked_generation;
        int budget = credit_wait_budget_ms(run);
        if (caller_budget_ms >= 0 && caller_budget_ms < budget) budget = caller_budget_ms;
        if (budget < 0) budget = 0;

        lk.unlock();
        const bool waited = wait_for_credit(seen, budget);
        lk.lock();

        if (!waited) expire_credit_deadline(run);

        // Re-read every decision input: the lane could have been closed,
        // poisoned or drained while this thread held nothing.
        if (closed || admission_stopped || poison != nullptr || worker == nullptr) return false;
        if (run->phase == ChipRunState::Phase::TERMINAL) return false;
        if (execution_at(0) != run) return false;
        return true;
    }

    int credit_wait_budget_ms(const std::shared_ptr<ChipRunState> &run) const noexcept {
        if (!run->credit_deadline_set) return simpler::dfx::runs::kCreditWaitBudgetMs;
        const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(
                              run->credit_deadline - std::chrono::steady_clock::now()
        )
                              .count();
        if (left <= 0) return 0;
        return static_cast<int>(left);
    }

    // Block on the device for the launched front, for waiters with no deadline
    // to bound them. The front is the oldest launched run, and the device
    // executes the launched runs in queue order, so its completion is the next
    // event that lets any waiter in the FIFO advance. Re-polling instead would
    // hold a core for the whole run — the case codestyle rule 5 sends to a
    // wakeup primitive rather than a busy loop. Reports whether it actually
    // blocked, so a caller that cannot be unblocked this way does not spin on
    // it.
    bool block_on_front(std::unique_lock<std::mutex> &lk) {
        const auto front = execution_at(0);
        if (!front) return false;
        if (front->resource_wait && !completed.empty()) {
            const auto previous = completed.front();
            if (previous->owner == ChipRunOwner::FrameworkObserver) {
                if (!transfer_framework(previous)) throw std::runtime_error("framework transfer is busy");
            } else {
                if (!wait_until_run_idle_for_locked_op(lk, previous)) return false;
                if (!front->resource_wait || completed.empty() || completed.front() != previous) return true;
                finish(previous);
            }
            return true;
        }
        if (front->phase != ChipRunState::Phase::LAUNCHED) return false;
        if (!wait_until_run_idle_for_locked_op(lk, front)) {
            return front->phase == ChipRunState::Phase::TERMINAL;
        }
        if (execution_at(0) != front || front->phase != ChipRunState::Phase::LAUNCHED) return true;
        if (front->error_finish_deferred) {
            front->error_finish_deferred = false;
            finish(front);
            launch_ready_prefix();
            return true;
        }
        try {
            wait_for_execution(front);
        } catch (const NativeRunWaitIncomplete &) {
            if (front->owner != ChipRunOwner::Lane) throw;
            try {
                if (worker->collect_native_run_verdict(front->native_run) == NativeRunVerdictProbe::Complete)
                    return false;
            } catch (...) {
                record_poll_failure(front, std::current_exception(), false);
                launch_ready_prefix();
                return true;
            }
            throw;
        } catch (...) {
            record_poll_failure(front, std::current_exception(), false);
        }
        launch_ready_prefix();
        return true;
    }

    // Immutable across fork; read before mu or the mutable worker pointer.
    const pid_t process_id{getpid()};
    ChipWorker *worker;
    mutable std::mutex mu;
    std::condition_variable resource_changed;
    std::condition_variable unlocked_worker_ops_done;
    std::deque<std::shared_ptr<ChipRunState>> fifo;
    std::vector<std::shared_ptr<ChipRunState>> completed;
    std::vector<uint64_t> generations;
    uint64_t direct_generation{0};
    std::exception_ptr poison;
    bool closed{false};
    bool worker_detaching{false};
    size_t active_unlocked_worker_ops{0};
    std::function<void()> before_unlocked_verdict_probe_for_test;
    std::function<void()> before_unlocked_worker_wait_for_test;
    std::function<void()> before_park_for_test;

    void signal_parked_wait_for_test() {
        if (auto hook = std::exchange(before_park_for_test, {})) hook();
    }
    // Set when a caller has established that nothing further may reach the
    // device. Distinct from `poison`, which says a run failed: this says the
    // lane must not launch, while the runs already launched keep their own
    // outcomes and their own drains.
    bool admission_stopped{false};
    bool retention_fenced{false};

    void drain_unlocked_worker_ops_locked(std::unique_lock<std::mutex> &lk) noexcept {
        worker_detaching = true;
        unlocked_worker_ops_done.wait(lk, [this] {
            if (active_unlocked_worker_ops == 0) return true;
            if (before_unlocked_worker_wait_for_test) {
                auto hook = std::exchange(before_unlocked_worker_wait_for_test, {});
                hook();
            }
            return false;
        });
    }

    struct UnlockedWorkerOpGuard {
        ChipRunLaneState *state;
        bool active{true};
        ~UnlockedWorkerOpGuard() noexcept {
            if (!active) return;
            try {
                std::lock_guard<std::mutex> lock(state->mu);
                if (state->active_unlocked_worker_ops > 0) --state->active_unlocked_worker_ops;
                if (state->active_unlocked_worker_ops == 0) state->unlocked_worker_ops_done.notify_all();
            } catch (...) {}
        }
    };
};

ChipRun::ChipRun(std::shared_ptr<ChipRunLaneState> lane, std::shared_ptr<ChipRunState> run) :
    lane_(std::move(lane)),
    run_(std::move(run)) {}

bool ChipRun::done() {
    if (lane_ == nullptr || run_ == nullptr) throw std::runtime_error("empty ChipRun handle");
    lane_->validate_process();
    std::unique_lock<std::mutex> lk(lane_->mu, std::try_to_lock);
    if (!lk.owns_lock()) return false;
    if (run_->finalize_in_progress) return false;
    if (run_->owner == ChipRunOwner::Caller) return run_->native_context_destroyed && run_->caller_last_use_proven;
    return lane_->progress(run_);
}

bool ChipRun::done_nonblocking() {
    if (lane_ == nullptr || run_ == nullptr) throw std::runtime_error("empty ChipRun handle");
    lane_->validate_process();
    std::unique_lock<std::mutex> lk(lane_->mu, std::try_to_lock);
    if (!lk.owns_lock()) return false;
    if (run_->finalize_in_progress) return false;
    if (run_->owner == ChipRunOwner::Caller) return run_->native_context_destroyed && run_->caller_last_use_proven;
    return lane_->progress(run_, false, true);
}

bool ChipRun::progress_observation() {
    if (!lane_ || !run_) throw std::runtime_error("empty ChipRun handle");
    lane_->validate_process();
    std::lock_guard<std::mutex> lock(lane_->mu);
    if (run_->owner != ChipRunOwner::Lane) throw std::logic_error("cooperative observation requires lane ownership");
    return lane_->progress(run_, run_->crossed_launch_fence, false);
}

bool ChipRun::progress_observation_nonblocking() {
    if (!lane_ || !run_) throw std::runtime_error("empty ChipRun handle");
    lane_->validate_process();
    std::lock_guard<std::mutex> lock(lane_->mu);
    if (run_->owner != ChipRunOwner::Lane) throw std::logic_error("cooperative observation requires lane ownership");
    return lane_->progress(run_, run_->crossed_launch_fence, true);
}

bool ChipRun::verdict_probe_pending() const {
    if (!lane_ || !run_) return false;
    lane_->validate_process();
    std::lock_guard<std::mutex> lock(lane_->mu);
    return (run_->stopped_probe == ChipRunState::StoppedProbe::Pending ||
            run_->stopped_probe == ChipRunState::StoppedProbe::Running) &&
           run_->phase == ChipRunState::Phase::LAUNCHED && !run_->error_finish_deferred;
}

bool ChipRun::probe_stopped_verdict() {
    if (!lane_ || !run_) throw std::runtime_error("empty ChipRun handle");
    lane_->validate_process();
    ChipWorker *worker = nullptr;
    ChipWorkerNativeRun token{};
    std::function<void()> test_hook;
    {
        std::lock_guard<std::mutex> lock(lane_->mu);
        if (run_->owner != ChipRunOwner::Lane)
            throw std::logic_error("cooperative observation requires lane ownership");
        if (lane_->closed || lane_->worker_detaching || lane_->worker == nullptr ||
            run_->phase != ChipRunState::Phase::LAUNCHED || run_->error_finish_deferred ||
            run_->stopped_probe != ChipRunState::StoppedProbe::Pending || lane_->retention_fenced) {
            return run_->error_finish_deferred || run_->phase == ChipRunState::Phase::TERMINAL ||
                   run_->phase == ChipRunState::Phase::ENDED;
        }
        worker = lane_->worker;
        token = run_->native_run;
        test_hook = lane_->before_unlocked_verdict_probe_for_test;
        run_->stopped_probe = ChipRunState::StoppedProbe::Running;
        ++lane_->active_unlocked_worker_ops;
    }
    ChipRunLaneState::UnlockedWorkerOpGuard op_guard{lane_.get()};
    std::exception_ptr failure;
    NativeRunVerdictProbe verdict = NativeRunVerdictProbe::Incomplete;
    try {
        if (test_hook) test_hook();
        // The backend observes the streams while the run keeps its URMA resources.
        verdict = worker->collect_native_run_verdict(token);
    } catch (const ExecutionContextRefused &) {
        std::lock_guard<std::mutex> lock(lane_->mu);
        if (run_->phase == ChipRunState::Phase::LAUNCHED && run_->stopped_probe == ChipRunState::StoppedProbe::Running)
            run_->stopped_probe = ChipRunState::StoppedProbe::Pending;
        lane_->resource_changed.notify_all();
        throw;
    } catch (...) {
        failure = std::current_exception();
    }
    std::lock_guard<std::mutex> lock(lane_->mu);
    if (lane_->active_unlocked_worker_ops > 0) --lane_->active_unlocked_worker_ops;
    if (lane_->active_unlocked_worker_ops == 0) lane_->unlocked_worker_ops_done.notify_all();
    op_guard.active = false;
    lane_->resource_changed.notify_all();
    if (run_->native_run.run_epoch != token.run_epoch || run_->native_run.generation != token.generation ||
        run_->native_run.slot_id != token.slot_id || run_->stopped_probe != ChipRunState::StoppedProbe::Running)
        return false;
    run_->stopped_probe = ChipRunState::StoppedProbe::Finished;
    if (run_->phase != ChipRunState::Phase::LAUNCHED || run_->error_finish_deferred) {
        return run_->error_finish_deferred || run_->phase == ChipRunState::Phase::TERMINAL ||
               run_->phase == ChipRunState::Phase::ENDED;
    }
    // The worker's reclamation fence closes native leases before the lane
    // fence is published. A refused lease in that window is not a run error.
    if (lane_->retention_fenced || worker->terminal_reclamation_fenced_) return false;
    if (lane_->closed || lane_->worker_detaching || lane_->worker == nullptr) {
        // Teardown owns any remaining drain and keeps an error already
        // established for this run.
        if (failure != nullptr) lane_->update_run_error(run_, failure);
        return false;
    }
    if (failure != nullptr) {
        bool is_generic = false;
        try {
            std::rethrow_exception(failure);
        } catch (const NativeRunObservationPollError &) {
            is_generic = true;
        } catch (...) {}
        if (is_generic && ++run_->consecutive_generic_verdict_errors < 3) {
            run_->stopped_probe = ChipRunState::StoppedProbe::Pending;
            return false;
        }
        lane_->record_poll_failure(run_, failure, true);
        return true;
    }
    run_->consecutive_generic_verdict_errors = 0;
    if (verdict == NativeRunVerdictProbe::Incomplete) {
        // Let the next expired URMA observation deadline schedule the retry.
        run_->stopped_probe = ChipRunState::StoppedProbe::Idle;
        return false;
    }
    run_->stream_verdict_settled = true;
    // The mailbox owner advances and retires the run.
    return false;
}

bool ChipRun::observe_ended_error() {
    if (!lane_ || !run_) throw std::runtime_error("empty ChipRun handle");
    lane_->validate_process();
    ChipWorker *worker = nullptr;
    ChipWorkerNativeRun token{};
    {
        std::lock_guard<std::mutex> lock(lane_->mu);
        if (run_->owner != ChipRunOwner::Lane)
            throw std::logic_error("cooperative observation requires lane ownership");
        if (run_->error_finish_deferred) return true;
        if (lane_->closed || lane_->worker_detaching || lane_->worker == nullptr || lane_->retention_fenced ||
            run_->phase != ChipRunState::Phase::ENDED || run_->ended_error_observe_in_progress) {
            return false;
        }
        worker = lane_->worker;
        token = run_->native_run;
        run_->ended_error_observe_in_progress = true;
        ++lane_->active_unlocked_worker_ops;
    }
    ChipRunLaneState::UnlockedWorkerOpGuard op_guard{lane_.get()};
    std::exception_ptr failure;
    std::exception_ptr immediate_rethrow;
    bool wait_incomplete = false;
    try {
        worker->observe_ended_native_run(token);
    } catch (const ExecutionContextRefused &) {
        immediate_rethrow = std::current_exception();
    } catch (const NativeRunWaitIncomplete &) {
        if (worker->inspect_run_state_fn_ != nullptr) immediate_rethrow = std::current_exception();
        else wait_incomplete = true;
    } catch (...) {
        failure = std::current_exception();
    }
    std::lock_guard<std::mutex> lock(lane_->mu);
    if (lane_->active_unlocked_worker_ops > 0) --lane_->active_unlocked_worker_ops;
    if (lane_->active_unlocked_worker_ops == 0) lane_->unlocked_worker_ops_done.notify_all();
    op_guard.active = false;
    run_->ended_error_observe_in_progress = false;
    lane_->resource_changed.notify_all();
    if (immediate_rethrow != nullptr) std::rethrow_exception(immediate_rethrow);
    if (wait_incomplete || failure == nullptr) return false;
    if (lane_->closed || lane_->worker_detaching || lane_->worker == nullptr ||
        run_->phase != ChipRunState::Phase::ENDED || run_->native_run.run_epoch != token.run_epoch) {
        return run_->error_finish_deferred;
    }
    if (!run_->error_finish_deferred) {
        lane_->record_poll_failure(run_, failure, true, false);
    }
    return true;
}

void ChipRun::raise_if_failed() {
    if (!lane_ || !run_) throw std::runtime_error("empty ChipRun handle");
    lane_->validate_process();
    {
        std::lock_guard<std::mutex> lock(lane_->mu);
        if (run_->error_finish_deferred) {
            lane_->rethrow_run_error(run_);
            return;
        }
    }
    if (!done()) throw std::logic_error("ChipRun is not terminal");
    (void)wait_until(Deadline::max());
}

bool ChipRun::retire_framework(bool wait_for_own_completion, Deadline deadline) {
    if (!lane_ || !run_) throw std::runtime_error("empty ChipRun handle");
    lane_->validate_process();
    while (true) {
        {
            std::lock_guard<std::mutex> lock(lane_->mu);
            if (run_->owner != ChipRunOwner::FrameworkObserver)
                throw std::logic_error("run has no framework observation owner");
            if (run_->framework_transferred) return true;
            lane_->require_reclamation_allowed();
            lane_->worker->validate_execution_context();
            // Physical retirement is established already. A later cleanup request may
            // retry the same canonical carrier, without polling, launching or observing
            // streams. ChipWorker itself isolates unknown destruction from any retry.
            if (run_->phase == ChipRunState::Phase::ENDED) return lane_->transfer_framework(run_);
            if (run_->error != nullptr) {
                bool complete = false;
                if (wait_for_own_completion && run_->phase == ChipRunState::Phase::LAUNCHED &&
                    Clock::now() < deadline) {
                    try {
                        complete = lane_->worker->poll_native_run(run_->native_run);
                    } catch (...) {
                        // A later poll failure does not replace the original verdict.
                    }
                }
                if (!complete) std::rethrow_exception(run_->error);
                lane_->retire_execution(run_);
                return lane_->transfer_framework(run_);
            }
            if (lane_->progress(run_)) return lane_->transfer_framework(run_);
            if (!wait_for_own_completion) return false;
            if (run_->phase != ChipRunState::Phase::LAUNCHED)
                throw std::runtime_error("framework run has not published its launch");
            // A finite caller budget must not enter the platform's blocking
            // completion wait, whose timeout belongs to the runtime instead.
            if (deadline == Deadline::max()) {
                try {
                    lane_->wait_for_execution(run_);
                } catch (const NativeRunWaitIncomplete &) {
                    throw;
                } catch (...) {
                    lane_->record_poll_failure(run_, std::current_exception(), false, true);
                }
                return lane_->transfer_framework(run_);
            }
        }
        if (Clock::now() >= deadline) return false;
    }
}

bool ChipRun::framework_transferred() const {
    if (!lane_ || !run_) return false;
    lane_->validate_process();
    std::lock_guard<std::mutex> lock(lane_->mu);
    return run_->framework_transferred;
}

bool ChipRun::wait_until(Deadline deadline) {
    if (lane_ == nullptr || run_ == nullptr) throw std::runtime_error("empty ChipRun handle");
    lane_->validate_process();
    {
        std::unique_lock<std::mutex> lock(lane_->mu);
        if (lane_->retention_fenced && run_->phase == ChipRunState::Phase::TERMINAL) {
            lane_->rethrow_run_error(run_);
            return true;
        }
        lane_->require_reclamation_allowed();
        if (run_->owner == ChipRunOwner::Caller) {
            const auto released = [&] {
                return run_->native_context_destroyed && run_->caller_last_use_proven;
            };
            const auto detached_terminal = [&] {
                return (lane_->closed || lane_->worker == nullptr) && run_->phase == ChipRunState::Phase::TERMINAL;
            };
            const auto ready = [&] {
                if (released() || detached_terminal() || lane_->retention_fenced) return true;
                lane_->signal_parked_wait_for_test();
                return false;
            };
            bool complete = true;
            if (deadline == Deadline::max()) lane_->resource_changed.wait(lock, ready);
            else complete = lane_->resource_changed.wait_until(lock, deadline, ready);
            lane_->require_reclamation_allowed();
            if (complete) {
                if (detached_terminal() && !released()) {
                    if (run_->error != nullptr) lane_->rethrow_run_error(run_);
                    if (lane_->poison != nullptr) lane_->rethrow_as_poisoned(lane_->poison);
                    throw std::runtime_error("chip run lane was detached before caller-owned release");
                }
                lane_->rethrow_run_error(run_);
            }
            return complete;
        }
        if (run_->phase == ChipRunState::Phase::TERMINAL || run_->error_finish_deferred) {
            if (!run_->native_context_destroyed && run_->native_run.run_epoch != 0 && lane_->worker != nullptr) {
                lane_->worker->validate_execution_context();
                (void)lane_->finish_unlocked(lock, run_, deadline, nullptr, true);
            }
            lane_->rethrow_run_error(run_);
            return true;
        }
    }
    const bool unbounded = deadline == Deadline::max();
    while (true) {
        std::shared_ptr<ChipRunState> blocked_front;
        std::shared_ptr<ChipRunState> probe_front;
        ChipWorker *probe_worker = nullptr;
        ChipWorkerNativeRun probe_token{};
        std::function<void()> probe_test_hook;
        {
            std::unique_lock<std::mutex> lk(lane_->mu);
            lane_->require_reclamation_allowed();
            if (lane_->closed && run_->phase == ChipRunState::Phase::TERMINAL) {
                lane_->rethrow_run_error(run_);
                return true;
            }
            if (lane_->closed || lane_->worker == nullptr) {
                throw std::runtime_error("chip run lane is closed");
            }
            if (run_->owner == ChipRunOwner::FrameworkObserver && run_->error != nullptr &&
                !run_->native_context_destroyed) {
                // Only an explicit observer may retry known-intact carrier
                // cleanup after a private transfer/poll failure. Admission
                // keeps refusing it; unknown native teardown stays isolated.
                lane_->worker->validate_execution_context();
                lane_->finish(run_);
                lane_->rethrow_run_error(run_);
                return true;
            }
            if (run_->stopped_probe == ChipRunState::StoppedProbe::Running) {
                const auto probe_finished = [&] {
                    return run_->phase == ChipRunState::Phase::TERMINAL ||
                           run_->stopped_probe != ChipRunState::StoppedProbe::Running;
                };
                lane_->signal_parked_wait_for_test();
                if (unbounded) lane_->resource_changed.wait(lk, probe_finished);
                else if (!lane_->resource_changed.wait_until(lk, deadline, probe_finished)) return false;
                continue;
            }
            if (run_->finalize_in_progress || run_->ended_error_observe_in_progress) {
                const auto op_done = [&] {
                    return (!run_->finalize_in_progress && !run_->ended_error_observe_in_progress) ||
                           run_->phase == ChipRunState::Phase::TERMINAL;
                };
                if (unbounded) {
                    lane_->resource_changed.wait(lk, op_done);
                    continue;
                }
                if (!lane_->resource_changed.wait_until(lk, deadline, op_done)) return false;
                continue;
            }
            if (lane_->progress(run_, false, !unbounded, !unbounded)) {
                if (run_->phase == ChipRunState::Phase::ENDED) {
                    if (run_->error_finish_deferred) {
                        if (unbounded) {
                            lane_->worker->validate_execution_context();
                            run_->error_finish_deferred = false;
                            if (!lane_->finish_unlocked(lk, run_, deadline)) run_->error_finish_deferred = true;
                        }
                        lane_->rethrow_run_error(run_);
                        return true;
                    }
                    if (!unbounded && !run_->stream_verdict_settled && !lane_->worker_detaching &&
                        lane_->worker != nullptr && lane_->worker->has_collect_run_verdict()) {
                        if (Clock::now() >= deadline) return false;
                        probe_front = run_;
                        probe_worker = lane_->worker;
                        probe_token = run_->native_run;
                        probe_test_hook = lane_->before_unlocked_verdict_probe_for_test;
                    } else {
                        // Observation still uses the original execution context. A refusal
                        // leaves the completed run intact for a later waiter.
                        lane_->worker->validate_execution_context();
                        std::exception_ptr retryable_incomplete;
                        if (!lane_->finish_unlocked(lk, run_, deadline, &retryable_incomplete)) return false;
                        if (retryable_incomplete != nullptr) std::rethrow_exception(retryable_incomplete);
                        lane_->rethrow_run_error(run_);
                        return true;
                    }
                } else {
                    if (run_->error_finish_deferred && unbounded) {
                        lane_->worker->validate_execution_context();
                        run_->error_finish_deferred = false;
                        if (!lane_->finish_unlocked(lk, run_, deadline)) run_->error_finish_deferred = true;
                    }
                    lane_->rethrow_run_error(run_);
                    return true;
                }
            }
            if (run_->finalize_in_progress) {
                if (unbounded) {
                    lane_->resource_changed.wait(lk, [&] {
                        return !run_->finalize_in_progress || run_->phase == ChipRunState::Phase::TERMINAL;
                    });
                    continue;
                }
                if (!lane_->resource_changed.wait_until(lk, deadline, [&] {
                        return !run_->finalize_in_progress || run_->phase == ChipRunState::Phase::TERMINAL;
                    })) {
                    return false;
                }
                continue;
            }
            if (probe_front == nullptr) {
                if (const auto front = lane_->execution_at(0);
                    front != nullptr && (front->finalize_in_progress || front->ended_error_observe_in_progress ||
                                         front->stopped_probe == ChipRunState::StoppedProbe::Running)) {
                    const auto available = [&] {
                        return front->phase == ChipRunState::Phase::TERMINAL ||
                               (!front->finalize_in_progress && !front->ended_error_observe_in_progress &&
                                front->stopped_probe != ChipRunState::StoppedProbe::Running);
                    };
                    if (unbounded) {
                        lane_->resource_changed.wait(lk, available);
                        continue;
                    }
                    if (!lane_->resource_changed.wait_until(lk, deadline, available)) {
                        return false;
                    }
                    continue;
                }
            }
            if (!unbounded && probe_front == nullptr) {
                if (const auto front = lane_->execution_at(0);
                    front != nullptr && front != run_ && front->error_finish_deferred && lane_->poison != nullptr) {
                    lane_->rethrow_as_poisoned(lane_->poison);
                }
            }
            // An unbounded waiter has no deadline to end its loop, so polling
            // here would spin for the whole run. Block on the device instead;
            // if nothing is blockable yet the poll loop below still applies.
            if (probe_front == nullptr && unbounded && lane_->block_on_front(lk)) continue;
            if (probe_front == nullptr && !unbounded) {
                if (Clock::now() >= deadline) return false;
                if (const auto front = lane_->execution_at(0);
                    front != nullptr && front->phase == ChipRunState::Phase::LAUNCHED && front->chip_stopped &&
                    front->owner == ChipRunOwner::Lane && !front->stream_verdict_settled && !lane_->worker_detaching &&
                    lane_->worker != nullptr && lane_->worker->has_collect_run_verdict()) {
                    probe_front = front;
                    probe_worker = lane_->worker;
                    probe_token = front->native_run;
                    probe_test_hook = lane_->before_unlocked_verdict_probe_for_test;
                }
            }
            // Nothing to block on at the device, because the front was never
            // launched: it is waiting for a collector's capacity. That is the
            // other thing this loop would otherwise spin on, and the only
            // place it can be waited for is outside this mutex.
            if (probe_front != nullptr) {
                probe_front->stopped_probe = ChipRunState::StoppedProbe::Running;
                ++lane_->active_unlocked_worker_ops;
            } else if (const auto front = lane_->execution_at(0)) {
                if (front->credit_blocked && front->phase == ChipRunState::Phase::PREPARED) blocked_front = front;
            }
        }
        if (probe_front != nullptr) {
            ChipRunLaneState::UnlockedWorkerOpGuard op_guard{lane_.get()};
            std::exception_ptr failure;
            auto verdict = NativeRunVerdictProbe::Incomplete;
            try {
                if (probe_test_hook) probe_test_hook();
                verdict = probe_worker->collect_native_run_verdict(probe_token, deadline);
            } catch (const ExecutionContextRefused &) {
                std::lock_guard<std::mutex> lk(lane_->mu);
                probe_front->stopped_probe = ChipRunState::StoppedProbe::Pending;
                lane_->resource_changed.notify_all();
                throw;
            } catch (...) {
                failure = std::current_exception();
            }
            std::lock_guard<std::mutex> lk(lane_->mu);
            if (lane_->active_unlocked_worker_ops > 0) --lane_->active_unlocked_worker_ops;
            if (lane_->active_unlocked_worker_ops == 0) lane_->unlocked_worker_ops_done.notify_all();
            op_guard.active = false;
            probe_front->stopped_probe = failure == nullptr && verdict == NativeRunVerdictProbe::Incomplete ?
                                             ChipRunState::StoppedProbe::Pending :
                                             ChipRunState::StoppedProbe::Finished;
            lane_->resource_changed.notify_all();
            if (lane_->closed || lane_->worker_detaching || lane_->worker == nullptr) {
                if (failure != nullptr && probe_front->phase != ChipRunState::Phase::TERMINAL &&
                    probe_front->native_run.run_epoch == probe_token.run_epoch) {
                    lane_->update_run_error(probe_front, failure);
                }
                if (run_->phase == ChipRunState::Phase::TERMINAL) {
                    lane_->rethrow_run_error(run_);
                    return true;
                }
                if (lane_->retention_fenced) lane_->require_reclamation_allowed();
                if (failure != nullptr) std::rethrow_exception(failure);
                return false;
            }
            if (probe_front->phase == ChipRunState::Phase::TERMINAL || probe_front->error_finish_deferred ||
                probe_front->native_run.run_epoch != probe_token.run_epoch) {
                continue;
            }
            if (failure != nullptr) {
                lane_->record_poll_failure(probe_front, failure, !unbounded);
                if (unbounded) lane_->launch_ready_prefix();
                continue;
            }
            if (verdict != NativeRunVerdictProbe::Incomplete) probe_front->stream_verdict_settled = true;
            if (verdict == NativeRunVerdictProbe::Complete) continue;
        } else if (blocked_front != nullptr) {
            // Bounded by whichever of the two deadlines comes first. They mean
            // different things and are never conflated: the caller's ends this
            // wait and leaves the run live, the run's ends the run.
            int caller_budget_ms = -1;
            if (!unbounded) {
                const int64_t left =
                    std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
                caller_budget_ms =
                    left <= 0 ? 0 : static_cast<int>(std::min<int64_t>(left, std::numeric_limits<int>::max()));
            }
            std::unique_lock<std::mutex> lk(lane_->mu);
            (void)lane_->park_for_credit(lk, blocked_front, caller_budget_ms);
        }
        if (Clock::now() >= deadline) return false;
    }
}

ChipRun::Deadline ChipRun::credit_deadline_for_test() const {
    if (lane_ == nullptr || run_ == nullptr) return Deadline{};
    std::lock_guard<std::mutex> lk(lane_->mu);
    return run_->credit_deadline_set ? run_->credit_deadline : Deadline{};
}

void ChipRun::expire_credit_deadline_for_test() {
    if (lane_ == nullptr || run_ == nullptr) return;
    std::lock_guard<std::mutex> lk(lane_->mu);
    run_->credit_deadline_set = true;
    run_->credit_deadline = Clock::now() - std::chrono::milliseconds(1);
}

void ChipRun::activate() {
    if (lane_ == nullptr || run_ == nullptr) throw std::runtime_error("empty ChipRun handle");
    lane_->validate_process();
    std::lock_guard<std::mutex> lk(lane_->mu);
    if (run_->owner == ChipRunOwner::Caller)
        throw std::logic_error("the caller owns submission and finalization of this run");
    if (run_->phase == ChipRunState::Phase::TERMINAL) {
        lane_->rethrow_run_error(run_);
        return;
    }
    lane_->require_reclamation_allowed();
    lane_->worker->validate_execution_context();
    run_->activated = true;
    lane_->launch_ready_prefix();
    // Activating a queued run is what launches it, and its launch is what lets the run behind it
    // be prepared — so this follows every activation, not only the front's.
    lane_->prepare_queued_successors();
}

void ChipRun::bind_peer_cancel(const int32_t *request) {
    if (lane_ == nullptr || run_ == nullptr || request == nullptr)
        throw std::runtime_error("invalid peer cancel binding");
    lane_->validate_process();
    std::lock_guard<std::mutex> lk(lane_->mu);
    // Eager successor preparation can finish with an error before submit returns its handle.
    if (run_->phase == ChipRunState::Phase::TERMINAL && !run_->crossed_launch_fence) lane_->rethrow_run_error(run_);
    if (run_->phase != ChipRunState::Phase::QUEUED && run_->phase != ChipRunState::Phase::PREPARED)
        throw std::runtime_error("peer cancellation must bind before launch");
    if (run_->peer_cancel_request != nullptr && run_->peer_cancel_request != request)
        throw std::runtime_error("peer cancellation already bound");
    if (run_->phase == ChipRunState::Phase::PREPARED) lane_->worker->bind_peer_cancel(run_->native_run, request);
    run_->peer_cancel_request = request;
}

void ChipRun::detach_peer_cancel() noexcept {
    if (lane_ == nullptr || run_ == nullptr) return;
    try {
        if (!lane_->in_current_process()) return;
        ChipWorker *worker = nullptr;
        ChipWorkerNativeRun token{};
        {
            std::lock_guard<std::mutex> lk(lane_->mu);
            if (run_->peer_cancel_request != nullptr) {
                const int32_t latched = __atomic_load_n(run_->peer_cancel_request, __ATOMIC_ACQUIRE);
                if (latched != 0) run_->inline_peer_cancel.request();
                run_->peer_cancel_request = &run_->inline_peer_cancel.requested;
            }
            if (lane_->worker != nullptr && !lane_->worker_detaching && run_->native_run.run_epoch != 0) {
                worker = lane_->worker;
                token = run_->native_run;
                ++lane_->active_unlocked_worker_ops;
            }
        }
        if (worker != nullptr) {
            ChipRunLaneState::UnlockedWorkerOpGuard op_guard{lane_.get()};
            worker->detach_peer_cancel(token);
        }
    } catch (...) {}
}

void ChipRun::abandon() {
    if (lane_ == nullptr || run_ == nullptr) throw std::runtime_error("empty ChipRun handle");
    lane_->validate_process();
    std::lock_guard<std::mutex> lk(lane_->mu);
    if (run_->owner == ChipRunOwner::Caller)
        throw std::logic_error("the caller owns submission and finalization of this run");
    if (run_->phase == ChipRunState::Phase::TERMINAL) return;
    lane_->require_reclamation_allowed();
    if (run_->phase == ChipRunState::Phase::LAUNCHED || run_->phase == ChipRunState::Phase::ENDED) {
        throw std::runtime_error("cannot abandon a launched ChipRun");
    }
    lane_->worker->validate_execution_context();
    auto it = std::find(lane_->fifo.begin(), lane_->fifo.end(), run_);
    if (it == lane_->fifo.end()) throw std::runtime_error("chip run lane lost an unlaunched run");
    if (run_->phase == ChipRunState::Phase::PREPARED) {
        bool finalized = true;
        try {
            lane_->worker->finalize_native_run(run_->native_run);
        } catch (...) {
            finalized = false;
            run_->error = std::current_exception();
            lane_->poison_with(run_, run_->error);
        }
        run_->native_context_destroyed = finalized;
        lane_->release_device_spans(run_, finalized);
    } else {
        const bool plan_released = lane_->release_run_plan(run_);
        run_->native_context_destroyed = plan_released;
        lane_->release_device_spans(run_, plan_released);
    }
    run_->phase = ChipRunState::Phase::TERMINAL;
    lane_->fifo.erase(it);
    if (run_->error != nullptr) std::rethrow_exception(run_->error);
}

bool ChipRun::launched() const {
    if (lane_ == nullptr || run_ == nullptr) throw std::runtime_error("empty ChipRun handle");
    lane_->validate_process();
    std::lock_guard<std::mutex> lk(lane_->mu);
    return run_->crossed_launch_fence;
}

bool ChipRun::execution_ended() const {
    if (lane_ == nullptr || run_ == nullptr) throw std::runtime_error("empty ChipRun handle");
    lane_->validate_process();
    std::lock_guard<std::mutex> lk(lane_->mu);
    return run_->phase == ChipRunState::Phase::ENDED;
}

bool ChipRun::lane_poisoned() const {
    if (lane_ == nullptr || run_ == nullptr) throw std::runtime_error("empty ChipRun handle");
    lane_->validate_process();
    std::lock_guard<std::mutex> lk(lane_->mu);
    return lane_->poison != nullptr;
}

bool ChipRun::error_finish_deferred() const {
    if (lane_ == nullptr || run_ == nullptr) throw std::runtime_error("empty ChipRun handle");
    lane_->validate_process();
    std::lock_guard<std::mutex> lk(lane_->mu);
    return run_->error_finish_deferred;
}

bool ChipRun::generic_observation_error() const {
    if (lane_ == nullptr || run_ == nullptr) throw std::runtime_error("empty ChipRun handle");
    lane_->validate_process();
    std::lock_guard<std::mutex> lk(lane_->mu);
    return run_->error_origin == ChipRunState::ErrorOrigin::GenericPoll;
}

bool ChipRun::retryable_cleanup_retained() const {
    if (lane_ == nullptr || run_ == nullptr) throw std::runtime_error("empty ChipRun handle");
    lane_->validate_process();
    std::lock_guard<std::mutex> lk(lane_->mu);
    return run_->error_finish_deferred || run_->retryable_finalize_retained ||
           (run_->phase == ChipRunState::Phase::TERMINAL && !run_->native_context_destroyed &&
            run_->native_run.run_epoch != 0);
}

bool ChipRun::owner_recovery_required() const {
    if (lane_ == nullptr || run_ == nullptr) throw std::runtime_error("empty ChipRun handle");
    lane_->validate_process();
    std::lock_guard<std::mutex> lk(lane_->mu);
    return !run_->native_context_destroyed || !run_->caller_last_use_proven;
}

void ChipRun::finalize_after_last_use() {
    if (!run_) return;
    lane_->validate_process();
    std::lock_guard<std::mutex> lock(lane_->mu);
    if (run_->owner != ChipRunOwner::Caller) throw std::logic_error("run has no caller-owned lifetime");
    if (run_->native_context_destroyed) return;
    if (lane_->closed || lane_->worker == nullptr) {
        if (run_->error != nullptr) lane_->rethrow_run_error(run_);
        if (lane_->poison != nullptr) lane_->rethrow_as_poisoned(lane_->poison);
        throw std::runtime_error("chip run lane is closed");
    }
    if (run_->native_run.run_epoch == 0) lane_->rethrow_run_error(run_);
    std::exception_ptr error;
    try {
        lane_->worker->finalize_native_run_impl(run_->native_run, nullptr, false, &run_->native_context_destroyed);
    } catch (...) {
        error = std::current_exception();
    }
    if (run_->native_context_destroyed) {
        lane_->release_device_spans(run_, true);
        run_->phase = ChipRunState::Phase::TERMINAL;
        lane_->erase_from_fifo(run_);
        lane_->resource_changed.notify_all();
    }
    if (error) std::rethrow_exception(error);
}

bool ChipRun::carrier_retired_for_submission() const {
    if (lane_ == nullptr || run_ == nullptr) return true;
    lane_->validate_process();
    std::lock_guard<std::mutex> lock(lane_->mu);
    return run_->native_context_destroyed;
}

ChipRunPreparationDisposition ChipRun::preparation_disposition() const {
    if (lane_ == nullptr || run_ == nullptr) throw std::runtime_error("empty ChipRun handle");
    lane_->validate_process();
    std::lock_guard<std::mutex> lk(lane_->mu);
    return run_->disposition;
}

ChipRunLane::ChipRunLane(ChipWorker &worker) :
    state_(std::make_shared<ChipRunLaneState>(worker)) {}

ChipRunLane::~ChipRunLane() {
    std::exception_ptr close_error;
    try {
        close();
    } catch (...) {
        close_error = std::current_exception();
    }
    if (state_ != nullptr && state_->in_current_process()) {
        bool has_live_runs = false;
        {
            std::lock_guard<std::mutex> lk(state_->mu);
            has_live_runs = !state_->closed || !state_->fifo.empty() || !state_->completed.empty();
        }
        if (has_live_runs) {
            if (close_error == nullptr) {
                close_error = std::make_exception_ptr(std::runtime_error("chip run lane destroyed while unclosed"));
            }
            detach_after_failed_teardown(close_error);
        } else {
            std::unique_lock<std::mutex> lk(state_->mu);
            state_->closed = true;
            state_->drain_unlocked_worker_ops_locked(lk);
            state_->worker = nullptr;
        }
    }
}

void ChipRunLane::set_verdict_probe_hook_for_test(std::function<void()> hook) {
    state_->validate_process();
    std::lock_guard<std::mutex> lk(state_->mu);
    state_->before_unlocked_verdict_probe_for_test = std::move(hook);
}

void ChipRunLane::set_parked_wait_hook_for_test(std::function<void()> hook) {
    state_->validate_process();
    std::lock_guard<std::mutex> lk(state_->mu);
    state_->before_park_for_test = std::move(hook);
}

void ChipRunLane::set_unlocked_worker_wait_hook_for_test(std::function<void()> hook) {
    state_->validate_process();
    std::lock_guard<std::mutex> lk(state_->mu);
    state_->before_unlocked_worker_wait_for_test = std::move(hook);
}

ChipRun ChipRunLane::submit(
    int32_t callable_id, const ChipStorageTaskArgs &args, const CallConfig &config, const PipelineSlotLease &lease,
    uint64_t run_id, uint64_t dispatch_id, volatile int32_t *accepted_state, int32_t accepted_value, bool activated,
    NativeRunProvenance provenance
) {
    state_->validate_process();
    std::lock_guard<std::mutex> lk(state_->mu);
    try {
        state_->require_usable();
    } catch (const ExecutionContextRefused &) {
        throw;
    } catch (const std::runtime_error &error) {
        throw RunPreparationRefused(error.what());
    }
    state_->require_eager_admission();
    if (lease.reserved != 0 || lease.generation == 0 || lease.slot_id >= state_->generations.size()) {
        throw RunPreparationRefused("chip run lane received an invalid pipeline lease");
    }
    if (lease.generation < state_->generations[lease.slot_id]) {
        throw RunPreparationRefused("chip run lane pipeline lease generation is stale");
    }
    for (const auto &candidate : state_->fifo) {
        // A parent run can dispatch multiple tasks to this endpoint. Its
        // dispatch ID identifies each task; the run ID groups those tasks.
        const bool has_dispatch_ids = dispatch_id != 0 && candidate->dispatch_id != 0;
        const bool duplicate =
            has_dispatch_ids ? candidate->dispatch_id == dispatch_id : run_id != 0 && candidate->run_id == run_id;
        if (duplicate) throw RunPreparationRefused("chip run lane received a duplicate run or dispatch identity");
        if (!ChipRunLaneState::external_only(*candidate) && candidate->lease.slot_id == lease.slot_id) {
            throw RunPreparationRefused("chip run lane pipeline slot is already occupied");
        }
    }
    if (state_->execution_size() >= state_->generations.size()) {
        throw RunPreparationRefused("chip run lane capacity exceeded before native preparation");
    }
    const auto executing_front = state_->execution_at(0);
    if (executing_front && executing_front->phase == ChipRunState::Phase::LAUNCHED &&
        dispatch_id < executing_front->dispatch_id) {
        throw RunPreparationRefused("chip run lane cannot reorder before an active dispatch");
    }
    auto run = std::make_shared<ChipRunState>();
    run->callable_id = callable_id;
    run->args = args;
    run->config = config;
    run->lease = lease;
    run->run_id = run_id;
    run->dispatch_id = dispatch_id;
    run->provenance = provenance;
    run->accepted_state = accepted_state;
    run->accepted_value = accepted_value;
    run->pipeline_leased = true;
    run->activated = activated;
    state_->generations[lease.slot_id] = lease.generation;
    auto position = std::upper_bound(
        state_->fifo.begin(), state_->fifo.end(), dispatch_id,
        [](uint64_t id, const std::shared_ptr<ChipRunState> &candidate) {
            return id < candidate->dispatch_id;
        }
    );
    state_->fifo.insert(position, run);

    try {
        // Inside the unwind, and before anything can prepare or launch: from admission on, the
        // caller's release of an address this run names is refused, and preparation — which is
        // what first hands those addresses to the device — is the next statement. Borrowing
        // allocates, so a failure here has to leave no queued entry behind.
        state_->borrow_device_spans(run);
        if (state_->execution_at(0) == run) {
            state_->launch_ready_prefix();
            state_->prepare_queued_successors();
        } else {
            state_->prepare_successor_if_eligible(run);
        }
    } catch (...) {
        run->error = std::current_exception();
        // Only what was acquired: this run threw while building its span list or taking its
        // borrow, so it established nothing and gives nothing back. The run ahead is untouched.
        //
        // `proven_done` is read from the launch fence rather than asserted: admission also runs
        // `launch_ready_prefix`, so a run that has already crossed it must not have its reference
        // dropped as if nothing could reach those bytes. Today nothing throws after that point —
        // `launch_ready_prefix` is noexcept — and this keeps the statement true by construction
        // rather than by that coincidence.
        const bool plan_released = state_->release_run_plan(run);
        const bool proven_done = plan_released && !run->crossed_launch_fence;
        if (proven_done && run->phase == ChipRunState::Phase::QUEUED) {
            run->native_context_destroyed = true;
        }
        state_->release_device_spans(run, proven_done);
        run->phase = ChipRunState::Phase::TERMINAL;
        auto it = std::find(state_->fifo.begin(), state_->fifo.end(), run);
        if (it != state_->fifo.end()) state_->fifo.erase(it);
    }
    return ChipRun(state_, std::move(run));
}

ChipRun ChipRunLane::submit(
    int32_t callable_id, const ChipStorageTaskArgs &args, const CallConfig &config, volatile int32_t *accepted_state,
    int32_t accepted_value, void *caller_stream, ChipRun *prepared_out, ChipRunOwner owner,
    std::shared_ptr<ChipRunCancelFlag> peer_cancel
) {
    state_->validate_process();
    std::unique_lock<std::mutex> lk(state_->mu);
    const bool caller_owned = owner == ChipRunOwner::Caller;
    try {
        state_->require_usable();
        if (caller_stream != nullptr) state_->worker->validate_caller_stream(caller_stream);
        if (state_->generations.empty()) throw std::runtime_error("chip run lane has no runtime slots");

        if (caller_owned && (!caller_stream || !prepared_out || state_->execution_size() != 0))
            throw RunPreparationRefused("caller-owned submission requires an available lane and a caller stream");
        state_->require_eager_admission();

        // Direct admission follows the runtime contract but keeps the lane as its
        // only authority. A run whose predecessor permits a native successor may queue behind it up to
        // the lane's capacity; otherwise admission drains the front and retains depth-one behavior.
        // In particular, the submit past that capacity waits here before a slot generation is
        // minted or native preparation begins.
        while (!caller_owned) {
            state_->require_eager_admission();
            const auto front = state_->execution_at(0);
            if (!front) break;
            const auto predecessor = state_->execution_back();
            const bool has_successor_capacity =
                state_->execution_size() < state_->generations.size() && state_->permits_native_successor(*predecessor);
            if (has_successor_capacity) break;
            const ChipRunLaneState::DrainOutcome drain_outcome = state_->drain_front(lk);
            if (drain_outcome == ChipRunLaneState::DrainOutcome::CreditBlocked) {
                // Retrying under this lock would spin: the capacity comes back on
                // a collector's writer, which this thread is holding the lane
                // against. Park outside it instead, bounded by that run's own
                // admission deadline, and re-attempt once credit moves.
                if (!state_->park_for_credit(lk, front, /*caller_budget_ms=*/-1)) {
                    state_->require_usable();
                    continue;
                }
            }
            state_->require_usable();
            state_->launch_ready_prefix();
        }
    } catch (const ExecutionContextRefused &) {
        throw;
    } catch (const RunPreparationRefused &) {
        throw;
    } catch (const std::runtime_error &err) {
        // Admission has not minted a slot or borrowed spans yet; classify
        // pre-admission failure or pending predecessor drain as an unsubmitted
        // preparation refusal so unused buffer borrows can still close.
        throw RunPreparationRefused(err.what());
    }

    uint32_t slot_id = 0;
    for (; slot_id < state_->generations.size(); ++slot_id) {
        const bool occupied = std::any_of(
            state_->fifo.begin(), state_->fifo.end(), [slot_id](const std::shared_ptr<ChipRunState> &candidate) {
                return !ChipRunLaneState::external_only(*candidate) && candidate->lease.slot_id == slot_id;
            }
        );
        if (!occupied) break;
    }
    if (slot_id == state_->generations.size()) {
        throw std::runtime_error("chip run lane has no free direct runtime slot after admission");
    }
    if (state_->direct_generation == std::numeric_limits<uint64_t>::max()) {
        throw std::overflow_error("chip run lane exhausted its direct generation space");
    }
    ++state_->direct_generation;

    auto run = std::make_shared<ChipRunState>();
    run->callable_id = callable_id;
    run->args = args;
    run->config = config;
    run->lease = PipelineSlotLease{slot_id, 0, state_->direct_generation};
    run->accepted_state = accepted_state;
    run->accepted_value = accepted_value;
    run->caller_stream = caller_stream;
    run->owner = owner;
    run->pipeline_leased = false;
    run->activated = true;
    run->owned_peer_cancel = std::move(peer_cancel);
    if (run->owned_peer_cancel) run->peer_cancel_request = &run->owned_peer_cancel->requested;
    state_->fifo.push_back(run);
    if (prepared_out != nullptr) *prepared_out = ChipRun(state_, run);
    try {
        state_->borrow_device_spans(run);
    } catch (...) {
        // This overload reports an admission failure by throwing, so the queued entry goes back
        // out and the caller sees its own error. The run ahead keeps its own borrow, and this
        // run's reference is discharged as proven-done only while it has not crossed the launch
        // fence — the same rule as the other overload's unwind.
        state_->release_device_spans(run, !run->crossed_launch_fence);
        run->native_context_destroyed = true;  // Preparation was never entered.
        run->phase = ChipRunState::Phase::TERMINAL;
        state_->fifo.pop_back();
        throw;
    }
    if (caller_owned) {
        try {
            state_->prepare(run);
        } catch (...) {
            state_->fail_prepare(run);
            state_->rethrow_run_error(run);
        }
        // The original run owns its epoch's buffer references through finalization.
        // A successful enqueue releases the slot, even before device execution.
        state_->worker->submit_native_run_to_caller(run->native_run, caller_stream);
        run->crossed_launch_fence = true;
        run->caller_references_live = false;
        run->device_spans_borrowed = false;
        run->phase = ChipRunState::Phase::CALLER_SUBMITTED;
        return ChipRun(state_, std::move(run));
    }
    if (state_->execution_at(0) == run) {
        state_->launch_ready_prefix();
    } else {
        state_->prepare_successor_if_eligible(run);
    }
    if (caller_stream != nullptr) {
        // Returning a prepared-only handle would let the caller enqueue its
        // consumer ahead of this run's exit wait. A declined join waits for
        // the predecessor here, before the caller can append any such work.
        std::exception_ptr wait_error;
        try {
            state_->launch_ready_prefix();
            while (run->phase != ChipRunState::Phase::LAUNCHED && run->phase != ChipRunState::Phase::TERMINAL) {
                const auto front = state_->execution_at(0);
                if (state_->drain_front(lk) == ChipRunLaneState::DrainOutcome::CreditBlocked && front != nullptr) {
                    // Same reason as the capacity loop above: nothing this thread
                    // can do under the lane mutex releases a collector's slot.
                    (void)state_->park_for_credit(lk, front, /*caller_budget_ms=*/-1);
                }
                if (state_->closed || state_->worker == nullptr) {
                    throw std::runtime_error("chip run lane is closed");
                }
                state_->launch_ready_prefix();
            }
        } catch (...) {
            wait_error = std::current_exception();
        }
        auto rethrow_pre_launch_error = [&](const std::exception_ptr &err) -> void {
            if (!run->crossed_launch_fence && run->native_context_destroyed) {
                try {
                    std::rethrow_exception(err);
                } catch (const RunPreparationRefused &) {
                    throw;
                } catch (const std::exception &ex) {
                    throw RunPreparationRefused(ex.what());
                } catch (...) {
                    throw RunPreparationRefused("predecessor run failed before caller-stream launch");
                }
            }
            std::rethrow_exception(err);
        };
        if (wait_error != nullptr) {
            if (!run->crossed_launch_fence &&
                (run->phase == ChipRunState::Phase::QUEUED || run->phase == ChipRunState::Phase::PREPARED)) {
                run->error = wait_error;
                state_->retire_unlaunched(run);
            }
            rethrow_pre_launch_error(wait_error);
        }
        if (run->error != nullptr) rethrow_pre_launch_error(run->error);
        else state_->rethrow_run_error(run);
        if (!run->crossed_launch_fence) throw std::runtime_error("caller-stream run did not reach launch");
    }
    return ChipRun(state_, std::move(run));
}

int32_t ChipRunLane::with_callable_addition(const std::function<int32_t()> &operation) {
    state_->validate_process();
    std::lock_guard<std::mutex> lock(state_->mu);
    if (state_->closed || state_->worker == nullptr) throw std::runtime_error("chip run lane is closed");
    state_->worker->validate_execution_context();
    return operation();
}

std::pair<int, bool> ChipRunLane::observe_framework_submissions() {
    state_->validate_process();
    std::lock_guard<std::mutex> lock(state_->mu);
    state_->require_reclamation_allowed();
    if (state_->worker == nullptr) throw std::runtime_error("chip run lane has no observation owner");
    return state_->observe_framework();
}

void ChipRunLane::drain() {
    state_->validate_process();
    std::unique_lock<std::mutex> lk(state_->mu);
    state_->require_reclamation_allowed();
    if (state_->worker != nullptr) state_->worker->validate_execution_context();
    if (std::any_of(state_->fifo.begin(), state_->fifo.end(), [](const auto &run) {
            return run->owner == ChipRunOwner::Caller;
        }))
        throw std::runtime_error("lane drain requires caller-owned runs to be finalized first");
    while (const auto front = state_->execution_at(0)) {
        if (state_->closed || state_->worker_detaching || state_->worker == nullptr) break;
        if (state_->drain_front(lk, true) == ChipRunLaneState::DrainOutcome::CreditBlocked) {
            // The run's own admission deadline bounds this: when it passes,
            // the next drain fails that run and the queue advances, so a drain
            // terminates even if credit never comes back. A park that declines
            // because the queue moved under it is progress and is retried;
            // one that declines with this run still at the front is the lane
            // going away, and there is nothing further to drain.
            if (!state_->park_for_credit(lk, front, /*caller_budget_ms=*/-1)) {
                if (state_->execution_at(0) == front) break;
            }
        }
    }
    while (!state_->completed.empty()) {
        const auto previous = state_->completed.front();
        if (!state_->wait_until_run_idle_for_locked_op(lk, previous)) {
            if (state_->closed || state_->worker_detaching || state_->worker == nullptr) break;
            continue;
        }
        if (state_->completed.empty() || state_->completed.front() != previous) continue;
        previous->error_finish_deferred = false;
        state_->finish(previous);
    }
    if (state_->poison != nullptr) std::rethrow_exception(state_->poison);
}

void ChipRunLane::close(bool report_run_error) {
    state_->validate_process();
    // Refusal before mutation. A close on the wrong device context is not a
    // close: it changes nothing and throws, and the worker it was called on is
    // still open afterwards. Cancelling first would have detached that open
    // worker's credit entries on the way to throwing, leaving a lane that can
    // never wait for capacity again and no record of why.
    //
    // Taken under the lane mutex so the worker pointer cannot be cleared
    // between the read and the call, and released again before the gate is
    // touched — `close_credit_gate` drains callers who need that mutex.
    {
        std::lock_guard<std::mutex> validate(state_->mu);
        state_->require_reclamation_allowed();
        if (state_->worker != nullptr) state_->worker->validate_execution_context();
        if (std::any_of(state_->fifo.begin(), state_->fifo.end(), [](const auto &run) {
                return run->owner == ChipRunOwner::Caller;
            }))
            throw std::runtime_error("lane close requires caller-owned runs to be finalized first");
    }

    // Now that the context is this one's: cancelling makes every parked
    // waiter's predicate true, and the drain below needs those waiters to
    // return in order to finish. The other order is the wait-owns-the-lease /
    // close-needs-the-lease cycle — a waiter parked for its whole budget would
    // hold a lease this close waits on while holding nothing it could take.
    // `close_credit_gate` is also what proves every credit call has left
    // before the targets are detached, so a later unload has no reader.
    //
    // Exactly one thread owns this; every other close joins it and returns
    // only once detaching is a fact.
    (void)close_credit_gate(state_->credit_gate);

    std::unique_lock<std::mutex> lk(state_->mu);
    if (state_->closed) {
        state_->drain_unlocked_worker_ops_locked(lk);
        if (report_run_error && state_->poison != nullptr) std::rethrow_exception(state_->poison);
        return;
    }
    state_->require_reclamation_allowed();
    state_->drain_unlocked_worker_ops_locked(lk);
    struct DetachingGuard {
        ChipRunLaneState *state;
        bool commit{false};
        ~DetachingGuard() noexcept {
            if (!commit) state->worker_detaching = false;
        }
    } detaching_guard{state_.get()};
    while (const auto front = state_->execution_at(0)) {
        if (state_->closed || state_->worker == nullptr) break;
        if (state_->drain_front(lk, true, true) == ChipRunLaneState::DrainOutcome::CreditBlocked) {
            // The gate was detached above, so no release can reach a waiter
            // any more and no amount of waiting will admit this run. Waiting
            // out its budget would be a spin against a signal nobody will
            // raise, so its deadline is brought to now and the next drain
            // fails it with its own credit reason — the same outcome, reached
            // without the wait.
            state_->expire_credit_deadline(front);
        }
    }
    while (!state_->completed.empty()) {
        const auto previous = state_->completed.front();
        if (!state_->wait_until_run_idle_for_locked_op(lk, previous, true)) {
            if (state_->closed || state_->worker == nullptr) break;
            continue;
        }
        if (state_->completed.empty() || state_->completed.front() != previous) continue;
        previous->error_finish_deferred = false;
        state_->finish(previous);
    }
    state_->closed = true;
    detaching_guard.commit = true;
    if (report_run_error && state_->poison != nullptr) std::rethrow_exception(state_->poison);
}

void ChipRunLane::detach_after_failed_teardown(std::exception_ptr error) noexcept {
    if (!state_->in_current_process()) return;
    std::unique_lock<std::mutex> lk(state_->mu);
    state_->closed = true;
    state_->drain_unlocked_worker_ops_locked(lk);
    if (error != nullptr) {
        state_->poison = error;
    }
    auto terminalize = [&](const auto &runs) {
        for (const auto &run : runs) {
            if (run->error == nullptr) run->error = error;
            if (run->poison_error == nullptr) run->poison_error = error;
            run->phase = ChipRunState::Phase::TERMINAL;
        }
    };
    terminalize(state_->fifo);
    terminalize(state_->completed);
    state_->worker = nullptr;
    state_->resource_changed.notify_all();
}

void ChipRunLane::stop_admission_for_close() {
    std::lock_guard<std::mutex> lk(state_->mu);
    if (std::any_of(state_->fifo.begin(), state_->fifo.end(), [](const auto &run) {
            return run->owner == ChipRunOwner::Caller;
        }))
        throw std::runtime_error("ChipWorker::finalize: caller-owned runs still require checked release");
    state_->admission_stopped = true;
    state_->abandon_unlaunched();
}

void ChipRunLane::stop_admission() noexcept {
    if (!state_->in_current_process()) return;
    std::lock_guard<std::mutex> lk(state_->mu);
    state_->admission_stopped = true;
    if (state_->retention_fenced) return;
    try {
        if (state_->worker != nullptr) state_->worker->validate_execution_context();
    } catch (...) {
        return;
    }
    state_->abandon_unlaunched();
}

void ChipRunLane::fence_admission() noexcept {
    if (!state_->in_current_process()) return;
    std::lock_guard<std::mutex> lock(state_->mu);
    state_->admission_stopped = true;
    state_->retention_fenced = true;
    state_->resource_changed.notify_all();
}

void ChipRunLane::release_terminal_fence() noexcept {
    if (!state_->in_current_process()) return;
    std::lock_guard<std::mutex> lock(state_->mu);
    state_->retention_fenced = false;
}

bool ChipRunLane::poisoned() const {
    state_->validate_process();
    std::lock_guard<std::mutex> lk(state_->mu);
    return state_->poison != nullptr;
}
