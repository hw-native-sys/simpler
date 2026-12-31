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
#include "native_call_arguments.h"
#include "credit_call_gate.h"

#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <exception>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "host/chip_swimlane_runs.h"
#include "common/host_span_attributes.h"
#include "common/strace.h"

static constexpr int bounded_wait_ms(int64_t milliseconds) noexcept {
    return static_cast<int>(std::clamp<int64_t>(milliseconds, 0, std::numeric_limits<int>::max()));
}

static_assert(bounded_wait_ms(-1) == 0);
static_assert(bounded_wait_ms(std::numeric_limits<int>::max() - 1) == std::numeric_limits<int>::max() - 1);
static_assert(bounded_wait_ms(int64_t{1} << 31) == std::numeric_limits<int>::max());
static_assert(bounded_wait_ms((int64_t{1} << 32) + 5) == std::numeric_limits<int>::max());

struct ChipRunState {
    enum class Phase : uint8_t { QUEUED, PREPARED, LAUNCHED, ENDED, CALLER_SUBMITTED, TERMINAL };

    explicit ChipRunState(ChipRunArgs submitted) :
        call(std::make_shared<NativeCallArguments>(std::move(submitted))) {}

    int32_t callable_id{0};
    const std::shared_ptr<NativeCallArguments> call;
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
    int32_t accepted_value{0};
    ChipWorkerNativeRun native_run{};
    void *caller_stream{nullptr};
    Phase phase{Phase::QUEUED};
    ChipRunPreparationDisposition disposition{ChipRunPreparationDisposition::VALIDATED_ONLY};
    bool pipeline_leased{true};
    bool prepare_at_front{false};
    bool held_enqueued{false};
    bool activated{false};
    bool crossed_launch_fence{false};
    bool depth_one_fallback{false};
    // Its prepare asked to wait: the device resources it needs are held by a
    // consumer this worker will finish, and its saved plan is what the next
    // attempt continues from. Unlike `depth_one_fallback` this is retried every
    // round, because what clears it is another run's retirement rather than
    // this run reaching the front. A run carrying it owns resources an
    // unprepared run does not, so every abandonment path gives them back.
    ChipWorkerNativeRun waiting_attempt;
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
    // A timed successor can record a poll failure but cannot join this run's streams.
    bool poll_cleanup_pending{false};
    bool observes_shared_streams{false};
    // Known allocations and communication views are retained. Direct eager Kernels
    // may additionally use external storage kept alive by the caller.
    bool join_storage_ready{false};
    uint64_t comm_generation{0};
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
    ChipRunOwner owner{ChipRunOwner::Lane};
    // A framework observer reads its release proof after dropping the lane.
    // A peer may already hold the lane in a blocking stream observation.
    enum class FrameworkRelease : uint8_t { Pending, Finalized, Transferred };
    std::atomic<FrameworkRelease> framework_release{FrameworkRelease::Pending};

    bool framework_transferred() const {
        return framework_release.load(std::memory_order_acquire) == FrameworkRelease::Transferred;
    }
    std::exception_ptr error;
    std::exception_ptr poison_error;

    // GO reuses the slot already granted to the held run.
    bool occupies_launch_slot() const {
        return phase == Phase::LAUNCHED || (phase == Phase::PREPARED && held_enqueued);
    }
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
        if (closed || closing) throw std::runtime_error("chip run lane is closed");
        if (admission_stopped) throw std::runtime_error("chip run lane has stopped admitting runs");
        if (poison != nullptr) rethrow_as_poisoned(poison);
        worker->validate_execution_context();
    }

    void require_attached(const std::shared_ptr<ChipRunState> &run) const {
        if (worker && !closed) return;
        rethrow_run_error(run);
        if (poison) rethrow_as_poisoned(poison);
        throw std::runtime_error("chip run lane is detached");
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
     * Prepared runs hand back their native preparation. If already enqueued
     * behind a gate, finalization cancels and drains them. Launched runs
     * retain device work and resources that only their own drain can retire.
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
            // A failed framework launch can still own device work. Keep it
            // with the lane until checked cleanup proves destruction.
            if (run->phase == ChipRunState::Phase::LAUNCHED ||
                (run->phase == ChipRunState::Phase::PREPARED && run->owner == ChipRunOwner::FrameworkObserver &&
                 run->error != nullptr)) {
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
     * An address-only backend can prepare even behind an untracked predecessor.
     * Eager Kernel device operands are consumed on the ordered device stream.
     */
    bool permits_native_successor(const ChipRunState &predecessor) const {
        if (!predecessor.occupies_launch_slot()) return false;
        const int mode = worker->native_prepare_mode();
        if (mode <= PTO_NATIVE_PREPARE_UNAVAILABLE) return false;
        return mode == PTO_NATIVE_PREPARE_DEVICE_ADDRESS_ONLY || joinable_shape(predecessor);
    }

    void prepare(const std::shared_ptr<ChipRunState> &run) {
        if (run->pipeline_leased && run->call->args.input_pack_offset && !run->call->program_inputs()) {
            // A dispatched run can arrive before its producers finish.
            // Preparation grants the same Host reads as native bind.
            const auto begin = STRACE_NOW_NS();
            worker->capture_program_inputs(run->callable_id, *run->call);
            if (SIMPLER_HOST_STRACE && unified_log_host_span_enabled()) {
                char attrs[SIMPLER_HOST_SPAN_ATTRIBUTES_CAPACITY];
                if (simpler::host_trace::format_attributes(
                        attrs, "run=", run->run_id, " disp=", run->dispatch_id, " copied=", run->call->copied_count,
                        " prefilled=", run->call->prefilled_count
                    )) {
                    STRACE_HOST_SPAN_AT_A("chip.run.capture_program_inputs", begin, STRACE_NOW_NS() - begin, 1, attrs);
                }
            }
        }
        run->native_run = worker->prepare_native_run_on_slot(
            run->callable_id, run->call, run->config, run->lease, run->run_id, run->dispatch_id, run->accepted_state,
            run->accepted_value, run->pipeline_leased, run->provenance, run->owner, &run->waiting_attempt
        );
        run->waiting_attempt = {};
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
     * The borrow covers every span the run may access, regardless of whether the run reads or writes it.
     * A direct eager Kernel validates the entire backing range, including offsets
     * and strides. Its external application addresses precede the mandatory domain views.
     */
    void borrow_device_spans(const std::shared_ptr<ChipRunState> &run, bool kernel_eager = false) {
        std::vector<ChipWorker::CallerDeviceSpan> spans;
        for (int32_t i = 0; i < run->call->args.count; ++i) {
            const auto tensor = run->call->args.tensors[i];
            if (!tensor.is_device_memory()) continue;
            const uint64_t bytes = kernel_eager ? tensor.buffer.size : tensor.nbytes();
            if (bytes == 0) continue;
            spans.push_back(ChipWorker::CallerDeviceSpan{tensor.buffer.addr, bytes});
        }
        const std::optional<size_t> application_count =
            kernel_eager ? std::optional<size_t>(spans.size()) : std::nullopt;
        run->comm_generation = worker->append_joined_comm_spans(spans);
        if (!spans.empty()) {
            run->join_storage_ready = worker->borrow_caller_device_spans(
                borrow_identity(*run), spans.data(), spans.size(), application_count
            );
            if (!run->join_storage_ready) run->comm_generation = 0;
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
        if (!run->waiting_attempt) return true;
        if (worker == nullptr) return true;
        int rc = 0;
        try {
            rc = worker->abort_run_plan(run->waiting_attempt);
            if (rc == 0) run->waiting_attempt = {};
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
        if (proven_done) {
            run->caller_last_use_proven = true;
            // A completed handle or exception can outlive the input snapshot.
            run->call->storage.reset();
        }
        if (run->caller_references_live) release_caller_references(run, proven_done);
        if (run->owner == ChipRunOwner::FrameworkObserver && run->native_context_destroyed &&
            run->caller_last_use_proven) {
            run->framework_release.store(ChipRunState::FrameworkRelease::Finalized, std::memory_order_release);
        }
    }

    void release_caller_references(const std::shared_ptr<ChipRunState> &run, bool proven_done) noexcept {
        worker->release_caller_device_borrow(borrow_identity(*run), !proven_done);
        try {
            if (SIMPLER_HOST_STRACE && unified_log_host_span_enabled()) {
                char attrs[SIMPLER_HOST_SPAN_ATTRIBUTES_CAPACITY];
                if (!simpler::host_trace::format_attributes(
                        attrs, "hk=i ctx=", worker->device_ctx_, " borrow=", borrow_identity(*run),
                        " gen=", run->lease.generation, " disp=", run->dispatch_id, " slot=", run->lease.slot_id,
                        " run=", run->run_id, " proof=", proven_done, " keep=", !proven_done
                    )) {
                    STRACE_HOST_SPAN_AT_A("chip.run.borrow_release.invalid", STRACE_NOW_NS(), 0, 1, "hk=i truncated=1");
                } else {
                    STRACE_HOST_SPAN_AT_A("chip.run.borrow_release", STRACE_NOW_NS(), 0, 1, attrs);
                }
            }
        } catch (...) {}
        run->caller_references_live = false;
        run->join_storage_ready = false;
    }

    void retire_execution(const std::shared_ptr<ChipRunState> &run, bool observing = false) {
        // Physical retirement returns execution capacity. The handle still owns its result.
        STRACE("chip.release_execution_credit");
        completed.push_back(run);
        release_device_spans(run, true);
        run->phase = ChipRunState::Phase::ENDED;
        const auto it = std::find(fifo.begin(), fifo.end(), run);
        if (it != fifo.end()) fifo.erase(it);
        if (run->owner == ChipRunOwner::Lane && run->observes_shared_streams &&
            (observing || run->observation_started)) {
            const auto next = execution_at(0);
            if (!next || !next->crossed_launch_fence) launch_observer = run;
        }
    }

    void wait_for_execution(const std::shared_ptr<ChipRunState> &run, bool observing = false) {
        worker->wait_native_run_completion(run->native_run);
        retire_execution(run, observing);
    }

    bool transfer_framework(const std::shared_ptr<ChipRunState> &run) {
        if (run->owner != ChipRunOwner::FrameworkObserver)
            throw std::logic_error("run has no framework observation owner");
        if (run->framework_transferred()) return true;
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
            const auto it = std::find(completed.begin(), completed.end(), run);
            if (it != completed.end()) completed.erase(it);
            // ENDED already establishes last use and releases the device spans.
            run->framework_release.store(ChipRunState::FrameworkRelease::Transferred, std::memory_order_release);
        }
        if (failure) {
            if (run->error == nullptr) run->error = failure;
            poison_with(run, run->error);
            std::rethrow_exception(run->error);
        }
        if (run->error != nullptr) std::rethrow_exception(run->error);
        return transferred && destroyed;
    }

    void finish(
        const std::shared_ptr<ChipRunState> &run, std::exception_ptr joined_failure = {},
        ChipWorker::FinalizeMode mode = ChipWorker::FinalizeMode::Caller
    ) noexcept {
        // A successful cleanup cannot clear a previously observed lane failure.
        const std::exception_ptr prior_poison = poison;
        if (prior_poison != nullptr && run->poison_error == nullptr) run->poison_error = prior_poison;
        auto record_finalize_error = [&](const std::exception_ptr &finalize_error) {
            // A plain poll only signalled that cleanup was needed. Prefer the
            // terminal device error, keeping independent lane failures intact.
            if (run->poll_cleanup_pending && !run->observation_started) {
                if (poison == run->error) poison = finalize_error;
                if (run->poison_error == run->error) run->poison_error = finalize_error;
                run->error = finalize_error;
            }
            if (run->error == nullptr) run->error = finalize_error;
        };
        bool finalized = true;
        bool no_submission_released = false;
        try {
            worker->finalize_native_run_impl(
                run->native_run, &no_submission_released, &run->native_context_destroyed, mode
            );
        } catch (const CoreSwimlaneCaptureFailed &) {
            record_finalize_error(std::current_exception());
        } catch (...) {
            finalized = no_submission_released;
            const std::exception_ptr finalize_error = std::current_exception();
            record_finalize_error(finalize_error);
            if (!finalized) poison_with(run, joined_failure != nullptr ? joined_failure : finalize_error);
            if (run->owner == ChipRunOwner::FrameworkObserver) {
                // The runtime can destroy the carrier and then return the
                // original launch error. Only an intact launch needs a retry.
                finalized = run->native_context_destroyed;
                if (!finalized && run->phase == ChipRunState::Phase::PREPARED &&
                    !worker->native_run_isolated(run->native_run))
                    return;
            }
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
        // A borrowed address stays live through the device drain and binding release.
        release_device_spans(run, finalized);
        run->phase = ChipRunState::Phase::TERMINAL;
        // By identity rather than from the front. Ordinarily the front is what
        // finishes first — the device executes the launched runs in order — but
        // a run that fails its own launch or is abandoned finishes wherever it
        // sits, and leaving it in the queue would make it the front of a FIFO
        // whose front is supposed to be the oldest live run.
        auto it = std::find(fifo.begin(), fifo.end(), run);
        if (it != fifo.end()) fifo.erase(it);
        const auto observed = std::find(completed.begin(), completed.end(), run);
        if (launch_observer == run) launch_observer.reset();
        if (observed != completed.end()) completed.erase(observed);
    }

    void retire_completed_front(bool allow_recovery) {
        // Both release paths can erase the front entry. Keep the run live through cleanup.
        const auto run = completed.front();
        if (run->owner != ChipRunOwner::FrameworkObserver) {
            finish(run);
            return;
        }
        try {
            if (transfer_framework(run)) return;
        } catch (...) {
            // An intact carrier stays at the front for a later transfer. A
            // destroyed one is already unlinked, so drain can finish its peers
            // before reporting the original poison.
            if (!allow_recovery) throw;
            if (!run->native_context_destroyed) {
                if (!worker->native_run_isolated(run->native_run)) throw;
                // Only owner teardown can reclaim unknown storage. Do not
                // publish a successful transfer or re-enter the native leaf.
                run->phase = ChipRunState::Phase::TERMINAL;
                completed.erase(completed.begin());
            }
            return;
        }
        throw std::runtime_error("framework transfer is busy");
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
        run->native_context_destroyed = inputs_released && plan_released;
        release_device_spans(run, inputs_released && plan_released);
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
            throw ChipRunCancelledBeforeLaunch("peer failed in the same run before launch");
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
                // A retained preparation already has its own failure and cleanup error.
                if (!run->error) run->error = poison;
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
        if ((!run->activated && !run->prepare_at_front) || run->phase == ChipRunState::Phase::LAUNCHED ||
            run->phase == ChipRunState::Phase::TERMINAL) {
            return;
        }
        if (cancel_before_launch(run)) return;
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
                return;
            } catch (...) {
                fail_prepare(run);
                return;
            }
        }
        if (!run->activated) return;
        // Read before the attempt, so a release landing between the two cannot
        // be missed by a waiter that parks on it.
        const uint64_t generation_before = credit_generation();
        try {
            if (cancel_before_launch(run)) return;
            if (launch_observer) return;
            if (run->held_enqueued) {
                worker->release_native_run_held(run->native_run);
            } else if (worker->launch_native_run(run->native_run, run->caller_stream, &run->observes_shared_streams) ==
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

    void retire_unlaunched(const std::shared_ptr<ChipRunState> &run, bool retry_on_close = false) noexcept {
        // PREPARED owns a carrier and bindings until finalize succeeds.
        // QUEUED may own a waiting plan but has no carrier.
        bool finalized = true;
        if (run->phase == ChipRunState::Phase::PREPARED) {
            try {
                worker->finalize_native_run_impl(run->native_run, nullptr, &run->native_context_destroyed);
            } catch (...) {
                // The admission failure is this run's first cause and is kept:
                // a cleanup that then failed is a second fact about the lane,
                // not a replacement for why the run never launched. It
                // poisons the lane on the existing terms, because an
                // un-retired carrier is exactly what a later run must not
                // prepare over.
                finalized = false;
                poison_with(run, std::current_exception());
                if (retry_on_close && !run->native_context_destroyed) {
                    // Keep the borrow until checked cleanup. The worker isolates unknown teardown.
                    run->activated = false;
                    run->credit_blocked = false;
                    return;
                }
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

    size_t enqueued_count() const {
        return static_cast<size_t>(std::count_if(fifo.begin(), fifo.end(), [](const auto &run) {
            return run->occupies_launch_slot();
        }));
    }

    static bool joinable_shape(const ChipRunState &run) {
        if (run.join_storage_ready) return true;
        for (int32_t i = 0; i < run.call->args.count; ++i) {
            if (run.call->args.tensors[i].is_device_memory()) return false;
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
     * Both must hold a complete, current communication resource snapshot.
     *
     * Every device diagnostic owner can hold two runs open: each stamps the
     * run that produced a record onto it, and each run's accounting is
     * published into a terminal bank its own identity reserved. What a pair
     * must still agree on is the *settings* — one shared word per owner that
     * the device latches once — and whether every enabled owner has capacity
     * for one more. `permits_joined_diagnostic_launch` decides the first here,
     * and asks the backend the second.
     */
    bool permits_joined_launch(const ChipRunState &predecessor, const ChipRunState &successor, size_t launched) const {
        if (!worker->supports_joined_native_launch()) return false;
        if (predecessor.phase != ChipRunState::Phase::LAUNCHED) return false;
        if (successor.phase != ChipRunState::Phase::PREPARED) return false;
        if (!successor.activated || successor.depth_one_fallback || successor.error != nullptr) return false;
        if (successor.joined_launch_declined || successor.held_enqueued) return false;
        if (!joinable_shape(predecessor) || !joinable_shape(successor)) return false;
        const auto comm_generation = worker->joined_comm_generation();
        if (comm_generation == 0 || predecessor.comm_generation != comm_generation ||
            successor.comm_generation != comm_generation)
            return false;
        if (predecessor.config.diagnostics_any() || successor.config.diagnostics_any()) {
            // The collector may have granted fewer epochs than the slot
            // directory. A refusal here can clear as the oldest run retires.
            if (launched >= worker->retained_epoch_limit_granted_) return false;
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
    bool permits_joined_diagnostic_launch(
        const ChipRunState &predecessor, const ChipRunState &successor, bool held_enqueue = false
    ) const {
        const CallConfig &pred = predecessor.config;
        const CallConfig &succ = successor.config;
        if (pred.enable_chip_swimlane != succ.enable_chip_swimlane) return false;
        if (pred.enable_core_swimlane != succ.enable_core_swimlane) return false;
        if (pred.enable_dump_args != succ.enable_dump_args) return false;
        if (pred.enable_pmu != succ.enable_pmu) return false;
        if (pred.enable_dep_gen != succ.enable_dep_gen) return false;
        if (pred.enable_scope_stats != succ.enable_scope_stats) return false;
        // The held enqueue entry checks native diagnostic admission even for a gated predecessor.
        return held_enqueue || worker->supports_joined_diagnostic_launch(successor.native_run, predecessor.native_run);
    }

    /**
     * Launch the front, then every activated run behind it that may follow it
     * onto the device. Every prepared run already owns a slot. A smaller
     * capacity report affects new leases only.
     *
     * The enqueued prefix consists of launched runs followed by any held
     * submissions. An ordinary join requires a launched predecessor, so
     * a pending gate also blocks ordinary launches behind it.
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
        size_t enqueued = enqueued_count();
        while (enqueued != 0) {
            const auto predecessor = execution_at(enqueued - 1);
            const auto successor = execution_at(enqueued);
            if (!predecessor || !successor) return;
            if (!permits_joined_launch(*predecessor, *successor, enqueued)) return;
            bool joined = false;
            const uint64_t generation_before = credit_generation();
            try {
                if (cancel_before_launch(successor)) return;
                joined = worker->launch_native_run_joined(
                    successor->native_run, predecessor->native_run, successor->caller_stream,
                    &successor->observes_shared_streams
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
            ++enqueued;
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

    bool progress(
        const std::shared_ptr<ChipRunState> &target, bool observation_requested = false,
        bool waiting_for_target = false, bool allow_predecessor_cleanup = true,
        const ChipRun::MailboxItem *mailbox = nullptr
    ) {
        if (target->owner == ChipRunOwner::FrameworkObserver && target->error != nullptr)
            std::rethrow_exception(target->error);
        if (target->phase == ChipRunState::Phase::TERMINAL || target->phase == ChipRunState::Phase::ENDED) return true;
        if (retention_fenced) return false;
        worker->validate_execution_context();
        const bool defer_cleanup = !waiting_for_target && !allow_predecessor_cleanup;
        if (target->poll_cleanup_pending) {
            if (defer_cleanup) return false;
            finish(target);
            launch_ready_prefix();
            return true;
        }
        const auto front = execution_at(0);
        if (!front) throw std::runtime_error("chip run lane lost a nonterminal execution");
        if (front != target) {
            // A nonblocking successor poll cannot take over deferred cleanup either.
            if (front->poll_cleanup_pending && !waiting_for_target) return false;
            (void)progress(
                front, observation_requested && target->crossed_launch_fence, false, allow_predecessor_cleanup
            );
            if (target->phase == ChipRunState::Phase::TERMINAL || target->phase == ChipRunState::Phase::ENDED)
                return true;
            if (execution_at(0) != target) return false;
        }

        launch_ready_prefix();
        // Mailbox progress never blocks on credit. Check the individual
        // deadline here so every caller observes a credit timeout.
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
        // The mailbox must publish launch even when a new kernel completes immediately.
        if (target->phase != ChipRunState::Phase::LAUNCHED || (mailbox && !mailbox->launch_published)) return false;

        target->observation_started = target->observation_started || observation_requested;
        try {
            const bool complete = target->observation_started ?
                                      worker->progress_native_run_observation(target->native_run) :
                                      worker->poll_native_run(target->native_run);
            if (!complete) return false;
        } catch (...) {
            const std::exception_ptr poll_error = std::current_exception();
            if (defer_cleanup && target->owner == ChipRunOwner::Lane) {
                // Keep the carrier and borrows live. Poison prevents later launches
                // until a direct observer, unbounded waiter or drain can finish it.
                if (target->error == nullptr) target->error = poll_error;
                poison_with(target, target->error);
                target->poll_cleanup_pending = true;
                return false;
            }
            // A STOP error is latched by the runner. Its finalizer can also
            // supply the device's committed orchestration diagnostic.
            if (target->observation_started && worker->program_event_status() <= 0) {
                // Observation failure is not a last-use proof. Preserve the runtime verdict through cleanup.
                if (target->error == nullptr) target->error = poll_error;
                poison_with(target, target->error);
                if (target->owner == ChipRunOwner::FrameworkObserver) std::rethrow_exception(target->error);
                finish(target);
                launch_ready_prefix();
                return true;
            }
            if (target->owner == ChipRunOwner::FrameworkObserver) {
                if (target->error == nullptr) target->error = poll_error;
                poison_with(target, target->error);
                std::rethrow_exception(target->error);
            }
            // A native error takes precedence over the poll error.
            finish(target);
            if (target->error == nullptr) target->error = poll_error;
            poison_with(target, target->error);
            launch_ready_prefix();
            return true;
        }
        retire_execution(target, waiting_for_target);
        // Validate the original call before launching a replacement. Its
        // completed events and retained SDK status are independent of successors.
        if (mailbox && worker->program_event_status() >= 0) finish(target, {}, ChipWorker::FinalizeMode::ExplicitWait);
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
    enum class DrainOutcome : int { Progressed, CreditBlocked };

    DrainOutcome drain_front(bool observe = false) {
        if (launch_observer) {
            finish(launch_observer);
            return DrainOutcome::Progressed;
        }
        const auto run = execution_at(0);
        if (!run) return DrainOutcome::Progressed;
        if (run->poll_cleanup_pending) {
            finish(run);
            return DrainOutcome::Progressed;
        }
        if (run->owner == ChipRunOwner::FrameworkObserver && run->error != nullptr) {
            if (!observe) std::rethrow_exception(run->error);
            // Failed launches still need checked rollback. A published launch
            // only needs its own completion proof, even after a failed poll.
            if (run->phase != ChipRunState::Phase::LAUNCHED) {
                finish(run);
                if (run->phase != ChipRunState::Phase::TERMINAL) std::rethrow_exception(run->error);
                return DrainOutcome::Progressed;
            }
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
        // Close can win the mutex after the submitter parks. If its drain
        // cannot launch either, roll back with the same proof as submit.
        if (closing && run->caller_stream && run->phase == ChipRunState::Phase::PREPARED && run->credit_blocked &&
            !run->error) {
            run->error = std::make_exception_ptr(RunPreparationRefused("chip run lane is closing"));
            retire_unlaunched(run, /*retry_on_close=*/true);
            return DrainOutcome::Progressed;
        }
        // Its own deadline may already have passed, in which case the run
        // fails here rather than being reported as blocked forever.
        if (fail_if_credit_deadline_passed(run)) return DrainOutcome::Progressed;
        if (run->phase == ChipRunState::Phase::PREPARED && (!run->activated || poison != nullptr)) {
            if (poison != nullptr && run->error == nullptr) {
                run->error = poison;
                run->poison_error = poison;
            }
            finish(run);
            return DrainOutcome::Progressed;
        }
        if (run->phase == ChipRunState::Phase::LAUNCHED) {
            try {
                wait_for_execution(run);
            } catch (...) {
                if (run->error == nullptr) run->error = std::current_exception();
                poison_with(run, run->error);
                if (run->owner == ChipRunOwner::FrameworkObserver) std::rethrow_exception(run->error);
                finish(run);
            }
            return DrainOutcome::Progressed;
        }
        if (run->waiting_attempt && !completed.empty()) {
            // Workspace pressure may require an older call's finalization.
            // Poll and progress never take this path.
            retire_completed_front(/*allow_recovery=*/observe);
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

    // A native observer may hold the lane indefinitely. Permit one immediate
    // attempt for a zero timeout, then check the deadline before every retry.
    static bool acquire_until(std::unique_lock<std::mutex> &lk, ChipRun::Deadline deadline) {
        if (deadline == ChipRun::Deadline::max()) {
            lk.lock();
            return true;
        }
        do {
            if (lk.try_lock()) return true;
        } while (ChipRun::Clock::now() < deadline);
        return false;
    }

    /**
     * Park until diagnostic credit moves, with this lane's mutex released.
     *
     * `lk` owns this lane's mutex on entry and reacquires it unless the caller times out. In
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
     *         front it was waiting as, or the caller timed out while relocking.
     */
    bool park_for_credit(
        std::unique_lock<std::mutex> &lk, const std::shared_ptr<ChipRunState> &run,
        ChipRun::Deadline deadline = ChipRun::Deadline::max()
    ) {
        const uint64_t seen = run->credit_blocked_generation;
        int budget = credit_wait_budget_ms(run);
        if (deadline != ChipRun::Deadline::max()) {
            const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - ChipRun::Clock::now());
            const int caller_budget = bounded_wait_ms(left.count());
            if (caller_budget == 0) return false;
            budget = std::min(budget, caller_budget);
        }

        lk.unlock();
        const bool waited = wait_for_credit(seen, budget);
        if (deadline != ChipRun::Deadline::max() && ChipRun::Clock::now() >= deadline) return false;
        if (!acquire_until(lk, deadline)) return false;

        // Re-read every decision input: the lane could have been closed,
        // poisoned or drained while this thread held nothing.
        if (closed || admission_stopped || poison != nullptr || worker == nullptr) return false;
        if (run->phase == ChipRunState::Phase::TERMINAL || execution_at(0) != run) return false;
        if (!waited && run->credit_blocked && run->phase == ChipRunState::Phase::PREPARED) expire_credit_deadline(run);
        return true;
    }

    int credit_wait_budget_ms(const std::shared_ptr<ChipRunState> &run) const noexcept {
        if (!run->credit_deadline_set) return simpler::dfx::runs::kCreditWaitBudgetMs;
        const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(
                              run->credit_deadline - std::chrono::steady_clock::now()
        )
                              .count();
        return bounded_wait_ms(left);
    }

    // Block on the device for the launched front, for waiters with no deadline
    // to bound them. The front is the oldest launched run, and the device
    // executes the launched runs in queue order, so its completion is the next
    // event that lets any waiter in the FIFO advance. Re-polling instead would
    // hold a core for the whole run — the case codestyle rule 5 sends to a
    // wakeup primitive rather than a busy loop. Reports whether it actually
    // blocked, so a caller that cannot be unblocked this way does not spin on
    // it.
    bool block_on_front(const std::shared_ptr<ChipRunState> &observer = nullptr) {
        const auto front = execution_at(0);
        if (!front) return false;
        if (front->waiting_attempt && !completed.empty()) {
            retire_completed_front(/*allow_recovery=*/false);
            return true;
        }
        if (front->phase != ChipRunState::Phase::LAUNCHED) return false;
        try {
            wait_for_execution(front, front == observer);
        } catch (...) {
            const std::exception_ptr wait_error = std::current_exception();
            if (front->error == nullptr) front->error = wait_error;
            poison_with(front, front->error);
            if (front->owner == ChipRunOwner::FrameworkObserver) std::rethrow_exception(front->error);
            finish(front);
        }
        launch_ready_prefix();
        return true;
    }

    // Immutable across fork; read before mu or the mutable worker pointer.
    const pid_t process_id{getpid()};
    ChipWorker *worker;
    mutable std::mutex mu;
    std::condition_variable resource_changed;
    std::deque<std::shared_ptr<ChipRunState>> fifo;
    std::vector<std::shared_ptr<ChipRunState>> completed;
    // The observed run that retired the last active execution owns the idle streams until finish().
    std::shared_ptr<ChipRunState> launch_observer;
    std::vector<uint64_t> generations;
    uint64_t direct_generation{0};
    std::exception_ptr poison;
    bool closing{false};
    bool closed{false};
    // Set when a caller has established that nothing further may reach the
    // device. Distinct from `poison`, which says a run failed: this says the
    // lane must not launch, while the runs already launched keep their own
    // outcomes and their own drains.
    bool admission_stopped{false};
    bool retention_fenced{false};
};

ChipRun::ChipRun(std::shared_ptr<ChipRunLaneState> lane, std::shared_ptr<ChipRunState> run) :
    lane_(std::move(lane)),
    run_(std::move(run)) {}

void ChipRun::progress_mailbox(std::vector<MailboxItem> &batch) {
    if (batch.empty()) return;
    const auto &lane = batch.front().handle.lane_;
    if (!lane) throw std::runtime_error("empty ChipRun handle");
    lane->validate_process();
    std::lock_guard<std::mutex> lock(lane->mu);
    size_t observe_through = 0;
    for (size_t i = 0; i < batch.size(); ++i) {
        const auto &item = batch[i];
        const auto &run = item.handle.run_;
        if (item.handle.lane_ != lane || !run || run->owner != ChipRunOwner::Lane)
            throw std::logic_error("mailbox progress requires one chip lane");
        // A launched successor can request observation of the executing
        // prefix. An unlaunched successor cannot start its predecessor's wait.
        if (item.observation_requested && run->phase == ChipRunState::Phase::LAUNCHED) observe_through = i + 1;
    }
    auto front = lane->execution_at(0);
    for (size_t i = 0; front && i < batch.size(); ++i) {
        const auto &item = batch[i];
        if (item.handle.run_ != front) continue;
        const bool observe = item.observation_requested || i < observe_through;
        if (front->poll_cleanup_pending && !observe) break;
        if (!lane->progress(front, observe, false, true, &item)) break;
        if (lane->poison) break;
        front = lane->execution_at(0);
    }
    for (auto &item : batch) {
        const auto &run = *item.handle.run_;
        item.native_prepared = run.disposition == ChipRunPreparationDisposition::NATIVE_PREPARED;
        item.launched = run.crossed_launch_fence;
        item.ended = run.phase == ChipRunState::Phase::ENDED;
        item.terminal = run.phase == ChipRunState::Phase::TERMINAL;
        item.completed_capacity.reset();
        if (item.terminal && item.launched && !run.error && !lane->closed && lane->worker->program_event_status() == 0)
            item.completed_capacity = lane->worker->admissible_run_resource_sets();
    }
}

bool ChipRun::done() {
    if (lane_ == nullptr || run_ == nullptr) throw std::runtime_error("empty ChipRun handle");
    lane_->validate_process();
    std::unique_lock<std::mutex> lk(lane_->mu, std::try_to_lock);
    if (!lk.owns_lock()) return false;
    if (run_->owner == ChipRunOwner::Caller) return run_->native_context_destroyed && run_->caller_last_use_proven;
    // A failed poll does not prove last use. Only a waiter or an explicit
    // observer may enter the blocking cleanup that a successor deferred.
    if (run_->poll_cleanup_pending) return run_->phase == ChipRunState::Phase::TERMINAL;
    return lane_->progress(run_);
}

bool ChipRun::progress_observation() {
    if (!lane_ || !run_) throw std::runtime_error("empty ChipRun handle");
    lane_->validate_process();
    std::lock_guard<std::mutex> lock(lane_->mu);
    if (run_->owner != ChipRunOwner::Lane) throw std::logic_error("cooperative observation requires lane ownership");
    return lane_->progress(run_, /*observation_requested=*/true);
}

bool ChipRun::retire_framework(bool wait_for_own_completion, Deadline deadline) {
    if (!lane_ || !run_) throw std::runtime_error("empty ChipRun handle");
    lane_->validate_process();
    if (!wait_for_own_completion) deadline = Clock::now();
    const bool unbounded = deadline == Deadline::max();
    while (true) {
        {
            std::unique_lock lock(lane_->mu, std::defer_lock);
            if (!lane_->acquire_until(lock, deadline)) return false;
            if (run_->owner != ChipRunOwner::FrameworkObserver)
                throw std::logic_error("run has no framework observation owner");
            if (run_->framework_transferred()) return true;
            lane_->require_reclamation_allowed();
            lane_->require_attached(run_);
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
            if (lane_->progress(
                    run_, /*observation_requested=*/false, /*waiting_for_target=*/false,
                    /*allow_predecessor_cleanup=*/unbounded
                ))
                return lane_->transfer_framework(run_);
            if (!wait_for_own_completion) return false;
            if (run_->phase != ChipRunState::Phase::LAUNCHED)
                throw std::runtime_error("framework run has not published its launch");
            // A finite caller budget must not enter the platform's blocking
            // completion wait, whose timeout belongs to the runtime instead.
            if (unbounded) {
                try {
                    lane_->wait_for_execution(run_);
                } catch (...) {
                    run_->error = std::current_exception();
                    lane_->poison_with(run_, run_->error);
                    throw;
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
    return run_->framework_transferred();
}

bool ChipRun::wait_until(Deadline deadline) {
    if (lane_ == nullptr || run_ == nullptr) throw std::runtime_error("empty ChipRun handle");
    lane_->validate_process();
    const bool unbounded = deadline == Deadline::max();
    {
        std::unique_lock lock(lane_->mu, std::defer_lock);
        if (!lane_->acquire_until(lock, deadline)) return false;
        if (lane_->retention_fenced && run_->phase == ChipRunState::Phase::TERMINAL) {
            lane_->rethrow_run_error(run_);
            return true;
        }
        lane_->require_reclamation_allowed();
        if (run_->owner == ChipRunOwner::Caller) {
            const auto released = [&] {
                return run_->native_context_destroyed && run_->caller_last_use_proven;
            };
            const auto ready = [&] {
                return released() || lane_->closed || lane_->retention_fenced;
            };
            bool complete = true;
            if (deadline == Deadline::max()) lane_->resource_changed.wait(lock, ready);
            else complete = lane_->resource_changed.wait_until(lock, deadline, ready);
            lane_->require_reclamation_allowed();
            if (complete && !released()) lane_->require_attached(run_);
            if (complete) lane_->rethrow_run_error(run_);
            return complete;
        }
    }
    while (true) {
        {
            std::unique_lock lk(lane_->mu, std::defer_lock);
            if (!lane_->acquire_until(lk, deadline)) return false;
            lane_->require_reclamation_allowed();
            if (run_->framework_transferred()) {
                lane_->rethrow_run_error(run_);
                return true;
            }
            if (run_->owner == ChipRunOwner::FrameworkObserver && run_->error != nullptr &&
                !run_->native_context_destroyed && !lane_->closed) {
                // Only an explicit observer may retry known-intact carrier
                // cleanup after a private transfer/poll failure. Admission
                // keeps refusing it; unknown native teardown stays isolated.
                lane_->worker->validate_execution_context();
                lane_->finish(run_);
                lane_->rethrow_run_error(run_);
                return true;
            }
            if (lane_->progress(
                    run_, /*observation_requested=*/false, /*waiting_for_target=*/true,
                    /*allow_predecessor_cleanup=*/unbounded
                )) {
                if (run_->phase == ChipRunState::Phase::ENDED) {
                    // Observation still uses the original execution context. A refusal
                    // leaves the completed run intact for a later waiter.
                    lane_->worker->validate_execution_context();
                    lane_->finish(run_, {}, ChipWorker::FinalizeMode::ExplicitWait);
                    lane_->launch_ready_prefix();
                    lane_->prepare_queued_successors();
                }
                lane_->rethrow_run_error(run_);
                return true;
            }
            if (unbounded && lane_->launch_observer && !run_->crossed_launch_fence) {
                lane_->finish(lane_->launch_observer);
                continue;
            }
            // An unbounded waiter has no deadline to end its loop, so polling
            // here would spin for the whole run. Block on the device instead;
            // if nothing is blockable yet the poll loop below still applies.
            if (unbounded && lane_->block_on_front(run_)) continue;
            // A declined diagnostic join can leave credit_blocked set while
            // the predecessor still owns the streams. Only an ordinary
            // launch attempt at the front can establish a credit wait.
            // Check eligibility and compute both budgets without dropping the lane in between.
            if (const auto front = lane_->execution_at(0); front && !lane_->launch_observer && front->credit_blocked &&
                                                           front->phase == ChipRunState::Phase::PREPARED) {
                (void)lane_->park_for_credit(lk, front, deadline);
                if (!lk.owns_lock()) return false;
            }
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

void ChipRun::prepare_front() {
    if (lane_ == nullptr || run_ == nullptr) throw std::runtime_error("empty ChipRun handle");
    lane_->validate_process();
    std::lock_guard<std::mutex> lk(lane_->mu);
    if (run_->owner == ChipRunOwner::Caller)
        throw std::logic_error("the caller owns submission and finalization of this run");
    if (run_->phase == ChipRunState::Phase::TERMINAL || run_->framework_transferred()) {
        lane_->rethrow_run_error(run_);
        return;
    }
    lane_->require_reclamation_allowed();
    lane_->worker->validate_execution_context();
    run_->prepare_at_front = true;
    lane_->launch_front();
    lane_->prepare_queued_successors();
    if (run_->phase == ChipRunState::Phase::TERMINAL) {
        lane_->rethrow_run_error(run_);
    }
}

bool ChipRun::enqueue_held() {
    if (lane_ == nullptr || run_ == nullptr) throw std::runtime_error("empty ChipRun handle");
    lane_->validate_process();
    std::lock_guard<std::mutex> lk(lane_->mu);
    lane_->require_usable();
    lane_->require_reclamation_allowed();
    if (!run_->pipeline_leased || run_->phase != ChipRunState::Phase::PREPARED) return false;
    if (run_->held_enqueued) return true;
    if (run_->owner != ChipRunOwner::Lane || run_->activated || !run_->prepare_at_front ||
        run_->caller_stream != nullptr || run_->config.enable_dump_args != 0 || run_->config.enable_pmu != 0 ||
        run_->config.enable_scope_stats != 0 || run_->config.enable_dep_gen != 0 || run_->error != nullptr ||
        run_->depth_one_fallback || run_->config.enable_core_swimlane != 0 || !lane_->joinable_shape(*run_) ||
        (run_->config.diagnostics_any() && lane_->enqueued_count() >= lane_->worker->retained_epoch_limit_granted_) ||
        !lane_->worker->supports_execution_gate())
        return false;
    if (lane_->cancel_before_launch(run_)) lane_->rethrow_run_error(run_);
    const auto generation = lane_->worker->joined_comm_generation();
    if (generation == 0 || generation != run_->comm_generation) return false;
    const auto predecessor = lane_->execution_predecessor(run_);
    // A queued intermediate run owns the next execution position. Giving this
    // run the claim tail before that intermediate launches would deadlock it.
    if (predecessor != nullptr && (!predecessor->occupies_launch_slot() || !lane_->joinable_shape(*predecessor) ||
                                   predecessor->comm_generation == 0))
        return false;
    if (predecessor != nullptr && (predecessor->config.diagnostics_any() || run_->config.diagnostics_any()) &&
        !lane_->permits_joined_diagnostic_launch(*predecessor, *run_, true))
        return false;
    const uint64_t credit_before = lane_->credit_generation();
    if (run_->credit_blocked && run_->credit_blocked_generation == credit_before) return false;
    try {
        bool credit_full = false;
        run_->held_enqueued = lane_->worker->enqueue_native_run_held(
            run_->native_run, predecessor != nullptr ? &predecessor->native_run : nullptr, credit_full
        );
        if (credit_full) lane_->note_credit_blocked(run_, credit_before, /*at_front=*/false);
        else run_->credit_blocked = false;
    } catch (...) {
        lane_->fail_launch(run_);
        lane_->rethrow_run_error(run_);
    }
    if (run_->held_enqueued) lane_->prepare_queued_successors();
    return run_->held_enqueued;
}

void ChipRun::activate() {
    if (lane_ == nullptr || run_ == nullptr) throw std::runtime_error("empty ChipRun handle");
    lane_->validate_process();
    std::lock_guard<std::mutex> lk(lane_->mu);
    if (run_->owner == ChipRunOwner::Caller)
        throw std::logic_error("the caller owns submission and finalization of this run");
    if (run_->phase == ChipRunState::Phase::TERMINAL || run_->framework_transferred()) {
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

uint64_t ChipRun::runtime_buffer_addr() const {
    if (lane_ == nullptr || run_ == nullptr) return 0;
    lane_->validate_process();
    std::unique_lock<std::mutex> lk(lane_->mu, std::try_to_lock);
    if (!lk.owns_lock() || lane_->closed || lane_->worker == nullptr) return 0;
    return lane_->worker->runtime_buffer_addr(run_->native_run);
}

bool ChipRun::lane_poisoned() const {
    if (lane_ == nullptr || run_ == nullptr) throw std::runtime_error("empty ChipRun handle");
    lane_->validate_process();
    std::lock_guard<std::mutex> lk(lane_->mu);
    return lane_->poison != nullptr;
}

bool ChipRun::owner_recovery_required() const {
    if (lane_ == nullptr || run_ == nullptr) throw std::runtime_error("empty ChipRun handle");
    lane_->validate_process();
    if (run_->owner == ChipRunOwner::FrameworkObserver)
        return run_->framework_release.load(std::memory_order_acquire) == ChipRunState::FrameworkRelease::Pending;
    std::lock_guard<std::mutex> lk(lane_->mu);
    return !run_->native_context_destroyed || !run_->caller_last_use_proven;
}

void ChipRun::finalize_after_last_use() {
    if (!run_) return;
    lane_->validate_process();
    std::lock_guard<std::mutex> lock(lane_->mu);
    if (run_->owner != ChipRunOwner::Caller) throw std::logic_error("run has no caller-owned lifetime");
    if (run_->native_context_destroyed) return;
    lane_->require_attached(run_);
    if (!run_->native_run) lane_->rethrow_run_error(run_);
    std::exception_ptr error;
    try {
        lane_->worker->finalize_native_run_impl(run_->native_run, nullptr, &run_->native_context_destroyed);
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
    if (!state_->in_current_process()) return;
    std::exception_ptr failure;
    try {
        close(false);
    } catch (...) {
        failure = std::current_exception();
        (void)close_credit_gate(state_->credit_gate);
    }
    detach_after_failed_teardown(failure);
}

ChipRun ChipRunLane::submit(
    int32_t callable_id, ChipArgsView args, const CallConfig &config, const PipelineSlotLease &lease, uint64_t run_id,
    uint64_t dispatch_id, volatile int32_t *accepted_state, int32_t accepted_value, bool activated,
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
        if (candidate->occupies_launch_slot() && dispatch_id < candidate->dispatch_id) {
            throw RunPreparationRefused("chip run lane cannot reorder before an enqueued dispatch");
        }
        if (!ChipRunLaneState::external_only(*candidate) && candidate->lease.slot_id == lease.slot_id) {
            throw RunPreparationRefused("chip run lane pipeline slot is already occupied");
        }
    }
    if (state_->execution_size() >= state_->generations.size()) {
        throw RunPreparationRefused("chip run lane capacity exceeded before native preparation");
    }
    std::shared_ptr<ChipRunState> run;
    try {
        run = std::make_shared<ChipRunState>(state_->worker->snapshot_args(args));
        run->callable_id = callable_id;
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
    } catch (const std::bad_alloc &) {
        // FIFO insertion has the strong exception guarantee. Only this pre-borrow refusal
        // permits the submitting child to retire Host uses without a returned run handle.
        throw UnadmittedAllocationError{};
    }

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
    int32_t callable_id, ChipArgsView args, const CallConfig &config, volatile int32_t *accepted_state,
    int32_t accepted_value, void *caller_stream, ChipRun *prepared_out, ChipRunOwner owner,
    std::shared_ptr<ChipRunCancelFlag> peer_cancel, bool defer_launch, uint64_t dispatch_id
) {
    state_->validate_process();
    std::unique_lock<std::mutex> lk(state_->mu);
    state_->require_usable();
    if (caller_stream != nullptr) state_->worker->validate_caller_stream(caller_stream);
    if (state_->generations.empty()) throw std::runtime_error("chip run lane has no runtime slots");

    const bool caller_owned = owner == ChipRunOwner::Caller;
    if (caller_owned && (!caller_stream || !prepared_out || state_->execution_size() != 0))
        throw RunPreparationRefused("caller-owned submission requires an available lane and a caller stream");

    // HOST preparation can already have written a control tensor. Diagnostic
    // transitions also need the previous collector settings to retire first.
    const bool kernel_eager = !caller_owned && caller_stream && state_->worker->is_device_kernel(args, config);
    const auto predecessor = kernel_eager ? state_->execution_back() : nullptr;
    const bool refuse_pressure = kernel_eager && !(predecessor && predecessor->config.diagnostics_any());
    const auto drain_for_submit = [&](const std::shared_ptr<ChipRunState> &pending) {
        if (!caller_stream) return state_->drain_front();

        // Framework observers throw from drain. Lane-owned predecessors record
        // the same failure on the lane and return after their own cleanup.
        std::exception_ptr error;
        try {
            if (pending && state_->closing) throw RunPreparationRefused("chip run lane is closing");
            if (refuse_pressure) {
                // Reclaim a completed predecessor, but leave waits and failure
                // cleanup to its observer. Never poll our own unlaunched attempt.
                const auto front = state_->execution_at(0);
                // A queued attempt may have a saved Host plan. Don't drive another
                // prepare through progress() while that plan is waiting for space.
                if ((!pending || pending->phase == ChipRunState::Phase::PREPARED) && front &&
                    front->phase == ChipRunState::Phase::LAUNCHED &&
                    state_->progress(front, false, false, /*allow_predecessor_cleanup=*/false))
                    return ChipRunLaneState::DrainOutcome::Progressed;
                if (state_->poison) std::rethrow_exception(state_->poison);
                throw RunPreparationRefused("Kernel cannot enqueue now. Wait for outstanding work before retrying.");
            }
            const auto outcome = state_->drain_front();
            if (!state_->poison) return outcome;
            error = state_->poison;
        } catch (...) {
            error = std::current_exception();
        }

        if (pending) {
            // The drain can join this submission before waiting on its predecessor.
            if (pending->error) state_->rethrow_run_error(pending);
            if (pending->crossed_launch_fence) return ChipRunLaneState::DrainOutcome::Progressed;
            if (pending->phase != ChipRunState::Phase::QUEUED && pending->phase != ChipRunState::Phase::PREPARED)
                std::rethrow_exception(error);
            pending->error = error;
            state_->retire_unlaunched(pending, /*retry_on_close=*/true);
            if (!pending->native_context_destroyed || pending->poison_error) state_->rethrow_run_error(pending);
        }
        try {
            std::rethrow_exception(error);
        } catch (const ExecutionContextRefused &) {
            throw;
        } catch (const std::exception &e) {
            throw RunPreparationRefused(e.what());
        } catch (...) {
            throw RunPreparationRefused("predecessor failed before caller-stream launch");
        }
    };

    // Direct submission can try the next free identity immediately. Prepare
    // checks actual workspace demand, including reuse and any required wait.
    // A parked prepare keeps its slot and prevents another successor passing it.
    const size_t slot_count = state_->generations.size();
    for (;;) {
        state_->require_eager_admission();
        const auto front = state_->execution_at(0);
        if (!front) break;
        if (state_->execution_size() < slot_count && state_->permits_native_successor(*state_->execution_back())) break;
        if (defer_launch) throw RunPreparationRefused("no native successor capacity");
        if (drain_for_submit(nullptr) == ChipRunLaneState::DrainOutcome::CreditBlocked) {
            // Retrying under this lock would spin: the capacity comes back on
            // a collector's writer, which this thread is holding the lane
            // against. Park outside it instead, bounded by that run's own
            // admission deadline, and re-attempt once credit moves.
            if (!state_->park_for_credit(lk, front)) {
                state_->require_usable();
                continue;
            }
        }
        state_->require_usable();
        state_->launch_ready_prefix();
    }

    uint32_t slot_id = 0;
    for (; slot_id < slot_count; ++slot_id) {
        const bool occupied = std::any_of(
            state_->fifo.begin(), state_->fifo.end(), [slot_id](const std::shared_ptr<ChipRunState> &candidate) {
                return !ChipRunLaneState::external_only(*candidate) && candidate->lease.slot_id == slot_id;
            }
        );
        if (!occupied) break;
    }
    if (slot_id == slot_count) {
        throw std::runtime_error("chip run lane has no free direct runtime slot after admission");
    }
    if (state_->direct_generation == std::numeric_limits<uint64_t>::max()) {
        throw std::overflow_error("chip run lane exhausted its direct generation space");
    }
    ++state_->direct_generation;

    auto run = std::make_shared<ChipRunState>(state_->worker->snapshot_args(args));
    state_->worker->capture_program_inputs(callable_id, *run->call);
    run->callable_id = callable_id;
    run->config = config;
    run->lease = PipelineSlotLease{slot_id, 0, state_->direct_generation};
    run->accepted_state = accepted_state;
    run->accepted_value = accepted_value;
    run->caller_stream = caller_stream;
    run->owner = owner;
    run->pipeline_leased = false;
    run->dispatch_id = dispatch_id;
    run->activated = !defer_launch;
    run->prepare_at_front = defer_launch;
    run->owned_peer_cancel = std::move(peer_cancel);
    if (run->owned_peer_cancel) run->peer_cancel_request = &run->owned_peer_cancel->requested;
    state_->fifo.push_back(run);
    if (prepared_out != nullptr) *prepared_out = ChipRun(state_, run);
    try {
        state_->borrow_device_spans(run, kernel_eager);
    } catch (...) {
        // This overload reports an admission failure by throwing, so the queued entry goes back
        // out and the caller sees its own error. The run ahead keeps its own borrow, and this
        // run's reference is discharged as proven-done only while it has not crossed the launch
        // fence — the same rule as the other overload's unwind.
        run->native_context_destroyed = true;  // Preparation was never entered.
        state_->release_device_spans(run, !run->crossed_launch_fence);
        run->phase = ChipRunState::Phase::TERMINAL;
        state_->fifo.pop_back();
        throw;
    }
    // Only this overload assigns a lane-wide generation under the submission lock.
    // An explicit lease can have dispatch_id=0 and a slot-local generation.
    try {
        if (SIMPLER_HOST_STRACE && unified_log_host_span_enabled()) {
            char attrs[SIMPLER_HOST_SPAN_ATTRIBUTES_CAPACITY];
            std::snprintf(
                attrs, sizeof(attrs), "ctx=%p slot_id=%u generation=%llu", state_->worker->device_ctx_, slot_id,
                static_cast<unsigned long long>(run->lease.generation)
            );
            STRACE_CONTEXT(0, 0, 0);
            STRACE_HOST_SPAN_AT_A("chip.direct_submit", STRACE_NOW_NS(), 0, 0, attrs);
        }
    } catch (...) {}
    if (caller_owned) {
        try {
            state_->prepare(run);
        } catch (...) {
            state_->fail_prepare(run);
            state_->rethrow_run_error(run);
        }
        // The submitted call holds its buffer references through finalization.
        // A successful enqueue releases the slot, even before device execution.
        state_->worker->submit_native_run_to_caller(run->native_run, caller_stream);
        run->crossed_launch_fence = true;
        run->caller_references_live = false;
        run->join_storage_ready = false;
        run->phase = ChipRunState::Phase::CALLER_SUBMITTED;
        return ChipRun(state_, std::move(run));
    }
    if (state_->execution_at(0) != run) state_->prepare_successor_if_eligible(run);
    state_->launch_ready_prefix();
    if (caller_stream != nullptr) {
        // Returning a prepared-only handle would let the caller enqueue its
        // consumer ahead of this run's exit wait. A declined join drains the
        // predecessor for Program or refuses this attempt for Kernel.
        while (!run->crossed_launch_fence && run->phase != ChipRunState::Phase::TERMINAL) {
            const auto front = state_->execution_at(0);
            if (drain_for_submit(run) == ChipRunLaneState::DrainOutcome::CreditBlocked && front != nullptr) {
                // Same reason as the capacity loop above: nothing this thread
                // can do under the lane mutex releases a collector's slot.
                (void)state_->park_for_credit(lk, front);
                if (run->crossed_launch_fence || run->phase == ChipRunState::Phase::TERMINAL) break;
                state_->require_reclamation_allowed();
                if (state_->closing) continue;
            }
            state_->launch_ready_prefix();
        }
        state_->rethrow_run_error(run);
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
        if (state_->drain_front(true) == ChipRunLaneState::DrainOutcome::CreditBlocked) {
            // The run's own admission deadline bounds this: when it passes,
            // the next drain fails that run and the queue advances, so a drain
            // terminates even if credit never comes back. A park that declines
            // because the queue moved under it is progress and is retried;
            // one that declines with this run still at the front is the lane
            // going away, and there is nothing further to drain.
            if (!state_->park_for_credit(lk, front)) {
                if (state_->execution_at(0) == front) break;
            }
        }
    }
    while (!state_->completed.empty())
        state_->retire_completed_front(/*allow_recovery=*/true);
    if (state_->poison != nullptr) std::rethrow_exception(state_->poison);
}

std::exception_ptr ChipRunLane::close(bool report_run_error) {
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
        state_->closing = true;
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
        if (report_run_error && state_->poison != nullptr) std::rethrow_exception(state_->poison);
        return state_->poison;
    }
    state_->require_reclamation_allowed();
    while (const auto front = state_->execution_at(0)) {
        if (state_->drain_front(true) == ChipRunLaneState::DrainOutcome::CreditBlocked) {
            // The gate was detached above, so no release can reach a waiter
            // any more and no amount of waiting will admit this run. Waiting
            // out its budget would be a spin against a signal nobody will
            // raise, so its deadline is brought to now and the next drain
            // fails it with its own credit reason — the same outcome, reached
            // without the wait.
            state_->expire_credit_deadline(front);
        }
    }
    while (!state_->completed.empty())
        state_->retire_completed_front(/*allow_recovery=*/true);
    state_->closed = true;
    if (report_run_error && state_->poison != nullptr) std::rethrow_exception(state_->poison);
    return state_->poison;
}

void ChipRunLane::detach_after_failed_teardown(std::exception_ptr error) noexcept {
    if (!state_->in_current_process()) return;
    std::lock_guard<std::mutex> lk(state_->mu);
    if (!state_->worker) return;
    state_->closed = true;
    if (state_->poison == nullptr) state_->poison = error;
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
