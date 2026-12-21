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

/**
 * The bounded pool of threads that record Graph bodies.
 *
 * Runtime-owned, and only in the host target: one pool per runtime SO, serving every
 * registered callable. It used to live in orchestration_api.h, which put a
 * function-local static — and therefore a pool and eight threads — inside every
 * orchestration .so. Those are dlopen'd one per callable with RTLD_LOCAL and are not
 * released as cases finish, so a process held one pool per registered callable: measured
 * at 3 concurrently mapped orchestration images over a four-case pytest session and 5
 * over the a2a3 host_build_graph corpus, i.e. 24-40 recorder threads where 8 suffice.
 *
 * A worker runs jobs the orchestration .so builds (each captures that .so's generated
 * orchestration function), reached through the ops table. Three properties make that
 * sound and are relied on here:
 *
 *   - No job outlives the bind that queued it. The host entry's scope guard
 *     drains that bind's jobs on both normal return and exception unwinding, before its
 *     build state is released. A job's code cannot still be queued when the
 *     caller subsequently unregisters the callable and dlcloses its .so.
 *   - The runtime a job binds to is a plain global in its own .so
 *     (orchestration/common.cpp, deliberately not thread_local), so a worker shared
 *     across callables reads the right one: the job's own inlined code reads its own
 *     .so's global.
 *   - **The boundary a job reads is owned by the in-flight entry, not by this pool.**
 *     start() forwards that reference rather than copying the arguments, so the entry
 *     must outlive the job. It does: graph_end only marks the entry, and graph_commit
 *     frees it only after waiting for every recording to finish. Teardown does not
 *     escape that either -- shutdown() closes admission before draining the queue, so a
 *     worker's stopping_ exit always finds an empty queue and no job runs after the
 *     entry it would read.
 */

#include <pthread.h>

#include <algorithm>
#include <array>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <exception>
#include <functional>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>
#include <vector>

// Deliberately no runtime_core.h: it defines the full RuntimeContext while
// orchestration_api.h defines a partial one, so a translation unit that sees both fails
// to compile. Only the ops implementations in graph_recorder_pool.cpp need it.
#include "graph_host_state.h"                       // MAX_RECORDED_GRAPHS_PER_RUN
#include "host_build_graph/host/graph_recording.h"  // graph_recorder_stand_up_storage
#include "host_build_graph/types.h"                 // GraphTaskArgs, GRAPH_MAX_{TENSOR,SCALAR}_ARGS

class GraphAsyncRecordingState {
public:
    GraphAsyncRecordingState() = default;
    ~GraphAsyncRecordingState() { shutdown(); }

    GraphAsyncRecordingState(const GraphAsyncRecordingState &) = delete;
    GraphAsyncRecordingState &operator=(const GraphAsyncRecordingState &) = delete;

    // A workload that cuts its forward pass into up to eight Graphs should
    // not create pthreads between outer shell submissions. Callable registration
    // parks those workers before the first run; start() can still grow to the
    // Graph limit if a workload records more identities concurrently.
    bool prewarm() {
        std::unique_lock<std::mutex> lock(mutex_);
        if (stopping_) return false;
        while (workers_.size() < kPrewarmedWorkerCount) {
            if (!create_worker_locked()) break;
        }
        auto done = [&]() {
            return stopping_ || ready_workers_ == workers_.size();
        };
#ifdef SIMPLER_HBG_RECORDER_TEST_HOOKS
        bool entered_wait = false;
#endif
        wait_cv_.wait(lock, [&]() {
            if (done()) return true;
#ifdef SIMPLER_HBG_RECORDER_TEST_HOOKS
            if (!entered_wait) {
                entered_wait = true;
                ++test_prewarm_waiting_count_;
            }
            test_last_prewarm_false_ready_workers_ = ready_workers_;
            test_last_prewarm_false_worker_count_ = workers_.size();
            test_observer_cv_.notify_all();
#endif
            return false;
        });
#ifdef SIMPLER_HBG_RECORDER_TEST_HOOKS
        if (entered_wait) {
            --test_prewarm_waiting_count_;
            test_observer_cv_.notify_all();
        }
#endif
        return !stopping_ && !storage_failed_ && workers_.size() >= kPrewarmedWorkerCount &&
               ready_workers_ == workers_.size();
    }

    // `args` is the in-flight entry's own boundary and is only forwarded, never copied:
    // the entry outlives every job that reads it. graph_commit frees an entry only once
    // every recording has left RECORDING, and the host orchestration entry's scope guard
    // joins its own jobs before its build state is released. Const because that boundary is
    // shared -- the submitting thread compares later same-key submissions against it
    // while a worker records.
    template <typename Job>
    bool start(const GraphTaskArgs &args, Job &&job, const void *owner = nullptr) {
        std::function<void(const GraphTaskArgs &)> next;
        try {
            next = std::forward<Job>(job);
        } catch (...) {
            return false;
        }

        std::unique_lock<std::mutex> lock(mutex_);
        if (stopping_ || job_count_ == kJobCapacity) return false;
        try {
            add_owner_locked(owner);
        } catch (...) {
            return false;
        }
        PendingJob &pending = jobs_[job_tail_];
        pending.function.swap(next);
        pending.args = &args;
        pending.owner = owner;
        job_tail_ = (job_tail_ + 1) % kJobCapacity;
        job_count_++;
        const size_t desired_workers = std::min(kMaxWorkerCount, job_count_ + active_jobs_);
        while (workers_.size() < desired_workers) {
            if (!create_worker_locked()) break;
        }
        if (workers_.empty()) {
            job_tail_ = (job_tail_ + kJobCapacity - 1) % kJobCapacity;
            PendingJob &rollback = jobs_[job_tail_];
            rollback.function.swap(next);
            rollback.args = nullptr;
            (void)finish_owner_locked(rollback.owner);
            rollback.owner = nullptr;
            job_count_--;
            return false;
        }
        lock.unlock();
        worker_cv_.notify_one();
        // graph_begin() has already installed the keyed in-flight entry and
        // submitted the zero-heap outer shell. Enqueuing the private job is
        // therefore the last dependency of the caller; graph_prepare() and the
        // recording of the body may start after later shells are submitted.
        return true;
    }

    // A non-null owner waits for its queued and running jobs, including closure
    // destruction. The caller keeps the owner alive through its final drain;
    // no submitting thread may enqueue more of that owner's jobs afterwards.
    // A null owner drains the whole pool. A recording thread returns
    // immediately: it may reach this through rt_orchestration_done in a Graph body
    // and must never wait for its own job, nor for a sibling's — the sibling makes
    // progress independently and waiting on it would trade a recording thread for
    // nothing.
    void wait(const void *owner = nullptr) {
        std::unique_lock<std::mutex> lock(mutex_);
        if (is_worker_thread_locked(std::this_thread::get_id())) return;
        auto done = [&]() {
            if (owner != nullptr) return !has_pending_owner_locked(owner);
            return job_count_ == 0 && active_jobs_ == 0;
        };
#ifdef SIMPLER_HBG_RECORDER_TEST_HOOKS
        bool entered_wait = false;
#endif
        wait_cv_.wait(lock, [&]() {
            if (done()) return true;
#ifdef SIMPLER_HBG_RECORDER_TEST_HOOKS
            if (!entered_wait) {
                entered_wait = true;
                ++test_wait_blocking_count_;
            }
            test_last_wait_false_pending_owners_ = pending_by_owner_.size();
            test_observer_cv_.notify_all();
#endif
            return false;
        });
#ifdef SIMPLER_HBG_RECORDER_TEST_HOOKS
        if (entered_wait) {
            --test_wait_blocking_count_;
            test_observer_cv_.notify_all();
        }
#endif
    }

    // Sum of every recording worker's CPU time. Differencing this across a phase says
    // how many threads' worth of work ran alongside the thread that runs the bind,
    // which a wall-clock duration cannot: the recorders overlap it.
    //
    // A per-thread CPU clock is the only instrument that resolves a phase of a
    // millisecond. rusage times are accounted per scheduler tick, 10 ms at
    // CLK_TCK=100, so on such a phase they quantise to either zero or a whole tick.
    //
    // Read under this pool's own mutex, from whichever thread asks, so no handle is
    // sampled while it is being created or destroyed: create_worker_locked() runs under
    // that mutex, and shutdown() empties workers_ under it before it joins anything. A
    // thread that has already exited answers EINVAL and contributes nothing, which is
    // correct: its time belongs to no phase still being measured.
    //
    // Linux only, and zero elsewhere: reading another thread's CPU clock needs
    // pthread_getcpuclockid, which Darwin does not provide. The bind breakdown profiles
    // onboard runs, so the platforms that lack it are the ones that never take this
    // measurement -- but rec_cpu_ns carries no information there, and the tooling says so.
    uint64_t worker_cpu_ns() {
        std::scoped_lock lock(mutex_);
        uint64_t total = 0;
#if defined(__linux__)
        for (std::thread &worker : workers_) {
            if (!worker.joinable()) continue;
            clockid_t clock_id{};
            if (pthread_getcpuclockid(worker.native_handle(), &clock_id) != 0) continue;
            timespec ts{};
            if (clock_gettime(clock_id, &ts) != 0) continue;
            total += static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + static_cast<uint64_t>(ts.tv_nsec);
        }
#endif
        return total;
    }

private:
    bool storage_failed_{false};

    static constexpr size_t kPrewarmedWorkerCount = 8;
    static constexpr size_t kMaxWorkerCount = MAX_RECORDED_GRAPHS_PER_RUN;
    static constexpr size_t kJobCapacity = MAX_RECORDED_GRAPHS_PER_RUN;
    static constexpr size_t kInitialOwnerCapacity = 4;

    struct OwnerPending {
        const void *owner{nullptr};
        size_t count{0};
    };

    struct PendingJob {
        std::function<void(const GraphTaskArgs &)> function;
        // The in-flight entry's boundary. Borrowed, not owned -- see start().
        const GraphTaskArgs *args{nullptr};
        const void *owner{nullptr};
    };

    void add_owner_locked(const void *owner) {
        if (owner == nullptr) return;
        for (OwnerPending &entry : pending_by_owner_) {
            if (entry.owner == owner) {
                ++entry.count;
                return;
            }
        }
        if (pending_by_owner_.capacity() == 0) {
            pending_by_owner_.reserve(kInitialOwnerCapacity);
        }
        pending_by_owner_.push_back({owner, 1});
    }

    bool has_pending_owner_locked(const void *owner) const {
        for (const OwnerPending &entry : pending_by_owner_) {
            if (entry.owner == owner) return true;
        }
        return false;
    }

    bool finish_owner_locked(const void *owner) {
        if (owner == nullptr) return false;
        for (size_t i = 0; i < pending_by_owner_.size(); ++i) {
            if (pending_by_owner_[i].owner != owner) continue;
            if (--pending_by_owner_[i].count != 0) return false;
            if (i + 1 != pending_by_owner_.size()) {
                pending_by_owner_[i] = pending_by_owner_.back();
            }
            pending_by_owner_.pop_back();
            return true;
        }
        return false;
    }

    bool is_worker_thread_locked(std::thread::id id) const {
        for (const std::thread &worker : workers_) {
            if (worker.get_id() == id) return true;
        }
        return false;
    }

    bool create_worker_locked() {
        if (stopping_ || workers_.size() >= kMaxWorkerCount) return false;
#ifdef SIMPLER_HBG_RECORDER_TEST_HOOKS
        if (test_fail_worker_creation_) return false;
#endif
        try {
#ifdef SIMPLER_HBG_RECORDER_TEST_HOOKS
            const size_t worker_index = workers_.size();
            workers_.emplace_back([this, worker_index]() {
                run(worker_index);
            });
#else
            workers_.emplace_back([this]() {
                run();
            });
#endif
            return true;
        } catch (...) {
            return false;
        }
    }

#ifdef SIMPLER_HBG_RECORDER_TEST_HOOKS
    void run(size_t worker_index) {
#else
    void run() {
#endif
        // Named so a `top -H` or a debugger can tell these apart from the scheduler and
        // collector threads a Worker also holds -- there are eight of them and they are
        // idle most of a run, which otherwise looks like a leak.
#if defined(__linux__)
        pthread_setname_np(pthread_self(), "hbg-recorder");
#endif
        // Before the ready handshake, so prewarm() does not return until every worker's
        // recording storage is standing. A worker that could not stand its storage up
        // still reports ready and prewarm() fails: the lazy stand-up in
        // graph_recording_reset is the backstop for the workers start() adds later.
        GraphRecording storage;
        std::optional<ScopedRecorderScratchBinding> storage_scope;
        bool storage_ready = false;
        try {
            storage_scope.emplace(storage);
            storage_ready = graph_recorder_stand_up_storage(storage);
        } catch (...) {
            // The ready handshake must complete even when TLS cannot bind.
        }
        {
#ifdef SIMPLER_HBG_RECORDER_TEST_HOOKS
            std::unique_lock<std::mutex> lock(mutex_);
            if (test_delay_storage_init_worker_ == worker_index) {
                test_delayed_worker_in_storage_init_ = true;
                test_observer_cv_.notify_all();
                test_observer_cv_.wait(lock, [&]() {
                    return test_release_delayed_worker_ || stopping_;
                });
                if (!test_delayed_worker_storage_ok_) storage_ready = false;
            }
#else
            std::scoped_lock lock(mutex_);
#endif
            if (!storage_ready) storage_failed_ = true;
            ready_workers_++;
#ifdef SIMPLER_HBG_RECORDER_TEST_HOOKS
            test_observer_cv_.notify_all();
#endif
        }
        wait_cv_.notify_all();
        for (;;) {
            PendingJob current;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                worker_cv_.wait(lock, [&]() {
                    return job_count_ != 0 || stopping_;
                });
                if (stopping_ && job_count_ == 0) return;
                PendingJob &pending = jobs_[job_head_];
                // The queue slot releases its closure before the job can finish.
                current.function.swap(pending.function);
                current.args = pending.args;
                current.owner = pending.owner;
                pending.args = nullptr;
                pending.owner = nullptr;
                job_head_ = (job_head_ + 1) % kJobCapacity;
                job_count_--;
                active_jobs_++;
            }
            current.function(*current.args);
            current.function = {};
            bool notify_waiters = false;
            {
                std::scoped_lock lock(mutex_);
                active_jobs_--;
                const bool owner_drained = finish_owner_locked(current.owner);
                const bool pool_idle = job_count_ == 0 && active_jobs_ == 0;
                notify_waiters = owner_drained || pool_idle;
#ifdef SIMPLER_HBG_RECORDER_TEST_HOOKS
                test_observer_cv_.notify_all();
#endif
            }
            if (notify_waiters) wait_cv_.notify_all();
        }
    }

public:
    // Close admission before draining. Concurrent closers wait for the same joins.
    void shutdown() {
        std::vector<std::thread> draining;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            // Release runs outside recorder workers. A worker joining the pool
            // would wait for its own job, so fail closed instead of parking the
            // module forever.
            if (is_worker_thread_locked(std::this_thread::get_id())) {
                std::fprintf(stderr, "graph recorder pool shutdown from a recorder worker\n");
                std::terminate();
            }
            if (stopping_) {
                auto done = [&]() {
                    return stopped_;
                };
#ifdef SIMPLER_HBG_RECORDER_TEST_HOOKS
                bool entered_wait = false;
#endif
                wait_cv_.wait(lock, [&]() {
                    if (done()) return true;
#ifdef SIMPLER_HBG_RECORDER_TEST_HOOKS
                    if (!entered_wait) {
                        entered_wait = true;
                        ++test_shutdown_follower_waiting_count_;
                        test_observer_cv_.notify_all();
                    }
#endif
                    return false;
                });
#ifdef SIMPLER_HBG_RECORDER_TEST_HOOKS
                if (entered_wait) {
                    --test_shutdown_follower_waiting_count_;
                    test_observer_cv_.notify_all();
                }
#endif
                return;
            }
            stopping_ = true;
            wait_cv_.notify_all();
#ifdef SIMPLER_HBG_RECORDER_TEST_HOOKS
            test_observer_cv_.notify_all();
#endif
            if (job_count_ != 0 || active_jobs_ != 0) {
                worker_cv_.notify_all();
                auto done = [&]() {
                    return job_count_ == 0 && active_jobs_ == 0;
                };
#ifdef SIMPLER_HBG_RECORDER_TEST_HOOKS
                bool entered_drain_wait = false;
#endif
                wait_cv_.wait(lock, [&]() {
                    if (done()) return true;
#ifdef SIMPLER_HBG_RECORDER_TEST_HOOKS
                    if (!entered_drain_wait) {
                        entered_drain_wait = true;
                        ++test_shutdown_leader_draining_count_;
                        test_observer_cv_.notify_all();
                    }
#endif
                    return false;
                });
#ifdef SIMPLER_HBG_RECORDER_TEST_HOOKS
                if (entered_drain_wait) {
                    --test_shutdown_leader_draining_count_;
                    test_observer_cv_.notify_all();
                }
#endif
            }
            // The handles leave workers_ under the lock and are joined without it.
            // Joining while holding mutex_ deadlocks: a worker reacquires it inside
            // worker_cv_.wait to observe stopping_ and return. Emptying workers_ here is also
            // what keeps worker_cpu_ns() off a handle mid-join, since it samples under
            // this same mutex and so sees an empty pool for the rest of teardown.
            draining.swap(workers_);
        }
        worker_cv_.notify_all();
        for (std::thread &worker : draining) {
            if (worker.joinable()) worker.join();
        }
        {
            std::scoped_lock lock(mutex_);
            stopped_ = true;
            // Notify while holding mutex_ so a concurrent closer waking on stopped_
            // cannot destroy wait_cv_ before pthread_cond_broadcast returns.
            wait_cv_.notify_all();
        }
    }

private:
    bool stopped_{false};
    std::vector<std::thread> workers_;
    std::mutex mutex_;
    // Workers wait on worker_cv_; prewarm(), wait(), and shutdown() wait on wait_cv_.
    std::condition_variable worker_cv_;
    std::condition_variable wait_cv_;
    std::array<PendingJob, kJobCapacity> jobs_;
    // Retained capacity avoids heap allocation under mutex_ on steady-state jobs.
    std::vector<OwnerPending> pending_by_owner_;
    size_t job_head_{0};
    size_t job_tail_{0};
    size_t job_count_{0};
    size_t ready_workers_{0};
    size_t active_jobs_{0};
    bool stopping_{false};
// Every translation unit in a target that includes this header must agree on
// SIMPLER_HBG_RECORDER_TEST_HOOKS because the fields below change class layout.
#ifdef SIMPLER_HBG_RECORDER_TEST_HOOKS
    friend struct GraphAsyncRecordingStateTestPeer;
    std::condition_variable test_observer_cv_;
    size_t test_prewarm_waiting_count_{0};
    std::optional<size_t> test_last_prewarm_false_ready_workers_;
    std::optional<size_t> test_last_prewarm_false_worker_count_;
    std::optional<size_t> test_delay_storage_init_worker_;
    bool test_delayed_worker_in_storage_init_{false};
    bool test_release_delayed_worker_{false};
    bool test_delayed_worker_storage_ok_{true};
    size_t test_wait_blocking_count_{0};
    std::optional<size_t> test_last_wait_false_pending_owners_;
    size_t test_shutdown_leader_draining_count_{0};
    size_t test_shutdown_follower_waiting_count_{0};
    bool test_fail_worker_creation_{false};
#endif
};

/**
 * The loaded runtime's recorder pool, shared by all its module owners.
 *
 * Callers must keep a host-service lease through every use of the returned
 * reference. A draining job may also look up the pool: final release keeps it
 * alive until jobs and their closures retire. The mutex protects lookup, not
 * the lifetime of the returned reference; never cache it beyond the lease.
 * See worker/runtime_host_services.h for the acquire/release contract.
 */
GraphAsyncRecordingState &graph_recorder_pool();

/**
 * Park the prewarmed workers and stand each one's recording storage up.
 *
 * Called from callable registration. Idempotent across callables: the second and later
 * registrations find the pool already at least at kPrewarmedWorkerCount and return immediately,
 * which is what keeps callable registration from multiplying workers.
 *
 * @return false when a worker could not be created or could not stand its storage up.
 */
bool graph_recorder_prewarm();
