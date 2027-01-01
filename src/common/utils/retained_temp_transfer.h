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

#include <unistd.h>
#if defined(__linux__)
#include <pthread.h>
#endif

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <new>
#include <thread>
#include <vector>

#include "common/host_api.h"
#include "utils/device_reset_error.h"
#include "task_interface/program_input.h"
#include "utils/host_tensor_transfers.h"
#include "utils/retained_temp_bump.h"

namespace simpler::host_transfer {

// Group retained slices by direction. An admitted pack is already laid out
// for H2D. Other callers can use per-slot staging or direct copies.
// The onboard runner queues asynchronous D2H for contiguous ranges of output
// slices. The simulator copies outputs during finalization.
inline constexpr size_t kCoalesceMaxTensorBytes = kProgramInputMaxTensorBytes;
inline constexpr size_t kCoalesceMaxSpanBytes = kProgramInputMaxSpanBytes;
inline constexpr size_t kParallelCopyMinBytes = 512u * 1024u;
inline constexpr size_t kMaxCopyWorkers = 4u;

namespace detail {

struct CopySegment {
    uint8_t *dst = nullptr;
    const uint8_t *src = nullptr;
    size_t bytes = 0;
};

#if defined(__GNUC__) || defined(__clang__)
__attribute__((visibility("hidden")))
#endif
inline size_t copy_hardware_concurrency() noexcept {
    static_assert(
        std::atomic<size_t>::is_always_lock_free, "copy_hardware_concurrency() cache must be lock-free for fork safety"
    );
    static std::atomic<size_t> cached{0};
    size_t n = cached.load(std::memory_order_relaxed);
    if (n == 0u) {
        n = static_cast<size_t>(std::thread::hardware_concurrency());
        if (n == 0u) n = 1u;
        cached.store(n, std::memory_order_relaxed);
    }
    return n;
}

inline void copy_segments_sequential(const CopySegment *segments, size_t segment_count) noexcept {
    for (size_t i = 0; i < segment_count; ++i) {
        if (segments[i].bytes > 0u) {
            std::memcpy(segments[i].dst, segments[i].src, segments[i].bytes);
        }
    }
}

// Partitions [0, total_bytes) across active_lanes, aligning cumulative byte
// split boundaries to 64 bytes when total_bytes / 64 >= active_lanes so skewed
// tensor sizes balance evenly across lanes.
inline void copy_lane(
    const CopySegment *segments, size_t segment_count, size_t total_bytes, size_t lane_idx, size_t active_lanes
) noexcept {
    if (active_lanes == 0u || lane_idx >= active_lanes || total_bytes == 0u) return;

    constexpr size_t kCacheLineBytes = 64u;
    const size_t base_chunk = total_bytes / active_lanes;
    const size_t remainder = total_bytes % active_lanes;
    const bool align_splits = (total_bytes / kCacheLineBytes) >= active_lanes;
    auto lane_boundary = [&](size_t lane) noexcept -> size_t {
        if (lane == 0u) return 0u;
        if (lane >= active_lanes) return total_bytes;
        const size_t raw = lane * base_chunk + std::min(lane, remainder);
        return align_splits ? (raw & ~(kCacheLineBytes - 1u)) : raw;
    };

    const size_t lane_begin = lane_boundary(lane_idx);
    const size_t lane_end = lane_boundary(lane_idx + 1u);
    if (lane_begin >= lane_end) return;

    size_t cursor = 0;
    for (size_t i = 0; i < segment_count && cursor < lane_end; ++i) {
        const CopySegment &seg = segments[i];
        if (seg.bytes == 0u) continue;
        const size_t seg_begin = cursor;
        const size_t seg_end = cursor + seg.bytes;
        cursor = seg_end;
        if (seg_end <= lane_begin) continue;
        const size_t copy_begin = std::max(seg_begin, lane_begin);
        const size_t copy_end = std::min(seg_end, lane_end);
        const size_t seg_offset = copy_begin - seg_begin;
        const size_t copy_bytes = copy_end - copy_begin;
        std::memcpy(seg.dst + seg_offset, seg.src + seg_offset, copy_bytes);
    }
}

// Persistent helper pool for large multi-segment host staging copies.
// Lane 0 runs on the calling thread; helper threads own lanes 1..N-1 and block
// on a condition variable when idle. The pool is constant-initialized with an
// unclaimed owner_pid_ (0) so first use has no __cxa_guard_acquire lock that
// could wedge a concurrent fork(), and a child forked before any large transfer
// can claim the pool for parallel copies. Once claimed, workers spawn lazily on
// the first copy() meeting the parallel threshold and join cleanly in shutdown()
// (called before DSO dlclose via simpler_runtime_release_host_services) or
// owning-process teardown. Worker state lives behind a raw pointer and exec_mu_
// lives in a union so a forked child (pid != owner_pid_) never touches pre-fork
// mutexes, condvars, or thread handles.
class TransferCopyPool {
public:
    constexpr TransferCopyPool() noexcept = default;

    ~TransferCopyPool() noexcept {
        const pid_t owner = owner_pid_.load(std::memory_order_acquire);
        if (owner == 0) {
            exec_mu_.mu.~mutex();
            return;
        }
        if (owner != ::getpid()) {
            return;
        }
        shutdown();
        exec_mu_.mu.~mutex();
    }

    TransferCopyPool(const TransferCopyPool &) = delete;
    TransferCopyPool &operator=(const TransferCopyPool &) = delete;

    // Concurrent callers are contention-free: if another thread owns the pool
    // (or shutdown is running), the caller runs sequential memcpy immediately.
    void copy(const CopySegment *segments, size_t segment_count, size_t total_bytes) noexcept {
        if (segment_count == 0u || total_bytes == 0u) return;
        const pid_t cur_pid = ::getpid();
        pid_t owner = owner_pid_.load(std::memory_order_acquire);
        if (owner == 0) {
            if (!owner_pid_.compare_exchange_strong(
                    owner, cur_pid, std::memory_order_acq_rel, std::memory_order_acquire
                ) &&
                owner != cur_pid) {
                copy_segments_sequential(segments, segment_count);
                return;
            }
        } else if (owner != cur_pid) {
            copy_segments_sequential(segments, segment_count);
            return;
        }

        std::unique_lock<std::mutex> exec_lk;
        size_t active_lanes = 1u;
        try {
            exec_lk = std::unique_lock<std::mutex>(exec_mu_.mu, std::try_to_lock);
            if (!exec_lk.owns_lock()) {
                copy_segments_sequential(segments, segment_count);
                return;
            }
            ensure_workers_locked();
            if (state_ == nullptr) {
                exec_lk.unlock();
                copy_segments_sequential(segments, segment_count);
                return;
            }

            const size_t total_lanes = state_->workers.size() + 1u;
            active_lanes = std::min(total_lanes, total_bytes);
            if (active_lanes <= 1u) {
                exec_lk.unlock();
                copy_segments_sequential(segments, segment_count);
                return;
            }

            bool stopping = false;
            {
                std::lock_guard<std::mutex> lk(state_->mu);
                if (state_->stop) {
                    stopping = true;
                } else {
                    state_->segments = segments;
                    state_->segment_count = segment_count;
                    state_->total_bytes = total_bytes;
                    state_->active_lanes = active_lanes;
                    state_->pending_workers = state_->workers.size();
                    ++state_->generation;
                }
            }
            if (stopping) {
                exec_lk.unlock();
                copy_segments_sequential(segments, segment_count);
                return;
            }
        } catch (...) {
            if (exec_lk.owns_lock()) exec_lk.unlock();
            copy_segments_sequential(segments, segment_count);
            return;
        }

        state_->worker_cv.notify_all();

        copy_lane(segments, segment_count, total_bytes, 0u, active_lanes);

        try {
            std::unique_lock<std::mutex> lk(state_->mu);
            state_->done_cv.wait(lk, [&]() {
                return state_->pending_workers == 0u;
            });
            state_->segments = nullptr;
            state_->segment_count = 0u;
            state_->total_bytes = 0u;
        } catch (...) {
            std::terminate();
        }
    }

    // Idempotent teardown. Acquires exec_mu_ so any in-flight copy finishes
    // before stop is published and helper threads join. In the owning process,
    // an unrecoverable lock or join failure terminates rather than leaving
    // helper threads running inside an unloading DSO.
    void shutdown() noexcept {
        const pid_t owner = owner_pid_.load(std::memory_order_acquire);
        if (owner == 0 || owner != ::getpid()) return;
        try {
            std::lock_guard<std::mutex> exec_lk(exec_mu_.mu);
            if (state_ == nullptr) {
                init_attempted_ = false;
                return;
            }
            {
                std::lock_guard<std::mutex> lk(state_->mu);
                state_->stop = true;
            }
            state_->worker_cv.notify_all();
            for (auto &worker : state_->workers) {
                if (worker.joinable()) {
                    worker.join();
                }
            }
            delete state_;
            state_ = nullptr;
            init_attempted_ = false;
        } catch (...) {
            std::terminate();
        }
    }

    size_t worker_count_for_test() noexcept {
        const pid_t owner = owner_pid_.load(std::memory_order_acquire);
        if (owner == 0 || owner != ::getpid()) return 0u;
        try {
            std::lock_guard<std::mutex> exec_lk(exec_mu_.mu);
            return state_ != nullptr ? state_->workers.size() : 0u;
        } catch (...) {
            return 0u;
        }
    }

private:
    struct State {
        std::mutex mu;
        std::condition_variable worker_cv;
        std::condition_variable done_cv;
        std::vector<std::thread> workers;

        bool stop = false;
        uint64_t generation = 0;
        size_t pending_workers = 0;
        const CopySegment *segments = nullptr;
        size_t segment_count = 0;
        size_t total_bytes = 0;
        size_t active_lanes = 1;
    };

    void ensure_workers_locked() noexcept {
        if (state_ != nullptr || init_attempted_) return;
        init_attempted_ = true;
        const size_t hw = copy_hardware_concurrency();
        if (hw < 4u) return;
        const size_t target_lanes = std::min(kMaxCopyWorkers, hw);
        const size_t helper_count = target_lanes > 1u ? target_lanes - 1u : 0u;
        if (helper_count == 0u) return;
        try {
            auto s = std::make_unique<State>();
            s->workers.reserve(helper_count);
            for (size_t i = 0; i < helper_count; ++i) {
                try {
                    s->workers.emplace_back(&TransferCopyPool::worker_loop, s.get(), i + 1u);
                } catch (...) {
                    break;
                }
            }
            if (!s->workers.empty()) {
                state_ = s.release();
            }
        } catch (...) {
            state_ = nullptr;
        }
    }

    static void worker_loop(State *s, size_t lane_idx) {
#if defined(__linux__)
        pthread_setname_np(pthread_self(), "transfer-copy");
#endif
        uint64_t seen_generation = 0;
        for (;;) {
            const CopySegment *segments = nullptr;
            size_t segment_count = 0;
            size_t total_bytes = 0;
            size_t active_lanes = 1;
            {
                std::unique_lock<std::mutex> lk(s->mu);
                s->worker_cv.wait(lk, [&]() {
                    return s->stop || s->generation != seen_generation;
                });
                if (s->stop && s->generation == seen_generation) return;
                seen_generation = s->generation;
                segments = s->segments;
                segment_count = s->segment_count;
                total_bytes = s->total_bytes;
                active_lanes = s->active_lanes;
            }
            if (lane_idx < active_lanes) {
                copy_lane(segments, segment_count, total_bytes, lane_idx, active_lanes);
            }
            bool notify_done = false;
            {
                std::lock_guard<std::mutex> lk(s->mu);
                if (s->pending_workers > 0u) {
                    --s->pending_workers;
                    notify_done = (s->pending_workers == 0u);
                }
            }
            if (notify_done) {
                s->done_cv.notify_one();
            }
        }
    }

    union ExecMutexStorage {
        constexpr ExecMutexStorage() noexcept :
            mu() {}
        ~ExecMutexStorage() noexcept {}
        std::mutex mu;
    };

    static_assert(
        std::atomic<pid_t>::is_always_lock_free, "TransferCopyPool::owner_pid_ must be lock-free for fork safety"
    );
    std::atomic<pid_t> owner_pid_{0};
    ExecMutexStorage exec_mu_{};
    State *state_{nullptr};
    bool init_attempted_{false};
};

// Module-private singleton: constant-initialized with hidden visibility so
// every translation unit in one DSO shares a single instance without emitting
// STB_GNU_UNIQUE or a first-use __cxa_guard_acquire lock.
#if defined(__GNUC__) || defined(__clang__)
__attribute__((visibility("hidden")))
#endif
inline TransferCopyPool g_transfer_copy_pool;

inline void parallel_copy_segments(const CopySegment *segments, size_t segment_count, size_t total_bytes) noexcept {
    if (segment_count == 0u || total_bytes == 0u) return;
    if (total_bytes < kParallelCopyMinBytes || copy_hardware_concurrency() < 4u) {
        copy_segments_sequential(segments, segment_count);
        return;
    }
    g_transfer_copy_pool.copy(segments, segment_count, total_bytes);
}

}  // namespace detail

// Join and release this module's parallel transfer-copy helper threads before
// dlclose(). Idempotent and a lock-free no-op if the pool is unclaimed.
inline void shutdown_transfer_copy_pool() noexcept { detail::g_transfer_copy_pool.shutdown(); }

struct StagedTempArg {
    int arg_index = -1;
    void *host_ptr = nullptr;
    void *dev_ptr = nullptr;
    size_t size = 0;
    bool needs_copy_in = true;
    bool needs_copy_back = true;
};

class ScopedHostTransferStaging {
public:
    ScopedHostTransferStaging(const HostApi *api, size_t bytes, size_t alignment) noexcept :
        api_(api) {
        if (api_ != nullptr && bytes > 0) {
            try {
                void *ptr = nullptr;
                status_ = api_->acquire_host_transfer_staging(bytes, alignment, &ptr);
                if (status_ == 0 && ptr != nullptr) {
                    data_ = static_cast<uint8_t *>(ptr);
                }
            } catch (...) {
                status_ = -1;
                data_ = nullptr;
            }
        }
    }

    ~ScopedHostTransferStaging() noexcept { reset(); }

    void reset() noexcept {
        if (data_ != nullptr && api_ != nullptr) {
            api_->release_host_transfer_staging();
        }
        data_ = nullptr;
    }

    ScopedHostTransferStaging(const ScopedHostTransferStaging &) = delete;
    ScopedHostTransferStaging &operator=(const ScopedHostTransferStaging &) = delete;
    ScopedHostTransferStaging(ScopedHostTransferStaging &&other) noexcept :
        api_(other.api_),
        data_(other.data_),
        status_(other.status_) {
        other.api_ = nullptr;
        other.data_ = nullptr;
        other.status_ = 0;
    }
    ScopedHostTransferStaging &operator=(ScopedHostTransferStaging &&other) noexcept {
        if (this != &other) {
            reset();
            api_ = other.api_;
            data_ = other.data_;
            status_ = other.status_;
            other.api_ = nullptr;
            other.data_ = nullptr;
            other.status_ = 0;
        }
        return *this;
    }

    uint8_t *data() const noexcept { return data_; }
    int status() const noexcept { return status_; }
    bool fatal_error() const noexcept { return data_ == nullptr && simpler_error_requires_device_reset(status_); }
    explicit operator bool() const noexcept { return data_ != nullptr; }

private:
    const HostApi *api_{nullptr};
    uint8_t *data_{nullptr};
    int status_{0};
};

struct NoopCopyError {
    void operator()(int, int) const noexcept {}
};

// Delegates to the shared device-reset table: device-fatal CANN codes where
// retrying additional host/device transfers against a faulted context is unsafe.
inline bool is_fatal_device_copy_error(int rc) noexcept { return simpler_error_requires_device_reset(rc); }

/**
 * Slice every non-empty staged host argument from `bump` in contiguous
 * direction bands (coalescable IN -> INOUT -> OUT -> direct) and copy every
 * `needs_copy_in` argument to device memory. Zero-size arguments take no bump
 * slice (`dev_ptr` remains nullptr) and issue no device copy.
 *
 * Total bump consumption matches `packed_temp_bytes` regardless of band order
 * because every non-empty slice consumes `RetainedTempBump::align_up(size)`.
 *
 * Returns 0 on success. On bump exhaustion or copy failure, populates
 * `failed_arg_index` / `bump_missed` (when non-null) and returns a non-zero
 * status code.
 */
inline int slice_and_copy_in_retained_temp_args(
    RetainedTempBump &bump, const HostApi *api, std::vector<StagedTempArg> &args, int *failed_arg_index = nullptr,
    bool *bump_missed = nullptr
) {
    if (failed_arg_index != nullptr) *failed_arg_index = -1;
    if (bump_missed != nullptr) *bump_missed = false;
    if (args.empty()) return 0;
    if (api == nullptr) return -1;

    auto copy_input = [api](const StagedTempArg &arg) {
        const void *input = api->program_input(arg.arg_index);
        if (input) return api->copy_program_input(arg.dev_ptr, input, arg.size);
        return api->copy_to_device(arg.dev_ptr, arg.host_ptr, arg.size);
    };

    // Single-argument fast path avoids band vector heap allocations and staging.
    if (args.size() == 1) {
        StagedTempArg &arg = args[0];
        if (arg.size == 0) {
            arg.dev_ptr = nullptr;
            return 0;
        }
        void *dev_ptr = bump.acquire(arg.size);
        if (dev_ptr == nullptr) {
            if (failed_arg_index != nullptr) *failed_arg_index = arg.arg_index;
            if (bump_missed != nullptr) *bump_missed = true;
            return -1;
        }
        arg.dev_ptr = dev_ptr;
        if (!arg.needs_copy_in) return 0;
        if (arg.host_ptr == nullptr) {
            if (failed_arg_index != nullptr) *failed_arg_index = arg.arg_index;
            return -1;
        }
        const int rc = copy_input(arg);
        if (rc != 0 && failed_arg_index != nullptr) *failed_arg_index = arg.arg_index;
        return rc;
    }

    std::vector<size_t> in_band;
    std::vector<size_t> inout_band;
    std::vector<size_t> out_band;
    std::vector<size_t> direct_band;

    size_t h2d_planned = 0;
    size_t h2d_payload_bytes = 0;
    size_t d2h_planned = 0;
    // The Program snapshot already places INOUT directly after IN. Earlier
    // OUTs must leave enough readback space to keep that H2D span intact.
    size_t pending_inout = 0;
    if (api->has_program_input_plan()) {
        for (const auto &arg : args) {
            if (arg.needs_copy_in && arg.needs_copy_back && arg.size && arg.size <= kCoalesceMaxTensorBytes &&
                api->program_input(arg.arg_index)) {
                pending_inout += RetainedTempBump::align_up(arg.size);
            }
        }
    }
    for (size_t idx = 0; idx < args.size(); ++idx) {
        StagedTempArg &arg = args[idx];
        if (arg.size == 0) {
            arg.dev_ptr = nullptr;
            continue;
        }
        if (arg.size > kCoalesceMaxTensorBytes) {
            direct_band.push_back(idx);
            continue;
        }
        const size_t aligned = RetainedTempBump::align_up(arg.size);
        if (arg.needs_copy_in && !arg.needs_copy_back) {
            if (aligned <= kCoalesceMaxSpanBytes - h2d_planned) {
                h2d_planned += aligned;
                h2d_payload_bytes += arg.size;
                in_band.push_back(idx);
                continue;
            }
        } else if (arg.needs_copy_in && arg.needs_copy_back) {
            if (api->program_input(arg.arg_index)) pending_inout -= aligned;
            if (aligned <= kCoalesceMaxSpanBytes - h2d_planned && aligned <= kCoalesceMaxSpanBytes - d2h_planned) {
                h2d_planned += aligned;
                h2d_payload_bytes += arg.size;
                d2h_planned += aligned;
                inout_band.push_back(idx);
                continue;
            }
        } else if (!arg.needs_copy_in && arg.needs_copy_back) {
            if (aligned + pending_inout <= kCoalesceMaxSpanBytes - d2h_planned) {
                d2h_planned += aligned;
                out_band.push_back(idx);
                continue;
            }
        }
        direct_band.push_back(idx);
    }

    auto acquire_band = [&](const std::vector<size_t> &band) -> int {
        for (size_t idx : band) {
            void *dev_ptr = bump.acquire(args[idx].size);
            if (dev_ptr == nullptr) {
                if (failed_arg_index != nullptr) *failed_arg_index = args[idx].arg_index;
                if (bump_missed != nullptr) *bump_missed = true;
                return -1;
            }
            args[idx].dev_ptr = dev_ptr;
        }
        return 0;
    };

    // INOUT borders both IN for copy-in and OUT for readback.
    if (acquire_band(in_band) != 0 || acquire_band(inout_band) != 0 || acquire_band(out_band) != 0 ||
        acquire_band(direct_band) != 0) {
        return -1;
    }

    for (const StagedTempArg &arg : args) {
        if (arg.needs_copy_in && arg.size > 0 && arg.host_ptr == nullptr) {
            if (failed_arg_index != nullptr) *failed_arg_index = arg.arg_index;
            return -1;
        }
    }

    const size_t coalesced_h2d_count = in_band.size() + inout_band.size();
    bool copied_h2d_coalesced = false;
    if (coalesced_h2d_count >= 2) {
        const size_t first_idx = !in_band.empty() ? in_band.front() : inout_band.front();
        const size_t last_idx = !inout_band.empty() ? inout_band.back() : in_band.back();
        const uintptr_t base_addr = reinterpret_cast<uintptr_t>(args[first_idx].dev_ptr);
        const uintptr_t last_addr = reinterpret_cast<uintptr_t>(args[last_idx].dev_ptr);
        if (last_addr >= base_addr && args[last_idx].size <= kCoalesceMaxSpanBytes &&
            static_cast<size_t>(last_addr - base_addr) <= kCoalesceMaxSpanBytes - args[last_idx].size) {
            const size_t span = static_cast<size_t>(last_addr - base_addr) + args[last_idx].size;
            // A large or direct slice can interrupt either band. Only submit
            // one DMA when every source belongs to the same pack at the
            // corresponding device offset. Otherwise upload individual slices.
            const void *first = api->program_input(args[first_idx].arg_index);
            if (first) {
                auto matches = [&](size_t idx) {
                    const auto &arg = args[idx];
                    const uintptr_t offset = reinterpret_cast<uintptr_t>(arg.dev_ptr) - base_addr;
                    return reinterpret_cast<uintptr_t>(api->program_input(arg.arg_index)) ==
                           reinterpret_cast<uintptr_t>(first) + offset;
                };
                if (std::all_of(in_band.begin(), in_band.end(), matches) &&
                    std::all_of(inout_band.begin(), inout_band.end(), matches)) {
                    const int rc = api->copy_program_input(reinterpret_cast<void *>(base_addr), first, span);
                    if (rc != 0) {
                        if (failed_arg_index != nullptr) *failed_arg_index = args[first_idx].arg_index;
                        return rc;
                    }
                    copied_h2d_coalesced = true;
                }
            } else if (!api->has_program_input_plan() && span > 0) {
                ScopedHostTransferStaging staging(api, span, alignof(std::max_align_t));
                if (staging.fatal_error()) {
                    if (failed_arg_index != nullptr) *failed_arg_index = args[first_idx].arg_index;
                    return staging.status();
                }
                if (staging) {
                    uint8_t *dst = staging.data();
                    size_t cursor = 0;
                    auto pack_band_sequential = [&](const std::vector<size_t> &band) {
                        for (size_t idx : band) {
                            const StagedTempArg &arg = args[idx];
                            const size_t offset =
                                static_cast<size_t>(reinterpret_cast<uintptr_t>(arg.dev_ptr) - base_addr);
                            if (offset > cursor) {
                                std::memset(dst + cursor, 0, offset - cursor);
                            }
                            std::memcpy(dst + offset, arg.host_ptr, arg.size);
                            cursor = offset + arg.size;
                        }
                    };
                    if (h2d_payload_bytes >= kParallelCopyMinBytes && detail::copy_hardware_concurrency() >= 4u) {
                        bool packed_parallel = false;
                        try {
                            std::vector<detail::CopySegment> segments;
                            segments.reserve(coalesced_h2d_count);
                            // Alignment gaps are zeroed before publishing payload copies; staging
                            // destination slices are strictly disjoint because they come from
                            // monotonic RetainedTempBump::acquire() offsets.
                            auto collect_band = [&](const std::vector<size_t> &band) {
                                for (size_t idx : band) {
                                    const StagedTempArg &arg = args[idx];
                                    const size_t offset =
                                        static_cast<size_t>(reinterpret_cast<uintptr_t>(arg.dev_ptr) - base_addr);
                                    if (offset > cursor) {
                                        std::memset(dst + cursor, 0, offset - cursor);
                                    }
                                    segments.push_back(
                                        {dst + offset, static_cast<const uint8_t *>(arg.host_ptr), arg.size}
                                    );
                                    cursor = offset + arg.size;
                                }
                            };
                            collect_band(in_band);
                            collect_band(inout_band);
                            detail::parallel_copy_segments(segments.data(), segments.size(), h2d_payload_bytes);
                            packed_parallel = true;
                        } catch (const std::bad_alloc &) {
                            cursor = 0;
                        }
                        if (!packed_parallel) {
                            pack_band_sequential(in_band);
                            pack_band_sequential(inout_band);
                        }
                    } else {
                        pack_band_sequential(in_band);
                        pack_band_sequential(inout_band);
                    }
                    const int rc = api->copy_to_device(reinterpret_cast<void *>(base_addr), dst, span);
                    if (rc != 0) {
                        if (failed_arg_index != nullptr) *failed_arg_index = args[first_idx].arg_index;
                        return rc;
                    }
                    copied_h2d_coalesced = true;
                }
            }
        }
    }

    auto copy_band_direct = [&](const std::vector<size_t> &band) -> int {
        for (size_t idx : band) {
            const StagedTempArg &arg = args[idx];
            if (!arg.needs_copy_in || arg.size == 0) continue;
            const int rc = copy_input(arg);
            if (rc != 0) {
                if (failed_arg_index != nullptr) *failed_arg_index = arg.arg_index;
                return rc;
            }
        }
        return 0;
    };

    if (!copied_h2d_coalesced) {
        if (const int rc = copy_band_direct(in_band); rc != 0) return rc;
        if (const int rc = copy_band_direct(inout_band); rc != 0) return rc;
    }
    if (const int rc = copy_band_direct(direct_band); rc != 0) return rc;
    return 0;
}

// Coalesce tightly packed outputs within this run's retained range. The
// device order can differ from argument order, so scatter to the accepted
// host addresses in the original argument order, including direct copies.
template <typename DeviceAddress, typename OnCopyError = NoopCopyError>
inline int copy_back_retained_temp_outputs(
    const HostTensorTransfers &transfers, DeviceAddress device_address, const HostApi *api, void *retained_raw,
    size_t retained_size, int *last_failed_index = nullptr, OnCopyError on_copy_error = {}
) {
    if (last_failed_index != nullptr) *last_failed_index = -1;
    if (transfers.outputs.none()) return 0;
    const auto &args = *transfers.args;
    const int count = args.tensor_count();
    if (api == nullptr) return -1;

    struct Candidate {
        int arg_index = -1;
        size_t offset = 0;
        size_t size = 0;
    };

    std::vector<uint8_t> in_coalesced;
    std::vector<size_t> coalesced_offset;
    ScopedHostTransferStaging staging(nullptr, 0, alignof(std::max_align_t));
    bool has_coalesced_run = false;
    int coalesced_rc = 0;

    // Planning allocations must never throw out of copy-back: on std::bad_alloc,
    // drop planning state and fall through to the zero-allocation direct loop so
    // callers can finish releasing the bindings.
    try {
        std::vector<Candidate> candidates;
        if (count >= 2 && api->has_host_transfer_staging() && retained_raw != nullptr && retained_size != 0) {
            const uintptr_t retained_base = reinterpret_cast<uintptr_t>(retained_raw);
            for (int i = 0; i < count; ++i) {
                if (!transfers.outputs[i]) continue;
                const size_t size = args.tensor(i).nbytes();
                if (size > kCoalesceMaxTensorBytes) continue;
                const uintptr_t dev_addr = reinterpret_cast<uintptr_t>(device_address(i));
                if (dev_addr < retained_base) continue;
                const size_t offset = static_cast<size_t>(dev_addr - retained_base);
                if (offset > retained_size || size > retained_size - offset) continue;
                candidates.push_back({i, offset, size});
            }
        }

        size_t best_start = 0;
        size_t best_count = 0;
        size_t best_span = 0;
        if (candidates.size() >= 2) {
            std::sort(candidates.begin(), candidates.end(), [](const Candidate &a, const Candidate &b) {
                if (a.offset != b.offset) return a.offset < b.offset;
                return a.arg_index < b.arg_index;
            });
            size_t run_start = 0;
            while (run_start < candidates.size()) {
                const size_t run_base = candidates[run_start].offset;
                size_t run_end = run_base + candidates[run_start].size;
                size_t run_idx = run_start + 1;
                while (run_idx < candidates.size()) {
                    const Candidate &next = candidates[run_idx];
                    if (next.offset < run_end) break;
                    const size_t gap = next.offset - run_end;
                    if (gap >= RetainedTempBump::kAlignment) break;
                    const size_t rel_off = next.offset - run_base;
                    if (rel_off > kCoalesceMaxSpanBytes || next.size > kCoalesceMaxSpanBytes - rel_off) break;
                    run_end = next.offset + next.size;
                    ++run_idx;
                }
                const size_t run_count = run_idx - run_start;
                if (run_count > best_count) {
                    best_start = run_start;
                    best_count = run_count;
                    best_span = run_end - run_base;
                }
                run_start = run_idx;
            }
        }

        if (best_count >= 2 && best_span > 0) {
            in_coalesced.assign(static_cast<size_t>(count), 0);
            coalesced_offset.assign(static_cast<size_t>(count), 0);
            ScopedHostTransferStaging acquired(api, best_span, alignof(std::max_align_t));
            if (acquired.fatal_error()) {
                const int fatal_rc = acquired.status();
                for (int i = 0; i < count; ++i) {
                    if (!transfers.outputs[i]) continue;
                    if (device_address(i) == nullptr) continue;
                    if (last_failed_index != nullptr) *last_failed_index = i;
                    on_copy_error(i, fatal_rc);
                    break;
                }
                return fatal_rc;
            }
            if (acquired) {
                const size_t run_base = candidates[best_start].offset;
                const uintptr_t dev_base = reinterpret_cast<uintptr_t>(retained_raw) + run_base;
                for (size_t k = best_start; k < best_start + best_count; ++k) {
                    const Candidate &c = candidates[k];
                    in_coalesced[static_cast<size_t>(c.arg_index)] = 1;
                    coalesced_offset[static_cast<size_t>(c.arg_index)] = c.offset - run_base;
                }
                coalesced_rc =
                    api->copy_from_device(acquired.data(), reinterpret_cast<const void *>(dev_base), best_span);
                if (coalesced_rc == 0) {
                    staging = std::move(acquired);
                    has_coalesced_run = true;
                } else if (is_fatal_device_copy_error(coalesced_rc)) {
                    // Device-fatal copy failure: do not retry per-output copies on the
                    // failed span; surface coalesced_rc for the selected outputs below.
                    acquired.reset();
                    has_coalesced_run = true;
                } else {
                    // Recoverable/per-slice copy failure: release staging and fall back
                    // to per-output direct D2H in argument order so independent outputs
                    // still complete and only actually failing outputs are reported.
                    acquired.reset();
                    has_coalesced_run = false;
                    coalesced_rc = 0;
                }
            }
        }
    } catch (const std::bad_alloc &) {
        staging.reset();
        in_coalesced.clear();
        coalesced_offset.clear();
        has_coalesced_run = false;
        coalesced_rc = 0;
    }

    const bool coalesced_fatal = has_coalesced_run && is_fatal_device_copy_error(coalesced_rc);
    int rc = coalesced_fatal ? coalesced_rc : 0;
    for (int i = 0; i < count; ++i) {
        if (!transfers.outputs[i]) continue;
        const void *src = device_address(i);
        if (src == nullptr) continue;
        const auto &host = args.tensor(i);
        void *dst = host.data_as<void>();
        const size_t size = host.nbytes();
        if (has_coalesced_run && in_coalesced[static_cast<size_t>(i)] != 0) {
            if (coalesced_rc != 0) {
                rc = coalesced_rc;
                if (last_failed_index != nullptr) *last_failed_index = i;
                on_copy_error(i, coalesced_rc);
            } else {
                std::memcpy(dst, staging.data() + coalesced_offset[static_cast<size_t>(i)], size);
            }
            continue;
        }
        if (coalesced_fatal) continue;
        const int copy_rc = api->copy_from_device(dst, src, size);
        if (copy_rc != 0) {
            if (!is_fatal_device_copy_error(rc)) rc = copy_rc;
            if (last_failed_index != nullptr) *last_failed_index = i;
            on_copy_error(i, copy_rc);
            if (is_fatal_device_copy_error(copy_rc)) return copy_rc;
        }
    }
    return rc;
}

}  // namespace simpler::host_transfer
