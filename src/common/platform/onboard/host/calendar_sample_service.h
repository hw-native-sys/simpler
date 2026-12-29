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

#include <acl/acl.h>
#include <runtime/rt.h>

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#include "common/strace.h"
#include "common/unified_log.h"
#include "host/memory_allocator.h"
#include "runtime_status/error_codes.h"

// One context owns both pools. A reserved Host block counts against admission
// through training, even when the device block is already available to another run.
class CalendarSampleService {
    static constexpr size_t alignment = 64;
    struct Block {
        void *allocation{};
        size_t capacity{};
        void *data() const {
            const auto p = reinterpret_cast<uintptr_t>(allocation);
            return reinterpret_cast<void *>((p + alignment - 1) & ~(alignment - 1));
        }
    };
    using Lease = std::shared_ptr<Block>;
    using Pool = std::vector<Lease>;

    struct Job {
        Lease device, host;
        size_t bytes{};
        std::function<void(const void *)> train;
        uint64_t inv{}, hid{};
        int64_t queued{};
        std::unique_ptr<Job> next;
    };

    // The run can keep references to this ticket after the sole job has moved.
    using Ticket = std::unique_ptr<Job>;

    struct Queue {
        std::mutex mutex;
        std::condition_variable ready;
        Ticket first;
        Job *last{};
        bool stopped{};

        void push(Ticket &job, std::function<void(const void *)> train = {}) {
            {
                std::lock_guard<std::mutex> lock(mutex);
                if (stopped || !job) return;
                if (train) {
                    job->train = std::move(train);
#if SIMPLER_HOST_STRACE
                    job->inv = simpler::strace::StraceScope::current_inv();
                    job->hid = simpler::strace::StraceScope::current_hid();
#endif
                }
                job->queued = STRACE_NOW_NS();
                auto *tail = job.get();
                (last ? last->next : first) = std::move(job);
                last = tail;
            }
            ready.notify_one();
        }

        Ticket pop() {
            std::unique_lock<std::mutex> lock(mutex);
            ready.wait(lock, [this] {
                return stopped || first;
            });
            if (!first) return {};
            auto job = std::move(first);
            first = std::move(job->next);
            if (!first) last = nullptr;
            return job;
        }

        void stop() {
            {
                std::lock_guard<std::mutex> lock(mutex);
                stopped = true;
            }
            ready.notify_one();
        }
    };

public:
    ~CalendarSampleService() { abandon(); }

    // Only the next admitted Program initialization can reopen a cleanly
    // closed service. Both queues are drained and their threads joined.
    void reopen() {
        if (!closing_ || abandoned_ || stream_ || !device_.empty() || !host_.empty()) return;
        context_ = nullptr;
        allocator_ = nullptr;
        blocked_ = false;
        read_.stopped = cpu_.stopped = closing_ = false;
    }

    int reserve(
        size_t bytes, void **device, size_t &device_capacity, std::shared_ptr<void> &owner, MemoryAllocator &allocator,
        size_t capacity, int32_t timeout_ms
    ) try {
        device_capacity = 0;
        if (!device || owner || !bytes || bytes > SIZE_MAX - (alignment - 1)) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
        *device = nullptr;
        std::lock_guard<std::mutex> lock(reserve_mutex_);
        if (closing_) return PTO_RUNTIME_ERR_INVALID_STATE;
        if (blocked_) {
            // A cold miss requests one retry on the reader. The ticket is
            // empty while that retry is queued or waiting on its stream.
            read_.push(pending_);
            return PTO_RUNTIME_ERR_INVALID_STATE;
        }
        aclrtContext current{};
        const int rc = aclrtGetCurrentContext(&current);
        if (rc != 0) return rc;
        if (!current || (context_ && (current != context_ || allocator_ != &allocator)))
            return PTO_RUNTIME_ERR_INVALID_STATE;
        if (!context_) {
            context_ = current;
            allocator_ = &allocator;
            timeout_ms_ = timeout_ms;
        }
        auto ticket = std::make_shared<Ticket>(std::make_unique<Job>());
        auto &job = **ticket;
        job.bytes = bytes;
        int status = acquire(host_, capacity, bytes, true, job.host);
        if (status == 0) status = acquire(device_, capacity, bytes, false, job.device);
        if (status != 0) return status;
        if (!trainer_.joinable())
            trainer_ = std::thread([this] {
                train_samples();
            });
        if (!reader_.joinable())
            reader_ = std::thread([this] {
                read_samples();
            });
        *device = job.device->data();
        device_capacity = job.device->capacity;
        owner = std::move(ticket);
        return 0;
    } catch (...) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }

    // The caller has proved physical retirement of both device streams.
    void submit(std::shared_ptr<void> owner, std::function<void(const void *)> train) {
        if (!owner || !train) return;
        auto &ticket = *std::static_pointer_cast<Ticket>(owner);
        read_.push(ticket, std::move(train));
    }

    // Pending DMA and training retain their own references. Only the
    // pool can lend an idle block while the reservation lock is held.
    int reclaim_idle_host(bool &reclaimed) {
        std::lock_guard<std::mutex> lock(reserve_mutex_);
        if (closing_ || abandoned_) return 0;
        for (auto &block : host_) {
            if (block.use_count() != 1 || !block->allocation) continue;
            const int rc = release(*block, true);
            if (rc != 0) return rc;
            reclaimed = true;
        }
        return 0;
    }

    // Called on the runner's attached context, before releasing its allocator.
    int close() {
        stop();
        if (pending_) {
            const int rc = aclrtSynchronizeStreamWithTimeout(stream_, timeout_ms_);
            if (rc != 0) return rc;
            pending_.reset();
        }
        if (stream_) {
            const int rc = rtStreamDestroy(stream_);
            if (rc != 0) return rc;
            stream_ = nullptr;
        }
        for (auto *pool : {&device_, &host_}) {
            for (auto &block : *pool) {
                if (block.use_count() != 1) return PTO_RUNTIME_ERR_INVALID_STATE;
                const int rc = release(*block, pool == &host_);
                if (rc != 0) return rc;
            }
            pool->clear();
        }
        return 0;
    }

    // Stop host readers before a reset attempt. Retain unconfirmed DMA
    // buffers while the device remains quarantined.
    void stop_for_device_failure() {
        abandoned_ = true;
        stop();
    }

    // An abandoned device context can no longer service SDK cleanup calls.
    void abandon() {
        stop_for_device_failure();
        pending_.reset();
        stream_ = nullptr;
        device_.clear();
        host_.clear();
    }

private:
    int release(Block &block, bool host) {
        if (!block.allocation) return 0;
        const int rc = host ? rtFreeHost(block.allocation) : allocator_->free(block.allocation);
        // A failed free leaves the address available only for cleanup.
        block.capacity = 0;
        if (rc == 0) block.allocation = nullptr;
        return rc;
    }

    // An idle block has only the pool's reference. Growth never moves a
    // borrowed address. A failed allocation's non-null output is cleanup only.
    int acquire(Pool &pool, size_t limit, size_t bytes, bool host, Lease &lease) {
        size_t used = 0;
        Lease *idle = nullptr;
        for (auto &block : pool) {
            if (block.use_count() != 1) {
                ++used;
                continue;
            }
            if (!idle || ((*idle)->capacity < bytes) ||
                (block->capacity >= bytes && block->capacity < (*idle)->capacity))
                idle = &block;
        }
        if (used >= limit) return SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE;
        if (!idle) {
            pool.push_back(std::make_shared<Block>());
            idle = &pool.back();
        }
        auto &block = **idle;
        if (block.capacity < bytes) {
            int rc = release(block, host);
            if (rc != 0) return rc;
            const size_t size = bytes + alignment - 1;
            if (host) rc = rtMallocHost(&block.allocation, size, 0);
            else block.allocation = allocator_->alloc(size, &rc);
            if (rc != 0) return rc;
            if (!block.allocation) return PTO_RUNTIME_ERR_INTERNAL;
            block.capacity = bytes;
        }
        lease = *idle;
        return 0;
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lock(reserve_mutex_);
            closing_ = true;
        }
        read_.stop();
        if (reader_.joinable()) reader_.join();
        cpu_.stop();
        if (trainer_.joinable()) trainer_.join();
    }

    void read_samples() {
        while (auto job = read_.pop()) {
            if (abandoned_ || (blocked_ && job->train)) continue;
            STRACE_CONTEXT(job->inv, job->hid, 0);
            STRACE_HOST_SPAN_AT("chip.run.calendar.read_queue", job->queued, STRACE_NOW_NS() - job->queued, 0);
            if (!stream_) {
                const int attach = aclrtSetCurrentContext(context_);
                const int rc = attach != 0 ? attach : rtStreamCreate(&stream_, 0);
                if (rc != 0 || !stream_) {
                    LOG_WARN("Calendar sample stream unavailable: %d", rc);
                    if (stream_) blocked_ = true;
                    continue;
                }
            }
            {
                STRACE("chip.run.calendar.readback");
                // A failed drain leaves a buffer pair without a training
                // callback. Its only remaining operation is the stream wait.
                int rc = 0;
                if (job->train)
                    rc = rtMemcpyAsync(
                        job->host->data(), job->bytes, job->device->data(), job->bytes, RT_MEMCPY_DEVICE_TO_HOST,
                        stream_
                    );
                // Even a rejected enqueue can leave DMA accessing both buffers.
                const int sync = aclrtSynchronizeStreamWithTimeout(stream_, timeout_ms_);
                if (sync != 0) {
                    auto discard = std::exchange(job->train, {});
                    {
                        std::lock_guard<std::mutex> lock(reserve_mutex_);
                        blocked_ = true;
                        pending_ = std::move(job);
                    }
                    LOG_WARN("Calendar sample readback drain failed: %d", sync);
                    continue;
                }
                if (!job->train) {
                    job.reset();
                    blocked_ = false;
                    continue;
                }
                job->device.reset();
                if (rc != 0) {
                    LOG_WARN("Calendar sample readback failed: %d", rc);
                    continue;
                }
            }
            cpu_.push(job);
        }
    }

    void train_samples() {
        while (auto job = cpu_.pop()) {
            if (abandoned_) continue;
            STRACE_CONTEXT(job->inv, job->hid, 0);
            STRACE_HOST_SPAN_AT("chip.run.calendar.train_queue", job->queued, STRACE_NOW_NS() - job->queued, 0);
            STRACE("chip.run.calendar.train");
            try {
                job->train(job->host->data());
            } catch (...) {
                LOG_WARN("Calendar training failed");
            }
        }
    }

    std::mutex reserve_mutex_;
    Pool device_, host_;
    MemoryAllocator *allocator_{};
    aclrtContext context_{};
    rtStream_t stream_{};
    int32_t timeout_ms_{};
    bool closing_{};
    std::atomic<bool> abandoned_{false}, blocked_{false};
    Queue read_, cpu_;
    std::thread reader_, trainer_;
    Ticket pending_;
};
