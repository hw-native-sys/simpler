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
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace wse {
enum class BarrierPhase { ARRIVE, READY, RELEASE };

template <class EpochAt>
bool barrier_complete(uint32_t count, EpochAt epoch_at, uint64_t epoch) {
    for (uint32_t i = 0; i < count; ++i)
        if (epoch_at(i) < epoch) return false;
    return true;
}

// Callers own the lock and storage; process-shared and local barriers use the same epoch protocol.
template <class EpochAt, class Check, class Wait, class Notify, class Observe>
bool barrier_round(
    uint32_t rank, uint32_t count, EpochAt epoch_at, Check check, Wait wait, Notify notify, Observe observe
) {
    if (rank >= count) throw std::out_of_range("WSE barrier rank");
    check();
    auto &arrival = epoch_at(rank);
    if (arrival == UINT64_MAX) throw std::overflow_error("WSE barrier epoch exhausted");
    const auto epoch = ++arrival;
    const bool last = barrier_complete(count, epoch_at, epoch);
    observe(rank, epoch, BarrierPhase::ARRIVE);
    if (last) observe(rank, epoch, BarrierPhase::READY);
    notify();
    check();
    while (!barrier_complete(count, epoch_at, epoch)) {
        wait(epoch);
        check();
    }
    observe(rank, epoch, BarrierPhase::RELEASE);
    return last;
}

enum class BarrierUse { KERNEL_BLOCK, TASK_START };

class ReusableBarrier {
public:
    explicit ReusableBarrier(uint32_t count, BarrierUse use = BarrierUse::KERNEL_BLOCK) :
        epochs_(count),
        departed_(count),
        use_(use) {
        if (!count) throw std::invalid_argument("WSE barrier has no members");
    }
    std::function<void(uint32_t, uint64_t, BarrierPhase)> observer;
    void abort() noexcept {
        std::lock_guard lock(mutex_);
        aborted_ = true;
        changed_.notify_all();
    }
    void depart(uint32_t rank) {
        std::lock_guard lock(mutex_);
        departed_.at(rank) = true;
        changed_.notify_all();
    }
    bool wait_for_departure(uint32_t rank, std::chrono::steady_clock::time_point deadline) {
        std::unique_lock lock(mutex_);
        return changed_.wait_until(lock, deadline, [&] {
            return aborted_ || departed_.at(rank);
        }) && !aborted_;
    }
    bool sync(uint32_t rank) {
        std::unique_lock lock(mutex_);
        const auto epoch_at = [&](uint32_t i) -> uint64_t & {
            return epochs_[i];
        };
        try {
            return barrier_round(
                rank, epochs_.size(), epoch_at,
                [&] {
                    if (aborted_) throw std::runtime_error("WSE barrier aborted");
                },
                [&](uint64_t epoch) {
                    const auto ready = [&] {
                        if (aborted_) return true;
                        for (size_t i = 0; i < epochs_.size(); ++i)
                            if (departed_[i] && epochs_[i] < epoch)
                                throw std::runtime_error("WSE Block member exited before barrier");
                        return barrier_complete(epochs_.size(), epoch_at, epoch);
                    };
                    if (use_ == BarrierUse::TASK_START) {
                        changed_.wait(lock, ready);
                    } else if (!changed_.wait_for(lock, std::chrono::seconds(15), ready)) {
                        throw std::runtime_error("WSE Block barrier timeout");
                    }
                },
                [&] {
                    changed_.notify_all();
                },
                [&](uint32_t member, uint64_t epoch, BarrierPhase phase) {
                    if (observer) observer(member, epoch, phase);
                }
            );
        } catch (...) {
            aborted_ = true;
            changed_.notify_all();
            throw;
        }
    }

private:
    std::mutex mutex_;
    std::condition_variable changed_;
    std::vector<uint64_t> epochs_;
    std::vector<bool> departed_;
    const BarrierUse use_;
    bool aborted_ = false;
};
}  // namespace wse
