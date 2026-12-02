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
#include <atomic>
#include <cstdint>

namespace cpu7 {

constexpr int owners = 3;
constexpr int watched_per_owner = 6;
constexpr int cores_per_owner = 24;
constexpr int first_offset = cores_per_owner - watched_per_owner;
constexpr uint32_t watched_mask = ((uint32_t{1} << watched_per_owner) - 1) << first_offset;

enum class Phase : uint64_t { Off, Active, Stopping, Quiet };
enum class Mode { Off, On, ProbeOff, ProbeOn, DropHints, FalseHints };

constexpr bool requested(Mode mode) { return mode != Mode::Off && mode != Mode::ProbeOff; }
constexpr bool instrumented(Mode mode) { return mode != Mode::Off && mode != Mode::On; }

// This object lives in the AICPU DSO with the existing single-run executor.
// Only the leader resets it, after the previous launch's terminal teardown.
class Observer {
public:
    using Conds = std::array<const volatile uint32_t *, watched_per_owner>;
    uint64_t begin() {
        const auto previous = lifecycle_.load(std::memory_order_acquire);
        const auto generation = (previous & ~phase_mask) + (phase_mask + 1);
        ready_.store(0, std::memory_order_relaxed);
        for (auto &slot : slots_)
            slot.hints.store(0, std::memory_order_relaxed);
        lifecycle_.store(generation | value(Phase::Off), std::memory_order_release);
        return generation;
    }

    uint64_t generation() const { return lifecycle_.load(std::memory_order_acquire) & ~phase_mask; }

    void publish(unsigned owner, const Conds &conds) {
        for (auto *cond : conds)
            if (cond == nullptr) return;
        slots_[owner].conds = conds;
        ready_.fetch_or(uint32_t{1} << owner, std::memory_order_acq_rel);
    }

    bool open(uint64_t generation) {
        if (ready_.load(std::memory_order_acquire) != (uint32_t{1} << owners) - 1) return false;
        auto expected = generation | value(Phase::Off);
        return lifecycle_.compare_exchange_strong(
            expected, generation | value(Phase::Active), std::memory_order_acq_rel
        );
    }

    bool active(uint64_t generation) const {
        return lifecycle_.load(std::memory_order_acquire) == (generation | value(Phase::Active));
    }

    uint32_t take(unsigned owner) { return slots_[owner].hints.exchange(0, std::memory_order_acquire); }

    // Call before any owner can retire or change a register window. An active
    // helper has already entered the OBSERVE entry. It waits on no owner.
    void close(uint64_t generation) {
        auto current = lifecycle_.load(std::memory_order_acquire);
        while ((current & ~phase_mask) == generation) {
            const auto phase = static_cast<Phase>(current & phase_mask);
            if (phase == Phase::Quiet) return;
            if (phase == Phase::Stopping) {
                current = lifecycle_.load(std::memory_order_acquire);
                continue;
            }
            const Phase next = phase == Phase::Off ? Phase::Quiet : Phase::Stopping;
            if (lifecycle_.compare_exchange_weak(current, generation | value(next), std::memory_order_acq_rel) &&
                next == Phase::Quiet)
                return;
        }
    }

    template <bool Probe, typename Read, typename Clock>
    void observe(
        uint64_t generation, Mode mode, Read read, Clock clock, uint64_t &open_tick, uint64_t &quiet_tick,
        uint64_t &reads, uint64_t &changes
    ) {
        if (!open(generation)) return;
        (void)clock;
        if constexpr (Probe) open_tick = clock();
        std::array<std::array<uint32_t, watched_per_owner>, owners> previous{};
        std::array<uint32_t, owners> observed{};
        do {
            for (unsigned owner = 0; owner < owners; ++owner) {
                for (unsigned offset = 0; offset < watched_per_owner; ++offset) {
                    if (!active(generation)) {
                        if constexpr (Probe) quiet_tick = clock();
                        lifecycle_.store(generation | value(Phase::Quiet), std::memory_order_release);
                        return;
                    }
                    auto &slot = slots_[owner];
                    const uint32_t raw = read(slot.conds[offset]);
                    const uint32_t seen = uint32_t{1} << offset;
                    const bool changed = !(observed[owner] & seen) || raw != previous[owner][offset];
                    if constexpr (Probe) {
                        ++reads;
                        changes += changed;
                    }
                    observed[owner] |= seen;
                    previous[owner][offset] = raw;
                    bool publish = changed;
                    if constexpr (Probe) publish = publish && mode != Mode::DropHints;
                    if (publish) slot.hints.fetch_or(seen << first_offset, std::memory_order_release);
                }
                if constexpr (Probe) {
                    if (mode == Mode::FalseHints) slots_[owner].hints.fetch_or(watched_mask, std::memory_order_release);
                }
            }
        } while (true);
    }

    bool quiet(uint64_t generation) const {
        return lifecycle_.load(std::memory_order_acquire) == (generation | value(Phase::Quiet));
    }

private:
    static constexpr uint64_t value(Phase phase) { return static_cast<uint64_t>(phase); }
    static constexpr uint64_t phase_mask = 3;
    struct alignas(64) Slot {
        std::atomic<uint32_t> hints{0};
        Conds conds{};
    };
    static_assert(sizeof(Slot) == 64);
    alignas(64) std::atomic<uint64_t> lifecycle_{value(Phase::Quiet)};
    std::atomic<uint32_t> ready_{0};
    std::array<Slot, owners> slots_{};
};
static_assert(std::atomic<uint64_t>::is_always_lock_free);
static_assert(std::atomic<uint32_t>::is_always_lock_free);

}  // namespace cpu7
