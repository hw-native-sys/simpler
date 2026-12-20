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

#include <atomic>
#include <cstddef>
#include <cstdint>

#include "common/memory_barrier.h"
#include "common/platform_config.h"

namespace simpler::tmr {
// Task tokens, early-dispatch doorbells and EXIT share DATA_MAIN_BASE.
// Announce a register writer before checking the closed mask. Sequential
// consistency prevents the writer and the retirement claimant both seeing zero.
class CorePublication {
    static constexpr int kWords = (PLATFORM_MAX_CORES + 63) / 64;
    struct alignas(64) Mask {
        std::atomic<uint64_t> words[kWords]{};
    };
    Mask closed_;
    Mask writers_[PLATFORM_MAX_AICPU_THREADS];
    std::atomic<uint32_t> doorbells_[PLATFORM_MAX_CORES]{};

    bool idle(int core) const {
        if (doorbells_[core].load() != 0) return false;
        for (const auto &writer : writers_)
            if (writer.words[core / 64].load() & (1ULL << (core % 64))) return false;
        return true;
    }

public:
    using CoreMask = uint64_t[kWords];

    void reset() {
        for (auto &word : closed_.words)
            word.store(0, std::memory_order_relaxed);
        for (auto &writer : writers_)
            for (auto &word : writer.words)
                word.store(0, std::memory_order_relaxed);
        for (auto &count : doorbells_)
            count.store(0, std::memory_order_relaxed);
    }

    // Each scheduler owns one slot. Drain the entire batch of MMIO writes
    // before allowing retirement to send EXIT to any of its targets.
    template <typename Write>
    bool publish_batch(int thread, const CoreMask &cores, Write write) {
        auto &writer = writers_[thread];
        bool open = true;
        for (int w = 0; w < kWords; ++w) {
            if (!cores[w]) continue;
            writer.words[w].store(cores[w]);
            if (closed_.words[w].load() & cores[w]) open = false;
        }
        if (open) {
            write();
            wmb();
        }
        for (int w = 0; w < kWords; ++w)
            if (cores[w]) writer.words[w].store(0, std::memory_order_release);
        return open;
    }

    // A staged-bit claimant may also be the orchestrator. It has no scheduler
    // slot and cannot borrow one from a concurrently publishing scheduler.
    template <typename Write>
    bool publish_doorbell(int core, Write write) {
        doorbells_[core].fetch_add(1);
        const bool open = !(closed_.words[core / 64].load() & (1ULL << (core % 64)));
        if (open) {
            write();
            wmb();
        }
        doorbells_[core].fetch_sub(1, std::memory_order_release);
        return open;
    }

    struct ClosedGroup {
        const CorePublication *publication;
        const int32_t *ids;
        static bool ready(const void *context, size_t i) {
            const auto &group = *static_cast<const ClosedGroup *>(context);
            return group.publication->idle(group.ids[i]);
        }
    };

    // Never spin here. The platform polls individual writers and EXIT ACKs
    // together so even a suspended writer cannot hold up unrelated targets.
    ClosedGroup close(const int32_t *ids, size_t count) {
        CoreMask cores{};
        for (size_t i = 0; i < count; ++i)
            cores[ids[i] / 64] |= 1ULL << (ids[i] % 64);
        for (int w = 0; w < kWords; ++w)
            if (cores[w]) closed_.words[w].fetch_or(cores[w]);
        return {this, ids};
    }
};
}  // namespace simpler::tmr
