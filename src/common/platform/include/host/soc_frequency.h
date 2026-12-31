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

#include <algorithm>
#include <functional>
#include <mutex>
#include <ostream>
#include <utility>
#include <vector>

#include "common/dfx_execution.h"
#include "common/frequency_ring.h"
#include "common/memory_barrier.h"
#include "host/chip_swimlane_runs.h"

namespace simpler::dfx {
struct FrequencyReader {
    const FrequencyRing *ring{};
    std::function<int(void *, const void *, size_t)> copy;

    std::vector<FrequencyPoint> window(uint64_t cut, uint64_t end, uint64_t *overwritten = nullptr) const noexcept try {
        if (overwritten) *overwritten = 0;
        const size_t count = FrequencyRing::count(cut);
        if (!ring || !copy || !count) return {};
        const uint32_t limit = cut >> 32;
        const size_t offset = (limit - count) % FrequencyRing::capacity;
        const size_t first = std::min(count, FrequencyRing::capacity - offset);
        std::vector<FrequencyPoint> points(count);
        if (copy(points.data(), ring->samples + offset, first * sizeof(FrequencyPoint)) != 0) return {};
        if (first < count && copy(points.data() + first, ring->samples, (count - first) * sizeof(FrequencyPoint)) != 0)
            return {};
        // The producer reserves before writing. Read its cursor last so a
        // concurrent lap only discards the overwritten prefix, with no retry.
        uint64_t cursor = 0;
        if (copy(&cursor, &ring->cursor, sizeof(cursor)) != 0) return {};
        const uint32_t newer = static_cast<uint32_t>(cursor) - limit;
        const size_t available = newer < FrequencyRing::capacity ? FrequencyRing::capacity - newer : 0;
        const size_t keep = std::min(count, available);
        if (overwritten) *overwritten = static_cast<uint32_t>(cut) - keep;
        points.erase(points.begin(), points.begin() + (count - keep));
        uint64_t previous = 0;
        for (const auto &point : points) {
            if (!point.mhz || point.cycle <= previous || point.cycle >= end) return {};
            previous = point.cycle;
        }
        return points;
    } catch (...) {
        return {};
    }
};

struct FrequencyExport {
    std::function<FrequencyReader()> open;
    FrequencyReader reader;
    std::mutex scratch;
    size_t empty{}, failed{}, overwritten{};

    void bind(uint64_t &dst, const std::function<int(void *, const void *, size_t)> &upload, int device_id) noexcept
        try {
        auto create = std::exchange(open, {});
        auto source = create();
        if (!source.ring) return;
        const auto address = reinterpret_cast<uint64_t>(source.ring);
        if (!upload) {
            dst = address;
            wmb();
        } else if (upload(&dst, &address, sizeof(address)) != 0) {
            LOG_WARN("ChipSwimlane: cannot publish the frequency ring on device %d", device_id);
            return;
        }
        reader = std::move(source);
    } catch (...) {
        LOG_WARN("ChipSwimlane: cannot bind the frequency ring on device %d", device_id);
    }

    void write(std::ostream &out, const DfxExecutionEndRecord &end) {
        if (!reader.ring) return;
        // The live replay and sealed-run writers share one fixed scratch
        // allowance. Never borrow the budget needed for the next END.
        static_assert(FrequencyRing::capacity * sizeof(FrequencyPoint) <= runs::kWriterScratchBytes);
        std::lock_guard<std::mutex> lock(scratch);
        const auto cut = dfx_feature_end(end, DfxExecutionFeature::ChipSwimlane).resource;
        uint64_t lost = 0;
        const auto points = reader.window(cut, end.end_cycle, &lost);
        overwritten += lost;
        if (!FrequencyRing::count(cut)) ++empty;
        else if (points.empty() && lost < static_cast<uint32_t>(cut)) ++failed;
        out << "  \"soc_frequency\": {\"period_ns\": " << kFrequencyPeriodNs << ", \"aicore_mhz\": [";
        for (size_t i = 0; i < points.size(); ++i) {
            if (i) out << ", ";
            out << "[" << points[i].cycle << ", " << points[i].mhz << "]";
        }
        out << "]},\n";
    }

    void reset(int device_id) {
        if (empty || failed || overwritten) {
            LOG_INFO(
                "ChipSwimlane: frequency windows on device %d: no_samples=%zu failed=%zu overwritten=%zu", device_id,
                empty, failed, overwritten
            );
        }
        empty = failed = overwritten = 0;
        open = {};
        reader = {};
    }
};
}  // namespace simpler::dfx
