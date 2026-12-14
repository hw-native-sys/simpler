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
/**
 * @file device_run_result_aicpu.h
 * @brief AICPU-side publication of one run's terminal record.
 *
 * See `common/device_run_result.h` for why the region exists. The publisher's
 * obligations, all of which this helper carries:
 *
 *   - Run **once per run, from the run's sole cleanup owner**, after the last
 *     work that could still change the run's outcome, so the record is the
 *     run's final state rather than one thread's view of it.
 *   - Run **before the kernel returns**, so the write precedes the fence that
 *     releases any successor to reset the shared state it was folded from.
 *   - Commit the verdict after the header and any diagnostic payload.
 *     The A5 recovery observer can inspect a failure before Core retirement.
 *     A2/A3 needs explicit cache writeback before Host DMA.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "aicpu/cache_maintenance.h"
#include "aicpu/device_run_result_base_aicpu.h"
#include "common/device_run_result.h"
#include "common/run_terminal_accumulator.h"

// Entry owns the prefix after prior physical exit. The replay evidence
// and peer cancellation word live beyond the prefix.
inline void aicpu_invalidate_run_terminal(uint64_t region_base) {
    if (region_base == 0) return;
    auto *region = reinterpret_cast<DeviceRunResultRegion *>(region_base);
    region->verdict = static_cast<uint32_t>(DeviceRunVerdict::None);
    cache_flush_range(&region->verdict, sizeof(region->verdict));
}

inline bool aicpu_publish_run_terminal(
    uint64_t region_base, DeviceRunVerdict verdict, int32_t completion_code, DeviceRunCodeSource code_source,
    const void *payload, size_t payload_bytes
) {
    if (region_base == 0) return false;
    if (payload_bytes > DEVICE_RUN_RESULT_PAYLOAD_BYTES) return false;
    if (payload == nullptr) payload_bytes = 0;

    if (verdict == DeviceRunVerdict::Ok) {
        if (completion_code != 0 || code_source != DeviceRunCodeSource::None || payload_bytes != 0) return false;
    } else if (verdict == DeviceRunVerdict::Error) {
        if (completion_code == 0 || !device_run_code_source_is_failure(code_source)) return false;
    } else {
        return false;
    }

    auto *region = reinterpret_cast<DeviceRunResultRegion *>(region_base);
    if (payload_bytes != 0) {
        std::memcpy(region->payload, payload, payload_bytes);
    }
    region->payload_bytes = static_cast<uint32_t>(payload_bytes);
    region->completion_code = completion_code;
    region->code_source = static_cast<uint32_t>(code_source);
    cache_flush_range(region, offsetof(DeviceRunResultRegion, payload) + payload_bytes);
    __atomic_store_n(&region->verdict, static_cast<uint32_t>(verdict), __ATOMIC_RELEASE);
    cache_flush_range(&region->verdict, sizeof(region->verdict));
    return true;
}

/**
 * Carries a run's terminal record across the gap the four executors share:
 * the record is decided where the runtime's shared state is still valid, and
 * published where the run's teardown is already finished.
 *
 * `take` snapshots the runtime result before teardown. The runtime cleanup
 * owner calls `handoff` after teardown; the native completion owner publishes
 * only after every callback's work and local destructors finish. The runtime
 * rendezvous makes this snapshot visible to its cleanup owner.
 *
 * The handoff consumes the snapshot.
 */
class RunTerminalPublisher {
public:
    void take(RunTerminalSelection selection, const void *payload, size_t payload_bytes) {
        selection_ = selection;
        payload_bytes_ = 0;
        if (selection.verdict != DeviceRunVerdict::Error || payload == nullptr) return;
        if (payload_bytes == 0 || payload_bytes > DEVICE_RUN_RESULT_PAYLOAD_BYTES) return;
        std::memcpy(payload_, payload, payload_bytes);
        payload_bytes_ = static_cast<uint32_t>(payload_bytes);
    }

    bool snapshot_is_ok() const { return selection_.verdict == DeviceRunVerdict::Ok; }

    bool handoff() {
        const auto selection = selection_;
        const auto bytes = payload_bytes_;
        selection_ = {};
        payload_bytes_ = 0;
        return aicpu_accept_runtime_terminal(selection, bytes != 0 ? payload_ : nullptr, bytes);
    }

private:
    RunTerminalSelection selection_{};
    uint32_t payload_bytes_{0};
    uint8_t payload_[DEVICE_RUN_RESULT_PAYLOAD_BYTES]{};
};
