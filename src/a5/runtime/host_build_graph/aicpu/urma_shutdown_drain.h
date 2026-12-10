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

#include <cstring>

#include "aicpu/cache_maintenance.h"
#include "aicpu/device_time.h"
#include "comm/async/backends/urma/queue_drain.h"
#include "platform_comm/async/io.h"
#include "scheduler/scheduler_watchdog.h"
#include "scheduler/wire_types.h"
#include "spin_hint.h"

namespace simpler::percounter {

struct AicpuQueueMemory {
    template <typename T>
    bool read(uint64_t address, T &value) const {
        const auto *ptr = reinterpret_cast<const T *>(address);
        cache_invalidate_range(ptr, sizeof(T));
        if constexpr (std::is_integral_v<T>) {
            value = __atomic_load_n(ptr, __ATOMIC_ACQUIRE);
        } else {
            // The binding and the queue metadata no longer have a producer.
            std::memcpy(&value, ptr, sizeof(T));
        }
        return true;
    }

    template <typename T>
    bool write(uint64_t address, T value) const {
        auto *ptr = reinterpret_cast<T *>(address);
        __atomic_store_n(ptr, value, __ATOMIC_RELEASE);
        cache_flush_range(ptr, sizeof(T));
        comm::async::HostAtomicIo{}.device_barrier();
        return true;
    }
};

template <typename Memory, typename Expired>
UrmaDrainReport
inspect_shutdown_urma(const PercounterControl &control, bool cores_retired, const Memory &memory, Expired expired) {
    UrmaDrainReport report{};
    if (control.urma.count == 0) {
        report.state = UrmaDrainState::READY;
        return report;
    }
    if (!cores_retired) {
        report.state = UrmaDrainState::CORES_NOT_RETIRED;
        return report;
    }

    const auto base = reinterpret_cast<uint64_t>(&control);
    const auto offset = control.urma.offset;
    if (offset < sizeof(control) || offset % alignof(UrmaRunBinding) != 0 || offset > control.image_bytes ||
        control.image_bytes > UINT64_MAX - base ||
        control.urma.count > (control.image_bytes - offset) / sizeof(UrmaRunBinding)) {
        report.state = UrmaDrainState::FAILED;
        report.reason = UrmaDrainReason::BINDING;
        return report;
    }

    for (uint32_t domain = 0; domain < control.urma.count; ++domain) {
        UrmaRunBinding binding{};
        report.domain_index = domain;
        if (!memory.read(base + offset + uint64_t{domain} * sizeof(binding), binding)) {
            report.state = UrmaDrainState::FAILED;
            report.reason = UrmaDrainReason::BINDING;
            return report;
        }
        uint32_t row = 0;
        for (;;) {
            const auto state = comm::async::urma::scan_stopped_queues<true>(memory, binding, row, expired, report);
            if (state == UrmaQueueState::READY) break;
            if (state == UrmaQueueState::FAILED) {
                report.state = UrmaDrainState::FAILED;
                return report;
            }
            if (expired()) {
                report.state = UrmaDrainState::TIMED_OUT;
                return report;
            }
            SPIN_WAIT_HINT();
        }
    }
    UrmaDrainReport ready{};
    ready.state = UrmaDrainState::READY;
    return ready;
}

inline UrmaDrainState drain_urma_on_shutdown(PercounterControl &control, uint64_t timeout_cycles, bool cores_retired) {
    const AicpuQueueMemory memory;
    const uint64_t start = get_sys_cnt_aicpu();
    const auto report = inspect_shutdown_urma(control, cores_retired, memory, [&] {
        return scheduler_watchdog_expired(start, get_sys_cnt_aicpu(), timeout_cycles);
    });
    control.urma_drain = report;
    cache_flush_range(&control.urma_drain, sizeof(control.urma_drain));
    comm::async::HostAtomicIo{}.device_barrier();
    memory.write(reinterpret_cast<uint64_t>(&control.urma_drain.completed_epoch), control.async_run_epoch);
    return report.state;
}

}  // namespace simpler::percounter
