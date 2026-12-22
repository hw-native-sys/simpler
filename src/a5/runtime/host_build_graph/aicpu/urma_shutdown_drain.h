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
UrmaDrainReport inspect_shutdown_urma_partition(
    const PercounterControl &control, bool cores_retired, const Memory &memory, Expired expired, int32_t part_idx,
    int32_t part_count
) {
    UrmaDrainReport report{};
    if (part_idx < 0 || part_count <= 0 || part_idx >= part_count ||
        (control.urma.flags & ~URMA_RUN_BINDING_EXCLUSIVE_ROWS) != 0) {
        report.state = UrmaDrainState::FAILED;
        report.reason = UrmaDrainReason::BINDING;
        return report;
    }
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
        uint32_t row_lo = 0;
        uint32_t row_hi = UINT32_MAX;
        if (part_count > 1) {
            comm::async::urma::DrainWorkspace info{};
            const bool valid_ws =
                comm::async::urma::shutdown_detail::valid_address(
                    binding.workspace, binding.workspace_bytes, alignof(comm::async::urma::DrainWorkspace)
                ) &&
                binding.workspace_bytes >= sizeof(info) && binding.local_rank < binding.rank_count &&
                binding.jetties_per_core != 0 && binding.jetties_per_core <= comm::async::urma::kMaxJettiesPerCore &&
                binding.rows_per_peer % binding.jetties_per_core == 0 && binding.row_owner != 0 &&
                memory.read(binding.workspace, info) && info.layout == comm::async::urma::kLayoutPerPeer &&
                info.rank_count == binding.rank_count && info.rows_per_peer != 0 &&
                info.rows_per_peer <= comm::async::urma::kMaxDrainRowsPerPeer &&
                info.jetties_per_core == binding.jetties_per_core &&
                uint64_t{info.rank_count} * info.rows_per_peer == info.jetty_count &&
                comm::async::urma::shutdown_detail::contains_rows(
                    binding, info.sq, sizeof(comm::async::urma::DrainSq), info.jetty_count
                ) &&
                comm::async::urma::shutdown_detail::contains_rows(
                    binding, info.scq, sizeof(comm::async::urma::DrainCq), info.jetty_count
                ) &&
                info.rows_per_peer == binding.rows_per_peer &&
                comm::async::urma::shutdown_detail::valid_address(
                    binding.row_owner, uint64_t{info.jetty_count} * sizeof(UrmaRowOwner), alignof(UrmaRowOwner)
                );
            if (valid_ws) {
                row_lo = static_cast<uint32_t>(
                    (uint64_t{info.jetty_count} * static_cast<uint32_t>(part_idx)) / static_cast<uint32_t>(part_count)
                );
                row_hi = static_cast<uint32_t>(
                    (uint64_t{info.jetty_count} * static_cast<uint32_t>(part_idx + 1)) /
                    static_cast<uint32_t>(part_count)
                );
                if (row_lo >= row_hi) continue;
            }
        }
        uint32_t row = row_lo;
        for (;;) {
            bool slice_done = false;
            const auto slice_expired = [&] {
                if (row_hi != UINT32_MAX && report.row != UINT32_MAX && report.row >= row_hi) {
                    slice_done = true;
                    return true;
                }
                return expired();
            };
            const auto state = comm::async::urma::scan_stopped_queues<true>(
                memory, binding, row, slice_expired, report, (control.urma.flags & URMA_RUN_BINDING_EXCLUSIVE_ROWS) != 0
            );
            if (state == UrmaQueueState::READY || slice_done) break;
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

template <typename Memory, typename Expired>
UrmaDrainReport
inspect_shutdown_urma(const PercounterControl &control, bool cores_retired, const Memory &memory, Expired expired) {
    return inspect_shutdown_urma_partition(control, cores_retired, memory, expired, 0, 1);
}

inline UrmaDrainReport merge_shutdown_urma_reports(const UrmaDrainReport *reports, int32_t count) {
    UrmaDrainReport merged{};
    merged.state = UrmaDrainState::READY;
    bool has_issue = false;
    const auto order_row = [](uint32_t row) -> int64_t {
        return row == UINT32_MAX ? -1 : static_cast<int64_t>(row);
    };
    for (int32_t i = 0; i < count; ++i) {
        const auto &r = reports[i];
        if (r.state == UrmaDrainState::READY) continue;
        if (r.state == UrmaDrainState::CORES_NOT_RETIRED) {
            UrmaDrainReport unretired{};
            unretired.state = UrmaDrainState::CORES_NOT_RETIRED;
            return unretired;
        }
        if (!has_issue || r.domain_index < merged.domain_index ||
            (r.domain_index == merged.domain_index && order_row(r.row) < order_row(merged.row))) {
            merged = r;
            has_issue = true;
        }
    }
    return merged;
}

inline UrmaDrainState publish_shutdown_urma_report(const PercounterControl &control, const UrmaDrainReport &report) {
    const uint64_t address = control.urma_report_address;
    if (address == 0 || address % alignof(UrmaDrainReport) != 0) return UrmaDrainState::FAILED;
    auto *target = reinterpret_cast<UrmaDrainReport *>(address);
    *target = report;
    cache_flush_range(target, sizeof(*target));
    comm::async::HostAtomicIo{}.device_barrier();
    AicpuQueueMemory{}.write(address, uint64_t{1});
    return report.state;
}

inline UrmaDrainReport inspect_shutdown_urma_device_partition(
    const PercounterControl &control, bool cores_retired, uint64_t timeout_cycles, int32_t part_idx, int32_t part_count
) {
    const AicpuQueueMemory memory;
    const uint64_t start = get_sys_cnt_aicpu();
    uint32_t checks = 0;
    bool timed_out = false;
    return inspect_shutdown_urma_partition(
        control, cores_retired, memory,
        [&] {
            if (timed_out || (++checks & 15U) != 0) return timed_out;
            timed_out = scheduler_watchdog_expired(start, get_sys_cnt_aicpu(), timeout_cycles);
            return timed_out;
        },
        part_idx, part_count
    );
}

inline UrmaDrainState drain_urma_on_shutdown(PercounterControl &control, uint64_t timeout_cycles, bool cores_retired) {
    const auto report = inspect_shutdown_urma_device_partition(control, cores_retired, timeout_cycles, 0, 1);
    return publish_shutdown_urma_report(control, report);
}

}  // namespace simpler::percounter
