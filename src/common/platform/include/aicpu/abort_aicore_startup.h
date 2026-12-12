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

#include "aicpu/cache_maintenance.h"
#include "aicpu/device_time.h"
#include "aicpu/platform_regs.h"
#include "common/memory_barrier.h"
#include "common/unified_log.h"
#include "runtime.h"

// Register-path startup abort uses retired_epoch for stamped A2/A3 TMR
// and a COND nonce otherwise. A5 HBG Calendar uses a separate GM ACK.
template <typename Target, typename Report>
inline auto startup_abort_target(uint64_t reg, AicoreTeardownControl *gate, Report *report, uint64_t epoch)
    -> decltype(Target{reg, gate, &report->retired_epoch, epoch}) {
    return {reg, gate, &report->retired_epoch, epoch};
}

template <typename Target>
inline Target startup_abort_target(uint64_t reg, AicoreTeardownControl *gate, const void *, uint64_t) {
    return {reg, gate};
}

#ifdef SIMPLER_HAS_AICORE_SOC_SRAM_LIFECYCLE
namespace simpler::startup_abort {

template <typename RuntimeType, typename GateType>
inline auto try_retire_calendar_handshake(
    RuntimeType *rt, const int32_t *ids, size_t count, GateType *gates, bool *released, int32_t &retire_rc, int
) -> decltype(rt->dev.scheduler_bootstrap.lifecycle_notify_address, &rt->get_workers()[0].retired_lifecycle, bool{}) {
    auto *notify = reinterpret_cast<volatile uint32_t *>(rt->dev.scheduler_bootstrap.lifecycle_notify_address);
    if (notify == nullptr) return false;
    const int32_t total = rt->dev.worker_count;
    auto *rejected = reinterpret_cast<uint32_t *>(rt->dev.scheduler_bootstrap.rejected_exit_address);
    const uint32_t previous = __atomic_load_n(notify, __ATOMIC_RELAXED);
    const uint32_t exit = ((previous + 2U) & AICORE_LIFECYCLE_GENERATION_MASK) | AICORE_LIFECYCLE_EXIT_BIT;
    AicoreHandshakeExitTarget hs_targets[PLATFORM_MAX_CORES];
    bool has_target[PLATFORM_MAX_CORES]{};
    for (size_t i = 0; i < count; ++i) {
        has_target[ids[i]] = true;
        hs_targets[i] = {&rt->get_workers()[ids[i]].retired_lifecycle, &gates[ids[i]]};
    }
    if (rejected != nullptr) {
        for (int32_t i = 0; i < total; ++i) {
            if (!has_target[i]) __atomic_store_n(&rejected[i], exit, __ATOMIC_RELEASE);
        }
        cache_flush_range(rejected, total * sizeof(*rejected));
    }
    publish_aicore_lifecycle_word(notify, exit);
    retire_rc =
        platform_retire_calendar_handshake_group(hs_targets, count, exit, platform_aicore_exit_deadline(), released);
    for (size_t i = 0; i < count; ++i) {
        if (released[i]) rt->get_workers()[ids[i]].retired_lifecycle = 0;
    }
    return true;
}

template <typename RuntimeType, typename GateType>
inline bool try_retire_calendar_handshake(RuntimeType *, const int32_t *, size_t, GateType *, bool *, int32_t &, long) {
    return false;
}

}  // namespace simpler::startup_abort
#endif

// Called once by callback 0 after the whole entry cohort rejected execution.
// No executor has initialized, and affinity TLS may be unavailable. Discover
// only this launch's reports and retire without publishing tasks or READY.
// A missing report/ACK leaves that core to host device recovery; returning an
// error is never proof that its storage may be reused.
inline int32_t abort_aicore_startup(Runtime *runtime, uint64_t regs_base, uint64_t epoch) {
    const int32_t total = runtime->dev.worker_count;
    if (total < 0 || total > PLATFORM_MAX_CORES || regs_base == 0) return -1;
    auto *regs = reinterpret_cast<const uint64_t *>(regs_base);
    auto *gates = runtime->get_teardown_gates();
    for (int32_t i = 0; i < total; ++i)
        gates[i] = {};
    wmb();

    uint64_t reg_addrs[PLATFORM_MAX_CORES]{};
    int32_t ids[PLATFORM_MAX_CORES]{};
    bool observed[PLATFORM_MAX_CORES]{};
    size_t count = 0;
    int32_t remaining = total;
    const uint64_t discovery_deadline = platform_aicore_exit_deadline();
    do {
        for (int32_t i = 0; i < total; ++i) {
            auto *report = &runtime->get_workers()[i];
            if (observed[i] || !aicore_report_accepted(report, epoch)) continue;
            rmb();
            observed[i] = true;
            --remaining;
            const uint32_t physical = report->physical_core_id;
            if (physical >= platform_get_physical_cores_count() || regs[physical] == 0) continue;
            // A corrupt duplicate report must not give two retirement owners
            // the same physical register window.
            bool duplicate = false;
            for (size_t j = 0; j < count; ++j)
                duplicate |= reg_addrs[j] == regs[physical];
            if (duplicate) continue;
            reg_addrs[count] = regs[physical];
            ids[count++] = i;
        }
    } while (remaining != 0 && get_sys_cnt_aicpu() <= discovery_deadline);

    bool released[PLATFORM_MAX_CORES];
    int32_t retire_rc = 0;
    bool retired_calendar = false;
#ifdef SIMPLER_HAS_AICORE_SOC_SRAM_LIFECYCLE
    retired_calendar =
        simpler::startup_abort::try_retire_calendar_handshake(runtime, ids, count, gates, released, retire_rc, 0);
#endif
    // Unlike normal initialization, register fallback must not publish IDLE: the
    // core must see EXIT before touching any uninitialized task/profiling state.
    if (!retired_calendar) {
        AicoreExitTarget targets[PLATFORM_MAX_CORES];
        for (size_t i = 0; i < count; ++i) {
            // `ids[i]` indexes both runtime->get_workers() and teardown_gates; keep
            // the launch block index and worker report index aligned.
            targets[i] = startup_abort_target<AicoreExitTarget>(
                reg_addrs[i], &gates[ids[i]], &runtime->get_workers()[ids[i]], epoch
            );
            platform_open_aicore_exit_window(targets[i].reg_addr);
        }
        retire_rc = platform_retire_aicore_group(targets, count, platform_aicore_exit_deadline(), released);
    }
    for (size_t i = 0; i < count; ++i) {
        if (!released[i]) continue;
        auto *report = &runtime->get_workers()[ids[i]];
        report->aicore_done = 0;
        report->aicpu_ready = 0;
        cache_flush_range(report, sizeof(*report));
    }
    wmb();
    const int32_t rc = count == static_cast<size_t>(total) && retire_rc == 0 ? 0 : -1;
    if (rc != 0)
        LOG_ERROR("AICore startup abort incomplete: discovered=%zu expected=%d; host recovery required", count, total);
    return rc;
}
