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
#include <cstdint>

#if defined(__DAV_VEC__)
// Match the runtime's mixed launch ABI. Only the cube owns this test window.
extern "C" __global__[aicore] void validation_window_0_mix_aiv(uint64_t) {}
#else
#include "lane_loop.h"
#include "kernel_error_api.h"
#include "validation_window.h"

inline __aicore__ uint32_t get_aicore_profiling_flag() { return 0; }
inline __aicore__ uint64_t get_aicore_pmu_reg_base() { return 0; }

static __aicore__ __attribute__((noinline)) void forward_index(__gm__ int64_t *args) {
    ++*reinterpret_cast<__gm__ uint32_t *>(args[0]);
    auto *value = reinterpret_cast<__gm__ int64_t *>(args[1]);
    if (args[2] && *value >= args[2]) {
        auto ctx = get_kernel_error_ctx(args);
        report_kernel_error(ctx, KernelErrorCode::INDEX_OUT_OF_RANGE, {*value, 0, args[2], 1});
        return;
    }
    value[1] = value[0];
}

extern "C" __global__[aicore] void validation_window_0_mix_aic(uint64_t address) {
    using namespace simpler::percounter;
    auto &image = *reinterpret_cast<__gm__ WindowImage *>(address);
    auto *control = &image.control;
    LaneConfig cfg{};
    const auto binding = percounter_prepare_lane_binding(control, 0, 0);
    if (control->calendar_offset) {
        // Model one cluster per die so the executing cube always has a local replica.
        cfg.control = control;
        cfg.cluster_count = PLATFORM_NUM_DIES;
        cfg.cluster_index = get_physical_core_id() / (PLATFORM_AICORE_PER_DIE * PLATFORM_CORES_PER_BLOCKDIM);
        for (auto &replica : image.calendar.replicas) {
            for (auto &dispatch : replica) {
                dispatch.kernel_entry = reinterpret_cast<uint64_t>(forward_index);
                dispatch.args_address = reinterpret_cast<uint64_t>(&image.payload[0]);
            }
        }
        CalendarLaunchWindow window;
        image.staged = percounter_stage_launch_window(cfg, binding, cfg.cluster_index, window);
        dcci(&image.staged, SINGLE_CACHE_LINE, CACHELINE_OUT);
        dsb(DSB_DDR);
        return;
    }
    percounter_prepare_lane_context(cfg, control, 0, binding, {0, 0}, 1, PLATFORM_AIV_CORES_PER_BLOCKDIM);
    const auto *base = reinterpret_cast<const __gm__ uint8_t *>(address);
    CalendarLocalCall calls[3];
    for (uint32_t i = 0; i < 3; ++i) {
        auto &dispatch = image.dispatch[i];
        dispatch.kernel_entry = reinterpret_cast<uint64_t>(forward_index);
        dispatch.args_address = reinterpret_cast<uint64_t>(&image.payload[i]);
        image.payload[i].args[0] = reinterpret_cast<uint64_t>(&image.entered[i]);
        image.payload[i].args[1] = reinterpret_cast<uint64_t>(&image.values[i]);
    }
    // Exercise the device interpreter directly. The host planner can split
    // a DONE-only chain into single calls, which would bypass this path.
    image.bound = percounter_bind_window(cfg, base, image.rows, 3, 0, false, calls);
    if (image.bound != 3) return;
    image.completed = percounter_issue_window(cfg, base, image.rows, calls, 3, true, CalendarBarrierKind::None);
    percounter_memory_barrier();
    for (uint32_t i = 0; i < 3; ++i)
        image.done[i] = percounter_soc_sram_read(*reinterpret_cast<__gm__ volatile uint32_t *>(image.counter[i]));
    dcci(reinterpret_cast<__gm__ void *>(address), cache_line_t::ENTIRE_DATA_CACHE);
    dsb(DSB_DDR);
    pipe_barrier(PIPE_ALL);
}
#endif
