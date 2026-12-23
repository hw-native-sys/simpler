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
#include <gtest/gtest.h>

#include <array>
#include <cstdlib>
#include <memory>
#include <vector>

#include "aicpu/chip_swimlane_collector_aicpu.h"
#include "common/chip_swimlane_profiling.h"
#include "common/platform/profiler_test_allocator.h"
#include "runtime.h"
#include "runtime_core.h"
#include "scheduler/scheduler_context.h"

namespace {
class SchedulerSwimlane : public testing::Test {
protected:
    void start(int cores, bool serial, ChipSwimlaneLevel level = ChipSwimlaneLevel::SCHED_PHASES) {
        ASSERT_NE(shared, nullptr);
        auto *base = shared.get();
        set_platform_chip_swimlane_base(reinterpret_cast<uint64_t>(base));
        set_chip_swimlane_enabled(true);
        runtime.dev.chip_swimlane_level = static_cast<uint32_t>(level);
        runtime.dev.serial_orch_sched = serial;
        runtime.set_worker_count(cores);
        runtime.dev.aicpu_thread_num = 4;
        task_buffers = std::make_unique<ChipSwimlaneAicpuTaskBuffer[]>(cores);
        core_buffers = std::make_unique<ChipSwimlaneAicoreTaskBuffer[]>(cores);
        windows.resize(cores);
        addresses.resize(cores);
        for (int i = 0; i < cores; ++i) {
            auto &report = runtime.get_workers()[i];
            report.physical_core_id = i;
            report.core_type = i < cores / 3 ? CoreType::AIC : CoreType::AIV;
            report.aicore_done = i + 1;
            addresses[i] = reinterpret_cast<uint64_t>(windows[i].data());
            get_perf_buffer_state(base, i)->head.current_buf_ptr = reinterpret_cast<uint64_t>(&task_buffers[i]);
            get_aicore_buffer_state(base, i)->head.current_buf_ptr = reinterpret_cast<uint64_t>(&core_buffers[i]);
        }
        for (int i = 0; i < 3; ++i) {
            get_sched_phase_buffer_state(base, i)->head.current_buf_ptr = reinterpret_cast<uint64_t>(&sched_buffers[i]);
        }
        get_orch_phase_buffer_state(base, 0)->head.current_buf_ptr = reinterpret_cast<uint64_t>(orch_buffer.get());
        ASSERT_EQ(ctx->pre_handshake_init(&runtime, 4, 3, reinterpret_cast<uint64_t>(addresses.data())), 0);
    }

    void TearDown() override {
        set_chip_swimlane_enabled(false);
        set_platform_chip_swimlane_base(0);
    }

    Runtime runtime;
    SharedMemoryHeader sm_header{};
    std::unique_ptr<RuntimeContext> rt = std::make_unique<RuntimeContext>();
    std::unique_ptr<SchedulerContext> ctx = std::make_unique<SchedulerContext>();
    std::unique_ptr<void, decltype(&std::free)> shared{
        profiler_test_calloc(calc_perf_data_size_with_phases()), &std::free
    };
    std::unique_ptr<ChipSwimlaneAicpuTaskBuffer[]> task_buffers;
    std::unique_ptr<ChipSwimlaneAicoreTaskBuffer[]> core_buffers;
    std::unique_ptr<ChipSwimlaneAicpuSchedPhaseBuffer[]> sched_buffers =
        std::make_unique<ChipSwimlaneAicpuSchedPhaseBuffer[]>(3);
    std::unique_ptr<ChipSwimlaneAicpuOrchPhaseBuffer> orch_buffer =
        std::make_unique<ChipSwimlaneAicpuOrchPhaseBuffer>();
    std::vector<std::array<uint32_t, reg_offset(RegId::COND) / sizeof(uint32_t) + 1>> windows;
    std::vector<uint64_t> addresses;
};

TEST_F(SchedulerSwimlane, LateSchedulerOwnsItsFullSliceAfterOrchestrationEnds) {
    ASSERT_NO_FATAL_FAILURE(start(72, false));
    rt->scheduler.sm_header = &sm_header;
    rt->orchestrator.sm_header = &sm_header;
    ctx->bind_runtime(rt.get());
    for (int t = 0; t < 3; ++t) {
        ctx->handshake_owned_clusters(&runtime, t, 3);
        if (t == 2) {
            ctx->on_orchestration_done(&runtime, rt.get(), 3, 0);
            EXPECT_EQ(get_chip_swimlane_header(shared.get())->num_phase_cores, 0u);
        }
        ctx->assign_own_clusters(&runtime, t);
    }
    ASSERT_FALSE(ctx->handshake_failed());
    ctx->post_handshake_profiling_init(&runtime);

    const auto *header = get_chip_swimlane_header(shared.get());
    ASSERT_EQ(header->num_phase_cores, 72u);
    // Each scheduler owns eight triples, including the two it can donate at shutdown.
    constexpr int8_t owners[] = {0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2};
    for (int i = 0; i < 24; ++i) {
        EXPECT_EQ(header->core_to_thread[i], owners[i]);
        EXPECT_EQ(header->core_to_thread[24 + 2 * i], owners[i]);
        EXPECT_EQ(header->core_to_thread[25 + 2 * i], owners[i]);
    }
}

TEST_F(SchedulerSwimlane, SerialAssignmentPublishesOnlyActiveCoresBeforeOrchestration) {
    ASSERT_NO_FATAL_FAILURE(start(6, true));
    for (int t = 0; t < 4; ++t) {
        ctx->handshake_partition(&runtime, t, 4);
    }
    ASSERT_EQ(ctx->post_handshake_init(&runtime), 0);
    const auto *header = get_chip_swimlane_header(shared.get());
    ASSERT_EQ(header->num_phase_cores, 6u);
    constexpr int8_t owners[] = {0, 1, 0, 0, 1, 1};
    for (int i = 0; i < 6; ++i) {
        EXPECT_EQ(header->core_to_thread[i], owners[i]);
    }
    EXPECT_EQ(header->core_to_thread[6], -1);
}

TEST_F(SchedulerSwimlane, SerialAssignmentPublishesUnevenRoundRobinSlices) {
    // Five clusters give the first two schedulers a second triple and the third just one.
    ASSERT_NO_FATAL_FAILURE(start(15, true));
    for (int t = 0; t < 4; ++t) {
        ctx->handshake_partition(&runtime, t, 4);
    }
    ASSERT_EQ(ctx->post_handshake_init(&runtime), 0);
    const auto *header = get_chip_swimlane_header(shared.get());
    ASSERT_EQ(header->num_phase_cores, 15u);
    constexpr int8_t owners[] = {0, 1, 2, 0, 1, 0, 0, 1, 1, 2, 2, 0, 0, 1, 1};
    for (int i = 0; i < 15; ++i) {
        EXPECT_EQ(header->core_to_thread[i], owners[i]) << "core " << i;
    }
    EXPECT_EQ(header->core_to_thread[15], -1);
}

TEST_F(SchedulerSwimlane, ScheduleTimingLeavesPhaseMapDisabled) {
    ASSERT_NO_FATAL_FAILURE(start(6, false, ChipSwimlaneLevel::SCHEDULE_TIMING));
    for (int t = 0; t < 3; ++t) {
        ctx->handshake_owned_clusters(&runtime, t, 3);
        ctx->assign_own_clusters(&runtime, t);
    }
    ASSERT_FALSE(ctx->handshake_failed());
    ctx->post_handshake_profiling_init(&runtime);
    EXPECT_EQ(get_chip_swimlane_header(shared.get())->num_phase_cores, 0u);
}
}  // namespace
