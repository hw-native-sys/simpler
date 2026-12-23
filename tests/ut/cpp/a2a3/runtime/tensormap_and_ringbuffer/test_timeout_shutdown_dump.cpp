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

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <future>
#include <memory>
#include <thread>

#include "aicpu/args_dump_aicpu.h"
#include "aicpu/device_run_result_base_aicpu.h"
#include "aicpu/platform_regs.h"
#include "runtime.h"
#include "runtime_core.h"
#include "scheduler/scheduler_context.h"

namespace {
const DumpMetaBuffer *winner_buffer;
unsigned retirement_calls;
thread_local std::function<void()> on_timeout_log;
}  // namespace

// Interleave a competing error between the deadline's initial poll and its error latch.
#define unified_log_error default_unified_log_error
#include "support/unified_log_stubs.cpp"
#undef unified_log_error
extern "C" void unified_log_error(const char *func, const char *fmt, ...) {
    if (on_timeout_log && std::strstr(fmt, "TIMEOUT_EXIT") != nullptr) {
        on_timeout_log();
    }
    va_list args;
    va_start(args, fmt);
    fprintf(stderr, "[ERROR] %s: ", func);
    vfprintf(stderr, fmt, args);
    fprintf(stderr, "\n");
    va_end(args);
}

uint64_t platform_aicore_exit_deadline() { return UINT64_MAX; }
uint64_t read_reg(uint64_t, RegId) { return 0; }
void AsyncWaitList::log_diagnostics(AICoreCompletionMailbox *, const char *) {}
int32_t
platform_retire_aicore_group(const AicoreExitTarget *, size_t count, uint64_t, bool *released, AicoreExitReadiness) {
    EXPECT_EQ(count, 1u);
    EXPECT_EQ(winner_buffer->count, 1u);
    std::fill_n(released, count, true);
    ++retirement_calls;
    return 0;
}

class SchedulerContextTestPeer {
public:
    static void bind(SchedulerContext &ctx, SchedulerState &scheduler, SharedMemoryHeader &header, int lanes) {
        ctx.active_sched_threads_ = lanes;
        ctx.sched_ = &scheduler;
        scheduler.sm_header = &header;
        for (int r = 0; r < CHIP_MAX_RING_DEPTH; ++r)
            scheduler.ring_sched_states[r].ring = &header.rings[r];
    }
    static void prepare_running_task(SchedulerContext &ctx, ChipTaskSlotState &slot, uint64_t &callable) {
        ctx.func_id_to_addr_ = &callable;
        ctx.func_id_to_addr_count_ = 1;
        ctx.cores_total_num_ = 6;
        auto &tracker = ctx.core_trackers_[1];
        tracker.set_cluster(0, 3, 4, 5);
        tracker.init(1);
        ctx.core_exec_states_[3].running_slot_state = &slot;
        ctx.core_exec_states_[3].reg_addr = 1;
        ctx.core_exec_states_[3].retirement_state = SchedulerContext::RETIREMENT_READY;
    }
    static void start_timeout(SchedulerContext &ctx, SharedMemoryHeader &header) {
        EXPECT_TRUE(ctx.latch_timeout_error(&header, 0));
    }
    static bool claim_shutdown(SchedulerContext &ctx, int32_t lane) { return ctx.begin_emergency_shutdown(lane); }
    static void latch(SharedMemoryHeader &header, int32_t lane, int32_t code) {
        EXPECT_TRUE(latch_scheduler_error(&header, lane, code));
    }
    static int32_t deadline(SchedulerContext &ctx, int32_t lane, SharedMemoryHeader &header, Runtime &runtime) {
        return ctx.handle_timeout_exit(lane, &header, &runtime, 1, 0, 0);
    }
};

namespace {
void expect_scheduler_dump(int32_t orch_error) {
    constexpr int lanes = 2;
    auto buffers = std::make_unique<DumpMetaBuffer[]>(lanes);
    uint32_t arenas[lanes]{};
    const size_t bytes = (calc_dump_data_size(lanes) + 63) / 64 * 64;
    std::unique_ptr<void, decltype(&std::free)> shared(std::aligned_alloc(64, bytes), &std::free);
    ASSERT_NE(shared, nullptr);
    std::memset(shared.get(), 0, bytes);
    auto *dump_header = get_dump_header(shared.get());
    dump_header->magic = ARGS_DUMP_MAGIC;
    dump_header->num_dump_threads = lanes;
    for (int i = 0; i < lanes; ++i) {
        auto *state = get_dump_buffer_state(shared.get(), i);
        state->free_queue.buffer_ptrs[0] = reinterpret_cast<uint64_t>(&buffers[i]);
        state->free_queue.tail = 1;
        state->arena_base = reinterpret_cast<uint64_t>(&arenas[i]);
        state->arena_size = sizeof(arenas[i]);
    }
    set_dump_args_enabled(true);
    set_platform_dump_base(reinterpret_cast<uint64_t>(shared.get()));
    dump_args_init(lanes, DumpArgsLevel::FULL);
    winner_buffer = &buffers[1];
    retirement_calls = 0;

    auto ctx = std::make_unique<SchedulerContext>();
    auto rt = std::make_unique<RuntimeContext>();
    SharedMemoryHeader header{};
    Runtime runtime;
    const ArgDirection direction = ArgDirection::OUT;
    auto callable = make_callable<CORE_MAX_TENSOR_ARGS>(&direction, 1, nullptr, 0);
    uint64_t addr = reinterpret_cast<uint64_t>(callable.data());
    uint32_t output = 42;
    TaskDescriptor task{};
    task.task_id = TaskId::make(0, 9);
    TaskPayload payload{};
    payload.tensor_count = 1;
    auto &tensor = payload.tensors[0];
    tensor.buffer.addr = reinterpret_cast<uint64_t>(&output);
    tensor.dtype = DataType::UINT32;
    tensor.ndims = 1;
    tensor.shapes[0] = tensor.strides[0] = 1;
    ChipTaskSlotState slot{};
    slot.bind_buffers(&payload, &task);
    slot.active_mask = LaneMask::aic();
    SchedulerContextTestPeer::bind(*ctx, rt->scheduler, header, lanes);
    SchedulerContextTestPeer::prepare_running_task(*ctx, slot, addr);

    std::promise<void> latched, retired;
    std::thread first([&] {
        SchedulerContextTestPeer::start_timeout(*ctx, header);
        latched.set_value();
        retired.get_future().wait();
        EXPECT_FALSE(SchedulerContextTestPeer::claim_shutdown(*ctx, 0));
    });
    latched.get_future().wait();
    if (orch_error != SIMPLER_ERROR_NONE) {
        header.orch_error_code.store(orch_error, std::memory_order_release);
        ctx->on_orchestration_done(&runtime, rt.get(), lanes, 1);
        EXPECT_FALSE(ctx->is_completed());
        EXPECT_EQ(retirement_calls, 0u);
    }
    constexpr int lane = 1;
    const int32_t expected_error = orch_error == SIMPLER_ERROR_NONE ? SIMPLER_ERROR_SCHEDULER_TIMEOUT : orch_error;
    EXPECT_EQ(SchedulerContextTestPeer::deadline(*ctx, lane, header, runtime), -expected_error);
    dump_args_flush(lane);
    dump_args_close_run(lane);
    retired.set_value();
    first.join();

    EXPECT_EQ(retirement_calls, 1u);
    EXPECT_EQ(buffers[0].count, 0u);
    EXPECT_EQ(buffers[1].count, 1u);
    EXPECT_EQ(buffers[1].records[0].task_id, task.task_id);
    EXPECT_EQ(dump_header->queue_tails[0], 0u);
    EXPECT_EQ(dump_header->queue_tails[1], 1u);
    const auto &published = dump_header->queues[1][0];
    EXPECT_EQ(published.thread_index, 1u);
    EXPECT_EQ(published.buffer_ptr, reinterpret_cast<uint64_t>(&buffers[1]));
    EXPECT_EQ(arenas[1], output);
    set_platform_dump_base(0);
    set_dump_args_enabled(false);
}
}  // namespace

TEST(TimeoutShutdownDump, SecondThreadDumpsRunningOutputBeforeRetirement) { expect_scheduler_dump(SIMPLER_ERROR_NONE); }

TEST(TimeoutShutdownDump, OrchestratorDefersLatchedTimeoutToScheduler) {
    // Peer cancellation can mirror the scheduler timeout, or orchestration can fail independently.
    for (int code : {SIMPLER_ERROR_SCHEDULER_TIMEOUT, SIMPLER_ERROR_KERNEL_INDEX_OUT_OF_RANGE}) {
        SCOPED_TRACE(code);
        expect_scheduler_dump(code);
    }
}

TEST(TimeoutShutdownDump, DeadlineReturnsErrorLatchedDuringStallDiagnosis) {
    for (int code : {SIMPLER_ERROR_PEER_RUN_FAILED, SIMPLER_ERROR_KERNEL_INDEX_OUT_OF_RANGE}) {
        SCOPED_TRACE(code);
        auto ctx = std::make_unique<SchedulerContext>();
        auto scheduler = std::make_unique<SchedulerState>();
        SharedMemoryHeader header{};
        Runtime runtime;
        SchedulerContextTestPeer::bind(*ctx, *scheduler, header, 2);
        on_timeout_log = [&] {
            std::thread reporter([&] {
                SchedulerContextTestPeer::latch(header, 1, code);
            });
            reporter.join();
        };
        const int32_t rc = SchedulerContextTestPeer::deadline(*ctx, 0, header, runtime);
        on_timeout_log = nullptr;
        EXPECT_EQ(header.sched_error_code.load(), code);
        EXPECT_EQ(rc, -code);
    }
}
