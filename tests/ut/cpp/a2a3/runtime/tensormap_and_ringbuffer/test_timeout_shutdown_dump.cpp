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
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <future>
#include <memory>
#include <thread>

#include "aicpu/args_dump_aicpu.h"
#include "aicpu/chip_swimlane_collector_aicpu.h"
#include "aicpu/device_run_result_base_aicpu.h"
#include "aicpu/platform_regs.h"
#include "aicpu/pmu_collector_aicpu.h"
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
std::atomic<unsigned> read_reg_calls{0};
uint64_t read_reg(uint64_t, RegId) {
    read_reg_calls.fetch_add(1, std::memory_order_relaxed);
    return 0;
}
extern "C" bool is_pmu_enabled() { return false; }
extern "C" unsigned long long get_dma_workspace_addr(int) { return 0; }
extern "C" unsigned long long get_dev_l2_cache_offset() { return 0; }
void pmu_aicpu_init(const uint32_t *, int, PmuEventType) {}
void pmu_aicpu_close_run_cores(const int *, int) {}
void pmu_aicpu_finalize(const int *, int) {}
void platform_init_aicore_regs(uint64_t) {}
uint32_t platform_get_physical_cores_count() { return PLATFORM_MAX_CORES; }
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
        ctx.runtime_bound_.store(true, std::memory_order_release);
        scheduler.sm_header = &header;
        for (int r = 0; r < CHIP_MAX_RING_DEPTH; ++r)
            scheduler.ring_sched_states[r].ring = &header.rings[r];
    }
    static void prepare_running_task(SchedulerContext &ctx, ChipTaskSlotState &slot, uint64_t &callable) {
        ctx.func_id_to_addr_ = &callable;
        ctx.func_id_to_addr_count_ = 1;
        ctx.cores_total_num_ = 1;
        ctx.core_exec_states_[0].running_slot_state = &slot;
        ctx.core_exec_states_[0].reg_addr = 1;
        ctx.core_exec_states_[0].retirement_state = SchedulerContext::RETIREMENT_READY;
    }
    static void start_timeout(SchedulerContext &ctx, SharedMemoryHeader &header) {
        EXPECT_TRUE(ctx.latch_timeout_error(&header, 0));
    }
    static bool claim_shutdown(SchedulerContext &ctx, int32_t lane) { return ctx.begin_emergency_shutdown(lane); }
    static void latch(SharedMemoryHeader &header, int32_t lane, int32_t code) {
        EXPECT_TRUE(SchedulerContext::latch_scheduler_error(&header, lane, code));
    }
    static int32_t deadline(SchedulerContext &ctx, int32_t lane, SharedMemoryHeader &header, Runtime &runtime) {
        return ctx.handle_timeout_exit(lane, &header, &runtime, 1, 0, 0);
    }
    static void handshake_owned(SchedulerContext &ctx, Runtime *runtime, int32_t tidx, int32_t active_threads) {
        ctx.handshake_owned_clusters(runtime, tidx, active_threads);
        ctx.assign_own_clusters(runtime, tidx);
    }
    static void handshake_part(SchedulerContext &ctx, Runtime *runtime, int32_t tidx, int32_t active_threads) {
        ctx.handshake_partition(runtime, tidx, active_threads);
    }
    static void post_profiling_init(SchedulerContext &ctx, Runtime *runtime) {
        ctx.post_handshake_profiling_init(runtime);
    }
    static int32_t post_init(SchedulerContext &ctx, Runtime *runtime) { return ctx.post_handshake_init(runtime); }
    static int32_t tracker_core_num(const SchedulerContext &ctx, int32_t t) { return ctx.core_trackers_[t].core_num(); }
    static const int32_t *tracker_core_ids(const SchedulerContext &ctx, int32_t t) {
        return ctx.core_trackers_[t].core_ids();
    }
    static void clear_trackers(SchedulerContext &ctx) {
        for (int32_t t = 0; t < MAX_AICPU_THREADS; ++t) {
            ctx.tracker_ready_[t].store(false, std::memory_order_relaxed);
            ctx.core_trackers_[t].init(0);
        }
    }
    static void assign_partial_tracker(SchedulerContext &ctx, int32_t t, int32_t clusters) {
        ctx.core_trackers_[t].init(clusters);
    }
    static void mark_busy_unmapped_core(SchedulerContext &ctx, int32_t t, int32_t core_id) {
        ctx.core_trackers_[t].init(1);
        ctx.core_trackers_[t].set_cluster(0, core_id, core_id + 1, core_id + 2);
        ctx.core_trackers_[t].change_core_state(0);  // AIC core at offset 0 marked busy
        ctx.core_exec_states_[core_id].reg_addr = 0;
        ctx.tracker_ready_[t].store(true, std::memory_order_release);
    }
    static int32_t call_find_core_owner(const SchedulerContext &ctx, int32_t core_id) {
        return ctx.find_core_owner_thread(core_id);
    }
    static bool call_no_thread_owns_running(const SchedulerContext &ctx) { return ctx.no_thread_owns_running_task(); }
    static void call_log_snapshot(SchedulerContext &ctx) {
        ctx.log_shutdown_stall_snapshot(0, 1, 0, "PARTIAL_INIT_TEST");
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
    for (int code : {SIMPLER_ERROR_SCHEDULER_TIMEOUT, SIMPLER_A2A3_TMR_KERNEL_INDEX_OUT_OF_RANGE}) {
        SCOPED_TRACE(code);
        expect_scheduler_dump(code);
    }
}

TEST(TimeoutShutdownDump, DeadlineReturnsErrorLatchedDuringStallDiagnosis) {
    for (int code : {SIMPLER_ERROR_PEER_RUN_FAILED, SIMPLER_A2A3_TMR_KERNEL_INDEX_OUT_OF_RANGE}) {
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

TEST(TimeoutShutdownDump, ChipSwimlaneCoreAssignmentsPublishAtInitAcrossSchedulerCountChanges) {
    const size_t perf_bytes = (calc_perf_data_size_with_phases() + 63) / 64 * 64;
    std::unique_ptr<void, decltype(&std::free)> perf_mem(std::aligned_alloc(64, perf_bytes), &std::free);
    ASSERT_NE(perf_mem, nullptr);
    std::memset(perf_mem.get(), 0, perf_bytes);
    auto *perf_header = get_chip_swimlane_header(perf_mem.get());

    struct SwimlaneGuard {
        ~SwimlaneGuard() {
            set_chip_swimlane_enabled(false);
            set_platform_chip_swimlane_base(0);
        }
    } guard;
    set_chip_swimlane_enabled(true);
    set_platform_chip_swimlane_base(reinterpret_cast<uint64_t>(perf_mem.get()));

    auto ctx = std::make_unique<SchedulerContext>();
    auto rt_ctx = std::make_unique<RuntimeContext>();
    SharedMemoryHeader sm_header{};
    Runtime runtime;
    std::array<uint64_t, PLATFORM_MAX_CORES> regs{};
    for (int i = 0; i < PLATFORM_MAX_CORES; ++i)
        regs[i] = static_cast<uint64_t>(i + 1);

    auto setup_workers = [&](int32_t workers, bool serial) {
        runtime.set_worker_count(workers);
        runtime.dev.serial_orch_sched = serial;
        runtime.dev.chip_swimlane_level = static_cast<uint32_t>(ChipSwimlaneLevel::SCHED_PHASES);
        const int32_t aic_n = workers / PLATFORM_CORES_PER_BLOCKDIM;
        for (int32_t i = 0; i < workers; ++i) {
            auto &hs = runtime.get_workers()[i];
            hs.physical_core_id = static_cast<uint32_t>(i);
            hs.core_type = i < aic_n ? CoreType::AIC : CoreType::AIV;
            hs.aicore_done = 1;
        }
    };

    auto verify_core_to_thread = [&](int32_t expected_workers, int32_t sched_threads) {
        EXPECT_EQ(perf_header->num_phase_cores, static_cast<uint32_t>(expected_workers));
        std::array<int8_t, PLATFORM_MAX_CORES> expected{};
        expected.fill(-1);
        for (int32_t t = 0; t < sched_threads; ++t) {
            const int32_t n = SchedulerContextTestPeer::tracker_core_num(*ctx, t);
            const int32_t *ids = SchedulerContextTestPeer::tracker_core_ids(*ctx, t);
            for (int32_t i = 0; i < n; ++i) {
                expected[ids[i]] = static_cast<int8_t>(t);
            }
        }
        for (int32_t c = 0; c < PLATFORM_MAX_CORES; ++c) {
            EXPECT_EQ(perf_header->core_to_thread[c], expected[c]) << "core " << c;
        }
    };

    // Generation 1: decoupled 4 AICPU / 3 schedulers / 18 workers.
    setup_workers(18, false);
    ASSERT_EQ(ctx->pre_handshake_init(&runtime, 4, 3, reinterpret_cast<uint64_t>(regs.data())), 0);
    SchedulerContextTestPeer::bind(*ctx, rt_ctx->scheduler, sm_header, 3);
    for (int32_t t = 0; t < 3; ++t)
        SchedulerContextTestPeer::handshake_owned(*ctx, &runtime, t, 3);
    SchedulerContextTestPeer::post_profiling_init(*ctx, &runtime);
    verify_core_to_thread(18, 3);
    // on_orchestration_done() must not overwrite core_to_thread even if trackers
    // are cleared concurrently.
    SchedulerContextTestPeer::clear_trackers(*ctx);
    ctx->on_orchestration_done(&runtime, rt_ctx.get(), 3, 0);
    ctx->deinit();
    for (int32_t c = 0; c < 18; ++c)
        EXPECT_NE(perf_header->core_to_thread[c], -1);

    // Generation 2: shrink to 3 AICPU / 2 schedulers / 12 workers.
    setup_workers(12, false);
    ASSERT_EQ(ctx->pre_handshake_init(&runtime, 3, 2, reinterpret_cast<uint64_t>(regs.data())), 0);
    for (int32_t t = 0; t < 2; ++t)
        SchedulerContextTestPeer::handshake_owned(*ctx, &runtime, t, 2);
    SchedulerContextTestPeer::post_profiling_init(*ctx, &runtime);
    verify_core_to_thread(12, 2);
    for (int32_t c = 12; c < PLATFORM_MAX_CORES; ++c)
        EXPECT_EQ(perf_header->core_to_thread[c], -1);
    ctx->deinit();

    // Generation 3: expand back to 4 AICPU / 3 schedulers / 24 workers.
    setup_workers(24, false);
    ASSERT_EQ(ctx->pre_handshake_init(&runtime, 4, 3, reinterpret_cast<uint64_t>(regs.data())), 0);
    for (int32_t t = 0; t < 3; ++t)
        SchedulerContextTestPeer::handshake_owned(*ctx, &runtime, t, 3);
    SchedulerContextTestPeer::post_profiling_init(*ctx, &runtime);
    verify_core_to_thread(24, 3);
    ctx->deinit();

    // Generation 4: serial path via post_handshake_init() with 2 schedulers / 6 workers.
    setup_workers(6, true);
    ASSERT_EQ(ctx->pre_handshake_init(&runtime, 3, 2, reinterpret_cast<uint64_t>(regs.data())), 0);
    for (int32_t t = 0; t < 3; ++t)
        SchedulerContextTestPeer::handshake_part(*ctx, &runtime, t, 3);
    ASSERT_EQ(SchedulerContextTestPeer::post_init(*ctx, &runtime), 0);
    verify_core_to_thread(6, 2);
    ctx->deinit();
}

TEST(TimeoutShutdownDump, UnpublishedTrackerAfterDeinitSkippedByStallDiagnostics) {
    auto ctx = std::make_unique<SchedulerContext>();
    auto rt_ctx = std::make_unique<RuntimeContext>();
    SharedMemoryHeader sm_header{};
    Runtime runtime;
    std::array<uint64_t, PLATFORM_MAX_CORES> regs{};
    for (int i = 0; i < PLATFORM_MAX_CORES; ++i)
        regs[i] = static_cast<uint64_t>(i + 1);

    runtime.set_worker_count(PLATFORM_MAX_CORES);
    runtime.dev.serial_orch_sched = false;
    const int32_t aic_n = PLATFORM_MAX_CORES / PLATFORM_CORES_PER_BLOCKDIM;
    for (int32_t i = 0; i < PLATFORM_MAX_CORES; ++i) {
        auto &hs = runtime.get_workers()[i];
        hs.physical_core_id = static_cast<uint32_t>(i);
        hs.core_type = i < aic_n ? CoreType::AIC : CoreType::AIV;
        hs.aicore_done = 1;
    }

    // Generation 1 populates tracker 0 with 72-core IDs, then deinit() keeps core_id_map_.
    ASSERT_EQ(ctx->pre_handshake_init(&runtime, 4, 3, reinterpret_cast<uint64_t>(regs.data())), 0);
    for (int32_t t = 0; t < 3; ++t)
        SchedulerContextTestPeer::handshake_owned(*ctx, &runtime, t, 3);
    ctx->deinit();

    // Generation 2 resets reg_addrs and tracker_ready_, then starts init(8) without finishing set_cluster/publish.
    ASSERT_EQ(ctx->pre_handshake_init(&runtime, 4, 3, reinterpret_cast<uint64_t>(regs.data())), 0);
    SchedulerContextTestPeer::bind(*ctx, rt_ctx->scheduler, sm_header, 3);
    SchedulerContextTestPeer::assign_partial_tracker(*ctx, 0, 8);

    read_reg_calls.store(0, std::memory_order_relaxed);
    EXPECT_EQ(SchedulerContextTestPeer::call_find_core_owner(*ctx, 24), -1);
    EXPECT_TRUE(SchedulerContextTestPeer::call_no_thread_owns_running(*ctx));
    SchedulerContextTestPeer::call_log_snapshot(*ctx);
    EXPECT_EQ(read_reg_calls.load(std::memory_order_relaxed), 0u);

    // Also verify a published tracker whose busy core has reg_addr == 0 never issues MMIO read_reg().
    SchedulerContextTestPeer::mark_busy_unmapped_core(*ctx, 1, 3);
    SchedulerContextTestPeer::call_log_snapshot(*ctx);
    EXPECT_EQ(read_reg_calls.load(std::memory_order_relaxed), 0u);
    ctx->deinit();
}
