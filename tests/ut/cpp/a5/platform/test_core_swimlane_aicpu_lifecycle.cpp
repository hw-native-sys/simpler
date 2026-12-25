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
#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <future>
#include <thread>
#include <utility>
#include <vector>

#include "common/core_swimlane_profiling.h"
#include "aicpu/platform_regs.h"
#include "aicpu/dfx_execution_aicpu.h"

static std::array<std::array<uint64_t, 64>, 2> regs{};
static uint32_t register_accesses = 0;
enum class Access { Read, Write };
using RegisterTrace = std::vector<std::pair<Access, RegId>>;
static std::array<RegisterTrace, 2> accesses_by_core;
static bool ignore_global_en_disable = false;
static bool advance_counter_on_armed_wptr_read = false;
static bool always_advance_counter_on_armed_wptr_read = false;
static int unavailable_core = -1;
static uint64_t unavailable_readback = UINT64_MAX;
static std::function<void(RegId)> register_read_hook;

struct CoreSwimlaneCaptureFixture {
    static constexpr size_t kDfxStorageWords =
        (sizeof(CoreSwimlaneDataHeader) + 2 * sizeof(CoreSwimlaneBufferState) + sizeof(uint64_t) - 1) /
        sizeof(uint64_t);
    std::array<uint64_t, 2> register_addresses{1, 2};
    std::array<uint64_t, 2> ring_addresses{0x10000, 0x20000};
    std::array<CoreSwimlaneStartSnapshot, 2> starts{};
    std::array<CoreSwimlaneEndSnapshot, 2> ends{};
    // CoreSwimlaneDataHeader and CoreSwimlaneBufferState are alignas(64); align the backing store to
    // match so the reinterpret_cast to CoreSwimlaneDataHeader* is well-aligned.
    alignas(64) std::array<uint64_t, kDfxStorageWords> shared_storage{};
    CoreSwimlaneDataHeader *dfx;

    CoreSwimlaneCaptureFixture() :
        dfx(reinterpret_cast<CoreSwimlaneDataHeader *>(shared_storage.data())) {
        regs = {};
        register_accesses = 0;
        accesses_by_core = {};
        ignore_global_en_disable = false;
        advance_counter_on_armed_wptr_read = false;
        always_advance_counter_on_armed_wptr_read = false;
        unavailable_core = -1;
        unavailable_readback = UINT64_MAX;
        register_read_hook = {};
        dfx->config.core_count = 2;
    }

    CoreSwimlaneConfigArgs config(uint32_t ring_len = 64, uint32_t ring_capacity = 0) {
        CoreSwimlaneConfigArgs args{};
        args.reg_addr_table = reinterpret_cast<uint64_t>(register_addresses.data());
        args.gm_addr_table = reinterpret_cast<uint64_t>(ring_addresses.data());
        args.snapshots = reinterpret_cast<uint64_t>(starts.data());
        args.end_snapshots = reinterpret_cast<uint64_t>(ends.data());
        args.dfx_shm = reinterpret_cast<uint64_t>(dfx);
        args.execution_sequence = 42;
        args.core_count = 2;
        args.buffer_len = ring_len;
        args.buffer_capacity = ring_capacity == 0 ? ring_len : ring_capacity;
        return args;
    }

    void configure(uint32_t ring_len = 64, uint32_t ring_capacity = 0) {
        auto args = config(ring_len, ring_capacity);
        ASSERT_EQ(configure_core_swimlane_capture(args), 0);
    }
};

uint64_t read_reg(uint64_t reg_base_addr, RegId reg) {
    if (register_read_hook) register_read_hook(reg);
    ++register_accesses;
    accesses_by_core.at(reg_base_addr - 1).emplace_back(Access::Read, reg);
    if (reg_base_addr - 1 == static_cast<uint64_t>(unavailable_core)) return unavailable_readback;
    auto &core = regs[reg_base_addr - 1];
    const uint64_t value = core[static_cast<uint8_t>(reg)];
    if ((advance_counter_on_armed_wptr_read || always_advance_counter_on_armed_wptr_read) && reg == RegId::L0_WPTR &&
        core[static_cast<uint8_t>(RegId::L0_GLOBAL_EN)] == 1) {
        core[static_cast<uint8_t>(RegId::L0_WPTR)] += 8;
        core[static_cast<uint8_t>(RegId::L0_SAMP_WRT)] += 8;
        advance_counter_on_armed_wptr_read = false;
    }
    return value;
}

void write_reg(uint64_t reg_base_addr, RegId reg, uint64_t value) {
    ++register_accesses;
    accesses_by_core.at(reg_base_addr - 1).emplace_back(Access::Write, reg);
    if (reg_base_addr - 1 == static_cast<uint64_t>(unavailable_core)) return;
    if (ignore_global_en_disable && reg == RegId::L0_GLOBAL_EN && value == 0) return;
    regs[reg_base_addr - 1][static_cast<uint8_t>(reg)] = value;
}

TEST(CoreSwimlaneAicpuLifecycle, FailedGateDisableDoesNotClaimProducerStopped) {
    CoreSwimlaneCaptureFixture capture;
    capture.configure();
    ignore_global_en_disable = true;

    simpler_aicpu_core_swimlane_snapshot();

    EXPECT_EQ(core_swimlane_buffer_state(capture.dfx, 0)->producer_stopped, 0u);
    EXPECT_EQ(capture.ends[0].reserved, CORE_SWIMLANE_STATUS_UNTRUSTWORTHY);
}

TEST(CoreSwimlaneAicpuLifecycle, TaskMarksFollowEffectiveLaunchFlagsOnAicAndAiv) {
    CoreSwimlaneCaptureFixture capture;
    capture.configure();
    auto *state = core_swimlane_buffer_state(capture.dfx, 0);
    core_swimlane_bind_launch_flags(SIMPLER_DFX_FLAG_CHIP_SWIMLANE | SIMPLER_DFX_FLAG_CORE_SWIMLANE);
    core_swimlane_note_worker(0, 0, true);
    EXPECT_EQ(state->task_marks, 1u);
    core_swimlane_note_worker(1, 1, false);
    EXPECT_EQ(core_swimlane_buffer_state(capture.dfx, 1)->task_marks, 1u);

    core_swimlane_bind_launch_flags(SIMPLER_DFX_FLAG_CORE_SWIMLANE);
    core_swimlane_note_worker(0, 0, true);
    EXPECT_EQ(state->task_marks, 1u);

    // A setup failure can clear Core on the launch while the sampler is still live.
    for (uint32_t flags : {SIMPLER_DFX_FLAG_CHIP_SWIMLANE, SIMPLER_DFX_FLAG_NONE}) {
        core_swimlane_bind_launch_flags(flags);
        core_swimlane_note_worker(0, 0, true);
        EXPECT_EQ(state->task_marks, 0u);
    }
    simpler_aicpu_core_swimlane_snapshot();
}

TEST(CoreSwimlaneAicpuLifecycle, TerminalSnapshotCoversAllPhysicalSlotsAfterProducerRetirement) {
    CoreSwimlaneCaptureFixture capture;
    capture.configure();
    for (auto &core_regs : regs) {
        core_regs[static_cast<uint8_t>(RegId::L0_WPTR)] = 16;
        core_regs[static_cast<uint8_t>(RegId::L0_SAMP_WRT)] = 16;
    }

    simpler_aicpu_core_swimlane_snapshot();

    for (uint32_t core = 0; core < 2; ++core) {
        EXPECT_EQ(core_swimlane_buffer_state(capture.dfx, core)->producer_stopped, 1u);
        EXPECT_EQ(capture.ends[core].reserved, CORE_SWIMLANE_STATUS_STAGED);
    }
    EXPECT_FALSE(is_core_swimlane_enabled());
}

TEST(CoreSwimlaneAicpuLifecycle, TerminalSnapshotMarksUnavailablePhysicalSlotsComplete) {
    CoreSwimlaneCaptureFixture capture;
    unavailable_core = 1;
    capture.configure();
    ASSERT_TRUE(core_swimlane_slot_unavailable(capture.starts[1]));
    regs[0][static_cast<uint8_t>(RegId::L0_WPTR)] = 16;
    regs[0][static_cast<uint8_t>(RegId::L0_SAMP_WRT)] = 16;

    simpler_aicpu_core_swimlane_snapshot();

    EXPECT_EQ(capture.ends[0].reserved, CORE_SWIMLANE_STATUS_STAGED);
    EXPECT_EQ(capture.ends[1].reserved, CORE_SWIMLANE_STATUS_UNAVAILABLE);
    EXPECT_EQ(core_swimlane_buffer_state(capture.dfx, 1)->producer_stopped, 1u);
    EXPECT_EQ(core_swimlane_buffer_state(capture.dfx, 1)->capture_error, CORE_SWIMLANE_CAPTURE_OK);
}

TEST(CoreSwimlaneAicpuLifecycle, HandshakeOnUnavailableSlotCannotProveStopOrPermitReuse) {
    CoreSwimlaneCaptureFixture capture;
    constexpr uint32_t len = 128u << 10;
    std::vector<uint32_t> ring(len / 4);
    capture.ring_addresses[0] = reinterpret_cast<uint64_t>(ring.data());
    unavailable_core = 1;
    unavailable_readback = 0;
    capture.configure(len);
    ASSERT_TRUE(core_swimlane_slot_unavailable(capture.starts[1]));
    accesses_by_core = {};
    for (uint32_t core : {0u, 1u}) {
        core_swimlane_task_start(core);
        core_swimlane_note_worker(core, core, true);
    }
    regs[0][static_cast<unsigned>(RegId::L0_WPTR)] = 16;
    regs[0][static_cast<unsigned>(RegId::L0_SAMP_WRT)] = 16;
    checkpoint_core_swimlane_capture(1);
    simpler_aicpu_core_swimlane_snapshot();

    EXPECT_EQ(capture.ends[0].reserved, CORE_SWIMLANE_STATUS_STAGED);
    EXPECT_EQ(capture.ends[1].reserved, CORE_SWIMLANE_STATUS_UNTRUSTWORTHY);
    EXPECT_EQ(core_swimlane_buffer_state(capture.dfx, 1)->capture_error, CORE_SWIMLANE_CAPTURE_RANGE_ERROR);
    EXPECT_EQ(core_swimlane_buffer_state(capture.dfx, 1)->producer_stopped, 0u);
    auto successor = capture.config(len);
    successor.mode = CORE_SWIMLANE_CONFIG_REUSE_LAYOUT;
    EXPECT_NE(configure_core_swimlane_capture(successor), 0);
    EXPECT_TRUE(accesses_by_core[1].empty());
}

TEST(CoreSwimlaneAicpuLifecycle, StoppedCursorRetriesOnlyUntilStableAndRejectsPersistentMovement) {
    constexpr uint32_t len = 128u << 10;
    for (bool persistent : {false, true}) {
        CoreSwimlaneCaptureFixture capture;
        unavailable_core = 1;
        std::vector<uint32_t> ring(len / 4);
        capture.ring_addresses[0] = reinterpret_cast<uint64_t>(ring.data());
        capture.configure(len);
        core_swimlane_task_start(0);
        core_swimlane_note_worker(0, 0, true);
        unsigned reads = 0;
        register_read_hook = [&](RegId reg) {
            if (reg != RegId::L0_WPTR) return;
            EXPECT_EQ(regs[0][static_cast<unsigned>(RegId::L0_GLOBAL_EN)], 0u);
            if (++reads == 1 || persistent) {
                regs[0][static_cast<unsigned>(RegId::L0_WPTR)] += 16;
                regs[0][static_cast<unsigned>(RegId::L0_SAMP_WRT)] += 16;
            }
        };
        simpler_aicpu_core_swimlane_snapshot();
        register_read_hook = {};
        EXPECT_EQ(reads, persistent ? 4u : 2u);
        EXPECT_EQ(
            capture.ends[0].reserved, persistent ? CORE_SWIMLANE_STATUS_UNTRUSTWORTHY : CORE_SWIMLANE_STATUS_STAGED
        );
        EXPECT_EQ(core_swimlane_buffer_state(capture.dfx, 0)->producer_stopped, 1u);
        if (!persistent) {
            EXPECT_EQ(capture.ends[0].samp_wrt_before, 16u);
            EXPECT_EQ(capture.ends[0].samp_wrt, 16u);
            EXPECT_EQ(capture.ends[0].wptr, 16u);
        }
    }
}

TEST(CoreSwimlaneAicpuLifecycle, OrdinaryHandshakeDiscardsPreTaskWrapsAndKeepsTheFirstTaskCursor) {
    CoreSwimlaneCaptureFixture capture;
    unavailable_core = 1;
    constexpr uint32_t len = 128u << 10;
    std::vector<uint32_t> ring(len / 4);
    capture.ring_addresses[0] = reinterpret_cast<uint64_t>(ring.data());
    capture.configure(len);
    EXPECT_EQ(regs[0][static_cast<unsigned>(RegId::L0_GLITCH_FILTER)], 10u);
    auto &ptr = regs[0][static_cast<unsigned>(RegId::L0_WPTR)];
    auto &count = regs[0][static_cast<unsigned>(RegId::L0_SAMP_WRT)];
    ptr = 16;
    count = 2 * len + 16;
    accesses_by_core = {};
    core_swimlane_task_start(1);
    EXPECT_TRUE(accesses_by_core[1].empty());
    core_swimlane_task_start(0);
    core_swimlane_note_worker(0, 0, false);
    ptr = 32;
    count = 2 * len + 32;
    core_swimlane_task_start(0);
    simpler_aicpu_core_swimlane_snapshot();
    const auto &start = capture.starts[0];
    const auto &end = capture.ends[0];
    EXPECT_EQ(start.initial_wptr, 16u);
    EXPECT_EQ(start.initial_samp_wrt, 2 * len + 16);
    EXPECT_EQ(end.reserved, CORE_SWIMLANE_STATUS_STAGED);
    const auto range = core_swimlane_gm_ring_range(start.initial_wptr, end.wptr, len, len);
    EXPECT_TRUE(range.trustworthy());
    EXPECT_EQ(range.start, 16u);
    EXPECT_EQ(range.bytes, 16u);
    EXPECT_TRUE(accesses_by_core[1].empty());
}

TEST(CoreSwimlaneAicpuLifecycle, RetainedSuccessorSkipsKnownUnavailableCoreThroughConfigAndStop) {
    CoreSwimlaneCaptureFixture first;
    CoreSwimlaneCaptureFixture second;
    unavailable_core = 1;
    first.configure();
    simpler_aicpu_core_swimlane_snapshot();
    ASSERT_TRUE(core_swimlane_slot_unavailable(first.starts[1]));
    const auto first_healthy_trace = accesses_by_core[0];
    accesses_by_core = {};

    second.ring_addresses = {0x30000, 0x40000};
    auto successor = second.config();
    successor.reg_addr_table = reinterpret_cast<uint64_t>(first.register_addresses.data());
    successor.execution_sequence++;
    successor.mode = CORE_SWIMLANE_CONFIG_REUSE_LAYOUT;
    ASSERT_EQ(configure_core_swimlane_capture(successor), 0);
    simpler_aicpu_core_swimlane_snapshot();

    EXPECT_TRUE(accesses_by_core[1].empty());
    ASSERT_FALSE(first_healthy_trace.empty());
    EXPECT_EQ(accesses_by_core[0], first_healthy_trace);
    EXPECT_EQ(first.ends[0].observed_base, first.ring_addresses[0]);
    EXPECT_EQ(second.ends[0].observed_base, second.ring_addresses[0]);
    EXPECT_EQ(second.ends[1].reserved, CORE_SWIMLANE_STATUS_UNAVAILABLE);

    // A run with Core Swimlane off neither consumes the stop proof nor re-probes a core.
    const auto after_second = register_accesses;
    ++successor.execution_sequence;
    ASSERT_EQ(bind_core_swimlane_execution(0), 0);
    simpler_aicpu_core_swimlane_snapshot();
    EXPECT_EQ(register_accesses, after_second);
    successor.execution_sequence++;
    ASSERT_EQ(configure_core_swimlane_capture(successor), 0);
    simpler_aicpu_core_swimlane_snapshot();
    EXPECT_TRUE(accesses_by_core[1].empty());
}

// Model sampler DMA separately from register access by the AICPU. Both sets of
// GM remain owned by the test until the real final-snapshot path has stopped.
TEST(CoreSwimlaneAicpuLifecycle, LiveGmHandoffKeepsGateAndRoutesSamplesWithoutCursorReads) {
    CoreSwimlaneCaptureFixture first;
    CoreSwimlaneCaptureFixture second;
    constexpr uint32_t len = 128u << 10;
    alignas(2 * len) static std::array<std::array<uint32_t, len / 4>, 2> payload;
    payload = {};
    first.ring_addresses[0] = reinterpret_cast<uint64_t>(payload[0].data());
    second.ring_addresses[0] = reinterpret_cast<uint64_t>(payload[1].data());
    unavailable_core = 1;
    auto &glitch_filter = regs[0][static_cast<unsigned>(RegId::L0_GLITCH_FILTER)];
    glitch_filter = 2;
    auto cold = first.config(len);
    cold.mode = CORE_SWIMLANE_CONFIG_CONTINUOUS_FIRST;
    ASSERT_EQ(configure_core_swimlane_capture(cold), 0);
    EXPECT_EQ(glitch_filter, 10u);
    auto successor = second.config(len);
    successor.reg_addr_table = first.config(len).reg_addr_table;
    successor.execution_sequence++;
    successor.mode = CORE_SWIMLANE_CONFIG_CONTINUOUS_NEXT;
    auto emit = [&](uint32_t word) {
        auto &core = regs[0];
        ASSERT_EQ(core[static_cast<unsigned>(RegId::L0_GLOBAL_EN)], 1u);
        const uint64_t base =
            (core[static_cast<unsigned>(RegId::L0_BASE_HI)] << 32) | core[static_cast<unsigned>(RegId::L0_BASE_LO)];
        ASSERT_TRUE(base == first.ring_addresses[0] || base == second.ring_addresses[0]);
        auto &wptr = core[static_cast<unsigned>(RegId::L0_WPTR)];
        payload[base == second.ring_addresses[0]][wptr / 4] = word;
        wptr = (wptr + 4) % len;
        core[static_cast<unsigned>(RegId::L0_SAMP_WRT)] += 4;
    };

    core_swimlane_task_start(0);
    core_swimlane_bind_launch_flags(SIMPLER_DFX_FLAG_CORE_SWIMLANE | SIMPLER_DFX_FLAG_CHIP_SWIMLANE);
    core_swimlane_note_worker(0, 1, false);
    emit(0xa1);
    accesses_by_core = {};
    simpler_aicpu_core_swimlane_snapshot();
    const RegisterTrace cursor_trace{
        {Access::Read, RegId::L0_SAMP_WRT}, {Access::Read, RegId::L0_WPTR}, {Access::Read, RegId::L0_SAMP_WRT}
    };
    EXPECT_EQ(accesses_by_core[0], cursor_trace);
    EXPECT_TRUE(accesses_by_core[1].empty());
    EXPECT_EQ(first.ends[0].reserved, CORE_SWIMLANE_STATUS_STAGED);
    EXPECT_EQ(core_swimlane_buffer_state(first.dfx, 0)->run_retired, 1u);
    EXPECT_EQ(first.ends[0].wptr, 4u);
    emit(0xf0);  // idle sample between the payloads
    accesses_by_core = {};
    auto stale = successor;
    stale.execution_sequence = cold.execution_sequence;
    EXPECT_NE(configure_core_swimlane_capture(stale), 0);
    EXPECT_TRUE(accesses_by_core[0].empty());
    EXPECT_TRUE(accesses_by_core[1].empty());
    core_swimlane_buffer_state(second.dfx, 0)->task_marks = 1;
    core_swimlane_buffer_state(second.dfx, 0)->worker_id_plus_one = 2;
    ASSERT_EQ(configure_core_swimlane_capture(successor), 0);
    EXPECT_EQ(core_swimlane_buffer_state(second.dfx, 0)->task_marks, 0u);
    EXPECT_EQ(core_swimlane_buffer_state(second.dfx, 0)->worker_id_plus_one, 0u);
    EXPECT_EQ(glitch_filter, 10u);
    const RegisterTrace switch_trace{{Access::Write, RegId::L0_BASE_LO}};
    EXPECT_EQ(accesses_by_core[0], switch_trace);
    EXPECT_TRUE(accesses_by_core[1].empty());
    EXPECT_EQ(core_swimlane_buffer_state(first.dfx, 0)->producer_stopped, 0u);
    emit(0xf1);
    accesses_by_core = {};
    core_swimlane_task_start(0);
    // Turning off Chip on a retained worker leaves Core boundaries enabled.
    core_swimlane_bind_launch_flags(SIMPLER_DFX_FLAG_CORE_SWIMLANE);
    core_swimlane_note_worker(0, 0, false);
    EXPECT_EQ(core_swimlane_buffer_state(first.dfx, 0)->task_marks, 1u);
    EXPECT_EQ(core_swimlane_buffer_state(second.dfx, 0)->task_marks, 1u);
    EXPECT_EQ(core_swimlane_buffer_state(first.dfx, 0)->worker_id_plus_one, 2u);
    EXPECT_EQ(core_swimlane_buffer_state(second.dfx, 0)->worker_id_plus_one, 1u);
    EXPECT_EQ(accesses_by_core[0], cursor_trace);
    EXPECT_EQ(second.starts[0].initial_wptr, 12u);
    EXPECT_EQ(payload[1][2], CORE_SWIMLANE_READBACK_GUARD);
    emit(0xb2);
    EXPECT_EQ(payload[0][0], 0xa1u);
    EXPECT_EQ(payload[0][1], 0xf0u);
    EXPECT_EQ(payload[0][3], 0u);
    EXPECT_EQ(payload[1][0], 0u);
    EXPECT_EQ(payload[1][3], 0xb2u);

    ASSERT_TRUE(is_core_swimlane_enabled());
    accesses_by_core = {};
    simpler_aicpu_core_swimlane_snapshot();
    EXPECT_EQ(accesses_by_core[0], cursor_trace);
    EXPECT_EQ(second.ends[0].wptr, 16u);
    const auto span = core_swimlane_plan_ring_range(
        second.starts[0].initial_wptr, second.starts[0].initial_samp_wrt, second.ends[0].samp_wrt, second.ends[0].wptr,
        len
    );
    ASSERT_EQ(span.bytes, 4u);
    EXPECT_EQ(payload[1][span.start / 4], 0xb2u);
    EXPECT_EQ(core_swimlane_buffer_state(second.dfx, 0)->producer_stopped, 0u);
    EXPECT_EQ(second.ends[0].reserved, CORE_SWIMLANE_STATUS_STAGED);
    EXPECT_EQ(second.ends[1].reserved, CORE_SWIMLANE_STATUS_UNAVAILABLE);
    EXPECT_TRUE(accesses_by_core[1].empty());
    uint32_t ack = 0;
    CoreSwimlaneConfigArgs stop{};
    stop.mode = CORE_SWIMLANE_CONFIG_STOP_SESSION;
    stop.dfx_shm = reinterpret_cast<uint64_t>(&ack);
    accesses_by_core = {};
    ASSERT_EQ(configure_core_swimlane_capture(stop), 0);
    const RegisterTrace stop_trace{{Access::Write, RegId::L0_GLOBAL_EN}, {Access::Read, RegId::L0_GLOBAL_EN}};
    EXPECT_EQ(accesses_by_core[0], stop_trace);
    EXPECT_TRUE(accesses_by_core[1].empty());
    EXPECT_EQ(regs[0][static_cast<unsigned>(RegId::L0_GLOBAL_EN)], 0u);
    EXPECT_EQ(ack, 1u);
}

TEST(CoreSwimlaneAicpuLifecycle, LiveGmHandoffChecksEveryAddressBeforeFirstMmio) {
    CoreSwimlaneCaptureFixture first;
    CoreSwimlaneCaptureFixture second;
    auto cold = first.config();
    cold.mode = CORE_SWIMLANE_CONFIG_CONTINUOUS_FIRST;
    ASSERT_EQ(configure_core_swimlane_capture(cold), 0);
    auto successor = second.config();
    successor.reg_addr_table = first.config().reg_addr_table;
    successor.execution_sequence++;
    successor.mode = CORE_SWIMLANE_CONFIG_CONTINUOUS_NEXT;
    EXPECT_NE(configure_core_swimlane_capture(successor), 0);
    simpler_aicpu_core_swimlane_snapshot();
    second.ring_addresses = {0x30000, 0x100040000ull};
    accesses_by_core = {};
    EXPECT_NE(configure_core_swimlane_capture(successor), 0);
    EXPECT_TRUE(accesses_by_core[0].empty());
    EXPECT_TRUE(accesses_by_core[1].empty());
    // The previous writer can still be copying the second core's old ring.
    second.ring_addresses[1] = first.ring_addresses[1];
    ASSERT_NE(configure_core_swimlane_capture(successor), 0);
    EXPECT_TRUE(accesses_by_core[0].empty());
    EXPECT_TRUE(accesses_by_core[1].empty());
    // A high-half-only change takes one write, too.
    second.ring_addresses[1] = first.ring_addresses[1] + (1ull << 32);
    ASSERT_EQ(configure_core_swimlane_capture(successor), 0);
    const RegisterTrace high_only{{Access::Write, RegId::L0_BASE_HI}};
    EXPECT_EQ(accesses_by_core[1], high_only);
    simpler_aicpu_core_swimlane_snapshot();
    uint32_t ack = 0;
    CoreSwimlaneConfigArgs stop{};
    stop.mode = CORE_SWIMLANE_CONFIG_STOP_SESSION;
    stop.dfx_shm = reinterpret_cast<uint64_t>(&ack);
    ASSERT_EQ(configure_core_swimlane_capture(stop), 0);
    EXPECT_EQ(ack, 1u);
}

TEST(CoreSwimlaneAicpuLifecycle, ContinuousStartIsOncePerParticipatingCoreAndStopNeedsProof) {
    CoreSwimlaneCaptureFixture capture;
    constexpr uint32_t len = 128u << 10;
    std::vector<uint32_t> ring(len / 4);
    capture.ring_addresses[0] = reinterpret_cast<uint64_t>(ring.data());
    auto cold = capture.config(len);
    cold.mode = CORE_SWIMLANE_CONFIG_CONTINUOUS_FIRST;
    ASSERT_EQ(configure_core_swimlane_capture(cold), 0);
    accesses_by_core = {};
    core_swimlane_task_start(0);
    const auto first = accesses_by_core[0];
    ASSERT_FALSE(first.empty());
    core_swimlane_task_start(0);
    core_swimlane_task_start(cold.core_count);
    EXPECT_EQ(accesses_by_core[0], first);
    core_swimlane_note_worker(0, 0, true);
    simpler_aicpu_core_swimlane_snapshot();
    EXPECT_TRUE(accesses_by_core[1].empty());
    EXPECT_EQ(capture.ends[1].reserved, CORE_SWIMLANE_STATUS_STAGED);
    EXPECT_EQ(core_swimlane_buffer_state(capture.dfx, 1)->run_retired, 1u);

    CoreSwimlaneConfigArgs stop{};
    uint32_t ack = 0;
    stop.mode = CORE_SWIMLANE_CONFIG_STOP_SESSION;
    stop.dfx_shm = reinterpret_cast<uint64_t>(&ack);
    ignore_global_en_disable = true;
    EXPECT_NE(configure_core_swimlane_capture(stop), 0);
    EXPECT_EQ(ack, 0u);
    ignore_global_en_disable = false;
    EXPECT_EQ(configure_core_swimlane_capture(stop), 0);
    EXPECT_EQ(ack, 1u);
}

TEST(CoreSwimlaneAicpuLifecycle, LivePointerWindowSurvivesContinuouslyAdvancingCounter) {
    CoreSwimlaneCaptureFixture capture;
    constexpr uint32_t len = 1u << 20;
    std::vector<uint32_t> ring(len / 4);
    capture.ring_addresses[0] = reinterpret_cast<uint64_t>(ring.data());
    auto cold = capture.config(len);
    cold.mode = CORE_SWIMLANE_CONFIG_CONTINUOUS_FIRST;
    ASSERT_EQ(configure_core_swimlane_capture(cold), 0);
    always_advance_counter_on_armed_wptr_read = true;
    core_swimlane_task_start(0);
    core_swimlane_note_worker(0, 0, false);
    regs[0][static_cast<unsigned>(RegId::L0_WPTR)] += 256;
    regs[0][static_cast<unsigned>(RegId::L0_SAMP_WRT)] += 256;
    simpler_aicpu_core_swimlane_snapshot();
    const auto &start = capture.starts[0];
    auto end = capture.ends[0];
    ASSERT_GT(start.initial_samp_wrt_after, start.initial_samp_wrt);
    ASSERT_GT(end.samp_wrt, end.samp_wrt_before);
    EXPECT_EQ(end.reserved, CORE_SWIMLANE_STATUS_STAGED);
    auto range = core_swimlane_gm_ring_range(start.initial_wptr, end.wptr, len, len);
    EXPECT_TRUE(range.trustworthy());
    EXPECT_EQ(range.bytes, 264u);
    uint32_t ack = 0;
    CoreSwimlaneConfigArgs stop{};
    stop.mode = CORE_SWIMLANE_CONFIG_STOP_SESSION;
    stop.dfx_shm = reinterpret_cast<uint64_t>(&ack);
    EXPECT_EQ(configure_core_swimlane_capture(stop), 0);
}

TEST(CoreSwimlaneAicpuLifecycle, MovingFirstCursorPublishesShortWrapOnFirstCheckpoint) {
    constexpr uint32_t len = 2u << 20;
    CoreSwimlaneCaptureFixture capture;
    std::vector<uint32_t> ring((len + CORE_SWIMLANE_TAIL_HEADROOM_BYTES) / 4);
    capture.ring_addresses[0] = reinterpret_cast<uint64_t>(ring.data());
    unavailable_core = 1;
    capture.configure(len, len + CORE_SWIMLANE_TAIL_HEADROOM_BYTES);
    auto &count = regs[0][static_cast<unsigned>(RegId::L0_SAMP_WRT)];
    auto &ptr = regs[0][static_cast<unsigned>(RegId::L0_WPTR)];
    count = 1000;
    ptr = len - 64;
    always_advance_counter_on_armed_wptr_read = true;
    core_swimlane_task_start(0);
    core_swimlane_note_worker(0, 0, true);
    ptr = 16;
    count = 1112;
    accesses_by_core = {};
    checkpoint_core_swimlane_capture(1);
    EXPECT_TRUE(accesses_by_core[1].empty());
    checkpoint_core_swimlane_capture(0);
    const auto &state = *core_swimlane_buffer_state(capture.dfx, 0);
    EXPECT_EQ(state.offered, 1u);
    EXPECT_EQ(state.begin.wptr, len - 64);
    EXPECT_EQ(state.end.wptr, 16u);
    EXPECT_EQ(accesses_by_core[0].size(), 3u);
    const auto range =
        core_swimlane_gm_ring_range(state.begin.wptr, state.end.wptr, len, len + CORE_SWIMLANE_TAIL_HEADROOM_BYTES);
    EXPECT_TRUE(range.trustworthy());
    EXPECT_EQ(range.first_bytes, 96u);
    EXPECT_EQ(range.second_bytes, 16u);
    always_advance_counter_on_armed_wptr_read = false;
    simpler_aicpu_core_swimlane_snapshot();
    EXPECT_EQ(capture.ends[0].reserved, CORE_SWIMLANE_STATUS_STAGED);
}

TEST(CoreSwimlaneAicpuLifecycle, UnacceptedWrapKeepsAnchorDespiteExtraGeneratedBytes) {
    constexpr uint32_t len = 1u << 20;
    constexpr uint32_t capacity = len + CORE_SWIMLANE_TAIL_HEADROOM_BYTES;
    for (bool continuous : {false, true}) {
        CoreSwimlaneCaptureFixture capture;
        std::vector<uint32_t> ring(capacity / 4);
        capture.ring_addresses[0] = reinterpret_cast<uint64_t>(ring.data());
        unavailable_core = 1;
        auto config = capture.config(len, capacity);
        config.mode = continuous ? CORE_SWIMLANE_CONFIG_CONTINUOUS_FIRST : CORE_SWIMLANE_CONFIG_INITIAL;
        ASSERT_EQ(configure_core_swimlane_capture(config), 0);
        auto &ptr = regs[0][static_cast<unsigned>(RegId::L0_WPTR)];
        auto &count = regs[0][static_cast<unsigned>(RegId::L0_SAMP_WRT)];
        ptr = len - 64;
        count = 1000;
        core_swimlane_task_start(0);
        core_swimlane_note_worker(0, 0, true);
        ptr = 64;
        count = 1192;  // 160 GM bytes plus 32 generated bytes.
        advance_counter_on_armed_wptr_read = true;
        checkpoint_core_swimlane_capture(0);
        const auto &state = *core_swimlane_buffer_state(capture.dfx, 0);
        EXPECT_EQ(state.offered, 1u);
        EXPECT_EQ(state.capture_error, CORE_SWIMLANE_CAPTURE_OK);
        ptr = 128;
        count = 1256;
        simpler_aicpu_core_swimlane_snapshot();
        EXPECT_EQ(capture.ends[0].reserved, CORE_SWIMLANE_STATUS_STAGED);
        EXPECT_EQ(state.capture_error, CORE_SWIMLANE_CAPTURE_OK);
        EXPECT_EQ(state.accepted, 0u);
        const auto range = core_swimlane_gm_ring_range(
            core_swimlane_committed_cursor(state, capture.starts[0]).wptr, capture.ends[0].wptr, len, capacity
        );
        EXPECT_TRUE(range.trustworthy());
        EXPECT_EQ(range.bytes, 224u);
        if (continuous) {
            uint32_t ack = 0;
            CoreSwimlaneConfigArgs stop{};
            stop.mode = CORE_SWIMLANE_CONFIG_STOP_SESSION;
            stop.dfx_shm = reinterpret_cast<uint64_t>(&ack);
            ASSERT_EQ(configure_core_swimlane_capture(stop), 0);
        }
    }
}

TEST(CoreSwimlaneAicpuLifecycle, OnlyGmWritesAdvanceTheCopyThresholdAndGuard) {
    constexpr uint32_t len = 1u << 20;
    constexpr uint32_t batch = len / 8;
    CoreSwimlaneCaptureFixture capture;
    unavailable_core = 1;
    std::vector<uint32_t> ring((len + CORE_SWIMLANE_TAIL_HEADROOM_BYTES) / 4);
    capture.ring_addresses[0] = reinterpret_cast<uint64_t>(ring.data());
    capture.configure(len, len + CORE_SWIMLANE_TAIL_HEADROOM_BYTES);
    core_swimlane_task_start(0);
    core_swimlane_note_worker(0, 0, true);
    auto &state = *core_swimlane_buffer_state(capture.dfx, 0);
    auto &ptr = regs[0][static_cast<unsigned>(RegId::L0_WPTR)];
    auto &count = regs[0][static_cast<unsigned>(RegId::L0_SAMP_WRT)];
    ptr = batch - 32;
    count = batch;
    checkpoint_core_swimlane_capture(0);
    EXPECT_EQ(state.offered, 0u);
    ptr += 32;
    count += 32;
    checkpoint_core_swimlane_capture(0);
    ASSERT_EQ(state.offered, 1u);
    EXPECT_EQ(state.end.wptr, batch);
    state.acknowledged = 1;
    checkpoint_core_swimlane_capture(0);
    ASSERT_EQ(state.accepted, 1u);
    EXPECT_EQ(ring[(batch - 4) / 4], CORE_SWIMLANE_READBACK_GUARD);
    ptr += 16;
    count += 48;
    simpler_aicpu_core_swimlane_snapshot();
    EXPECT_EQ(capture.ends[0].reserved, CORE_SWIMLANE_STATUS_STAGED);
    EXPECT_EQ(capture.ends[0].wptr, batch + 16);
}

TEST(CoreSwimlaneAicpuLifecycle, AcknowledgedRangesMoveGuardAndRetireBeyondOneLap) {
    constexpr uint32_t len = 1u << 20;
    constexpr uint32_t batch = len / 8;
    constexpr uint32_t wrap = len + 32;
    for (const bool continuous : {false, true}) {
        CoreSwimlaneCaptureFixture capture;
        std::vector<uint32_t> ring(wrap / 4);
        capture.ring_addresses[0] = reinterpret_cast<uint64_t>(ring.data());
        unavailable_core = 1;
        auto config = capture.config(len, wrap);
        config.mode = continuous ? CORE_SWIMLANE_CONFIG_CONTINUOUS_FIRST : CORE_SWIMLANE_CONFIG_INITIAL;
        ASSERT_EQ(configure_core_swimlane_capture(config), 0);
        core_swimlane_task_start(0);
        core_swimlane_note_worker(0, 0, true);
        auto &state = *core_swimlane_buffer_state(capture.dfx, 0);
        uint32_t written = 0;
        auto emit = [&](uint32_t bytes) {
            for (uint32_t i = 0; i < bytes; i += 4)
                ring[((written + i) % wrap) / 4] = 0xf0000001;
            written += bytes;
            regs[0][static_cast<unsigned>(RegId::L0_SAMP_WRT)] = written;
            regs[0][static_cast<unsigned>(RegId::L0_WPTR)] = written % wrap;
        };
        for (uint32_t sequence = 1; sequence <= 10; ++sequence) {
            // A wrap triggers an offer even before reaching the threshold.
            if (written % wrap + batch - 4 < wrap) {
                emit(batch - 4);
                checkpoint_core_swimlane_capture(0);
                ASSERT_EQ(state.offered, sequence - 1);
                emit(4);
            } else {
                emit(batch);
            }
            checkpoint_core_swimlane_capture(0);
            ASSERT_EQ(state.offered, sequence);
            EXPECT_EQ(state.begin.before, written - batch);
            EXPECT_EQ(state.end.after, written);
            checkpoint_core_swimlane_capture(0);
            ASSERT_EQ(state.accepted, sequence - 1);
            state.acknowledged = sequence;
            if (sequence < 10) {
                checkpoint_core_swimlane_capture(0);
                ASSERT_EQ(state.accepted, sequence);
                EXPECT_EQ(
                    ring[core_swimlane_readback_guard_offset(state.end.wptr, len) / 4], CORE_SWIMLANE_READBACK_GUARD
                );
            }
        }
        emit(8);
        simpler_aicpu_core_swimlane_snapshot();
        EXPECT_EQ(state.accepted, 10u);
        EXPECT_EQ(capture.starts[0].initial_wptr, 0u);
        EXPECT_EQ(capture.ends[0].reserved, CORE_SWIMLANE_STATUS_STAGED);
        const auto tail = core_swimlane_gm_ring_range(
            core_swimlane_committed_cursor(state, capture.starts[0]).wptr, capture.ends[0].wptr, len, wrap
        );
        EXPECT_TRUE(tail.trustworthy());
        EXPECT_EQ(tail.bytes, 8u);
        if (continuous) {
            uint32_t ack = 0;
            CoreSwimlaneConfigArgs stop{};
            stop.mode = CORE_SWIMLANE_CONFIG_STOP_SESSION;
            stop.dfx_shm = reinterpret_cast<uint64_t>(&ack);
            ASSERT_EQ(configure_core_swimlane_capture(stop), 0);
        }
    }
}

TEST(CoreSwimlaneAicpuLifecycle, MovingWritePointerKeepsOrderedBytesAcrossTwoPhysicalWraps) {
    constexpr uint32_t len = 1u << 20;
    constexpr uint32_t batch = len / 8;
    constexpr uint32_t wrap = len + 32;
    CoreSwimlaneCaptureFixture capture;
    std::vector<uint32_t> ring(wrap / 4);
    capture.ring_addresses[0] = reinterpret_cast<uint64_t>(ring.data());
    unavailable_core = 1;
    capture.configure(len, wrap);
    advance_counter_on_armed_wptr_read = true;
    core_swimlane_task_start(0);
    ASSERT_NE(capture.starts[0].initial_samp_wrt, capture.starts[0].initial_samp_wrt_after);
    core_swimlane_note_worker(0, 0, true);
    auto &state = *core_swimlane_buffer_state(capture.dfx, 0);
    auto &count = regs[0][static_cast<unsigned>(RegId::L0_SAMP_WRT)];
    auto &wptr = regs[0][static_cast<unsigned>(RegId::L0_WPTR)];
    uint32_t written = 0;
    uint32_t copied = 0;
    const auto record = [](uint32_t offset) {
        return 0xf0000000u | (offset / 4);
    };
    auto materialize_writes = [&] {
        for (; written < count; written += 4)
            ring[(written % wrap) / 4] = record(written);
    };
    for (uint32_t sequence = 1; sequence <= 18; ++sequence) {
        count += batch;
        wptr = count % wrap;
        materialize_writes();
        advance_counter_on_armed_wptr_read = true;
        checkpoint_core_swimlane_capture(0);
        materialize_writes();
        checkpoint_core_swimlane_capture(0);
        ASSERT_EQ(state.offered, sequence);
        const auto range = core_swimlane_gm_ring_range(state.begin.wptr, state.end.wptr, len, wrap);
        ASSERT_TRUE(range.trustworthy());
        ASSERT_LT(state.end.before, state.end.after);
        for (uint32_t i = 0; i < range.bytes; i += 4) {
            uint32_t offset = i < range.first_bytes ? range.start + i : i - range.first_bytes;
            ASSERT_EQ(ring[offset / 4], record(copied + i));
        }
        copied += range.bytes;
        ASSERT_EQ(copied, state.end.before);
        state.acknowledged = sequence;
        checkpoint_core_swimlane_capture(0);
        ASSERT_EQ(state.accepted, sequence);
    }
    simpler_aicpu_core_swimlane_snapshot();
    EXPECT_EQ(capture.ends[0].reserved, CORE_SWIMLANE_STATUS_STAGED);
}

TEST(CoreSwimlaneAicpuLifecycle, RetainedTerminalKeepsFirstEndPointerAcrossWrap) {
    constexpr uint32_t len = 1u << 20;
    constexpr uint32_t wrap = len + 32;
    CoreSwimlaneCaptureFixture capture;
    std::vector<uint32_t> ring(wrap / 4);
    capture.ring_addresses[0] = reinterpret_cast<uint64_t>(ring.data());
    unavailable_core = 1;
    auto config = capture.config(len, wrap);
    config.mode = CORE_SWIMLANE_CONFIG_CONTINUOUS_FIRST;
    ASSERT_EQ(configure_core_swimlane_capture(config), 0);
    auto &count = regs[0][static_cast<unsigned>(RegId::L0_SAMP_WRT)];
    auto &ptr = regs[0][static_cast<unsigned>(RegId::L0_WPTR)];
    count = ptr = len * 7 / 8;
    core_swimlane_task_start(0);
    core_swimlane_note_worker(0, 0, false);
    count += len / 4;
    ptr = count % wrap;
    const uint32_t end_ptr = ptr;
    const uint32_t end_count = count;
    advance_counter_on_armed_wptr_read = true;
    simpler_aicpu_core_swimlane_snapshot();
    const auto &end = capture.ends[0];
    EXPECT_GT(ptr, end_ptr);
    EXPECT_EQ(end.wptr, end_ptr);
    EXPECT_EQ(end.samp_wrt_before, end_count);
    EXPECT_EQ(end.samp_wrt, end_count + 8);
    EXPECT_EQ(end.reserved, CORE_SWIMLANE_STATUS_STAGED);
    const auto range = core_swimlane_gm_ring_range(capture.starts[0].initial_wptr, end.wptr, len, wrap);
    EXPECT_EQ(range.first_bytes, wrap - len * 7 / 8);
    EXPECT_EQ(range.second_bytes, end_ptr);
    uint32_t ack = 0;
    CoreSwimlaneConfigArgs stop{};
    stop.mode = CORE_SWIMLANE_CONFIG_STOP_SESSION;
    stop.dfx_shm = reinterpret_cast<uint64_t>(&ack);
    EXPECT_EQ(configure_core_swimlane_capture(stop), 0);
}

TEST(CoreSwimlaneAicpuLifecycle, StoppedRangeRechecksBytesWhenSamplerReachesGuardBeforeItsFirstLap) {
    constexpr uint32_t len = 1u << 20;
    for (uint32_t total : {992u << 10, len + (32u << 10)}) {
        CoreSwimlaneCaptureFixture capture;
        std::vector<uint32_t> ring(len / 4);
        capture.ring_addresses[0] = reinterpret_cast<uint64_t>(ring.data());
        unavailable_core = 1;
        capture.configure(len);
        core_swimlane_task_start(0);
        core_swimlane_note_worker(0, 0, true);
        auto &state = *core_swimlane_buffer_state(capture.dfx, 0);
        for (uint32_t i = 0; i < total; i += 4)
            ring[(i % len) / 4] = 0xf0000001;
        regs[0][static_cast<unsigned>(RegId::L0_SAMP_WRT)] = total;
        regs[0][static_cast<unsigned>(RegId::L0_WPTR)] = total % len;
        checkpoint_core_swimlane_capture(0);
        ASSERT_EQ(state.capture_error, CORE_SWIMLANE_CAPTURE_READBACK_UNVERIFIED);
        simpler_aicpu_core_swimlane_snapshot();
        EXPECT_EQ(
            capture.ends[0].reserved, total < len ? CORE_SWIMLANE_STATUS_STAGED : CORE_SWIMLANE_STATUS_UNTRUSTWORTHY
        );
        EXPECT_EQ(state.capture_error == CORE_SWIMLANE_CAPTURE_OK, total < len);
    }
}

TEST(CoreSwimlaneAicpuLifecycle, OverwrittenGuardPreventsAcceptingAnAcknowledgedRange) {
    constexpr uint32_t len = 1u << 20;
    CoreSwimlaneCaptureFixture capture;
    std::vector<uint32_t> ring(len / 4);
    capture.ring_addresses[0] = reinterpret_cast<uint64_t>(ring.data());
    capture.configure(len);
    core_swimlane_task_start(0);
    core_swimlane_note_worker(0, 0, false);
    regs[0][static_cast<unsigned>(RegId::L0_SAMP_WRT)] = len / 8;
    regs[0][static_cast<unsigned>(RegId::L0_WPTR)] = len / 8;
    checkpoint_core_swimlane_capture(0);
    auto &state = *core_swimlane_buffer_state(capture.dfx, 0);
    ASSERT_EQ(state.offered, 1u);
    state.acknowledged = 1;
    ring[core_swimlane_readback_guard_offset(0, len) / 4] = 0xf0000001;
    simpler_aicpu_core_swimlane_snapshot();
    EXPECT_EQ(state.accepted, 0u);
    EXPECT_EQ(state.capture_error, CORE_SWIMLANE_CAPTURE_READBACK_UNVERIFIED);
    EXPECT_EQ(capture.ends[0].reserved, CORE_SWIMLANE_STATUS_UNTRUSTWORTHY);
    EXPECT_NE(ring[core_swimlane_readback_guard_offset(len / 8, len) / 4], CORE_SWIMLANE_READBACK_GUARD);
}

TEST(CoreSwimlaneRingRange, GmPointersBoundLinearAndWrappedCopies) {
    for (const uint32_t len : {1u << 20, 2u << 20, 32u << 20, 4095u << 20}) {
        const auto capacity = len + CORE_SWIMLANE_TAIL_HEADROOM_BYTES;
        EXPECT_FALSE(core_swimlane_gm_ring_range(len - 64, 16, len, len).trustworthy());
        EXPECT_FALSE(core_swimlane_gm_ring_range(len + 36, 16, len, capacity).trustworthy());
        EXPECT_FALSE(core_swimlane_gm_ring_range(0, len + 36, len, capacity).trustworthy());
        EXPECT_FALSE(core_swimlane_gm_ring_range(0, 15, len, capacity).trustworthy());
        EXPECT_FALSE(core_swimlane_gm_ring_range(8, 4, len, capacity).trustworthy());
        const auto range = core_swimlane_gm_ring_range(len - 64, 16, len, capacity);
        EXPECT_TRUE(core_swimlane_copy_due(range, len));
        EXPECT_EQ(range.first_bytes, 96u);
        EXPECT_EQ(range.second_bytes, 16u);
        EXPECT_FALSE(core_swimlane_copy_due(core_swimlane_gm_ring_range(0, 112, len, capacity), len));
        EXPECT_EQ(core_swimlane_gm_ring_range(128, 128, len, capacity).bytes, 0u);
        EXPECT_EQ(core_swimlane_gm_ring_range(128, 384, len, capacity).bytes, 256u);
    }
}

TEST(CoreSwimlaneAicpuLifecycle, RetainedSuccessorRequiresTerminalStopBeforeAnyRegisterAccess) {
    CoreSwimlaneCaptureFixture first;
    CoreSwimlaneCaptureFixture second;
    first.configure();
    auto successor = second.config();
    successor.reg_addr_table = reinterpret_cast<uint64_t>(first.register_addresses.data());
    successor.execution_sequence++;
    successor.mode = CORE_SWIMLANE_CONFIG_REUSE_LAYOUT;
    const auto before_stop = register_accesses;
    EXPECT_NE(configure_core_swimlane_capture(successor), 0);
    EXPECT_EQ(register_accesses, before_stop);
    EXPECT_TRUE(is_core_swimlane_enabled());

    ignore_global_en_disable = true;
    simpler_aicpu_core_swimlane_snapshot();
    ASSERT_EQ(core_swimlane_buffer_state(first.dfx, 0)->producer_stopped, 0u);
    const auto after_failed_stop = register_accesses;
    EXPECT_NE(configure_core_swimlane_capture(successor), 0);
    EXPECT_EQ(register_accesses, after_failed_stop);
}

TEST(CoreSwimlaneAicpuLifecycle, TerminalSnapshotPreservesAnExactlyFullRingAndRejectsOverwrite) {
    CoreSwimlaneCaptureFixture capture;
    for (auto &core : regs)
        core[static_cast<uint8_t>(RegId::L0_WPTR)] = 8;
    constexpr uint32_t len = 128u << 10;
    std::array<std::vector<uint32_t>, 2> rings{
        std::vector<uint32_t>((len + 32) / 4), std::vector<uint32_t>((len + 32) / 4)
    };
    for (size_t i = 0; i < rings.size(); ++i)
        capture.ring_addresses[i] = reinterpret_cast<uint64_t>(rings[i].data());
    capture.configure(len, len + 32);
    core_swimlane_task_start(0);
    core_swimlane_task_start(1);
    // The first producer advances by len and stops in headroom. The
    // second laps its original pointer, overwriting its guard.
    std::fill_n(rings[0].begin() + 2, len / 4, 0xf0000001u);
    std::fill(rings[1].begin(), rings[1].end(), 0xf0000001u);
    regs[0][static_cast<uint8_t>(RegId::L0_SAMP_WRT)] = len;
    regs[0][static_cast<uint8_t>(RegId::L0_WPTR)] = len + 8;
    regs[1][static_cast<uint8_t>(RegId::L0_SAMP_WRT)] = len + 32;

    simpler_aicpu_core_swimlane_snapshot();

    EXPECT_EQ(capture.ends[0].reserved, CORE_SWIMLANE_STATUS_STAGED);
    EXPECT_EQ(capture.ends[1].reserved, CORE_SWIMLANE_STATUS_UNTRUSTWORTHY);
}

TEST(CoreSwimlaneAicpuLifecycle, ConcurrentTerminalRequestDoesNotTouchAnOwnedSnapshot) {
    CoreSwimlaneCaptureFixture capture;
    capture.configure();
    std::promise<void> reader_entered;
    auto entered = reader_entered.get_future();
    std::promise<void> resume_reader;
    auto resume = resume_reader.get_future();
    std::atomic<bool> announced{false};
    register_read_hook = [&](RegId reg) {
        if (reg == RegId::L0_EN && !announced.exchange(true)) {
            reader_entered.set_value();
            resume.wait();
        }
    };
    std::thread owner([] {
        simpler_aicpu_core_swimlane_snapshot();
    });
    const bool reached_read = entered.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
    if (reached_read) {
        const uint32_t accesses_before = register_accesses;
        simpler_aicpu_core_swimlane_snapshot();
        EXPECT_EQ(register_accesses, accesses_before);
    }
    resume_reader.set_value();
    owner.join();
    register_read_hook = {};
    ASSERT_TRUE(reached_read);
    EXPECT_EQ(capture.ends[0].reserved, CORE_SWIMLANE_STATUS_STAGED);
    EXPECT_EQ(capture.ends[1].reserved, CORE_SWIMLANE_STATUS_STAGED);
}

TEST(CoreSwimlaneAicpuLifecycle, DisabledInvocationDoesNotTouchRetiredCapture) {
    CoreSwimlaneCaptureFixture capture;
    capture.configure();
    simpler_aicpu_core_swimlane_snapshot();
    const uint32_t accesses_before = register_accesses;

    ASSERT_EQ(bind_core_swimlane_execution(0), 0);
    simpler_aicpu_core_swimlane_snapshot();

    EXPECT_FALSE(is_core_swimlane_enabled());
    EXPECT_EQ(register_accesses, accesses_before);
}

TEST(CoreSwimlaneAicpuLifecycle, TerminalSnapshotIsIdempotentAcrossRepeatedRequests) {
    CoreSwimlaneCaptureFixture capture;
    capture.configure();
    for (auto &core_regs : regs) {
        core_regs[static_cast<uint8_t>(RegId::L0_WPTR)] = 16;
        core_regs[static_cast<uint8_t>(RegId::L0_SAMP_WRT)] = 16;
    }

    simpler_aicpu_core_swimlane_snapshot();
    EXPECT_FALSE(is_core_swimlane_enabled());
    const uint32_t accesses_after_terminal_snapshots = register_accesses;
    simpler_aicpu_core_swimlane_snapshot();
    EXPECT_EQ(core_swimlane_buffer_state(capture.dfx, 0)->producer_stopped, 1u);
    EXPECT_EQ(core_swimlane_buffer_state(capture.dfx, 1)->producer_stopped, 1u);
    EXPECT_EQ(register_accesses, accesses_after_terminal_snapshots);
}

TEST(CoreSwimlaneAicpuLifecycle, NewConfigurationRearmsTerminalSnapshot) {
    CoreSwimlaneCaptureFixture first;
    first.configure();
    simpler_aicpu_core_swimlane_snapshot();

    CoreSwimlaneCaptureFixture second;
    second.configure();
    const uint32_t accesses_before_terminal = register_accesses;
    simpler_aicpu_core_swimlane_snapshot();

    EXPECT_GT(register_accesses, accesses_before_terminal);
    EXPECT_EQ(core_swimlane_buffer_state(second.dfx, 0)->producer_stopped, 1u);
    EXPECT_EQ(core_swimlane_buffer_state(second.dfx, 1)->producer_stopped, 1u);
}

TEST(CoreSwimlaneAicpuLifecycle, UnreportedCoresNeverReadCursorRegisters) {
    CoreSwimlaneCaptureFixture capture;
    unavailable_core = 1;
    capture.configure(2u << 20, (2u << 20) + CORE_SWIMLANE_TAIL_HEADROOM_BYTES);
    checkpoint_core_swimlane_capture(0);
    checkpoint_core_swimlane_capture(1);
    simpler_aicpu_core_swimlane_snapshot();
    for (const auto &accesses : accesses_by_core) {
        for (const auto &access : accesses) {
            EXPECT_NE(access.second, RegId::L0_WPTR);
            EXPECT_NE(access.second, RegId::L0_SAMP_WRT);
        }
    }
    EXPECT_EQ(capture.ends[0].reserved, CORE_SWIMLANE_STATUS_STAGED);
    EXPECT_EQ(capture.ends[1].reserved, CORE_SWIMLANE_STATUS_UNAVAILABLE);
}

TEST(CoreSwimlaneAicpuLifecycle, TerminalOnlyCaptureSkipsCheckpointsButKeepsTaskCursors) {
    using namespace simpler::dfx::device_execution;
    constexpr uint32_t len = 128u << 10;
    for (bool continuous : {false, true}) {
        CoreSwimlaneCaptureFixture capture;
        unavailable_core = 1;
        std::vector<uint32_t> ring(len / 4);
        capture.ring_addresses[0] = reinterpret_cast<uint64_t>(ring.data());
        CoreSwimlaneExecutionControl pool{};
        pool.slot_count = continuous ? 2 : 1;
        pool.continuous = continuous;
        pool.incremental_copy = 0;
        pool.configs[0] = capture.config(len);
        pool.configs[0].execution_sequence = 0;
        CoreSwimlaneConfigArgs warmup{};
        warmup.mode = CORE_SWIMLANE_CONFIG_WARMUP;
        warmup.dfx_shm = reinterpret_cast<uint64_t>(&pool);
        ASSERT_EQ(configure_core_swimlane_capture(warmup), 0);
        DfxExecutionEndQueue ends{};
        ASSERT_EQ(
            begin(
                reinterpret_cast<uint64_t>(&ends), DFX_RECORDING_KEY_TAG | 7,
                dfx_feature_bit(DfxExecutionFeature::CoreSwimlane)
            ),
            0
        );
        ASSERT_EQ(bind_core_swimlane_execution(reinterpret_cast<uint64_t>(&pool)), 0);
        EXPECT_TRUE(is_core_swimlane_enabled());
        EXPECT_FALSE(is_core_swimlane_incremental_copy_enabled());
        auto &ptr = regs[0][static_cast<unsigned>(RegId::L0_WPTR)];
        auto &count = regs[0][static_cast<unsigned>(RegId::L0_SAMP_WRT)];
        ptr = count = 16;
        core_swimlane_task_start(0);
        core_swimlane_note_worker(0, 0, true);
        EXPECT_EQ(ring[3], continuous ? CORE_SWIMLANE_READBACK_GUARD : 0u);
        ptr = count = 16 + len / 4;
        const auto before = register_accesses;
        checkpoint_core_swimlane_capture(0);
        EXPECT_EQ(register_accesses, before);
        EXPECT_EQ(core_swimlane_buffer_state(capture.dfx, 0)->offered, 0u);
        unsigned terminal_reads = 0;
        register_read_hook = [&](RegId reg) {
            if (reg == RegId::L0_WPTR && ++terminal_reads == 1 && !continuous) {
                ptr += 4;
                count += 4;
            }
        };
        simpler_aicpu_core_swimlane_snapshot();
        register_read_hook = {};
        EXPECT_EQ(terminal_reads, continuous ? 1u : 2u);
        finish_dfx_execution_aicpu(0);
        EXPECT_EQ(capture.starts[0].initial_wptr, 16u);
        EXPECT_EQ(capture.ends[0].wptr, 16 + len / 4 + (continuous ? 0 : 4));
        EXPECT_EQ(capture.ends[0].reserved, CORE_SWIMLANE_STATUS_STAGED);
        uint32_t ack = 0;
        CoreSwimlaneConfigArgs stop{};
        stop.mode = CORE_SWIMLANE_CONFIG_STOP_SESSION;
        stop.dfx_shm = reinterpret_cast<uint64_t>(&ack);
        ASSERT_EQ(configure_core_swimlane_capture(stop), 0);
        EXPECT_EQ(ack, 1u);
    }
}

TEST(CoreSwimlaneAicpuLifecycle, DeviceSequenceClaimsEachRingAndPublishesItsResource) {
    using namespace simpler::dfx::device_execution;
    constexpr auto feature = DfxExecutionFeature::CoreSwimlane;
    constexpr uint32_t len = 128u << 10;
    constexpr uint32_t capacity = len + CORE_SWIMLANE_TAIL_HEADROOM_BYTES;
    alignas(4 * len) static std::array<std::array<uint32_t, capacity / 4>, 2> payload{};
    CoreSwimlaneCaptureFixture first;
    CoreSwimlaneCaptureFixture second;
    first.ring_addresses[0] = reinterpret_cast<uint64_t>(payload[0].data());
    second.ring_addresses[0] = reinterpret_cast<uint64_t>(payload[1].data());
    unavailable_core = 1;
    CoreSwimlaneExecutionControl pool{};
    pool.slot_count = 2;
    pool.continuous = 1;
    pool.incremental_copy = 1;
    pool.configs[0] = first.config(len, capacity);
    pool.configs[1] = second.config(len, capacity);
    for (auto &config : pool.configs) {
        config.reg_addr_table = pool.configs[0].reg_addr_table;
        config.execution_sequence = 0;
    }
    CoreSwimlaneConfigArgs warmup{};
    warmup.mode = CORE_SWIMLANE_CONFIG_WARMUP;
    warmup.dfx_shm = reinterpret_cast<uint64_t>(&pool);
    ASSERT_EQ(configure_core_swimlane_capture(warmup), 0);
    EXPECT_FALSE(is_core_swimlane_enabled());
    EXPECT_EQ(pool.credits[0].device_lease_sequence, 0u);
    const auto accesses_before_first_claim = register_accesses;

    DfxExecutionEndQueue ends{};
    constexpr uint64_t recording = DFX_RECORDING_KEY_TAG | 7;
    for (uint64_t sequence = 1; sequence <= 3; ++sequence) {
        ASSERT_EQ(begin(reinterpret_cast<uint64_t>(&ends), recording, dfx_feature_bit(feature)), 0);
        ASSERT_EQ(bind_core_swimlane_execution(reinterpret_cast<uint64_t>(&pool)), 0);
        EXPECT_TRUE(is_core_swimlane_enabled());
        EXPECT_TRUE(is_core_swimlane_incremental_copy_enabled());
        if (sequence == 1) EXPECT_EQ(register_accesses, accesses_before_first_claim);
        const auto index = (sequence - 1) % 2;
        EXPECT_EQ(pool.credits[index].device_lease_sequence, sequence);
        EXPECT_EQ(
            reinterpret_cast<CoreSwimlaneDataHeader *>(pool.configs[index].dfx_shm)->config.execution_sequence, sequence
        );
        simpler_aicpu_core_swimlane_snapshot();
        finish_dfx_execution_aicpu(0);
        const auto &end = ends.records[sequence - 1];
        EXPECT_EQ(end.execution_sequence, sequence);
        EXPECT_EQ(end.recording_key, recording);
        EXPECT_EQ(dfx_feature_end(end, feature).resource, index + 1);
        EXPECT_EQ(dfx_feature_end(end, feature).published_buffers, 1u);
        ends.head = sequence;
        // Keep the predecessor owned until the successor has also retired.
        if (sequence == 2) pool.credits[0].host_release_sequence = 1;
    }
    uint32_t ack = 0;
    CoreSwimlaneConfigArgs stop{};
    stop.mode = CORE_SWIMLANE_CONFIG_STOP_SESSION;
    stop.dfx_shm = reinterpret_cast<uint64_t>(&ack);
    EXPECT_EQ(configure_core_swimlane_capture(stop), 0);
    EXPECT_EQ(ack, 1u);
}

TEST(CoreSwimlaneRingRange, DetectsOverwriteAndSplitsWrappedCopy) {
    const auto first = core_swimlane_plan_ring_range(0, 0, 256, 256, 1024);
    EXPECT_TRUE(first.trustworthy());
    EXPECT_EQ(first.start, 0u);
    EXPECT_EQ(first.first_bytes, 256u);
    EXPECT_EQ(first.second_bytes, 0u);

    const auto nonzero_start = core_swimlane_plan_ring_range(128, 100, 356, 384, 1024);
    EXPECT_TRUE(nonzero_start.trustworthy());
    EXPECT_EQ(nonzero_start.start, 128u);
    EXPECT_EQ(nonzero_start.first_bytes, 256u);
    EXPECT_EQ(nonzero_start.second_bytes, 0u);

    const auto full = core_swimlane_plan_ring_range(128, 0, 1024, 128, 1024);
    EXPECT_TRUE(full.trustworthy());
    EXPECT_EQ(full.bytes, 1024u);
    EXPECT_EQ(full.start, 128u);

    const auto overwritten = core_swimlane_plan_ring_range(128, 0, 1280, 384, 1024);
    EXPECT_FALSE(overwritten.trustworthy());
    EXPECT_EQ(overwritten.lost_bytes, 256u);
    EXPECT_EQ(overwritten.start, 384u);
    EXPECT_EQ(overwritten.first_bytes, 640u);
    EXPECT_EQ(overwritten.second_bytes, 384u);

    const auto starts_near_end = core_swimlane_plan_ring_range(900, 100, 400, 176, 1024);
    EXPECT_TRUE(starts_near_end.trustworthy());
    EXPECT_EQ(starts_near_end.start, 900u);
    EXPECT_EQ(starts_near_end.first_bytes, 124u);
    EXPECT_EQ(starts_near_end.second_bytes, 176u);

    const auto short_tail = core_swimlane_plan_ring_range(900, 0, 200, 100, 1024);
    EXPECT_TRUE(short_tail.trustworthy());
    EXPECT_TRUE(short_tail.wrapped);
    EXPECT_EQ(short_tail.tail_unused_bytes, 24u);
    EXPECT_EQ(short_tail.start, 900u);
    EXPECT_EQ(short_tail.first_bytes, 100u);
    EXPECT_EQ(short_tail.second_bytes, 100u);

    // The counter can advance 32 bytes farther than the programmed ring length
    // when a record reaches the guard. Those bytes are still part of GM.
    const auto guarded_tail = core_swimlane_plan_ring_range(900, 0, 160, 4, 1024, 1088);
    EXPECT_TRUE(guarded_tail.trustworthy());
    EXPECT_EQ(guarded_tail.first_bytes, 156u);
    EXPECT_EQ(guarded_tail.second_bytes, 4u);
    EXPECT_EQ(guarded_tail.bytes, 160u);

    const auto early_overwrite = core_swimlane_plan_ring_range(900, 0, 970, 920, 1024);
    EXPECT_FALSE(early_overwrite.trustworthy());
    EXPECT_EQ(early_overwrite.tail_unused_bytes, 74u);
    EXPECT_EQ(early_overwrite.lost_bytes, 20u);
    EXPECT_EQ(early_overwrite.start, 920u);
    EXPECT_EQ(early_overwrite.first_bytes, 30u);
    EXPECT_EQ(early_overwrite.second_bytes, 920u);

    EXPECT_TRUE(core_swimlane_plan_ring_range(128, 0, 256, 128, 1u << 20).pointer_mismatch);
    EXPECT_TRUE(core_swimlane_plan_ring_range(128, 0, 256, 300, 1024).pointer_mismatch);
    EXPECT_TRUE(core_swimlane_plan_ring_range(0, 0, 2500, 452, 1024).pointer_mismatch);
    EXPECT_TRUE(core_swimlane_plan_ring_range(0, UINT32_MAX - 3, 4, 8, 1024).counter_wrapped);
    EXPECT_TRUE(core_swimlane_plan_ring_range(0, 0, 256, 1025, 1024).invalid_pointer);
    EXPECT_TRUE(core_swimlane_plan_ring_range(1025, 0, 256, 256, 1024).invalid_pointer);
}
