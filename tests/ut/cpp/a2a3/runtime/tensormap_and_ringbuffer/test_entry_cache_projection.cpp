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
#include "common/kernel_args.h"
#include "aicpu/device_phase_aicpu.h"
#include "aicpu/platform_entry_args.h"
#include "aicpu/soc_frequency_aicpu.h"
#include "aicpu/device_run_result_base_aicpu.h"
#include "runtime.h"
#include "task_interface/task_args.h"
#include <cstring>

extern "C" int simpler_aicpu_exec_abi2(void *);
int32_t select_frequency_sampler(const int32_t *, const int32_t *, int32_t, int32_t) { return -1; }
void finish_frequency_role(const AicpuEntryGateResult &) {}
namespace {
PlatformEntryArgs received;
int calls = 0;
int resets = 0;
int clock_reads = 0;
uint64_t cycle = 0;
uint32_t published = 0;
}  // namespace
// Advance the clock at observable entry and completion events.
uint64_t get_sys_cnt_aicpu() {
    ++clock_reads;
    return published && platform_aicpu_affinity_thread_idx() == -1 ? 300 : cycle;
}
extern "C" void aicpu_reset_execution_entry() {
    ++resets;
    cycle = 200;
}
extern "C" int aicpu_execute(Runtime *) {
    received = get_platform_entry_args(0);
    ++calls;
    aicpu_arm_success_flag(&published);
    EXPECT_TRUE(aicpu_accept_runtime_terminal({DeviceRunVerdict::Ok, 0, DeviceRunCodeSource::None}, nullptr, 0));
    cycle = 250;
    return 0;
}
namespace {
void run_entry(uint64_t phase_base) {
    Runtime runtime;
    runtime.set_aicpu_allowed_cpu_count(1);
    runtime.set_aicpu_launch_count(1);
    runtime.dev.entry_args_source_ = static_cast<uint32_t>(EntryArgsSource::RuntimeLaunch);
    runtime.dev.entry_tensor_count_ = 4;
    runtime.dev.entry_scalar_count_ = 2;
    runtime.dev.callable_generation_ = 7;
    constexpr size_t offset = runtime_launch_payload_offset(RUNTIME_LAUNCH_DESCRIPTOR_BYTES);
    alignas(64) unsigned char packet[offset + 4 * sizeof(ChipTensor) + 2 * sizeof(uint64_t)]{};
    KernelArgs args{};
    args.device_wall_data_base = phase_base;
    args.runtime_descriptor_bytes = RUNTIME_LAUNCH_DESCRIPTOR_BYTES;
    args.runtime_section = {LAUNCH_ENVELOPE_HEADER_BYTES, sizeof(packet)};
    std::memcpy(packet, &args, sizeof(args));
    std::memcpy(packet + LAUNCH_ENVELOPE_HEADER_BYTES, &runtime.dev, RUNTIME_LAUNCH_DESCRIPTOR_BYTES);
    const int before = calls;
    const int resets_before = resets;
    published = 0;
    cycle = 100;
    clock_reads = 0;
    const int rc = simpler_aicpu_exec_abi2(packet);
    set_platform_phase_base(0);
    set_platform_entry_args(0, {});
    ASSERT_EQ(rc, 0);
    ASSERT_EQ(calls, before + 1);
    EXPECT_EQ(resets, resets_before + 1);
    EXPECT_EQ(received.args_base, packet);
    EXPECT_EQ(received.offset, offset);
    EXPECT_EQ(received.tensor_count, 4u);
    EXPECT_EQ(received.scalar_count, 2u);
    EXPECT_EQ(received.source, static_cast<uint32_t>(EntryArgsSource::RuntimeLaunch));
}
}  // namespace

TEST(EntryCacheProjection, ActualKernelEntryProjectsCompactArgumentsFromControl) {
    run_entry(0);
    EXPECT_EQ(clock_reads, 0);
}

TEST(EntryCacheProjection, RunWallIncludesResetAndCompletionAfterIdentityRelease) {
    constexpr int threads = PLATFORM_MAX_AICPU_THREADS_JUST_FOR_LAUNCH;
    DevicePhaseBufferStorage<threads> buffer{};
    reset_device_phase_buffer(&buffer, threads);
    run_entry(reinterpret_cast<uint64_t>(&buffer));
    const auto &wall = buffer.phases[static_cast<int>(AicpuPhase::RunWall)];
    EXPECT_EQ(wall.start_cycle, 100u);
    EXPECT_EQ(wall.end_cycle, 300u);
    const auto &executor = buffer.phases[static_cast<int>(AicpuPhase::Executor)];
    EXPECT_EQ(executor.start_cycle, 200u);
    EXPECT_EQ(executor.end_cycle, 250u);
    EXPECT_EQ(clock_reads, 4);
}
