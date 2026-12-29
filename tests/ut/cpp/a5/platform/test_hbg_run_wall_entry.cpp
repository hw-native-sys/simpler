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

#include <atomic>
#include <cstring>
#include <thread>

#include "aicpu/platform_aicpu_affinity.h"
#include "aicpu/device_phase_aicpu.h"
#include "aicpu/device_run_result_base_aicpu.h"
#include "aicpu/platform_entry_args.h"
#include "aicpu/soc_frequency_aicpu.h"
#include "common/frequency_ring.h"
#include "common/kernel_args.h"
#include "common/native_invocation_evidence.h"
#include "runtime.h"

extern "C" int simpler_aicpu_exec_abi2(void *);

namespace {
constexpr int kCallbacks = 3;
constexpr AicpuPhaseRecord kWindows[kCallbacks] = {{100, 180}, {150, 250}, {160, 300}};
constexpr int kAllowedCpu = 1;
thread_local int cpu;
thread_local int clock_reads;
std::atomic<int> arrivals{0};
std::atomic<int> executions{0};
std::atomic<int> classifications{0};
std::atomic<int> samplers{0};
}  // namespace

// Use the real entry gate and observe its placement before any executor starts.
int32_t select_frequency_sampler(const int32_t *cpus, const int32_t *roles, int32_t count, int32_t active) {
    EXPECT_EQ(count, kCallbacks);
    EXPECT_EQ(active, 1);
    simpler::dfx::FrequencyCpus pool{};
    for (int i = 0; i < count; ++i) {
        EXPECT_EQ(cpus[i], i);
        EXPECT_EQ(roles[i], i == kAllowedCpu ? 0 : -1);
        pool.add(i, i);
    }
    ++classifications;
    return pool.sampler_index(cpus, roles, count);
}
void finish_frequency_role(const AicpuEntryGateResult &entry) {
    EXPECT_EQ(entry.sampler, cpu == 0);
    EXPECT_EQ(entry.execute, cpu == kAllowedCpu);
    if (entry.sampler) {
        EXPECT_EQ(platform_aicpu_affinity_thread_idx(), -1);
        ++samplers;
    }
}

// The gate queries the CPU after claiming a callback index. Each report admits
// the next caller, so both the launch indices and CPU identities are fixed.
extern "C" int __wrap_sched_getcpu() {
    arrivals.store(cpu + 1, std::memory_order_release);
    return cpu;
}

uint64_t get_sys_cnt_aicpu() {
    ++clock_reads;
    if (clock_reads == 1) return kWindows[cpu].start_cycle;
    if (cpu == kAllowedCpu && clock_reads == 2) return 160;
    if (cpu == kAllowedCpu && clock_reads == 3) return 240;
    return kWindows[cpu].end_cycle;
}

// This launch has no Calendar. Neither startup nor rejection should touch it.
void aicpu_prepare_calendar_launch(Runtime *) { ADD_FAILURE() << "unexpected Calendar preparation"; }

void aicpu_finish_rejected_calendar_launch(Runtime *, bool) { ADD_FAILURE() << "unexpected Calendar rejection"; }

extern "C" void aicpu_reset_execution_entry() {}
extern "C" int aicpu_execute(Runtime *) {
    EXPECT_EQ(classifications.load(), 1);
    ++executions;
    EXPECT_EQ(cpu, kAllowedCpu);
    EXPECT_EQ(clock_reads, 2);
    EXPECT_EQ(platform_aicpu_affinity_thread_idx(), 0);
    AicpuPhaseTimer timer(runtime_phase<0>(), 0);
    timer.start(175);
    timer.finish(225);
    EXPECT_TRUE(aicpu_accept_runtime_terminal({DeviceRunVerdict::Ok, 0, DeviceRunCodeSource::None}, nullptr, 0));
    return 0;
}

TEST(A5RunWallEntry, FilteredCallbacksDefineBothEndsOfTheLaunch) {
    constexpr int threads = PLATFORM_MAX_AICPU_THREADS_JUST_FOR_LAUNCH;
    DevicePhaseBufferStorage<threads> buffer{};
    NativeInvocationResultStorage result{};
    alignas(64) unsigned char packet[runtime_launch_payload_offset(RUNTIME_LAUNCH_DESCRIPTOR_BYTES)]{};
    KernelArgs args{};
    args.runtime_descriptor_bytes = RUNTIME_LAUNCH_DESCRIPTOR_BYTES;
    args.runtime_section = {LAUNCH_ENVELOPE_HEADER_BYTES, sizeof(packet)};
    args.device_wall_data_base = reinterpret_cast<uint64_t>(&buffer);
    args.phase_generation = 7;
    args.run_result_data_base = reinterpret_cast<uint64_t>(&result);
    DeviceRuntimeLaunchDesc desc{};
    desc.aicpu_launch_count = kCallbacks;
    desc.aicpu_thread_num = desc.aicpu_allowed_cpu_count = 1;
    desc.aicpu_allowed_cpus[0] = kAllowedCpu;
    std::memcpy(packet, &args, sizeof(args));
    std::memcpy(packet + LAUNCH_ENVELOPE_HEADER_BYTES, &desc, sizeof(desc));

    arrivals = 0;
    executions = 0;
    classifications = 0;
    samplers = 0;
    std::thread workers[kCallbacks];
    for (int i = 0; i < kCallbacks; ++i) {
        workers[i] = std::thread([&, i] {
            cpu = i;
            while (arrivals.load(std::memory_order_acquire) != i)
                std::this_thread::yield();
            EXPECT_EQ(simpler_aicpu_exec_abi2(packet), 0);
            EXPECT_EQ(clock_reads, cpu == kAllowedCpu ? 4 : 2);
        });
    }
    for (auto &worker : workers)
        worker.join();
    set_platform_phase_base(0);
    set_platform_entry_args(0, {});
    EXPECT_EQ(executions.load(), 1);
    EXPECT_EQ(classifications.load(), 1);
    EXPECT_EQ(samplers.load(), 1);
    EXPECT_EQ(device_run_result_terminal(result.result).state, DeviceRunTerminalState::Succeeded);
    EXPECT_EQ(buffer.header.phase_generation, 7u);
    constexpr int wall = static_cast<int>(AicpuPhase::RunWall);
    for (int i = 0; i < kCallbacks; ++i) {
        const auto &record = buffer.phases[i * NUM_AICPU_PHASES + wall];
        EXPECT_EQ(record.start_cycle, kWindows[i].start_cycle);
        EXPECT_EQ(record.end_cycle, kWindows[i].end_cycle);
    }
    uint64_t start[NUM_AICPU_PHASES]{}, span[NUM_AICPU_PHASES]{};
    reduce_aicpu_phase_windows(buffer.phases, threads, start, span);
    EXPECT_EQ(start[wall], 100u);
    EXPECT_EQ(span[wall], 200u);
    constexpr int executor = static_cast<int>(AicpuPhase::Executor);
    EXPECT_EQ(buffer.phases[executor].start_cycle, 160u);
    EXPECT_EQ(buffer.phases[executor].end_cycle, 240u);
    EXPECT_EQ(buffer.phases[NUM_AICPU_PHASES + executor].start_cycle, kPhaseUnset);
    EXPECT_EQ(span[static_cast<int>(runtime_phase<0>())], 50u);
}
