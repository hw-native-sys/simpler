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
#include <cerrno>
#include <cstdlib>
#include <memory>
#include <thread>
#include <pthread.h>
#include <sched.h>
#include "aicore/aicore_profiling_state.h"
#include "aicpu/abort_aicore_startup.h"
#include "aicpu/native_invocation_entry.h"
#include "aicpu/runtime_launch_view.h"
#include "aicpu/device_run_result_base_aicpu.h"
#include "common/native_invocation_evidence.h"
#ifdef TEST_CALENDAR_STARTUP
#include "scheduler/wire_types.h"
#endif

void aicore_execute(Runtime *, int, CoreType);
Runtime::Runtime() :
    dev{},
    host_shared_state_{} {
    dev.shared_state_addr = reinterpret_cast<uint64_t>(&host_shared_state_);
}
namespace {
alignas(64) std::array<uint8_t, 0x10000> registers{};
std::atomic<bool> reject_binding{false};
std::atomic<int> finishes{0};
std::atomic<bool> retired{false};
constexpr uint64_t result_epoch = 42;
bool expire_immediately = false;
int32_t finish(int32_t index, int32_t rc, void (*finish_dfx)(int32_t)) {
    if (finishes.fetch_add(1) == 2 && !retired.load()) std::_Exit(20);
    return aicpu_finish_native_invocation(index, rc, finish_dfx);
}
template <typename Descriptor>
void set_empty_launch_tail(Descriptor &desc) {
    if constexpr (sizeof(Descriptor) != RUNTIME_LAUNCH_DESCRIPTOR_BYTES)
        desc.entry_args_source_ = static_cast<uint32_t>(EntryArgsSource::RuntimeLaunch);
}

// The subprocess bounds a broken startup/retirement wait without leaving live
// core threads behind. This runs the actual executor and register protocol.
void rejected_launch(uint32_t mode, bool valid_base = true, bool reject_payload = false) {
    auto runtime = std::make_unique<Runtime>();
    runtime->dev.worker_count = 1;
#ifdef TEST_CALENDAR_STARTUP
    simpler::percounter::PercounterControl control{};
    alignas(32) uint32_t lifecycle = UINT32_MAX;
    runtime->publish_scheduler_bootstrap(
        mode, valid_base ? reinterpret_cast<uint64_t>(&control) : 0, reinterpret_cast<uint64_t>(&lifecycle),
        reinterpret_cast<uint64_t>(control.rejected_exit)
    );
#else
    (void)mode;
    (void)valid_base;
#endif
    std::array<uint64_t, PLATFORM_MAX_CORES> regs{};
    regs[0] = reinterpret_cast<uint64_t>(registers.data());
    NativeInvocationResultStorage result;
    constexpr size_t payload_offset = runtime_launch_payload_offset(RUNTIME_LAUNCH_DESCRIPTOR_BYTES);
    alignas(64) std::array<unsigned char, payload_offset + 1> packet{};
    auto &header = *reinterpret_cast<KernelArgs *>(packet.data());
    header.runtime_descriptor_bytes = RUNTIME_LAUNCH_DESCRIPTOR_BYTES;
    header.runtime_section = {LAUNCH_ENVELOPE_HEADER_BYTES, static_cast<uint32_t>(packet.size())};
    header.run_result_data_base = reinterpret_cast<uint64_t>(&result);
    header.run_result_epoch = result_epoch;
    header.regs = reinterpret_cast<uint64_t>(regs.data());
    runtime->set_aicpu_launch_count(3);
    runtime->set_aicpu_allowed_cpu_count(1);
    runtime->get_aicpu_allowed_cpus()[0] = sched_getcpu();
    set_empty_launch_tail(runtime->dev);
    // The fixture's control names a real local shared state and register target.
    // An extra tail byte makes the argument section inconsistent with its counts.
    std::memcpy(packet.data() + LAUNCH_ENVELOPE_HEADER_BYTES, &runtime->dev, RUNTIME_LAUNCH_DESCRIPTOR_BYTES);
    for (int round = 0; round < 2; ++round) {
        registers.fill(0);
        finishes = 0;
        retired = false;
        reject_binding = !reject_payload;
        std::atomic<bool> core_returned{false};
        std::thread core([&] {
            aicore_execute(runtime.get(), 0, CoreType::AIC);
            core_returned = true;
        });
        const int32_t allowed[] = {sched_getcpu()};
        std::array<std::thread, 3> callbacks;
        for (auto &callback : callbacks)
            callback = std::thread([&] {
                RuntimeLaunchView view;
                Runtime *control = runtime.get();
                if (reject_payload) {
                    control = view.bind(header);
                    if (control != nullptr) std::_Exit(28);
                    control = view.control_for_rejection();
                    if (control == nullptr || view.execution_image() != nullptr ||
                        view.entry_args().args_base != nullptr)
                        std::_Exit(28);
                }
                NativeInvocationEntry invocation{
                    3, reinterpret_cast<uint64_t>(&result), result_epoch, aicpu_begin_native_invocation, [] {}, finish
                };
                invocation.preflight_status = reject_payload ? -1 : 0;
                const auto gate = platform_aicpu_entry_gate_filter(allowed, 1, 3, invocation.initializer());
                if (gate.status == 0 || gate.execute) std::_Exit(21);
                invocation.complete(
                    gate,
                    [] {
                        std::_Exit(23);
                        return 0;
                    },
                    [&] {
                        if (abort_aicore_startup(control, reinterpret_cast<uint64_t>(regs.data())) != 0) std::_Exit(22);
                        retired = true;
                    }
                );
            });
        for (auto &callback : callbacks)
            callback.join();
        core.join();
        const auto terminal = device_run_result_terminal(result.result);
        if (terminal.state != DeviceRunTerminalState::Failed || terminal.code != -1) std::_Exit(27);
        if (!core_returned || finishes != 3 || runtime->get_workers()[0].aicore_done != 0) std::_Exit(24);
    }
    std::_Exit(0);
}
bool final_bind_only = false;
}  // namespace
extern "C" int __real_pthread_setspecific(pthread_key_t, const void *);
extern "C" int __wrap_pthread_setspecific(pthread_key_t key, const void *value) {
    if ((!final_bind_only || value != nullptr) && reject_binding.exchange(false)) return ENOMEM;
    return __real_pthread_setspecific(key, value);
}
volatile uint8_t *sim_get_reg_base() { return registers.data(); }
uint32_t sim_get_physical_core_id() { return 0; }
uint32_t get_aicore_profiling_flag() { return SIMPLER_DFX_FLAG_CHIP_SWIMLANE; }
ChipSwimlaneActiveHead *get_chip_swimlane_aicore_head() { std::_Exit(25); }
struct PmuAicoreRing;
PmuAicoreRing *get_aicore_pmu_ring() { std::_Exit(26); }
uint64_t get_aicore_pmu_reg_base() { return 0; }
uint64_t platform_ssbuf_hardware_base_address() { return 0; }
TEST(AbortAicoreStartupDeathTest, BindingFailureRetiresRealCoreBeforeLastCallback) {
    for (bool final_bind : {false, true}) {
        final_bind_only = final_bind;
        EXPECT_EXIT(rejected_launch(0), testing::ExitedWithCode(0), "");
#ifdef TEST_CALENDAR_STARTUP
        EXPECT_EXIT(rejected_launch(SCHEDULER_RUNTIME_MODE_CALENDAR), testing::ExitedWithCode(0), "");
        for (uint32_t mode : {3U, 4U, UINT32_MAX})
            EXPECT_EXIT(rejected_launch(mode), testing::ExitedWithCode(0), "");
        EXPECT_EXIT(rejected_launch(SCHEDULER_RUNTIME_MODE_CALENDAR, false), testing::ExitedWithCode(0), "");
#endif
    }
}

TEST(AbortAicoreStartupDeathTest, RejectedPayloadRetiresRealCoreBeforeLastCallback) {
    EXPECT_EXIT(rejected_launch(0, true, true), testing::ExitedWithCode(0), "");
#ifdef TEST_CALENDAR_STARTUP
    EXPECT_EXIT(rejected_launch(SCHEDULER_RUNTIME_MODE_CALENDAR, true, true), testing::ExitedWithCode(0), "");
#endif
}

#ifdef TEST_CALENDAR_STARTUP
TEST(AbortAicoreStartup, LateCalendarCoreWithdrawsReportBeforeReplay) {
    auto runtime = std::make_unique<Runtime>();
    runtime->dev.worker_count = 1;
    simpler::percounter::PercounterControl control{};
    alignas(32) uint32_t lifecycle = 0;
    runtime->publish_scheduler_bootstrap(
        SCHEDULER_RUNTIME_MODE_CALENDAR, reinterpret_cast<uint64_t>(&control), reinterpret_cast<uint64_t>(&lifecycle),
        reinterpret_cast<uint64_t>(control.rejected_exit)
    );
    registers.fill(0);
    std::array<uint64_t, PLATFORM_MAX_CORES> regs{};
    regs[0] = reinterpret_cast<uint64_t>(registers.data());
    // Repeat on the same worker storage. If the previous report survived,
    // discovery targets a nonexistent Core instead of rejecting the late lane.
    for (int round = 0; round < 2; ++round) {
        expire_immediately = true;
        EXPECT_EQ(abort_aicore_startup(runtime.get(), reinterpret_cast<uint64_t>(regs.data())), -1);
        expire_immediately = false;
        ASSERT_NE(lifecycle & AICORE_LIFECYCLE_EXIT_BIT, 0U);
        ASSERT_EQ(control.rejected_exit[0], lifecycle);

        aicore_execute(runtime.get(), 0, CoreType::AIC);
        EXPECT_EQ(control.rejected_exit[0], 0u);
        EXPECT_EQ(read_reg(regs[0], RegId::DATA_MAIN_BASE), 0u);
        EXPECT_EQ(runtime->get_teardown_gates()[0].post_close_release, 0u);
        EXPECT_FALSE(aicore_report_accepted(&runtime->get_workers()[0]));
    }
}
#endif

TEST(AbortAicoreStartup, RejectionControlNeedsValidFramingAndStartupBinding) {
    auto runtime = std::make_unique<Runtime>();
    runtime->set_worker_count(1);
    runtime->set_aicpu_launch_count(3);
    runtime->set_aicpu_allowed_cpu_count(1);
    set_empty_launch_tail(runtime->dev);
    constexpr auto payload_offset = runtime_launch_payload_offset(RUNTIME_LAUNCH_DESCRIPTOR_BYTES);
    alignas(64) std::array<unsigned char, payload_offset + 1> packet{};
    auto &header = *reinterpret_cast<KernelArgs *>(packet.data());
    header.runtime_descriptor_bytes = RUNTIME_LAUNCH_DESCRIPTOR_BYTES;
    header.runtime_section = {LAUNCH_ENVELOPE_HEADER_BYTES, static_cast<uint32_t>(packet.size())};
    header.run_result_epoch = result_epoch;
    std::array<uint64_t, PLATFORM_MAX_CORES> regs{};
    header.regs = reinterpret_cast<uint64_t>(regs.data());
    auto refresh = [&] {
        std::memcpy(packet.data() + LAUNCH_ENVELOPE_HEADER_BYTES, &runtime->dev, RUNTIME_LAUNCH_DESCRIPTOR_BYTES);
    };
    refresh();
    RuntimeLaunchView view;
    EXPECT_EQ(view.bind(header), nullptr);
    ASSERT_NE(view.control_for_rejection(), nullptr);
    EXPECT_EQ(view.control_for_rejection()->get_workers(), runtime->get_workers());
    EXPECT_EQ(view.entry_args().args_base, nullptr);
    EXPECT_EQ(view.execution_image(), nullptr);
    // A subsequent valid packet must not retain a rejection view.
    --header.runtime_section.packet_bytes;
    EXPECT_NE(view.bind(header), nullptr);
    EXPECT_EQ(view.control_for_rejection(), nullptr);
    --header.runtime_section.packet_bytes;
    EXPECT_EQ(view.bind(header), nullptr);
    EXPECT_EQ(view.control_for_rejection(), nullptr);
    header.runtime_section.packet_bytes = static_cast<uint32_t>(packet.size());
    const auto state = runtime->dev.shared_state_addr;
    runtime->dev.shared_state_addr = 0;
    refresh();
    EXPECT_EQ(view.bind(header), nullptr);
    EXPECT_EQ(view.control_for_rejection(), nullptr);
    runtime->dev.shared_state_addr = state;
    runtime->set_aicpu_launch_count(PLATFORM_MAX_AICPU_THREADS_JUST_FOR_LAUNCH + 1);
    refresh();
    EXPECT_EQ(view.bind(header), nullptr);
    EXPECT_EQ(view.control_for_rejection(), nullptr);
}

// Shorten only negative-path deadlines; successful protocol tests retain the
// production budget. No wall-clock sleep is needed to cover recovery debt.
extern "C" uint64_t __real__Z29platform_aicore_exit_deadlinev();
extern "C" uint64_t __wrap__Z29platform_aicore_exit_deadlinev() {
    return expire_immediately ? 0 : __real__Z29platform_aicore_exit_deadlinev();
}
TEST(AbortAicoreStartup, MissingReportOrAckDoesNotReleaseOrInvalidateCore) {
    auto runtime = std::make_unique<Runtime>();
    runtime->dev.worker_count = 1;
    registers.fill(0);
    std::array<uint64_t, PLATFORM_MAX_CORES> regs{};
    regs[0] = reinterpret_cast<uint64_t>(registers.data());
    auto &report = runtime->get_workers()[0];
    auto &gate = runtime->get_teardown_gates()[0];
    gate = {AICORE_POST_CLOSE_RELEASE, AICORE_EXIT_NONCE_0};
    report.physical_core_id = 0;
    report.aicore_done = 0;
    expire_immediately = true;
    EXPECT_EQ(abort_aicore_startup(runtime.get(), reinterpret_cast<uint64_t>(regs.data())), -1);
    EXPECT_EQ(read_reg(regs[0], RegId::DATA_MAIN_BASE), 0u);
    EXPECT_EQ(report.aicore_done, 0);
    EXPECT_EQ(gate.exit_request, 0u);
    EXPECT_EQ(gate.post_close_release, 0u);
    report.aicore_done = 1;
    EXPECT_EQ(abort_aicore_startup(runtime.get(), reinterpret_cast<uint64_t>(regs.data())), -1);
    EXPECT_EQ(read_reg(regs[0], RegId::DATA_MAIN_BASE), AICORE_EXIT_SIGNAL);
    EXPECT_EQ(runtime->get_teardown_gates()[0].post_close_release, 0u);
    EXPECT_EQ(report.aicore_done, 1);
    expire_immediately = false;
}

TEST(AbortAicoreStartup, DuplicatePhysicalReportNeverCreatesTwoRetirementOwners) {
    auto runtime = std::make_unique<Runtime>();
    runtime->dev.worker_count = 2;
    registers.fill(0);
    std::array<uint64_t, PLATFORM_MAX_CORES> regs{};
    regs[0] = reinterpret_cast<uint64_t>(registers.data());
    for (int32_t i = 0; i < 2; ++i) {
        runtime->get_workers()[i].physical_core_id = 0;
        runtime->get_workers()[i].aicore_done = 1;
    }
    expire_immediately = true;
    EXPECT_EQ(abort_aicore_startup(runtime.get(), reinterpret_cast<uint64_t>(regs.data())), -1);
    // The duplicate cannot create a second owner. Neither report was released.
    EXPECT_EQ(read_reg(regs[0], RegId::DATA_MAIN_BASE), AICORE_EXIT_SIGNAL);
    EXPECT_EQ(runtime->get_teardown_gates()[0].post_close_release, 0u);
    EXPECT_EQ(runtime->get_workers()[0].aicore_done, 1);
    EXPECT_EQ(runtime->get_workers()[1].aicore_done, 1);
    expire_immediately = false;
}
