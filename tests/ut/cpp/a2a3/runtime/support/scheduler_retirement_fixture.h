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

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <vector>

#include "common/platform_config.h"
#include "runtime.h"
#include "scheduler/scheduler_context.h"

namespace retirement_test {
constexpr int kCores = 6;
struct CoreProbe {
    std::atomic<int> opened{0};
    std::atomic<int> retired{0};
    uint32_t condition = 0;
    Handshake *report = nullptr;
};

// Rebuild only between runs. Handshake retains pointers to the live condition registers.
inline std::vector<CoreProbe> probes;
inline uint64_t data_main = 0;
inline std::atomic<int> batches{0};
inline std::atomic<int> deadlines{0};
inline std::mutex init_mutex;
inline std::condition_variable init_cv;
inline bool pause_open = false;
inline bool open_paused = false;
inline bool resume_open = false;
inline bool silent_first_core = false;
inline int silent_core_id = -1;
inline std::function<void(const AicoreExitTarget *, size_t, const bool *, bool)> on_retire_batch;
inline std::shared_future<void> peer_dispatch_exits;
struct ExitProbe {
    alignas(8) uint64_t data_main = AICPU_IDLE_TASK_ID;
    bool pause_doorbell = false;
    std::promise<void> doorbell_entered;
    std::promise<void> resume_doorbell;
    std::promise<void> first_sweep;
    std::promise<void> resume_ack;
    bool ack = false;
};
inline ExitProbe *exit_probe = nullptr;

void observe_next_poll(std::promise<void> &event);
void expect_register_bounds(uint64_t cores);
void check_exit_target(const AicoreExitTarget &target, const AicoreExitReadiness &readiness, const CoreProbe &probe);
}  // namespace retirement_test

class SchedulerContextTestPeer {
public:
    struct RuntimePeer;
    static int32_t request_all(SchedulerContext &context, Runtime *runtime) {
        return context.retire_all_cores(runtime);
    }
    static void emergency(SchedulerContext &context, Runtime *runtime) { context.emergency_shutdown(runtime); }
    static bool handshake_failed(const SchedulerContext &context) {
        return context.handshake_failed_.load(std::memory_order_acquire);
    }
    static int32_t request(SchedulerContext &context, Runtime *runtime, const int32_t *ids, int count) {
        return context.retire_cores(runtime, ids, count);
    }
    static void clear_register_address(SchedulerContext &context, int core) {
        context.core_exec_states_[core].reg_addr = 0;
    }
    static void clear_ownership(SchedulerContext &context) {
        context.core_trackers_[0].init(0);
        context.core_trackers_[1].init(0);
    }
    static void force_assignment_failure(SchedulerContext &context) {
        // Fault-injected discovery geometry stays within the allocated tables.
        context.cores_total_num_ = PLATFORM_MAX_CORES;
        configure_two_threads(context);
        for (int i = 0; i < PLATFORM_MAX_CORES; ++i)
            context.core_type_compact_[i] = static_cast<uint8_t>(CoreType::AIC);
    }
    static void assign(SchedulerContext &context) {
        context.core_trackers_[0].set_cluster(0, 0, 2, 3);
        context.core_trackers_[0].init(1);
        context.core_trackers_[1].set_cluster(0, 1, 4, 5);
        context.core_trackers_[1].init(1);
    }

private:
    static void configure_two_threads(SchedulerContext &context);
};

namespace retirement_test {
class SchedulerRetirement : public testing::Test {
protected:
    // HBG exercises the executor that owns the context. TMR needs only the context.
    struct Executor;
    std::unique_ptr<Executor> executor;
    SchedulerContext *context;
    SchedulerRetirement();
    ~SchedulerRetirement() override;
    int32_t initialize();
    void TearDown() override;
    std::unique_ptr<Runtime> runtime = std::make_unique<Runtime>();
    std::array<uint64_t, kCores> regs{};

    void SetUp() override {
        probes = std::vector<CoreProbe>(kCores);
        batches = 0;
        deadlines = 0;
        pause_open = false;
        open_paused = false;
        resume_open = false;
        silent_first_core = false;
        for (int i = 0; i < kCores; ++i) {
            regs[i] = i + 1;
        }
        runtime->set_worker_count(kCores);
        ASSERT_EQ(initialize(), 0);
        for (int i = 0; i < kCores; ++i) {
            auto &handshake = runtime->get_workers()[i];
            probes.at(i).report = &handshake;
            handshake.physical_core_id = i;
            handshake.core_type = i < 2 ? CoreType::AIC : CoreType::AIV;
            handshake.aicore_done = 1;
        }
        SchedulerContextTestPeer::assign(*context);
    }
    void handshake() {
        context->handshake_partition(runtime.get(), 0, 1);
        const bool failed = SchedulerContextTestPeer::handshake_failed(*context);
        EXPECT_EQ(context->post_handshake_init(runtime.get()), failed ? -1 : 0);
    }
    int32_t request_all() { return SchedulerContextTestPeer::request_all(*context, runtime.get()); }
    void emergency() { SchedulerContextTestPeer::emergency(*context, runtime.get()); }
    void expect_once(int unacknowledged_core = -1) {
        for (int i = 0; i < kCores; ++i) {
            EXPECT_EQ(probes.at(i).retired.load(), 1) << "core " << i;
            EXPECT_EQ(
                runtime->get_teardown_gates()[i].post_close_release,
                ((silent_first_core && i == 0) || i == unacknowledged_core) ? 0U : AICORE_POST_CLOSE_RELEASE
            ) << "core "
              << i;
        }
    }
};
}  // namespace retirement_test
