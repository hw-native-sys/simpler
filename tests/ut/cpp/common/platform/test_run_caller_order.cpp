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

#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "host/run_caller_order.h"

namespace {
using Role = RunCompletionFence::StreamRole;
constexpr NativeRunIdentity kRun{1, 1, 0};
constexpr NativeRunIdentity kNext{1, 2, 0};

class CallerOrderTest : public testing::Test {
protected:
    int tokens[16]{};
    int created = 0, destroyed = 0, operation = 0, fail_at = 0;
    int sync_error = 0;
    int query_error = 0;
    int fail_create_at = -1;
    bool fail_destroy = false;
    bool completed = false;
    std::vector<std::string> trace;
    void *caller = &tokens[10], *cpu = &tokens[11], *core = &tokens[12];
    RunCompletionFence::DeviceEventOps ops() {
        return {
            [this](void **out) {
                if (created == fail_create_at) return -101;
                *out = &tokens[created++];
                return 0;
            },
            [this](void *, void *stream) {
                return submit("record", stream);
            },
            [this](void *, bool *out) {
                *out = completed;
                return query_error;
            },
            [this](void *, int) {
                trace.push_back("event_wait");
                return completed ? 0 : -91;
            },
            [this](void *) {
                if (fail_destroy) return -102;
                ++destroyed;
                return 0;
            },
        };
    }
    int submit(const char *op, void *stream) {
        trace.push_back(std::string(op) + (stream == caller ? " caller" : stream == cpu ? " cpu" : " core"));
        return ++operation == fail_at ? -77 : 0;
    }
    RunCompletionFence fence{ops()};
    RunCallerOrder order{
        ops(),
        [this](void *stream, void *) {
            return submit("wait", stream);
        },
        [this](void *stream, int) {
            trace.push_back(stream == caller ? "sync caller" : "sync private");
            return sync_error;
        }
    };

    void arm() {
        ASSERT_EQ(fence.arm(kRun), 0);
        ASSERT_EQ(order.arm(kRun, caller, cpu, core), 0);
    }
    void publish_whole_boundary() {
        fence.note_kernel_submitted(kRun, Role::Aicore);
        ASSERT_EQ(fence.record(kRun, Role::Aicore, core), 0);
        fence.note_kernel_submitted(kRun, Role::Aicpu);
        ASSERT_EQ(fence.record(kRun, Role::Aicpu, cpu), 0);
    }

    RunCallerOrder ready_order(int &retirements, int &error) {
        auto events = ops();
        events.retire_ready = [&](void *) {
            ++retirements;
            return error;
        };
        return RunCallerOrder(
            std::move(events),
            [this](void *stream, void *) {
                return submit("wait", stream);
            },
            [this](void *stream, int) {
                trace.push_back(stream == caller ? "sync caller" : "sync private");
                return sync_error;
            }
        );
    }

    void launch_caller(RunCallerOrder &target) {
        ASSERT_EQ(fence.arm(kRun), 0);
        ASSERT_EQ(target.arm(kRun, caller, cpu, core), 0);
        LaunchProgressSink sink;
        ASSERT_EQ(
            target.fork(
                kRun, sink,
                [] {
                    return 0;
                }
            ),
            0
        );
        publish_whole_boundary();
        ASSERT_EQ(target.join(kRun, fence), 0);
    }
};

TEST_F(CallerOrderTest, ReadyCallerTailIsRetiredOnlyByDischarge) {
    int retirements = 0, error = 0;
    auto target = ready_order(retirements, error);
    launch_caller(target);
    EXPECT_EQ(target.poll(kRun), RunCompletionFence::Completion::Pending);
    EXPECT_EQ(target.poll_discharge(kRun, true), SIMPLER_NATIVE_RUN_POLL_NOT_READY);
    EXPECT_EQ(retirements, 0);
    completed = true;
    for (int i = 0; i < 3; ++i) {
        ASSERT_EQ(target.poll(kRun), RunCompletionFence::Completion::Complete);
        EXPECT_EQ(retirements, 0);
        EXPECT_NE(fence.retire(kRun), 0);
        EXPECT_NE(target.retire(kRun), 0);
    }
    ASSERT_EQ(target.poll_discharge(kRun, true), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
    EXPECT_EQ(retirements, 1);
    const auto discharged_trace = trace;
    EXPECT_EQ(target.poll(kRun), RunCompletionFence::Completion::Complete);
    EXPECT_EQ(target.progress_discharge(kRun, 6000, EventObservationBudget::TimePoint{}), std::optional<int>(0));
    EXPECT_EQ(target.discharge(kRun, 6000, true, false), 0);
    EXPECT_EQ(retirements, 1);
    EXPECT_EQ(trace, discharged_trace);
    EXPECT_EQ(target.retire(kRun), 0);
    EXPECT_EQ(fence.retire(kRun), 0);
}

TEST_F(CallerOrderTest, ReadyCallerTailFailureKeepsItsBoundaryReference) {
    int retirements = 0, error = 507015;
    auto target = ready_order(retirements, error);
    launch_caller(target);
    completed = true;
    EXPECT_EQ(target.poll(kRun), RunCompletionFence::Completion::Complete);
    EXPECT_EQ(retirements, 0);
    EXPECT_EQ(target.progress_discharge(kRun, 6000, EventObservationBudget::TimePoint{}), std::optional<int>(507015));
    EXPECT_EQ(retirements, 1);
    EXPECT_NE(fence.retire(kRun), 0);
    EXPECT_NE(target.retire(kRun), 0);
    EXPECT_EQ(target.poll(kRun), RunCompletionFence::Completion::Complete);
    EXPECT_EQ(retirements, 1);
    error = 0;
    EXPECT_EQ(target.poll_discharge(kRun, true), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
    EXPECT_EQ(retirements, 2);
    EXPECT_EQ(target.retire(kRun), 0);
    EXPECT_EQ(fence.retire(kRun), 0);
}

TEST_F(CallerOrderTest, CallerTailQueryFailureDoesNotRetireOrReleaseTheBoundary) {
    int retirements = 0, error = 0;
    auto target = ready_order(retirements, error);
    launch_caller(target);
    completed = true;
    query_error = 507018;
    EXPECT_EQ(target.poll(kRun), RunCompletionFence::Completion::Error);
    EXPECT_EQ(target.progress_discharge(kRun, 6000, EventObservationBudget::TimePoint{}), std::optional<int>(507018));
    EXPECT_EQ(retirements, 0);
    EXPECT_NE(target.retire(kRun), 0);
    EXPECT_NE(fence.retire(kRun), 0);
    query_error = 0;
    EXPECT_EQ(target.poll(kRun), RunCompletionFence::Completion::Complete);
    EXPECT_EQ(retirements, 0);
    EXPECT_EQ(target.poll_discharge(kRun, true), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
    EXPECT_EQ(retirements, 1);
    EXPECT_EQ(target.retire(kRun), 0);
    EXPECT_EQ(fence.retire(kRun), 0);
}

TEST_F(CallerOrderTest, SuccessfulCallerTailWaitDoesNotRepeatReadyRetirement) {
    int retirements = 0, error = 0;
    auto target = ready_order(retirements, error);
    launch_caller(target);
    completed = true;
    ASSERT_EQ(target.poll(kRun), RunCompletionFence::Completion::Complete);
    EXPECT_EQ(retirements, 0);
    const auto before_wait = trace.size();
    ASSERT_EQ(target.discharge(kRun, 6000, true, false), 0);
    EXPECT_EQ(trace.size(), before_wait + 1);
    EXPECT_EQ(retirements, 0);
    EXPECT_EQ(trace.back(), "event_wait");
    const auto waited_trace = trace;
    EXPECT_EQ(target.poll(kRun), RunCompletionFence::Completion::Complete);
    EXPECT_EQ(target.progress_discharge(kRun, 6000, EventObservationBudget::TimePoint{}), std::optional<int>(0));
    EXPECT_EQ(target.discharge(kRun, 6000, true, false), 0);
    EXPECT_EQ(retirements, 0);
    EXPECT_EQ(trace, waited_trace);
    EXPECT_EQ(target.retire(kRun), 0);
    EXPECT_EQ(fence.retire(kRun), 0);
}

TEST_F(CallerOrderTest, ColdPreparationCreatesAllEdgesWithoutBindingOrSubmitting) {
    ASSERT_EQ(order.prepare_resources(), 0);
    EXPECT_EQ(created, 3);
    EXPECT_TRUE(trace.empty());
    LaunchProgressSink sink;
    EXPECT_NE(
        order.fork(
            kRun, sink,
            [] {
                return 0;
            }
        ),
        0
    );
    ASSERT_EQ(order.arm(kRun, caller, cpu, core), 0);
    EXPECT_EQ(created, 3);
    ASSERT_EQ(order.prepare_resources(), 0);
    ASSERT_EQ(
        order.fork(
            kRun, sink,
            [] {
                return 0;
            }
        ),
        0
    );
    EXPECT_EQ(trace, (std::vector<std::string>{"record caller", "wait cpu", "record cpu", "wait core"}));
    EXPECT_EQ(created, 3);
}

TEST_F(CallerOrderTest, UnusedColdResourcesCanBeReleased) {
    ASSERT_EQ(order.prepare_resources(), 0);
    bool released = false;
    EXPECT_EQ(order.release_idle_events(released), 0);
    EXPECT_FALSE(released);
    EXPECT_EQ(destroyed, 0);
    EXPECT_EQ(order.release(), 0);
    EXPECT_EQ(destroyed, 3);
    EXPECT_TRUE(trace.empty());
}

TEST_F(CallerOrderTest, PartialColdPreparationCanRetryWithoutBindingOrLeaking) {
    fail_create_at = 1;
    EXPECT_EQ(order.prepare_resources(), -101);
    EXPECT_EQ(created, 1);
    LaunchProgressSink sink;
    EXPECT_NE(
        order.fork(
            kRun, sink,
            [] {
                return 0;
            }
        ),
        0
    );
    EXPECT_FALSE(sink.submitted());
    fail_create_at = -1;
    ASSERT_EQ(order.prepare_resources(), 0);
    EXPECT_EQ(created, 3);
    EXPECT_EQ(order.release(), 0);
    EXPECT_EQ(destroyed, 3);
    EXPECT_TRUE(trace.empty());
}

TEST_F(CallerOrderTest, CallerWaitPinsTheKernelFenceUntilItsOwnProofCompletes) {
    arm();
    LaunchProgressSink sink;
    ASSERT_EQ(
        order.fork(
            kRun, sink,
            [] {
                return 0;
            }
        ),
        0
    );
    EXPECT_TRUE(sink.submitted());
    EXPECT_EQ(trace, (std::vector<std::string>{"record caller", "wait cpu", "record cpu", "wait core"}));
    publish_whole_boundary();
    ASSERT_EQ(order.join(kRun, fence), 0);
    EXPECT_EQ(trace[6], "wait caller");
    EXPECT_EQ(trace[7], "record caller");
    EXPECT_NE(fence.retire(kRun), 0);
    EXPECT_NE(fence.arm(kNext), 0);
    EXPECT_NE(order.release(), 0);
    bool released = false;
    EXPECT_EQ(order.release_idle_events(released), 0);
    EXPECT_FALSE(released);
    EXPECT_EQ(destroyed, 0);
    EXPECT_EQ(order.poll(kRun), RunCallerOrder::Completion::Pending);
    EXPECT_NE(order.discharge(kRun, 100), 0);
    EXPECT_NE(fence.retire(kRun), 0);
    completed = true;
    EXPECT_EQ(order.discharge(kRun, 100), 0);
    EXPECT_EQ(order.retire(kRun), 0);
    EXPECT_EQ(fence.retire(kRun), 0);
    const int allocations = created;
    ASSERT_EQ(order.arm(kNext, &tokens[13], cpu, core), 0);
    EXPECT_EQ(created, allocations);
    // Re-arming protects the previous bindings even before this run submits anything.
    EXPECT_EQ(order.release_idle_events(released), 0);
    EXPECT_FALSE(released);
    EXPECT_EQ(destroyed, 0);
    ASSERT_EQ(order.retire(kNext), 0);
    EXPECT_EQ(order.release_idle_events(released), 0);
    EXPECT_TRUE(released);
    EXPECT_EQ(destroyed, 3);
    ASSERT_EQ(order.arm(kNext, caller, cpu, core), 0);
    EXPECT_EQ(created, allocations + 3);
    EXPECT_EQ(order.retire(kNext), 0);
    EXPECT_EQ(order.release(), 0);
}

TEST_F(CallerOrderTest, CooperativeTailWaitRetainsTheCallerReferenceOnExpiry) {
    arm();
    LaunchProgressSink sink;
    ASSERT_EQ(
        order.fork(
            kRun, sink,
            [] {
                return 0;
            }
        ),
        0
    );
    publish_whole_boundary();
    ASSERT_EQ(order.join(kRun, fence), 0);
    using namespace std::chrono_literals;
    const EventObservationBudget::TimePoint start{};
    EXPECT_FALSE(order.progress_discharge(kRun, 100, start).has_value());
    EXPECT_FALSE(order.progress_discharge(kRun, 100, start + 99ms).has_value());
    EXPECT_NE(fence.retire(kRun), 0);
    EXPECT_EQ(order.progress_discharge(kRun, 100, start + 100ms), std::optional<int>(-91));
    EXPECT_NE(fence.retire(kRun), 0);
    completed = true;
    EXPECT_EQ(order.discharge(kRun, 100, true, false), 0);
    EXPECT_EQ(order.retire(kRun), 0);
    EXPECT_EQ(fence.retire(kRun), 0);
}

TEST_F(CallerOrderTest, EveryForkFailureIsSubmittedAndNeedsAllThreeStreams) {
    for (int fault = 1; fault <= 4; ++fault) {
        SCOPED_TRACE(fault);
        arm();
        operation = 0;
        fail_at = fault;
        LaunchProgressSink sink;
        EXPECT_EQ(
            order.fork(
                kRun, sink,
                [] {
                    return 0;
                }
            ),
            -77
        );
        EXPECT_TRUE(sink.submitted());
        EXPECT_NE(order.retire(kRun), 0);
        sync_error = -88;
        EXPECT_EQ(order.discharge(kRun, 100), -88);
        EXPECT_NE(order.release(), 0);
        sync_error = 0;
        trace.clear();
        EXPECT_EQ(order.discharge(kRun, 100), 0);
        EXPECT_EQ(trace, (std::vector<std::string>{"sync caller", "sync private", "sync private"}));
        EXPECT_EQ(order.retire(kRun), 0);
        EXPECT_EQ(fence.retire(kRun), 0);
    }
}

TEST_F(CallerOrderTest, FailedExitWaitOrTailRecordStillPinsTheBoundary) {
    for (int fault = 1; fault <= 2; ++fault) {
        SCOPED_TRACE(fault);
        fail_at = 0;
        arm();
        LaunchProgressSink sink;
        ASSERT_EQ(
            order.fork(
                kRun, sink,
                [] {
                    return 0;
                }
            ),
            0
        );
        publish_whole_boundary();
        operation = 0;
        fail_at = fault;
        EXPECT_EQ(order.join(kRun, fence), -77);
        EXPECT_NE(fence.retire(kRun), 0);
        sync_error = -88;
        trace.clear();
        EXPECT_EQ(order.discharge(kRun, 100, /*boundaries_complete=*/true), -88);
        EXPECT_EQ(trace, (std::vector<std::string>{"sync caller"}));
        EXPECT_NE(fence.retire(kRun), 0);
        sync_error = 0;
        trace.clear();
        EXPECT_EQ(order.discharge(kRun, 100, /*boundaries_complete=*/true), 0);
        EXPECT_EQ(trace, (std::vector<std::string>{"sync caller"}));
        EXPECT_EQ(order.retire(kRun), 0);
        EXPECT_EQ(fence.retire(kRun), 0);
    }
}

TEST_F(CallerOrderTest, ArmingFailureAndStaleIdentityNeverQueueWork) {
    EXPECT_NE(order.arm(kRun, core, cpu, core), 0);
    arm();
    LaunchProgressSink sink;
    EXPECT_NE(
        order.fork(
            kNext, sink,
            [] {
                return 0;
            }
        ),
        0
    );
    EXPECT_FALSE(sink.submitted());
    EXPECT_TRUE(trace.empty());
    EXPECT_NE(order.arm(kNext, caller, cpu, core), 0);
    EXPECT_EQ(order.retire(kRun), 0);
    EXPECT_EQ(order.retire(kRun), 0);
}

TEST_F(CallerOrderTest, CallerCpuQueuesForkEvenWhenPublicationIsCached) {
    caller = cpu;
    ASSERT_EQ(fence.arm(kRun), 0);
    ASSERT_EQ(order.arm(kRun, caller, cpu, core), 0);
    EXPECT_EQ(created, 4);
    LaunchProgressSink sink;
    ASSERT_EQ(
        order.fork(
            kRun, sink,
            [] {
                return 0;
            }
        ),
        0
    );
    EXPECT_TRUE(sink.submitted());
    EXPECT_EQ(trace, (std::vector<std::string>{"record caller", "wait core"}));
    publish_whole_boundary();
    trace.clear();
    ASSERT_EQ(order.join(kRun, fence), 0);
    EXPECT_EQ(trace, (std::vector<std::string>{"record caller"}));
    EXPECT_EQ(order.poll(kRun), RunCallerOrder::Completion::Pending);
    EXPECT_NE(order.retire(kRun), 0);
    completed = true;
    trace.clear();
    EXPECT_EQ(order.discharge(kRun, 100, true), 0);
    EXPECT_EQ(trace, (std::vector<std::string>{"event_wait"}));
    EXPECT_EQ(order.retire(kRun), 0);
    EXPECT_EQ(fence.retire(kRun), 0);
    EXPECT_EQ(order.release(), 0);
    EXPECT_EQ(destroyed, 2);
}

TEST_F(CallerOrderTest, CallerCpuPartialForkDrainsEachDistinctStreamOnce) {
    caller = cpu;
    ASSERT_EQ(fence.arm(kRun), 0);
    ASSERT_EQ(order.arm(kRun, caller, cpu, core), 0);
    LaunchProgressSink sink;
    fail_at = 1;
    EXPECT_EQ(
        order.fork(
            kRun, sink,
            [] {
                return 0;
            }
        ),
        -77
    );
    EXPECT_TRUE(sink.submitted());
    trace.clear();
    sync_error = -88;
    EXPECT_EQ(order.discharge(kRun, 100), -88);
    EXPECT_EQ(trace, (std::vector<std::string>{"sync caller", "sync private"}));
    EXPECT_NE(order.retire(kRun), 0);
    EXPECT_NE(order.release(), 0);
    sync_error = 0;
    EXPECT_EQ(order.discharge(kRun, 100), 0);
    EXPECT_EQ(order.retire(kRun), 0);
    EXPECT_EQ(fence.retire(kRun), 0);
}

TEST_F(CallerOrderTest, CallerCpuFailedTailRetainsTheOrderUntilDrain) {
    caller = cpu;
    ASSERT_EQ(fence.arm(kRun), 0);
    ASSERT_EQ(order.arm(kRun, caller, cpu, core), 0);
    LaunchProgressSink sink;
    ASSERT_EQ(
        order.fork(
            kRun, sink,
            [] {
                return 0;
            }
        ),
        0
    );
    publish_whole_boundary();
    operation = 0;
    fail_at = 1;
    EXPECT_EQ(order.join(kRun, fence), -77);
    EXPECT_EQ(order.poll(kRun), RunCallerOrder::Completion::Unfenced);
    sync_error = -88;
    EXPECT_EQ(order.discharge(kRun, 100), -88);
    EXPECT_NE(order.retire(kRun), 0);
    sync_error = 0;
    EXPECT_EQ(order.discharge(kRun, 100), 0);
    EXPECT_EQ(order.retire(kRun), 0);
    EXPECT_EQ(fence.retire(kRun), 0);
}

TEST_F(CallerOrderTest, AbandonAfterFenceQuarantineMakesNoDeviceCalls) {
    arm();
    LaunchProgressSink sink;
    ASSERT_EQ(
        order.fork(
            kRun, sink,
            [] {
                return 0;
            }
        ),
        0
    );
    publish_whole_boundary();
    ASSERT_EQ(order.join(kRun, fence), 0);
    fence.abandon();
    order.abandon();
    EXPECT_EQ(order.release(), 0);
    EXPECT_EQ(destroyed, 0);
}
}  // namespace

TEST_F(CallerOrderTest, PublicationPrecedesTheCoreForkAfterTheCallerDependency) {
    arm();
    LaunchProgressSink sink;
    ASSERT_EQ(
        order.fork(
            kRun, sink,
            [&] {
                trace.push_back("publish cpu");
                sink.mark_submitted();
                return 0;
            }
        ),
        0
    );
    EXPECT_EQ(trace, (std::vector<std::string>{"record caller", "wait cpu", "publish cpu", "record cpu", "wait core"}));
    publish_whole_boundary();
    ASSERT_EQ(order.join(kRun, fence), 0);
    completed = true;
    ASSERT_EQ(order.discharge(kRun, 100), 0);
    EXPECT_EQ(order.retire(kRun), 0);
}

TEST_F(CallerOrderTest, PublicationWithoutACallerOrdersBothPrivateStreams) {
    ASSERT_EQ(order.arm(kRun, nullptr, cpu, core), 0);
    EXPECT_EQ(created, 1);
    LaunchProgressSink sink;
    ASSERT_EQ(
        order.fork(
            kRun, sink,
            [&] {
                trace.push_back("publish cpu");
                sink.mark_submitted();
                return 0;
            }
        ),
        0
    );
    EXPECT_EQ(trace, (std::vector<std::string>{"publish cpu", "record cpu", "wait core"}));
    EXPECT_NE(order.retire(kRun), 0);
    ASSERT_EQ(order.discharge(kRun, 100, true), 0);
    EXPECT_EQ(trace.size(), 3U) << "run boundaries consume the entry wait without a whole-stream sync";
    EXPECT_EQ(order.retire(kRun), 0);
    bool released = false;
    fail_destroy = true;
    EXPECT_EQ(order.release_idle_events(released), -102);
    EXPECT_EQ(order.arm(kNext, nullptr, cpu, core), -102);
    EXPECT_FALSE(released);
    EXPECT_EQ(destroyed, 0);
    fail_destroy = false;
    EXPECT_EQ(order.release_idle_events(released), 0);
    EXPECT_TRUE(released);
    EXPECT_EQ(destroyed, 1);
}

TEST_F(CallerOrderTest, AnUnchangedDescriptorWithoutACallerQueuesNoFork) {
    ASSERT_EQ(order.arm(kRun, nullptr, cpu, core), 0);
    LaunchProgressSink sink;
    ASSERT_EQ(
        order.fork(
            kRun, sink,
            [] {
                return 0;
            }
        ),
        0
    );
    EXPECT_FALSE(sink.submitted());
    EXPECT_TRUE(trace.empty());
    EXPECT_EQ(order.discharge(kRun, 100), 0);
    EXPECT_TRUE(trace.empty());
    EXPECT_EQ(order.retire(kRun), 0);
}

TEST_F(CallerOrderTest, PublicationFailureRetainsItsPrivateStreamReaders) {
    ASSERT_EQ(order.arm(kRun, nullptr, cpu, core), 0);
    LaunchProgressSink sink;
    EXPECT_EQ(
        order.fork(
            kRun, sink,
            [&] {
                sink.mark_submitted();
                return -82;
            }
        ),
        -82
    );
    EXPECT_TRUE(sink.submitted());
    EXPECT_TRUE(trace.empty());
    EXPECT_NE(order.retire(kRun), 0);
    sync_error = -88;
    EXPECT_EQ(order.discharge(kRun, 100), -88);
    EXPECT_NE(order.retire(kRun), 0);
    sync_error = 0;
    EXPECT_EQ(order.discharge(kRun, 100), 0);
    EXPECT_EQ(order.retire(kRun), 0);
    EXPECT_EQ(trace, (std::vector<std::string>{"sync private", "sync private", "sync private", "sync private"}));
}

TEST_F(CallerOrderTest, AThrowAfterCopySubmissionStillRequiresDischarge) {
    ASSERT_EQ(order.arm(kRun, nullptr, cpu, core), 0);
    LaunchProgressSink sink;
    EXPECT_THROW(
        order.fork(
            kRun, sink,
            [&]() -> int {
                sink.mark_submitted();
                throw std::runtime_error("copy");
            }
        ),
        std::runtime_error
    );
    EXPECT_NE(order.retire(kRun), 0);
    ASSERT_EQ(order.discharge(kRun, 100), 0);
    EXPECT_EQ(trace, (std::vector<std::string>{"sync private", "sync private"}));
    EXPECT_EQ(order.retire(kRun), 0);
}

TEST_F(CallerOrderTest, FailedPublicationForkRecordDoesNotDiscardTheCopy) {
    ASSERT_EQ(order.arm(kRun, nullptr, cpu, core), 0);
    fail_at = 1;
    LaunchProgressSink sink;
    EXPECT_EQ(
        order.fork(
            kRun, sink,
            [&] {
                sink.mark_submitted();
                return 0;
            }
        ),
        -77
    );
    EXPECT_TRUE(sink.submitted());
    EXPECT_EQ(trace, (std::vector<std::string>{"record cpu"}));
    EXPECT_NE(order.retire(kRun), 0);
    ASSERT_EQ(order.discharge(kRun, 100), 0);
    EXPECT_EQ(order.retire(kRun), 0);
}

TEST_F(CallerOrderTest, RecordingKeepsEventsUntilExternalUseEndsWithoutWaitingForExecution) {
    ASSERT_EQ(fence.arm(kRun), 0);
    ASSERT_EQ(order.arm(kRun, caller, caller, core), 0);
    LaunchProgressSink sink;
    ASSERT_EQ(
        order.fork(
            kRun, sink,
            [] {
                return 0;
            }
        ),
        0
    );
    ASSERT_EQ(order.join(kRun, fence), 0);
    const auto recording_trace = trace;
    EXPECT_NE(order.retire(kRun), 0);
    EXPECT_NE(order.release(), 0);
    EXPECT_NE(order.confirm_caller_drained(kNext), 0);
    EXPECT_EQ(destroyed, 0);
    ASSERT_EQ(order.confirm_caller_drained(kRun), 0);
    ASSERT_EQ(order.retire(kRun), 0);
    EXPECT_EQ(trace, recording_trace);
    EXPECT_EQ(order.release(), 0);
    EXPECT_GT(destroyed, 0);
}

TEST_F(CallerOrderTest, ExternalRecordingEndDoesNotDischargeAnEagerCallerReference) {
    arm();
    LaunchProgressSink sink;
    ASSERT_EQ(
        order.fork(
            kRun, sink,
            [] {
                return 0;
            }
        ),
        0
    );
    publish_whole_boundary();
    ASSERT_EQ(order.join(kRun, fence), 0);
    EXPECT_NE(order.confirm_caller_drained(kRun), 0);
    EXPECT_NE(order.retire(kRun), 0);
    EXPECT_EQ(destroyed, 0);
}

// The same reference transition serves pure polls and bounded waits, but a
// pure poll cannot start a deadline or invoke an SDK wait/stream synchronization.
TEST_F(CallerOrderTest, QueryOnlyDischargeNeverArmsOrWaitsAndConsumesOnce) {
    arm();
    LaunchProgressSink sink;
    ASSERT_EQ(
        order.fork(
            kRun, sink,
            [] {
                return 0;
            }
        ),
        0
    );
    publish_whole_boundary();
    ASSERT_EQ(order.join(kRun, fence), 0);
    const auto before = trace;
    for (int i = 0; i < 3; ++i) {
        EXPECT_EQ(order.poll_discharge(kRun, true), SIMPLER_NATIVE_RUN_POLL_NOT_READY);
    }
    EXPECT_EQ(trace, before);
    EXPECT_NE(fence.retire(kRun), 0);
    // Query-only calls did not start the cooperative budget.
    using namespace std::chrono_literals;
    const EventObservationBudget::TimePoint start{};
    EXPECT_FALSE(order.progress_discharge(kRun, 100, start + 500ms).has_value());
    EXPECT_FALSE(order.progress_discharge(kRun, 100, start + 599ms).has_value());
    EXPECT_EQ(trace, before);
    completed = true;
    EXPECT_EQ(order.poll_discharge(kRun, true), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
    EXPECT_EQ(order.poll_discharge(kRun, true), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
    EXPECT_EQ(trace, before);
    EXPECT_EQ(order.retire(kRun), 0);
    EXPECT_EQ(fence.retire(kRun), 0);
}
