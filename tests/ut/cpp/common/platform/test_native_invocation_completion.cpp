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
#include <thread>
#include <vector>

#include "aicpu/native_invocation_completion.h"

namespace {
constexpr RunTerminalSelection success{DeviceRunVerdict::Ok, 0, DeviceRunCodeSource::None};
struct Publication {
    int count{0};
    RunTerminalSelection result{};
    std::vector<uint8_t> payload;
    NativeTerminalPublication operator()(RunTerminalSelection value, const void *data, size_t bytes) {
        ++count;
        result = value;
        if (bytes != 0) {
            const auto *begin = static_cast<const uint8_t *>(data);
            payload.assign(begin, begin + bytes);
        }
        return NativeTerminalPublication::Published;
    }
};
}  // namespace

TEST(NativeInvocationCompletion, DroppedCallbackCanFinishLastAndReturnEarlierError) {
    NativeInvocationCompletion completion;
    ASSERT_TRUE(completion.begin(6));
    ASSERT_TRUE(completion.accept_runtime_terminal(success, nullptr, 0));
    Publication publish;
    std::array<int, 5> returns{};
    std::vector<std::thread> workers;
    for (int i = 0; i < 5; ++i) {
        workers.emplace_back([&, i] {
            returns[i] = completion.finish(i, i == 1 ? -71 : 0, publish);
        });
    }
    for (auto &worker : workers)
        worker.join();
    for (int rc : returns)
        EXPECT_EQ(rc, 0);
    EXPECT_EQ(publish.count, 0);
    EXPECT_EQ(completion.finish(5, 0, publish), -71);
    EXPECT_EQ(publish.count, 1);
    EXPECT_EQ(publish.result.source, DeviceRunCodeSource::ThreadRc);
}

TEST(NativeInvocationCompletion, ImageOwnerWaitsForFinalReaderOnError) {
    NativeInvocationCompletion completion;
    ASSERT_TRUE(completion.begin(2));
    Publication publish;
    std::atomic<bool> owner_finished{false};
    std::atomic<bool> reader_released{false};
    std::thread owner([&] {
        EXPECT_EQ(completion.finish(0, -71, publish), 0);
        owner_finished.store(true, std::memory_order_release);
        completion.wait_for_callbacks();
        EXPECT_TRUE(reader_released.load(std::memory_order_relaxed));
    });
    while (!owner_finished.load(std::memory_order_acquire))
        std::this_thread::yield();
    reader_released.store(true, std::memory_order_relaxed);
    EXPECT_EQ(completion.finish(1, 0, publish), -71);
    owner.join();
}

TEST(NativeInvocationCompletion, LastContributorObservesAllPriorWrites) {
    NativeInvocationCompletion completion;
    ASSERT_TRUE(completion.begin(6));
    std::array<int, 6> writes{};
    std::array<int, 6> returns{};
    std::atomic<bool> start{false};
    std::atomic<int> published{0};
    std::vector<std::thread> workers;
    for (int i = 0; i < 6; ++i) {
        workers.emplace_back([&, i] {
            while (!start.load(std::memory_order_acquire))
                std::this_thread::yield();
            writes[i] = i + 1;
            if (i == 0) EXPECT_TRUE(completion.accept_runtime_terminal(success, nullptr, 0));
            returns[i] = completion.finish(i, 0, [&](RunTerminalSelection, const void *, size_t) {
                for (int j = 0; j < 6; ++j)
                    EXPECT_EQ(writes[j], j + 1);
                published.fetch_add(1);
                return NativeTerminalPublication::Published;
            });
        });
    }
    start.store(true, std::memory_order_release);
    for (auto &worker : workers)
        worker.join();
    EXPECT_EQ(published.load(), 1);
    for (int rc : returns)
        EXPECT_EQ(rc, 0);
}

TEST(NativeInvocationCompletion, RuntimeFailureOutranksEntryErrorAndOwnsPayload) {
    NativeInvocationCompletion completion;
    ASSERT_TRUE(completion.begin(2));
    uint8_t bytes[] = {1, 2, 3};
    ASSERT_TRUE(completion.accept_runtime_terminal(
        {DeviceRunVerdict::Error, -93, DeviceRunCodeSource::Header}, bytes, sizeof(bytes)
    ));
    bytes[0] = 99;
    Publication publish;
    EXPECT_EQ(completion.finish(0, -72, publish), 0);
    EXPECT_EQ(completion.finish(1, 0, publish), -93);
    EXPECT_EQ(publish.result.source, DeviceRunCodeSource::Header);
    EXPECT_EQ(publish.payload, (std::vector<uint8_t>{1, 2, 3}));
}

TEST(NativeInvocationCompletion, MissingTerminalIsUnknownButEarlyErrorCanBePublished) {
    NativeInvocationCompletion completion;
    Publication publish;
    ASSERT_TRUE(completion.begin(1));
    EXPECT_EQ(completion.finish(0, 0, publish), NativeInvocationCompletion::kInternalError);
    EXPECT_EQ(publish.count, 0);
    ASSERT_TRUE(completion.begin(1));
    EXPECT_EQ(completion.finish(0, -17, publish), -17);
    EXPECT_EQ(publish.count, 1);
}

TEST(NativeInvocationCompletion, DuplicateAndInvalidIndicesDoNotCompleteMissingParticipant) {
    NativeInvocationCompletion completion;
    ASSERT_TRUE(completion.begin(2));
    ASSERT_TRUE(completion.accept_runtime_terminal(success, nullptr, 0));
    Publication publish;
    EXPECT_EQ(completion.finish(0, 0, publish), 0);
    EXPECT_EQ(completion.finish(0, 0, publish), NativeInvocationCompletion::kInternalError);
    EXPECT_EQ(completion.finish(-1, 0, publish), NativeInvocationCompletion::kInternalError);
    EXPECT_EQ(completion.finish(2, 0, publish), NativeInvocationCompletion::kInternalError);
    EXPECT_EQ(publish.count, 0);
    EXPECT_EQ(completion.finish(1, 0, publish), 0);
    EXPECT_EQ(publish.count, 1);
}

TEST(NativeInvocationCompletion, SerialReuseDoesNotInheritSuccessOrPayload) {
    NativeInvocationCompletion completion;
    for (int round = 0; round < 3; ++round) {
        Publication publish;
        ASSERT_TRUE(completion.begin(1));
        ASSERT_TRUE(completion.accept_runtime_terminal(success, nullptr, 0));
        EXPECT_EQ(completion.finish(0, 0, publish), 0);
        EXPECT_EQ(publish.count, 1);
        ASSERT_TRUE(completion.begin(1));
        EXPECT_EQ(completion.finish(0, 0, publish), NativeInvocationCompletion::kInternalError);
        EXPECT_EQ(publish.count, 1);
    }
}

TEST(NativeInvocationCompletion, InvalidHandoffAndPublicationFailureCannotSucceed) {
    NativeInvocationCompletion completion;
    Publication publish;
    ASSERT_TRUE(completion.begin(1));
    EXPECT_FALSE(completion.accept_runtime_terminal(success, nullptr, 1));
    EXPECT_EQ(completion.finish(0, 0, publish), NativeInvocationCompletion::kInternalError);
    EXPECT_EQ(publish.count, 0);
    ASSERT_TRUE(completion.begin(1));
    ASSERT_TRUE(completion.accept_runtime_terminal(success, nullptr, 0));
    EXPECT_FALSE(completion.accept_runtime_terminal(success, nullptr, 0));
    EXPECT_EQ(completion.finish(0, 0, publish), NativeInvocationCompletion::kInternalError);
    ASSERT_TRUE(completion.begin(1));
    ASSERT_TRUE(completion.accept_runtime_terminal(success, nullptr, 0));
    EXPECT_EQ(
        completion.finish(
            0, 0,
            [](RunTerminalSelection, const void *, size_t) {
                return NativeTerminalPublication::InvalidState;
            }
        ),
        NativeInvocationCompletion::kInternalError
    );
}

TEST(NativeInvocationCompletion, RejectsUntrustedCountsAndUninitializedFinish) {
    NativeInvocationCompletion completion;
    Publication publish;
    EXPECT_FALSE(completion.begin(0));
    EXPECT_FALSE(completion.begin(MAX_GATE_THREADS + 1));
    EXPECT_EQ(completion.finish(0, 0, publish), NativeInvocationCompletion::kInternalError);
    EXPECT_EQ(publish.count, 0);
}

TEST(NativeInvocationCompletion, ColdSuccessDoesNotCreateFaultEvidence) {
    NativeInvocationCompletion completion;
    NativeInvocationEvidence evidence;
    Publication publish;
    ASSERT_TRUE(completion.begin(1, &evidence));
    EXPECT_FALSE(evidence.acknowledge_after_exit());
    ASSERT_TRUE(completion.accept_runtime_terminal(success, nullptr, 0));
    EXPECT_EQ(completion.finish(0, 0, publish), 0);
    EXPECT_EQ(evidence.read_after_exit().kind, NativeInvocationEvidence::Kind::None);
    EXPECT_EQ(evidence.read_after_exit().fault_count, 0);
}

TEST(NativeInvocationCompletion, IndependentSuccessDoesNotEraseUnacknowledgedFailure) {
    NativeInvocationCompletion completion;
    NativeInvocationEvidence evidence;
    Publication publish;
    uint8_t bytes[] = {4, 5};
    ASSERT_TRUE(completion.begin(1, &evidence));
    ASSERT_TRUE(completion.accept_runtime_terminal(
        {DeviceRunVerdict::Error, -51, DeviceRunCodeSource::Header}, bytes, sizeof(bytes)
    ));
    EXPECT_EQ(completion.finish(0, 0, publish), -51);
    bytes[0] = 99;
    ASSERT_TRUE(completion.begin(1, &evidence));
    ASSERT_TRUE(completion.accept_runtime_terminal(success, nullptr, 0));
    EXPECT_EQ(completion.finish(0, 0, publish), 0);
    auto saved = evidence.read_after_exit();
    EXPECT_EQ(saved.kind, NativeInvocationEvidence::Kind::Error);
    EXPECT_EQ(saved.terminal.code, -51);
    EXPECT_EQ(saved.payload[0], 4);
    EXPECT_EQ(saved.fault_count, 1);
    ASSERT_TRUE(completion.begin(1, &evidence));
    EXPECT_EQ(completion.finish(0, -72, publish), -72);
    saved = evidence.read_after_exit();
    EXPECT_EQ(saved.terminal.code, -51);
    EXPECT_EQ(saved.fault_count, 2);
    EXPECT_TRUE(evidence.acknowledge_after_exit());
    EXPECT_EQ(evidence.read_after_exit().kind, NativeInvocationEvidence::Kind::None);
}

TEST(NativeInvocationCompletion, MissingCallbackBecomesUnknownBeforeSerialReset) {
    NativeInvocationCompletion completion;
    NativeInvocationEvidence evidence;
    Publication publish;
    ASSERT_TRUE(completion.begin(2, &evidence));
    EXPECT_EQ(completion.finish(0, 0, publish), 0);
    // The fixture models physical exit of an incomplete invocation. begin is
    // not a means to force a still-running invocation out of the device.
    ASSERT_TRUE(completion.begin(1, &evidence));
    ASSERT_TRUE(completion.accept_runtime_terminal(success, nullptr, 0));
    EXPECT_EQ(completion.finish(0, 0, publish), 0);
    const auto saved = evidence.read_after_exit();
    EXPECT_EQ(saved.kind, NativeInvocationEvidence::Kind::MissingTerminal);
    EXPECT_EQ(saved.fault_count, 1);
    EXPECT_EQ(publish.count, 1);
}

TEST(NativeInvocationCompletion, PostExitReadDetectsMissingTerminalWithoutAnotherReplay) {
    NativeInvocationCompletion completion;
    NativeInvocationEvidence evidence;
    ASSERT_TRUE(completion.begin(1, &evidence));
    EXPECT_EQ(evidence.read_after_exit().kind, NativeInvocationEvidence::Kind::MissingTerminal);
    EXPECT_EQ(evidence.read_after_exit().fault_count, 1);
    EXPECT_EQ(evidence.read_after_exit().fault_count, 1);
    EXPECT_TRUE(evidence.acknowledge_after_exit());
}

TEST(NativeInvocationCompletion, FailedPublicationRetainsOriginalErrorAndPayload) {
    NativeInvocationCompletion completion;
    NativeInvocationEvidence evidence;
    auto refuse = [](RunTerminalSelection, const void *, size_t) {
        return NativeTerminalPublication::InvalidState;
    };
    ASSERT_TRUE(completion.begin(1, &evidence));
    ASSERT_TRUE(completion.accept_runtime_terminal(success, nullptr, 0));
    EXPECT_EQ(completion.finish(0, 0, refuse), NativeInvocationCompletion::kInternalError);
    EXPECT_EQ(evidence.read_after_exit().kind, NativeInvocationEvidence::Kind::PublicationFailed);
    ASSERT_TRUE(evidence.acknowledge_after_exit());
    ASSERT_TRUE(completion.begin(1, &evidence));
    uint8_t bytes[] = {17};
    ASSERT_TRUE(completion.accept_runtime_terminal(
        {DeviceRunVerdict::Error, -93, DeviceRunCodeSource::ShutdownRc}, bytes, sizeof(bytes)
    ));
    EXPECT_EQ(completion.finish(0, 0, refuse), -93);
    const auto saved = evidence.read_after_exit();
    EXPECT_EQ(saved.kind, NativeInvocationEvidence::Kind::Error);
    EXPECT_EQ(saved.terminal.code, -93);
    EXPECT_EQ(saved.terminal.source, DeviceRunCodeSource::ShutdownRc);
    EXPECT_FALSE(saved.publication_succeeded);
    EXPECT_EQ(saved.payload[0], 17);
}

TEST(NativeInvocationCompletion, EvidenceBelongsToPreparedOwnerNotExecutorSingleton) {
    NativeInvocationCompletion completion;
    NativeInvocationEvidence first, second;
    Publication publish;
    ASSERT_TRUE(completion.begin(1, &first));
    EXPECT_EQ(completion.finish(0, -37, publish), -37);
    ASSERT_TRUE(completion.begin(1, &second));
    ASSERT_TRUE(completion.accept_runtime_terminal(success, nullptr, 0));
    EXPECT_EQ(completion.finish(0, 0, publish), 0);
    EXPECT_EQ(first.read_after_exit().terminal.code, -37);
    EXPECT_EQ(second.read_after_exit().kind, NativeInvocationEvidence::Kind::None);
}

TEST(NativeInvocationCompletion, UnrequestedPrivateRecordDoesNotGateSuccessOrLoseFunctionalError) {
    NativeInvocationCompletion completion;
    NativeInvocationEvidence evidence;
    const auto omitted = [](RunTerminalSelection, const void *, size_t) {
        return NativeTerminalPublication::NotRequested;
    };
    ASSERT_TRUE(completion.begin(1, &evidence));
    ASSERT_TRUE(completion.accept_runtime_terminal(success, nullptr, 0));
    EXPECT_EQ(completion.finish(0, 0, omitted), 0);
    EXPECT_EQ(evidence.read_after_exit().kind, NativeInvocationEvidence::Kind::None);
    ASSERT_TRUE(completion.begin(1, &evidence));
    ASSERT_TRUE(
        completion.accept_runtime_terminal({DeviceRunVerdict::Error, -73, DeviceRunCodeSource::Header}, nullptr, 0)
    );
    EXPECT_EQ(completion.finish(0, 0, omitted), -73);
    EXPECT_EQ(evidence.read_after_exit().terminal.code, -73);
    EXPECT_FALSE(evidence.read_after_exit().publication_succeeded);
}

TEST(NativeInvocationCompletion, PublishedKernelFailureRemainsANonzeroEntryResult) {
    for (int code : {-105, -106, -107}) {
        for (auto publication :
             {NativeTerminalPublication::Published, NativeTerminalPublication::NotRequested,
              NativeTerminalPublication::InvalidState}) {
            NativeInvocationCompletion completion;
            NativeInvocationEvidence evidence;
            ASSERT_TRUE(completion.begin(2, &evidence));
            const uint64_t payload = 19;
            ASSERT_TRUE(completion.accept_runtime_terminal(
                {DeviceRunVerdict::Error, code, DeviceRunCodeSource::Header}, &payload, sizeof(payload)
            ));
            int completed = 0;
            auto publish = [&](RunTerminalSelection result, const void *, size_t bytes) {
                EXPECT_EQ(result.code, code);
                EXPECT_EQ(bytes, sizeof(payload));
                return publication;
            };
            EXPECT_EQ(
                completion.finish(
                    0, 0, publish,
                    [&](int32_t status) {
                        EXPECT_EQ(status, code);
                        ++completed;
                    }
                ),
                0
            );
            EXPECT_EQ(completed, 0);
            EXPECT_EQ(
                completion.finish(
                    1, 0, publish,
                    [&](int32_t status) {
                        EXPECT_EQ(status, code);
                        ++completed;
                    }
                ),
                code
            );
            EXPECT_EQ(completed, 1);
            EXPECT_EQ(evidence.read_after_exit().terminal.code, code);
        }
    }
}
