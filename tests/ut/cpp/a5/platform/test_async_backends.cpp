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

#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#define __CPU_SIM 1
#include "platform_comm/async/backends/urma/submit.h"
#undef __CPU_SIM

#include "platform_comm/async/arch_backends.h"
#include "platform_comm/async/backends/ccu/submit.h"
#include "platform_comm/async/backends/rdma/submit.h"
#include "platform_comm/ccu/ccu_native_abi.h"

namespace {

using simpler::comm::async::CompletionPollState;
using simpler::comm::async::CompletionReservation;
using simpler::comm::async::CompletionToken;
using simpler::comm::async::CompletionType;
using simpler::comm::async::SubmitState;

struct IdleCqeHook {
    void operator()(const CompletionToken &, uint64_t, uint32_t, uint32_t) const {}
};

// The architecture list instantiates the RDMA backend, which reads on_cqe_error.
struct PollEnv {
    IdleCqeHook on_cqe_error;
};

struct FakeIo {
    std::vector<std::pair<uint64_t, uint64_t>> words;
    mutable int barriers{0};

    uint64_t load_u64(uint64_t addr) const {
        for (const auto &word : words) {
            if (word.first == addr) return word.second;
        }
        return 0;
    }
    uint32_t load_u32(uint64_t addr) const { return static_cast<uint32_t>(load_u64(addr)); }
    void store_u64(uint64_t addr, uint64_t value) { write(addr, value); }
    void store_u32(uint64_t addr, uint32_t value) { write(addr, value); }
    void device_barrier() const { ++barriers; }

    void write(uint64_t addr, uint64_t value) {
        for (auto &word : words) {
            if (word.first == addr) {
                word.second = value;
                return;
            }
        }
        words.push_back({addr, value});
    }
};

struct FakeWriter {
    uint32_t capacity{4};
    uint32_t commit_limit{100};
    int32_t error{SIMPLER_ERROR_NONE};
    uint32_t commits{0};
    int fail_count{0};
    int publish_count{0};
    bool finish_fails{false};
    std::vector<CompletionToken> tokens;

    int32_t error_code() const { return error; }
    void fail(int32_t code) {
        ++fail_count;
        if (error == SIMPLER_ERROR_NONE) error = code;
    }
    bool reserve(uint32_t upper_bound, CompletionReservation &reservation) {
        reservation = {};
        if (upper_bound == 0 || upper_bound > capacity) {
            fail(upper_bound == 0 ? SIMPLER_ERROR_ASYNC_COMPLETION_INVALID : SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW);
            return false;
        }
        reservation.capacity = upper_bound;
        reservation.valid = true;
        return true;
    }
    bool commit(CompletionReservation &reservation, const CompletionToken &token) {
        if (!reservation.valid || commits >= commit_limit || commits >= reservation.capacity) return false;
        tokens.push_back(token);
        ++commits;
        return true;
    }
    bool finish(CompletionReservation &reservation, uint32_t actual_count) {
        const bool ok = reservation.valid && actual_count == commits && !finish_fails;
        reservation.valid = false;
        return ok;
    }
    void publish() { ++publish_count; }
};

struct QuietWriter : FakeWriter {
    bool reserve(uint32_t, CompletionReservation &reservation) {
        reservation = {};
        return false;
    }
};

struct RdmaFakeEvent {
    uint64_t handle{0x11};
    uint32_t engine{1};
};

}  // namespace

TEST(AsyncProtocol, CcuSubmitStoresTheHistoricalEngineId) {
    FakeWriter writer;
    const auto result = simpler::comm::async::ccu::submit_request(
        writer, simpler::comm::async::ccu::mission(0x40, SIMPLER_CCU_EVENT_MASK)
    );
    EXPECT_EQ(result.state, SubmitState::ACCEPTED);
    EXPECT_EQ(writer.fail_count, 0);
    EXPECT_EQ(writer.publish_count, 1);
    ASSERT_EQ(writer.tokens.size(), 1u);
    EXPECT_EQ(writer.tokens[0].engine, 3u);
    EXPECT_EQ(writer.tokens[0].completion_type, static_cast<int32_t>(CompletionType::CCU));
    EXPECT_EQ(writer.tokens[0].backend_cookie, SIMPLER_CCU_EVENT_MASK);

    writer = {};
    const auto rejected =
        simpler::comm::async::ccu::submit_request(writer, simpler::comm::async::ccu::mission(0x40, 2));
    EXPECT_TRUE(rejected.failed());
    EXPECT_EQ(writer.fail_count, 1);
    EXPECT_EQ(writer.publish_count, 1);
    EXPECT_TRUE(writer.tokens.empty());
}

TEST(AsyncProtocol, CcuSubmitReportsRegistrationFailures) {
    FakeWriter writer;
    writer.commit_limit = 0;
    auto commit_failed = simpler::comm::async::ccu::submit_request(
        writer, simpler::comm::async::ccu::mission(0x40, SIMPLER_CCU_EVENT_MASK)
    );
    EXPECT_EQ(commit_failed.state, SubmitState::REJECTED);
    EXPECT_EQ(commit_failed.registered_count, 0u);
    EXPECT_EQ(commit_failed.error_code, SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED);
    EXPECT_EQ(writer.fail_count, 1);
    EXPECT_EQ(writer.publish_count, 1);

    writer = {};
    writer.capacity = 0;
    auto ccu_overflow = simpler::comm::async::ccu::submit_request(
        writer, simpler::comm::async::ccu::mission(0x40, SIMPLER_CCU_EVENT_MASK)
    );
    EXPECT_EQ(ccu_overflow.state, SubmitState::REJECTED);
    EXPECT_EQ(ccu_overflow.error_code, SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW);
    EXPECT_EQ(writer.fail_count, 1);
    EXPECT_EQ(writer.publish_count, 1);

    writer = {};
    writer.finish_fails = true;
    auto ccu_finish = simpler::comm::async::ccu::submit_request(
        writer, simpler::comm::async::ccu::mission(0x40, SIMPLER_CCU_EVENT_MASK)
    );
    EXPECT_EQ(ccu_finish.state, SubmitState::PARTIAL_FAILURE);
    EXPECT_EQ(ccu_finish.registered_count, 1u);
    EXPECT_EQ(writer.fail_count, 1);
    EXPECT_EQ(writer.publish_count, 1);
}

TEST(AsyncProtocol, CcuPollConsumesTheEventOnce) {
    FakeIo io;
    io.write(0x40, 0);
    const auto token = simpler::comm::async::ccu::event_token(0x40, SIMPLER_CCU_EVENT_MASK);
    PollEnv env;
    EXPECT_EQ(simpler::comm::async::poll_completion(token, io, env).state, CompletionPollState::PENDING);
    io.write(0x40, SIMPLER_CCU_EVENT_MASK);
    io.barriers = 0;
    EXPECT_EQ(simpler::comm::async::poll_completion(token, io, env).state, CompletionPollState::READY);
    EXPECT_EQ(io.barriers, 2);
    EXPECT_EQ(io.load_u64(0x40), 0u);
    EXPECT_EQ(simpler::comm::async::poll_completion(token, io, env).state, CompletionPollState::PENDING);

    struct StuckIo : FakeIo {
        void store_u64(uint64_t addr, uint64_t) { write(addr, 0x4); }
    } stuck;
    stuck.write(0x40, SIMPLER_CCU_EVENT_MASK);
    EXPECT_EQ(simpler::comm::async::poll_completion(token, stuck, env).state, CompletionPollState::FAILED);
}

TEST(AsyncProtocol, UnifiedEntryDispatchesTheCcuMission) {
    FakeWriter writer;
    const auto mission =
        simpler::comm::async::submit_request(writer, simpler::comm::async::ccu::mission(0x40, SIMPLER_CCU_EVENT_MASK));
    EXPECT_EQ(mission.state, SubmitState::ACCEPTED);
    EXPECT_EQ(writer.publish_count, 1);
    ASSERT_EQ(writer.tokens.size(), 1u);
    EXPECT_EQ(writer.tokens[0].engine, 3u);
    EXPECT_EQ(writer.tokens[0].completion_type, static_cast<int32_t>(CompletionType::CCU));
}

TEST(AsyncProtocol, UrmaAndRdmaRejectAnUnusableToken) {
    FakeIo io;
    const auto urma = simpler::comm::async::urma::event_token(1, 2, 3, 0);
    EXPECT_EQ(simpler::comm::async::urma::poll(urma, io).state, CompletionPollState::FAILED);
    EXPECT_EQ(
        simpler::comm::async::rdma::poll(simpler::comm::async::rdma::event_token(0, 0), io).state,
        CompletionPollState::READY
    );
    const auto bad = simpler::comm::async::rdma::event_token((uint64_t{0xffffffffu} << 32) | 1u, 0x200);
    EXPECT_EQ(simpler::comm::async::rdma::poll(bad, io).state, CompletionPollState::FAILED);
    CompletionToken unknown;
    unknown.completion_type = 99;
    PollEnv env;
    const auto unknown_result = simpler::comm::async::poll_completion(unknown, io, env);
    EXPECT_EQ(unknown_result.state, CompletionPollState::FAILED);
    EXPECT_EQ(unknown_result.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
}

TEST(AsyncProtocol, RdmaReportsTheFailingCqeBeforeTheTailMoves) {
    using simpler::comm::async::rdma::kCqBuf;
    using simpler::comm::async::rdma::kCqCqeSize;
    using simpler::comm::async::rdma::kCqDbSw;
    using simpler::comm::async::rdma::kCqDepth;
    using simpler::comm::async::rdma::kCqTail;
    using simpler::comm::async::rdma::kOpcodeError;
    using simpler::comm::async::rdma::kOpcodeShift;

    constexpr uint64_t kWorkspace = 0x1000;
    constexpr uint64_t kSq = 0x2000;
    constexpr uint64_t kScq = 0x3000;
    constexpr uint64_t kCqBufAddr = 0x4000;
    constexpr uint64_t kTailAddr = 0x5000;
    constexpr uint64_t kDbSwAddr = 0x5100;
    constexpr uint32_t kDepth = 4;
    constexpr uint32_t kCqeSize = 32;

    FakeIo io;
    io.write(kWorkspace + simpler::comm::async::rdma::kInfoMagic, simpler::comm::async::rdma::kWorkspaceMagic);
    io.write(kWorkspace + simpler::comm::async::rdma::kInfoVersion, simpler::comm::async::rdma::kWorkspaceVersion);
    io.write(kWorkspace + simpler::comm::async::rdma::kInfoBackend, simpler::comm::async::rdma::kBackendHns1825);
    io.write(kWorkspace + simpler::comm::async::rdma::kInfoQpNum, 1);
    io.write(kWorkspace + simpler::comm::async::rdma::kInfoRankCount, 1);
    io.write(kWorkspace + simpler::comm::async::rdma::kInfoSq, kSq);
    io.write(kWorkspace + simpler::comm::async::rdma::kInfoScq, kScq);
    io.write(kScq + kCqBuf, kCqBufAddr);
    io.write(kScq + kCqCqeSize, kCqeSize);
    io.write(kScq + kCqDepth, kDepth);
    io.write(kScq + kCqTail, kTailAddr);
    io.write(kScq + kCqDbSw, kDbSwAddr);
    io.write(kTailAddr, 0);
    // Slot 0 holds an owner-ready error CQE; the poll must report it before the
    // tail passes it and the CQE becomes unreachable. At tail 0 the owner bit
    // reads ready when it is clear.
    io.write(kCqBufAddr, 0x37u);
    io.write(kCqBufAddr + 4, kOpcodeError << kOpcodeShift);

    struct Capture {
        int calls{0};
        uint64_t cqe{0};
        uint32_t tail{0};
        uint32_t tail_when_called{0};
        const FakeIo *io{nullptr};

        void operator()(const CompletionToken &, uint64_t failing_cqe, uint32_t failing_tail, uint32_t) {
            ++calls;
            cqe = failing_cqe;
            tail = failing_tail;
            tail_when_called = io->load_u32(kTailAddr);
        }
    };
    Capture capture;
    capture.io = &io;

    struct CaptureEnv {
        std::reference_wrapper<Capture> on_cqe_error;
    };
    CaptureEnv hook{std::ref(capture)};

    const auto token = simpler::comm::async::rdma::event_token(1u, kWorkspace);
    const auto result = simpler::comm::async::poll_completion(token, io, hook);
    EXPECT_EQ(result.state, CompletionPollState::FAILED);
    EXPECT_EQ(result.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    EXPECT_EQ(capture.calls, 1);
    EXPECT_EQ(capture.cqe, kCqBufAddr);
    EXPECT_EQ(capture.tail, 0u);
    EXPECT_EQ(capture.tail_when_called, 0u);
    EXPECT_EQ(io.load_u32(kTailAddr), 1u);
}

TEST(AsyncProtocol, RdmaLeavesTheHookIdleOnPendingAndReadyPolls) {
    struct Counter {
        int calls{0};
        void operator()(const CompletionToken &, uint64_t, uint32_t, uint32_t) { ++calls; }
    };
    Counter counter;
    FakeIo io;
    const auto ready = simpler::comm::async::rdma::event_token(0, 0);
    EXPECT_EQ(simpler::comm::async::rdma::poll(ready, io, std::ref(counter)).state, CompletionPollState::READY);
    const auto invalid = simpler::comm::async::rdma::event_token((uint64_t{0xffffffffu} << 32) | 1u, 0x200);
    EXPECT_EQ(simpler::comm::async::rdma::poll(invalid, io, std::ref(counter)).state, CompletionPollState::FAILED);
    EXPECT_EQ(counter.calls, 0);
}

TEST(AsyncProtocol, RdmaSubmitRegistersTheEventHandle) {
    using simpler::comm::async::rdma::submit_request;
    FakeWriter writer;
    RdmaFakeEvent event;
    const auto accepted = submit_request(writer, event, 0x800, 1u);
    EXPECT_EQ(accepted.state, SubmitState::ACCEPTED);
    EXPECT_EQ(writer.fail_count, 0);
    EXPECT_EQ(writer.publish_count, 1);
    ASSERT_EQ(writer.tokens.size(), 1u);
    EXPECT_EQ(writer.tokens[0].addr, event.handle);
    EXPECT_EQ(writer.tokens[0].backend_cookie, 0x800u);
    EXPECT_EQ(writer.tokens[0].engine, 1u);
    EXPECT_EQ(writer.tokens[0].completion_type, static_cast<int32_t>(CompletionType::RDMA_EVENT_HANDLE));
    EXPECT_EQ(writer.tokens[0].expected_value, 0u);

    writer = {};
    event.handle = 0;
    const auto synchronous = simpler::comm::async::submit_request(writer, event, 0x800, 1u);
    EXPECT_EQ(synchronous.state, SubmitState::COMPLETED_SYNCHRONOUSLY);
    EXPECT_EQ(writer.fail_count, 0);
    EXPECT_EQ(writer.publish_count, 1);
    EXPECT_TRUE(writer.tokens.empty());

    writer = {};
    event.handle = 0x11;
    event.engine = 0;
    const auto wrong_engine = simpler::comm::async::submit_request(writer, event, 0x800, 1u);
    EXPECT_EQ(wrong_engine.state, SubmitState::REJECTED);
    EXPECT_EQ(wrong_engine.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    EXPECT_EQ(writer.fail_count, 1);
    EXPECT_EQ(writer.publish_count, 1);
    EXPECT_TRUE(writer.tokens.empty());

    writer = {};
    event.engine = 1;
    const auto missing_workspace = simpler::comm::async::submit_request(writer, event, 0, 1u);
    EXPECT_EQ(missing_workspace.state, SubmitState::REJECTED);
    EXPECT_EQ(missing_workspace.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);

    QuietWriter quiet;
    const auto no_room = simpler::comm::async::submit_request(quiet, event, 0x800, 1u);
    EXPECT_EQ(no_room.state, SubmitState::REJECTED);
    EXPECT_EQ(no_room.error_code, SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED);
    EXPECT_EQ(no_room.registered_count, 0u);
    EXPECT_EQ(quiet.fail_count, 1);
    EXPECT_EQ(quiet.publish_count, 1);

    writer = {};
    writer.commit_limit = 0;
    const auto commit_failed = simpler::comm::async::submit_request(writer, event, 0x800, 1u);
    EXPECT_EQ(commit_failed.state, SubmitState::REJECTED);
    EXPECT_EQ(commit_failed.registered_count, 0u);
    EXPECT_EQ(commit_failed.error_code, SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED);
    EXPECT_EQ(writer.publish_count, 1);

    writer = {};
    writer.finish_fails = true;
    const auto finish_failed = simpler::comm::async::submit_request(writer, event, 0x800, 1u);
    EXPECT_EQ(finish_failed.state, SubmitState::PARTIAL_FAILURE);
    EXPECT_EQ(finish_failed.registered_count, 1u);
    EXPECT_EQ(writer.fail_count, 1);
    EXPECT_EQ(writer.publish_count, 1);
    EXPECT_EQ(writer.tokens.size(), 1u);
}
