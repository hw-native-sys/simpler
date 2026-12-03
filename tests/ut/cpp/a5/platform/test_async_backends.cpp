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
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "platform_comm/async/arch_backends.h"
#include "platform_comm/async/backends/ccu/submit.h"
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
