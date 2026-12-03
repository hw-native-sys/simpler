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
#include <vector>

#include <gtest/gtest.h>

#include "platform_comm/async/backends/counter/completion.h"
#include "platform_comm/async/backends/sdma/completion.h"
#include "platform_comm/async/dispatch.h"
#include "platform_comm/async/submit.h"

namespace {

using simpler::comm::async::Backend;
using simpler::comm::async::BackendList;
using simpler::comm::async::CompletionPollResult;
using simpler::comm::async::CompletionPollState;
using simpler::comm::async::CompletionReservation;
using simpler::comm::async::CompletionToken;
using simpler::comm::async::CompletionType;
using simpler::comm::async::engine_id;
using simpler::comm::async::make_token;
using simpler::comm::async::NoPollEnv;
using simpler::comm::async::SubmitResult;
using simpler::comm::async::SubmitState;

using AllBackends = BackendList<simpler::comm::async::counter::Backend, simpler::comm::async::sdma::Backend>;

struct RetireProbe {
    int calls{0};
};

struct ProbeBackend {
    static constexpr CompletionType kType = CompletionType::COUNTER;

    template <typename Io, typename Env>
    static CompletionPollResult poll(const CompletionToken &, Io &, Env &) {
        return simpler::comm::async::poll_pending();
    }

    template <typename Env>
    static void retire(const CompletionToken &, Env &env) {
        ++env.calls;
    }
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
    void acquire() const {}
    void release() const {}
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
    bool published{false};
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
    void publish() {
        ++publish_count;
        published = true;
    }
};

struct FakeRecord {
    int kind{1};
    int *addr{reinterpret_cast<int *>(0x1000)};
    uint64_t expected{4};
};

struct FakeSession {};

struct FakeEvent {
    bool postFailed{false};
    uint32_t engine{0};
    uint64_t handle{8};
    uint32_t count_override{0xffffffffu};
    std::vector<FakeRecord> records{FakeRecord{}};

    uint32_t CompletionRecordCount(const FakeSession &) const {
        return count_override != 0xffffffffu ? count_override : static_cast<uint32_t>(records.size());
    }
    FakeRecord CompletionRecordAt(const FakeSession &, uint32_t index) const { return records[index]; }
};

constexpr uint32_t kCountError = 0xfffffffeu;
constexpr int kPostDone = 1;

SubmitResult commit_fake(FakeWriter &writer, const FakeEvent &event) {
    CompletionReservation reservation{};
    if (!writer.reserve(writer.capacity, reservation)) {
        return {SubmitState::REJECTED, writer.error_code(), 0, 0};
    }
    return simpler::comm::async::sdma::commit_event_records(
        writer, reservation, event, FakeSession{}, 0u, kCountError, [](int kind) {
            return kind == kPostDone;
        }
    );
}

}  // namespace

TEST(AsyncProtocol, TokenKeepsAStable32ByteLayout) {
    CompletionToken token = make_token(Backend::SDMA, CompletionType::SDMA_EVENT_RECORD, 0x20, 0, 9);
    EXPECT_EQ(sizeof(token), 32u);
    EXPECT_EQ(alignof(CompletionToken), 8u);
    EXPECT_EQ(token.engine, engine_id(Backend::SDMA));
    EXPECT_EQ(token.backend_cookie, 9u);
    EXPECT_EQ(engine_id(Backend::COUNTER), 0u);
    EXPECT_EQ(engine_id(Backend::SDMA), 0u);
    EXPECT_EQ(engine_id(Backend::URMA), 2u);
    EXPECT_EQ(engine_id(Backend::RDMA), 1u);
    EXPECT_EQ(engine_id(Backend::CCU), 3u);
    EXPECT_EQ(make_token(Backend::COUNTER, CompletionType::COUNTER, 0x10, 1, 0).engine, 0u);
    EXPECT_EQ(make_token(Backend::URMA, CompletionType::URMA_EVENT_HANDLE, 1, 2, 3).engine, 2u);
    EXPECT_EQ(make_token(Backend::RDMA, CompletionType::RDMA_EVENT_HANDLE, 1, 0, 2).engine, 1u);
    EXPECT_EQ(make_token(Backend::CCU, CompletionType::CCU, 0x40, 0, 1).engine, 3u);
}

TEST(AsyncProtocol, SdmaPollComparesThePostId) {
    FakeIo io;
    io.write(0x80, 4);
    const auto pending = simpler::comm::async::sdma::poll(simpler::comm::async::sdma::post_done_token(0x80, 5), io);
    const auto ready = simpler::comm::async::sdma::poll(simpler::comm::async::sdma::post_done_token(0x80, 4), io);
    const auto later = simpler::comm::async::sdma::poll(simpler::comm::async::sdma::post_done_token(0x80, 3), io);
    const auto invalid = simpler::comm::async::sdma::poll(simpler::comm::async::sdma::post_done_token(0, 4), io);
    EXPECT_EQ(pending.state, CompletionPollState::PENDING);
    EXPECT_EQ(ready.state, CompletionPollState::READY);
    EXPECT_EQ(later.state, CompletionPollState::READY);
    EXPECT_EQ(invalid.state, CompletionPollState::FAILED);
    EXPECT_EQ(io.load_u64(0x80), 4u);
}

TEST(AsyncProtocol, CounterSubmitReportsRegistrationFailures) {
    FakeWriter writer;
    writer.capacity = 0;
    auto overflow = simpler::comm::async::counter::submit_request(writer, simpler::comm::async::counter::wait(0x10, 1));
    EXPECT_EQ(overflow.state, SubmitState::REJECTED);
    EXPECT_EQ(overflow.error_code, SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW);
    EXPECT_EQ(writer.fail_count, 1);
    EXPECT_EQ(writer.publish_count, 1);

    writer = {};
    auto invalid = simpler::comm::async::counter::submit_request(writer, simpler::comm::async::counter::wait(0, 1));
    EXPECT_EQ(invalid.state, SubmitState::REJECTED);
    EXPECT_EQ(invalid.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    EXPECT_EQ(writer.fail_count, 1);
    EXPECT_EQ(writer.publish_count, 1);

    writer = {};
    writer.finish_fails = true;
    auto finish_failed =
        simpler::comm::async::counter::submit_request(writer, simpler::comm::async::counter::wait(0x10, 1));
    EXPECT_EQ(finish_failed.state, SubmitState::PARTIAL_FAILURE);
    EXPECT_EQ(finish_failed.registered_count, 1u);
    EXPECT_EQ(writer.fail_count, 1);
    EXPECT_EQ(writer.publish_count, 1);

    writer = {};
    auto accepted = simpler::comm::async::counter::submit_request(writer, simpler::comm::async::counter::wait(0x10, 1));
    EXPECT_EQ(accepted.state, SubmitState::ACCEPTED);
    EXPECT_EQ(writer.fail_count, 0);
    EXPECT_EQ(writer.publish_count, 1);
    EXPECT_EQ(writer.tokens[0].engine, 0u);

    writer = {};
    writer.commit_limit = 0;
    auto counter_commit =
        simpler::comm::async::counter::submit_request(writer, simpler::comm::async::counter::wait(0x10, 1));
    EXPECT_EQ(counter_commit.state, SubmitState::REJECTED);
    EXPECT_EQ(counter_commit.registered_count, 0u);
    EXPECT_EQ(writer.fail_count, 1);
    EXPECT_EQ(writer.publish_count, 1);
}

TEST(AsyncProtocol, SdmaRecordsFollowThePostResult) {
    FakeWriter writer;
    FakeEvent event;
    event.records = {
        FakeRecord{kPostDone, reinterpret_cast<int *>(0x1000), 3},
        FakeRecord{kPostDone, reinterpret_cast<int *>(0x2000), 3}
    };
    auto accepted = commit_fake(writer, event);
    EXPECT_EQ(accepted.state, SubmitState::ACCEPTED);
    EXPECT_EQ(accepted.registered_count, 2u);
    EXPECT_EQ(writer.tokens.size(), 2u);
    EXPECT_EQ(writer.tokens[0].engine, 0u);
    EXPECT_EQ(writer.fail_count, 0);
    EXPECT_EQ(writer.publish_count, 1);

    writer = {};
    event = {};
    event.postFailed = true;
    event.records.clear();
    auto failed_empty = commit_fake(writer, event);
    EXPECT_EQ(failed_empty.state, SubmitState::REJECTED);
    EXPECT_TRUE(writer.tokens.empty());
    EXPECT_EQ(writer.fail_count, 1);
    EXPECT_EQ(writer.publish_count, 1);

    writer = {};
    event.records = {
        FakeRecord{kPostDone, reinterpret_cast<int *>(0x1000), 3},
        FakeRecord{kPostDone, reinterpret_cast<int *>(0x2000), 3}
    };
    auto failed_kept = commit_fake(writer, event);
    EXPECT_EQ(failed_kept.state, SubmitState::PARTIAL_FAILURE);
    EXPECT_EQ(failed_kept.registered_count, 2u);
    EXPECT_EQ(writer.tokens.size(), 2u);

    writer = {};
    event = {};
    event.engine = 9;
    auto wrong_engine = commit_fake(writer, event);
    EXPECT_EQ(wrong_engine.state, SubmitState::REJECTED);
    EXPECT_TRUE(writer.tokens.empty());

    // A posted event that reports no handle was rejected by the queue. The
    // error reaches the writer before publish, whatever the operation was.
    writer = {};
    event = {};
    event.handle = 0;
    event.records.clear();
    auto zero_handle = commit_fake(writer, event);
    EXPECT_EQ(zero_handle.state, SubmitState::REJECTED);
    EXPECT_EQ(zero_handle.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    EXPECT_EQ(writer.error_code(), SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    EXPECT_EQ(writer.fail_count, 1);
    EXPECT_EQ(writer.publish_count, 1);

    writer = {};
    event = {};
    event.count_override = kCountError;
    auto bad_count = commit_fake(writer, event);
    EXPECT_EQ(bad_count.state, SubmitState::REJECTED);
    EXPECT_TRUE(writer.tokens.empty());

    writer = {};
    event = {};
    event.count_override = 8;
    writer.capacity = 2;
    auto over_capacity = commit_fake(writer, event);
    EXPECT_EQ(over_capacity.state, SubmitState::REJECTED);

    writer = {};
    event = {};
    event.records = {
        FakeRecord{kPostDone, reinterpret_cast<int *>(0x1000), 3}, FakeRecord{0, reinterpret_cast<int *>(0x2000), 3}
    };
    auto wrong_kind = commit_fake(writer, event);
    EXPECT_EQ(wrong_kind.state, SubmitState::PARTIAL_FAILURE);
    EXPECT_EQ(wrong_kind.registered_count, 1u);
    EXPECT_EQ(writer.tokens.size(), 1u);
    EXPECT_EQ(wrong_kind.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);

    writer = {};
    event = {};
    event.records = {
        FakeRecord{kPostDone, reinterpret_cast<int *>(0x1000), 3},
        FakeRecord{kPostDone, reinterpret_cast<int *>(0x2000), 3}
    };
    writer.commit_limit = 1;
    auto second_commit = commit_fake(writer, event);
    EXPECT_EQ(second_commit.state, SubmitState::PARTIAL_FAILURE);
    EXPECT_EQ(second_commit.registered_count, 1u);
    EXPECT_EQ(writer.tokens.size(), 1u);
    EXPECT_EQ(second_commit.error_code, SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED);
    EXPECT_EQ(writer.fail_count, 1);
    EXPECT_EQ(writer.publish_count, 1);
}

TEST(AsyncProtocol, CounterPollTreatsANegativeSampleAsPending) {
    FakeIo io;
    io.write(0x10, 0xffffffffu);
    const auto negative = simpler::comm::async::counter::poll(
        simpler::comm::async::counter::token_for(simpler::comm::async::counter::wait(0x10, 1)), io
    );
    io.write(0x10, 2);
    const auto ready = simpler::comm::async::counter::poll(
        simpler::comm::async::counter::token_for(simpler::comm::async::counter::wait(0x10, 2)), io
    );
    EXPECT_EQ(negative.state, CompletionPollState::PENDING);
    EXPECT_EQ(ready.state, CompletionPollState::READY);
}

TEST(AsyncProtocol, UnifiedEntryDispatchesOnTheRequestType) {
    FakeWriter writer;
    const auto counter = simpler::comm::async::submit_request(writer, simpler::comm::async::counter::wait(0x20, 3));
    EXPECT_EQ(counter.state, SubmitState::ACCEPTED);
    EXPECT_EQ(writer.fail_count, 0);
    EXPECT_EQ(writer.publish_count, 1);
    ASSERT_EQ(writer.tokens.size(), 1u);
    EXPECT_EQ(writer.tokens[0].engine, 0u);
    EXPECT_EQ(writer.tokens[0].completion_type, static_cast<int32_t>(CompletionType::COUNTER));
    EXPECT_EQ(writer.tokens[0].expected_value, 3u);
}

TEST(AsyncProtocol, DispatchRejectsATypeOutsideTheList) {
    using CounterOnly = BackendList<simpler::comm::async::counter::Backend>;
    FakeIo io;
    io.write(0x80, 4);
    const auto token = simpler::comm::async::sdma::post_done_token(0x80, 4);
    NoPollEnv env;
    const auto result = simpler::comm::async::poll_in(CounterOnly{}, token, io, env);
    EXPECT_EQ(result.state, CompletionPollState::FAILED);
    EXPECT_EQ(result.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    EXPECT_EQ(io.load_u64(0x80), 4u);

    CompletionToken unknown;
    unknown.completion_type = 99;
    const auto unknown_result = simpler::comm::async::poll_in(AllBackends{}, unknown, io, env);
    EXPECT_EQ(unknown_result.state, CompletionPollState::FAILED);
    EXPECT_EQ(unknown_result.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
}

TEST(AsyncProtocol, RetireLeavesAnUnlistedTypeUntouched) {
    using ProbeList = BackendList<ProbeBackend>;
    RetireProbe env;
    CompletionToken unknown;
    unknown.completion_type = static_cast<int32_t>(CompletionType::SDMA_EVENT_RECORD);
    simpler::comm::async::retire_in(ProbeList{}, unknown, env);
    EXPECT_EQ(env.calls, 0);

    CompletionToken known;
    known.completion_type = static_cast<int32_t>(CompletionType::COUNTER);
    simpler::comm::async::retire_in(ProbeList{}, known, env);
    EXPECT_EQ(env.calls, 1);
}

TEST(AsyncProtocol, LegacyBraceInitializationStillSetsTheEngineSlot) {
    const CompletionToken token{0x20, 7u, 0u, 0, 0};
    EXPECT_EQ(token.addr, 0x20u);
    EXPECT_EQ(token.expected_value, 7u);
    EXPECT_EQ(token.engine, 0u);
    EXPECT_EQ(token.completion_type, 0);
}
