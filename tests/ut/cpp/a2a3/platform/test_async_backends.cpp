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
#include <string>
#include <vector>

#include <gtest/gtest.h>

#ifndef __gm__
#define __gm__
#endif

// The include guards keep the PTO instruction headers from contributing device
// intrinsics. The stand-in below is the session and post surface submit calls.
#define PTO_COMM_ASYNC_COMMON_ASYNC_EVENT_IMPL_HPP
#define PTO_COMM_COMM_TYPES_HPP
#define PTO_COMM_INST_HPP

namespace {

struct SdmaScript {
    bool build_ok{true};
    uint32_t queue_num{1};
    bool post_failed{false};
    uint64_t handle{0};
    uint32_t record_count{0};
    int *record_addr{nullptr};
    uint64_t record_expected{0};
    std::vector<std::string> steps;

    void reset() { *this = SdmaScript{}; }
};

SdmaScript g_sdma;

struct Transfer {
    int elements{4};
    int GetShape(int) const { return elements; }
};

struct Scratch {};

}  // namespace

namespace pto {
namespace GlobalTensorDim {
constexpr int DIM_4 = 4;
}  // namespace GlobalTensorDim

namespace comm {

enum class DmaEngine : uint32_t { SDMA = 0 };

enum class CompletionKind : uint32_t { SDMA_POST_DONE = 1 };

constexpr uint32_t kCompletionRecordCountError = 0xffffffffu;

struct AsyncCompletionRecord {
    int *addr{nullptr};
    uint64_t expected{0};
    CompletionKind kind{CompletionKind::SDMA_POST_DONE};
};

struct AsyncSession {
    DmaEngine engine{DmaEngine::SDMA};
    uint8_t valid{0};
    __gm__ uint8_t *contextGm{nullptr};
    struct {
        struct {
            uint32_t queueNum{0};
        } sdma;
    } cfg{};
};

struct AsyncEvent {
    bool postFailed{false};
    uint64_t handle{0};
    DmaEngine engine{DmaEngine::SDMA};
    uint32_t record_count{0};
    AsyncCompletionRecord record{};

    uint32_t CompletionRecordCount(const AsyncSession &) const { return record_count; }
    AsyncCompletionRecord CompletionRecordAt(const AsyncSession &, uint32_t) const { return record; }
};

template <typename ScratchTile>
bool BuildAsyncSession(ScratchTile &, __gm__ uint8_t *workspace, AsyncSession &session, uint32_t) {
    session.engine = DmaEngine::SDMA;
    session.contextGm = workspace;
    session.cfg.sdma.queueNum = g_sdma.queue_num;
    session.valid = g_sdma.build_ok ? 1 : 0;
    return g_sdma.build_ok;
}

inline AsyncEvent posted_event() {
    AsyncEvent event;
    event.postFailed = g_sdma.post_failed;
    event.handle = g_sdma.handle;
    event.engine = DmaEngine::SDMA;
    event.record_count = g_sdma.record_count;
    event.record.addr = g_sdma.record_addr;
    event.record.expected = g_sdma.record_expected;
    event.record.kind = CompletionKind::SDMA_POST_DONE;
    g_sdma.steps.push_back("post");
    return event;
}

template <typename Dst, typename Src>
AsyncEvent TGET_ASYNC(Dst &, Src &, AsyncSession &) {
    return posted_event();
}

template <typename Dst, typename Src>
AsyncEvent TPUT_ASYNC(Dst &, Src &, AsyncSession &) {
    return posted_event();
}

}  // namespace comm
}  // namespace pto

#include "platform_comm/async/backends/sdma/completion.h"
#include "comm/async/backends/sdma/submit.h"

namespace {

using simpler::comm::async::CompletionPollState;
using simpler::comm::async::CompletionReservation;
using simpler::comm::async::CompletionToken;
using simpler::comm::async::CompletionType;
using simpler::comm::async::SubmitResult;
using simpler::comm::async::SubmitState;

struct FakeIo {
    std::vector<std::pair<uint64_t, uint64_t>> words;

    uint64_t load_u64(uint64_t addr) const {
        for (const auto &word : words) {
            if (word.first == addr) return word.second;
        }
        return 0;
    }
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
    int finish_count{0};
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
        ++finish_count;
        const bool ok = reservation.valid && actual_count == commits && !finish_fails;
        reservation.valid = false;
        return ok;
    }
    void publish() { ++publish_count; }
};

struct CountingWriter : FakeWriter {
    bool reserve(uint32_t upper_bound, CompletionReservation &reservation) {
        g_sdma.steps.push_back("reserve");
        return FakeWriter::reserve(upper_bound, reservation);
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
        EXPECT_EQ(engine, 0u);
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

template <typename Writer>
SubmitResult submit_tput(Writer &writer, int elements) {
    Transfer dst;
    Transfer src;
    src.elements = elements;
    Scratch scratch;
    uint8_t workspace = 0;
    return simpler::comm::async::submit_request(
        writer, simpler::comm::async::sdma::tput(dst, src, scratch, &workspace, 1u)
    );
}

}  // namespace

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

TEST(AsyncProtocol, SdmaRetireLeavesTheSharedRecord) {
    FakeIo io;
    io.write(0x80, 4);
    const auto token = simpler::comm::async::sdma::post_done_token(0x80, 4);
    simpler::comm::async::sdma::Backend::retire(token, io);
    EXPECT_EQ(io.load_u64(0x80), 4u);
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
    EXPECT_EQ(writer.finish_count, 1);

    writer = {};
    event = {};
    event.engine = 9;
    auto wrong_engine = commit_fake(writer, event);
    EXPECT_EQ(wrong_engine.state, SubmitState::REJECTED);
    EXPECT_TRUE(writer.tokens.empty());
    EXPECT_EQ(writer.finish_count, 1);
    EXPECT_EQ(writer.fail_count, 1);
    EXPECT_EQ(writer.publish_count, 1);

    writer = {};
    event = {};
    event.records.clear();
    writer.finish_fails = true;
    auto empty = commit_fake(writer, event);
    EXPECT_EQ(empty.state, SubmitState::REJECTED);
    EXPECT_EQ(empty.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    EXPECT_EQ(writer.finish_count, 1);
    EXPECT_TRUE(writer.tokens.empty());

    writer = {};
    event = {};
    event.handle = 0;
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

TEST(AsyncProtocol, SdmaTputPostsToTheQueueAndRegistersTheRecord) {
    g_sdma.reset();
    g_sdma.handle = 8;
    g_sdma.record_count = 1;
    g_sdma.record_addr = reinterpret_cast<int *>(0x1000);
    g_sdma.record_expected = 3;
    CountingWriter writer;
    const auto accepted = submit_tput(writer, 4);
    EXPECT_EQ(accepted.state, SubmitState::ACCEPTED);
    EXPECT_EQ(accepted.registered_count, 1u);
    EXPECT_EQ(writer.fail_count, 0);
    EXPECT_EQ(writer.publish_count, 1);
    ASSERT_EQ(writer.tokens.size(), 1u);
    EXPECT_EQ(writer.tokens[0].completion_type, static_cast<int32_t>(CompletionType::SDMA_EVENT_RECORD));
    EXPECT_EQ(writer.tokens[0].addr, reinterpret_cast<uint64_t>(g_sdma.record_addr));
    EXPECT_EQ(writer.tokens[0].backend_cookie, 3u);
    EXPECT_EQ(g_sdma.steps, (std::vector<std::string>{"reserve", "post"}));

    g_sdma.reset();
    CountingWriter rejected;
    const auto zero_handle = submit_tput(rejected, 4);
    EXPECT_EQ(zero_handle.state, SubmitState::REJECTED);
    EXPECT_EQ(zero_handle.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    EXPECT_TRUE(rejected.tokens.empty());
    EXPECT_EQ(rejected.fail_count, 1);
    EXPECT_EQ(g_sdma.steps, (std::vector<std::string>{"reserve", "post"}));
}
