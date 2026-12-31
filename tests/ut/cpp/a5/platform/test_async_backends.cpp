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
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

namespace pto {

enum class GlobalTensorDim : int { DIM_0 = 0, DIM_1 = 1, DIM_2 = 2, DIM_3 = 3, DIM_4 = 4 };

}  // namespace pto

#define __CPU_SIM 1
#define SIMPLER_URMA_TEST_STUBS 1
#include "comm/async/backends/urma/submit.h"
#undef SIMPLER_URMA_TEST_STUBS
#undef __CPU_SIM

#include "comm/async/arch_backends.h"
#include "comm/async/backends/ccu/submit.h"
#include "comm/ccu/ccu_native_abi.h"

// Use the pinned RDMA event codec with the ordinary host test compiler.
// Only the kernel instruction and scratch-tile dependencies need stand-ins.
#define PTO_INST_HPP
#define PTO_COMM_ASYNC_ASYNC_TYPES_HPP
#define AICORE
#define PTO_INTERNAL inline
#define __ubuf__
namespace pto {
enum class TileType { Vec };
template <typename>
constexpr bool is_tile_data_v = false;
}  // namespace pto
#include "comm/async/backends/rdma/submit.h"
#undef __ubuf__
#undef PTO_INTERNAL
#undef AICORE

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

}  // namespace

namespace pto {
namespace comm {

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
    uint8_t load_u8(uint64_t addr) const { return static_cast<uint8_t>(load_u64(addr)); }
    bool compare_exchange_u64(uint64_t addr, uint64_t expected, uint64_t desired) {
        if (load_u64(addr) != expected) return false;
        write(addr, desired);
        return true;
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

struct QuietWriter : FakeWriter {
    bool reserve(uint32_t, CompletionReservation &reservation) {
        reservation = {};
        return false;
    }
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

simpler::comm::async::SubmitResult commit_fake(FakeWriter &writer, const FakeEvent &event) {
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

struct Transfer {
    int elements{4};
    int GetShape(int) const { return elements; }
};

struct Scratch {};

template <typename Writer>
simpler::comm::async::SubmitResult submit_tput(Writer &writer, int elements) {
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
    const auto bad = simpler::comm::async::rdma::decode_event_token(pto::comm::rdma::EncodeErrorHandle(1), 0x200);
    EXPECT_EQ(simpler::comm::async::rdma::poll(bad, io).state, CompletionPollState::FAILED);
    CompletionToken unknown;
    unknown.completion_type = 99;
    PollEnv env;
    const auto unknown_result = simpler::comm::async::poll_completion(unknown, io, env);
    EXPECT_EQ(unknown_result.state, CompletionPollState::FAILED);
    EXPECT_EQ(unknown_result.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
}

TEST(AsyncProtocol, RdmaReportsTheFailingCqeBeforeTheTailMoves) {
    namespace isa = pto::comm::rdma;
    namespace hns = pto::comm::rdma::hns_1825;

    constexpr uint64_t kWorkspace = 0x1000;
    constexpr uint64_t kSq = 0x2000;
    constexpr uint64_t kScq = 0x3000;
    constexpr uint64_t kState = 0x6000;
    constexpr uint64_t kCqBufAddr = 0x4000;
    constexpr uint64_t kTailAddr = 0x5000;
    constexpr uint64_t kDbSwAddr = 0x5100;
    constexpr uint32_t kDepth = 4;
    constexpr uint32_t kCqeSize = sizeof(hns::Cqe);

    FakeIo io;
    io.write(kWorkspace + offsetof(isa::RdmaInfo, magic), isa::kRdmaWorkspaceMagic);
    io.write(kWorkspace + offsetof(isa::RdmaInfo, version), isa::kRdmaWorkspaceVersion);
    io.write(kWorkspace + offsetof(isa::RdmaInfo, backend), static_cast<uint32_t>(pto::comm::RdmaBackend::HNS_1825));
    io.write(kWorkspace + offsetof(isa::RdmaInfo, qpNum), 1);
    io.write(kWorkspace + offsetof(isa::RdmaInfo, rankCount), 1);
    io.write(kWorkspace + offsetof(isa::RdmaInfo, sqPtr), kSq);
    io.write(kWorkspace + offsetof(isa::RdmaInfo, scqPtr), kScq);
    io.write(kSq + offsetof(hns::SqContext, stateAddr), kState);
    io.write(kSq + offsetof(hns::SqContext, tailAddr), 0x5200);
    io.write(kState + offsetof(hns::QueueState, postedHead), 1);
    io.write(kScq + offsetof(hns::CqContext, bufAddr), kCqBufAddr);
    io.write(kScq + offsetof(hns::CqContext, cqeSize), kCqeSize);
    io.write(kScq + offsetof(hns::CqContext, depth), kDepth);
    io.write(kScq + offsetof(hns::CqContext, tailAddr), kTailAddr);
    io.write(kScq + offsetof(hns::CqContext, dbSwAddr), kDbSwAddr);
    io.write(kTailAddr, 0);
    // Slot 0 holds an owner-ready error CQE; the poll must report it before the
    // tail passes it and the CQE becomes unreachable. At tail 0 the owner bit
    // reads ready when it is clear.
    io.write(kCqBufAddr, 0x37u);
    io.write(kCqBufAddr + offsetof(hns::Cqe, op_sr_wqebb), 0xf0000000u);  // HNS error opcode on the wire.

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

    const auto token = simpler::comm::async::rdma::decode_event_token(pto::comm::rdma::EncodeHandle(0, 1), kWorkspace);
    const auto result = simpler::comm::async::poll_completion(token, io, hook);
    EXPECT_EQ(result.state, CompletionPollState::FAILED);
    EXPECT_EQ(result.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    EXPECT_EQ(capture.calls, 1);
    EXPECT_EQ(capture.cqe, kCqBufAddr);
    EXPECT_EQ(capture.tail, 0u);
    EXPECT_EQ(capture.tail_when_called, 0u);
    EXPECT_EQ(io.load_u32(kTailAddr), 1u);
}

TEST(AsyncProtocol, RdmaTensorRequestsKeepTheEndpointsWorkspaceAndRanks) {
    const Transfer local{16};
    const Transfer peer{32};
    Scratch scratch;
    uint8_t workspace{};
    const auto put = RdmaTput(peer, local, scratch, &workspace, 5, 2, 7);
    const auto get = RdmaTget(local, peer, scratch, &workspace, 5, 2);

    EXPECT_EQ(put.op, RdmaOp::TPUT);
    EXPECT_EQ(put.dst.elements, 32);
    EXPECT_EQ(put.src.elements, 16);
    EXPECT_EQ(put.sync_id, 7u);
    EXPECT_EQ(get.op, RdmaOp::TGET);
    EXPECT_EQ(get.dst.elements, 16);
    EXPECT_EQ(get.src.elements, 32);
    EXPECT_EQ(get.sync_id, 0u);
    for (const auto &request : {put, get}) {
        EXPECT_EQ(request.workspace, &workspace);
        EXPECT_EQ(request.peer_rank, 5u);
        EXPECT_EQ(request.local_rank, 2u);
    }
}

TEST(AsyncProtocol, RdmaSubmitRegistersTheDecodedQueueTarget) {
    using simpler::comm::async::rdma::submit_request;
    FakeWriter writer;
    constexpr auto engine = pto::comm::DmaEngine::RDMA;
    constexpr auto engine_id = static_cast<uint32_t>(engine);
    pto::comm::AsyncEvent event;
    event.engine = engine;
    event.handle = pto::comm::rdma::EncodeHandle(3, 17);
    const auto accepted = submit_request(writer, event, 0x800, engine_id);
    EXPECT_EQ(accepted.state, SubmitState::ACCEPTED);
    EXPECT_EQ(writer.fail_count, 0);
    EXPECT_EQ(writer.publish_count, 1);
    ASSERT_EQ(writer.tokens.size(), 1u);
    EXPECT_EQ(writer.tokens[0].addr, 3u);
    EXPECT_EQ(writer.tokens[0].backend_cookie, 0x800u);
    EXPECT_EQ(writer.tokens[0].engine, 1u);
    EXPECT_EQ(writer.tokens[0].completion_type, 3);
    EXPECT_EQ(writer.tokens[0].expected_value, 17u);

    writer = {};
    event.handle = pto::comm::rdma::EncodeErrorHandle(9);
    EXPECT_EQ(submit_request(writer, event, 0x800, engine_id).state, SubmitState::ACCEPTED);
    ASSERT_EQ(writer.tokens.size(), 1u);
    FakeIo io;
    PollEnv env;
    EXPECT_EQ(writer.tokens[0].expected_value, 9u);
    EXPECT_EQ(simpler::comm::async::poll_completion(writer.tokens[0], io, env).state, CompletionPollState::FAILED);

    writer = {};
    event.handle = 0;
    const auto synchronous = simpler::comm::async::submit_request(writer, event, 0x800, engine_id);
    EXPECT_EQ(synchronous.state, SubmitState::COMPLETED_SYNCHRONOUSLY);
    EXPECT_EQ(writer.fail_count, 0);
    EXPECT_EQ(writer.publish_count, 1);
    EXPECT_TRUE(writer.tokens.empty());

    writer = {};
    event.handle = 0x11;
    event.engine = pto::comm::DmaEngine::SDMA;
    const auto wrong_engine = simpler::comm::async::submit_request(writer, event, 0x800, engine_id);
    EXPECT_EQ(wrong_engine.state, SubmitState::REJECTED);
    EXPECT_EQ(wrong_engine.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    EXPECT_EQ(writer.fail_count, 1);
    EXPECT_EQ(writer.publish_count, 1);
    EXPECT_TRUE(writer.tokens.empty());

    writer = {};
    event.engine = engine;
    const auto missing_workspace = simpler::comm::async::submit_request(writer, event, 0, engine_id);
    EXPECT_EQ(missing_workspace.state, SubmitState::REJECTED);
    EXPECT_EQ(missing_workspace.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);

    QuietWriter quiet;
    const auto no_room = simpler::comm::async::submit_request(quiet, event, 0x800, engine_id);
    EXPECT_EQ(no_room.state, SubmitState::REJECTED);
    EXPECT_EQ(no_room.error_code, SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED);
    EXPECT_EQ(no_room.registered_count, 0u);
    EXPECT_EQ(quiet.fail_count, 1);
    EXPECT_EQ(quiet.publish_count, 1);

    writer = {};
    writer.commit_limit = 0;
    const auto commit_failed = simpler::comm::async::submit_request(writer, event, 0x800, engine_id);
    EXPECT_EQ(commit_failed.state, SubmitState::REJECTED);
    EXPECT_EQ(commit_failed.registered_count, 0u);
    EXPECT_EQ(commit_failed.error_code, SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED);
    EXPECT_EQ(writer.publish_count, 1);

    writer = {};
    writer.finish_fails = true;
    const auto finish_failed = simpler::comm::async::submit_request(writer, event, 0x800, engine_id);
    EXPECT_EQ(finish_failed.state, SubmitState::PARTIAL_FAILURE);
    EXPECT_EQ(finish_failed.registered_count, 1u);
    EXPECT_EQ(writer.fail_count, 1);
    EXPECT_EQ(writer.publish_count, 1);
    EXPECT_EQ(writer.tokens.size(), 1u);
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

TEST(AsyncProtocol, SdmaGetAndExplicitAsyncPostReserveBeforePosting) {
    namespace sdma = simpler::comm::async::sdma;
    uint8_t workspace{};
    // The completion policy only describes TPUT. A GET remains queued
    // even when the request carries the default synchronous PUT policy.
    auto get = sdma::tget(Transfer{}, Transfer{}, Scratch{}, &workspace);
    get.tput_completion = sdma::TputCompletion::SYNCHRONOUS;
    const auto put = sdma::tput(Transfer{}, Transfer{}, Scratch{}, &workspace, 0, sdma::TputCompletion::ASYNC_POST);

    for (const auto &request : {get, put}) {
        SCOPED_TRACE(static_cast<int>(request.operation));
        g_sdma.reset();
        CountingWriter writer;
        writer.capacity = 0;
        const auto result = sdma::submit_request(writer, request);
        EXPECT_EQ(result.state, SubmitState::REJECTED);
        EXPECT_EQ(result.error_code, SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW);
        EXPECT_EQ(result.submitted_count, 0u);
        EXPECT_EQ(result.registered_count, 0u);
        EXPECT_EQ(writer.fail_count, 1);
        EXPECT_EQ(writer.publish_count, 1);
        EXPECT_TRUE(writer.tokens.empty());
        EXPECT_EQ(g_sdma.steps, (std::vector<std::string>{"reserve"}));
    }
}

TEST(AsyncProtocol, SdmaExplicitAsyncPostRejectsMockZeroHandleAfterPosting) {
    // The explicit policy expects a queued event even when PTO returns the synchronous MTE result.
    namespace sdma = simpler::comm::async::sdma;
    g_sdma.reset();
    uint8_t workspace{};
    const auto put = sdma::tput(Transfer{}, Transfer{}, Scratch{}, &workspace, 0, sdma::TputCompletion::ASYNC_POST);
    CountingWriter writer;
    writer.capacity = 1;
    const auto result = sdma::submit_request(writer, put);
    EXPECT_EQ(result.state, SubmitState::REJECTED);
    EXPECT_EQ(result.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    EXPECT_EQ(result.submitted_count, 1u);
    EXPECT_EQ(result.registered_count, 0u);
    EXPECT_EQ(writer.fail_count, 1);
    EXPECT_EQ(writer.publish_count, 1);
    EXPECT_TRUE(writer.tokens.empty());
    EXPECT_EQ(g_sdma.steps, (std::vector<std::string>{"reserve", "post"}));
}

TEST(AsyncProtocol, SdmaMockTputHandleCountsThePostOnLateReservationFailure) {
    g_sdma.reset();
    g_sdma.handle = 8;
    CountingWriter writer;
    writer.capacity = 0;
    writer.tokens.push_back(simpler::comm::async::sdma::post_done_token(0x2000, 7));
    const auto result = submit_tput(writer, 4);
    EXPECT_EQ(result.state, SubmitState::REJECTED);
    EXPECT_EQ(result.error_code, SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW);
    EXPECT_EQ(result.submitted_count, 1u);
    EXPECT_EQ(result.registered_count, 0u);
    ASSERT_EQ(writer.tokens.size(), 1u);
    EXPECT_EQ(writer.tokens[0].addr, 0x2000u);
    EXPECT_EQ(writer.tokens[0].backend_cookie, 7u);
    EXPECT_EQ(writer.fail_count, 1);
    EXPECT_EQ(writer.publish_count, 1);
    EXPECT_EQ(g_sdma.steps, (std::vector<std::string>{"post", "reserve"}));
}

TEST(AsyncProtocol, SdmaMockFailedTputKeepsExportedRecords) {
    g_sdma.reset();
    g_sdma.post_failed = true;
    g_sdma.handle = 8;
    g_sdma.record_count = 1;
    g_sdma.record_addr = reinterpret_cast<int *>(0x1000);
    g_sdma.record_expected = 3;
    CountingWriter writer;
    const auto result = submit_tput(writer, 4);
    EXPECT_EQ(result.state, SubmitState::PARTIAL_FAILURE);
    EXPECT_EQ(result.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    EXPECT_EQ(result.submitted_count, 1u);
    EXPECT_EQ(result.registered_count, 1u);
    ASSERT_EQ(writer.tokens.size(), 1u);
    EXPECT_EQ(writer.tokens[0].addr, 0x1000u);
    EXPECT_EQ(writer.tokens[0].backend_cookie, 3u);
    EXPECT_EQ(writer.fail_count, 1);
    EXPECT_EQ(writer.publish_count, 1);
    EXPECT_EQ(g_sdma.steps, (std::vector<std::string>{"post", "reserve"}));
}

TEST(AsyncProtocol, SdmaCallerSessionChecksWorkspaceBeforeEmptyTransfer) {
    namespace sdma = simpler::comm::async::sdma;
    g_sdma.reset();
    uint8_t workspace{}, other{};
    pto::comm::AsyncSession session{};
    session.valid = 1;
    session.contextGm = &workspace;
    session.cfg.sdma.queueNum = 1;
    auto request = sdma::tget(Transfer{}, Transfer{0}, Scratch{}, &other);
    CountingWriter wrong;
    const auto rejected = sdma::submit_request(wrong, request, session);
    EXPECT_EQ(rejected.state, SubmitState::REJECTED);
    EXPECT_EQ(rejected.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    EXPECT_EQ(wrong.publish_count, 1);

    request.workspace = &workspace;
    CountingWriter empty;
    const auto completed = sdma::submit_request(empty, request, session);
    EXPECT_EQ(completed.state, SubmitState::COMPLETED_SYNCHRONOUSLY);
    EXPECT_EQ(completed.submitted_count, 0u);
    EXPECT_EQ(empty.publish_count, 1);
    EXPECT_TRUE(g_sdma.steps.empty());
}

TEST(AsyncProtocol, SdmaDefaultTputCompletesSynchronouslyWithoutReserving) {
    for (const auto capacity : {0u, 1u}) {
        SCOPED_TRACE(capacity);
        g_sdma.reset();
        CountingWriter writer;
        writer.capacity = capacity;
        const auto result = submit_tput(writer, 4);
        EXPECT_EQ(result.state, SubmitState::COMPLETED_SYNCHRONOUSLY);
        EXPECT_EQ(result.error_code, SIMPLER_ERROR_NONE);
        EXPECT_EQ(result.submitted_count, 1u);
        EXPECT_EQ(result.registered_count, 0u);
        EXPECT_EQ(writer.fail_count, 0);
        EXPECT_EQ(writer.publish_count, 1);
        EXPECT_TRUE(writer.tokens.empty());
        EXPECT_EQ(g_sdma.steps, (std::vector<std::string>{"post"}));
    }
}

TEST(AsyncProtocol, SdmaMockTputRegistersUnexpectedHandle) {
    g_sdma.reset();
    g_sdma.handle = 8;
    g_sdma.record_count = 1;
    g_sdma.record_addr = reinterpret_cast<int *>(0x1000);
    g_sdma.record_expected = 3;
    CountingWriter recorded;
    const auto unexpected = submit_tput(recorded, 4);
    EXPECT_EQ(unexpected.state, SubmitState::ACCEPTED);
    EXPECT_EQ(unexpected.submitted_count, 1u);
    EXPECT_EQ(unexpected.registered_count, 1u);
    ASSERT_EQ(recorded.tokens.size(), 1u);
    EXPECT_EQ(recorded.tokens[0].completion_type, static_cast<int32_t>(CompletionType::SDMA_EVENT_RECORD));
    EXPECT_EQ(recorded.tokens[0].backend_cookie, 3u);
    EXPECT_EQ(g_sdma.steps, (std::vector<std::string>{"post", "reserve"}));
}
