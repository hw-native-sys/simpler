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
#include <string>

#include <gtest/gtest.h>

#include <pto/comm/async/rdma/backends/hns_1825/hns_1825_types.hpp>

#include "backend/rdma/rdma_completion_scheduler.h"

namespace {

namespace isa = pto::comm::rdma;
namespace hns = pto::comm::rdma::hns_1825;
using simpler::comm::async::rdma::owner_ready;

constexpr uint32_t kCqeBytes = hns::kDefaultCqeSize;

CompletionPollResult poll_queue(uint32_t row, uint32_t target, uint64_t workspace) {
    simpler::comm::async::HostAtomicIo io;
    const auto token = simpler::comm::async::rdma::queue_target_token(row, target, workspace);
    return simpler::comm::async::rdma::poll(token, io);
}

constexpr uint32_t kTestCqDepth = 1024;

struct alignas(kCqeBytes) TestRdmaCqe : hns::Cqe {};

struct TestRdmaWorkspace {
    isa::RdmaInfo info;
    hns::SqContext sq[4];
    hns::CqContext scq[4];
    hns::QueueState state[4];
    uint32_t sq_tail[4];
    uint32_t cq_tail[4];
    uint32_t cq_sw_doorbell[4];
    TestRdmaCqe scq_entries[4][kTestCqDepth];
};

void set_cqe(TestRdmaCqe &cqe, uint32_t sequence, uint32_t opcode = 0, bool ready = true) {
    namespace rdma = simpler::comm::async::rdma;
    const bool ready_owner = (sequence & kTestCqDepth) != 0;
    const uint32_t owner = ready ? ready_owner : !ready_owner;
    cqe.owner_id_qpn = owner << rdma::kOwnerShift;
    cqe.op_sr_wqebb = opcode << rdma::kOpcodeShift;
    cqe.syndrome = opcode == rdma::kOpcodeError ? 9 : 0;
}

struct SchedulerWorkspaceFixture {
    TestRdmaWorkspace ws{};

    explicit SchedulerWorkspaceFixture(uint32_t qp_num = 1) {
        ws.info.magic = isa::kRdmaWorkspaceMagic;
        ws.info.version = isa::kRdmaWorkspaceVersion;
        ws.info.backend = pto::comm::RdmaBackend::HNS_1825;
        ws.info.qpNum = qp_num;
        ws.info.rankCount = 2;
        ws.info.sqPtr = reinterpret_cast<uint64_t>(ws.sq);
        ws.info.scqPtr = reinterpret_cast<uint64_t>(ws.scq);
        for (uint32_t row = 0; row < ws.info.rankCount * qp_num; ++row) {
            auto &sq = ws.sq[row];
            sq.wqeSize = kCqeBytes;
            sq.depth = kTestCqDepth;
            sq.tailAddr = reinterpret_cast<uint64_t>(&ws.sq_tail[row]);
            sq.stateAddr = reinterpret_cast<uint64_t>(&ws.state[row]);
            ws.state[row].postedHead = 1;

            auto &cq = ws.scq[row];
            cq.bufAddr = reinterpret_cast<uint64_t>(ws.scq_entries[row]);
            cq.cqeSize = kCqeBytes;
            cq.depth = kTestCqDepth;
            cq.tailAddr = reinterpret_cast<uint64_t>(&ws.cq_tail[row]);
            cq.dbSwAddr = reinterpret_cast<uint64_t>(&ws.cq_sw_doorbell[row]);
        }
    }

    uint64_t addr() { return reinterpret_cast<uint64_t>(&ws); }

    std::string snapshot(uint32_t row, uint32_t target) {
        testing::internal::CaptureStderr();
        pto2::rdma_backend::log_rdma_queue_snapshot(row, target, addr(), 0, 0);
        return testing::internal::GetCapturedStderr();
    }
};

}  // namespace

TEST(A5RdmaCompletionScheduler, FirstQueueWaitsForItsPostedTarget) {
    SchedulerWorkspaceFixture fixture;
    simpler::comm::async::HostAtomicIo io;
    const auto token = simpler::comm::async::rdma::queue_target_token(0, 1, fixture.addr());
    const auto unexpected_error = [](const auto &, uint64_t, uint32_t, uint32_t) {
        ADD_FAILURE() << "unexpected CQE error";
    };
    set_cqe(fixture.ws.scq_entries[0][0], 0, 0, false);
    EXPECT_EQ(simpler::comm::async::rdma::poll(token, io, unexpected_error).state, CompletionPollState::PENDING);
    set_cqe(fixture.ws.scq_entries[0][0], 0);
    EXPECT_EQ(simpler::comm::async::rdma::poll(token, io, unexpected_error).state, CompletionPollState::READY);
    EXPECT_EQ(fixture.ws.state[0].completedHead, 1u);
}

TEST(A5RdmaCompletionScheduler, WideRowCannotAliasFirstQueue) {
    SchedulerWorkspaceFixture fixture;
    auto token = simpler::comm::async::rdma::queue_target_token(0, 1, fixture.addr());
    token.addr = UINT64_C(1) << 32;
    simpler::comm::async::HostAtomicIo io;
    EXPECT_EQ(simpler::comm::async::rdma::poll(token, io).state, CompletionPollState::FAILED);
    EXPECT_EQ(fixture.ws.state[0].completedHead, 0u);
}

TEST(A5RdmaCompletionScheduler, NullWorkspaceFails) {
    auto result = poll_queue(1, 1, 0);
    EXPECT_EQ(result.state, CompletionPollState::FAILED);
    EXPECT_EQ(result.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
}

TEST(A5RdmaCompletionScheduler, OwnerReadyMatchesHns1825Backend) {
    EXPECT_TRUE(owner_ready(false, 0, kTestCqDepth));
    EXPECT_FALSE(owner_ready(true, 0, kTestCqDepth));
    EXPECT_TRUE(owner_ready(true, kTestCqDepth, kTestCqDepth));
    EXPECT_FALSE(owner_ready(false, kTestCqDepth, kTestCqDepth));
}

TEST(A5RdmaCompletionScheduler, InvalidWorkspaceMagicFails) {
    SchedulerWorkspaceFixture fixture;
    fixture.ws.info.magic = 0;

    auto result = poll_queue(1, 1, fixture.addr());
    EXPECT_EQ(result.state, CompletionPollState::FAILED);
    EXPECT_EQ(result.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
}

TEST(A5RdmaCompletionScheduler, RejectsAnUnsupportedWorkspaceVersionBeforeDereferencingQueues) {
    SchedulerWorkspaceFixture fixture;
    fixture.ws.state[1].completedHead = 1;
    ASSERT_EQ(poll_queue(1, 1, fixture.addr()).state, CompletionPollState::READY);

    struct NoQueueReads : simpler::comm::async::HostAtomicIo {
        uint64_t load_u64(uint64_t) const {
            ADD_FAILURE() << "unsupported workspace version reached queue metadata";
            return 0;
        }
    } io;
    fixture.ws.info.version = 1;
    const auto token = simpler::comm::async::rdma::queue_target_token(1, 1, fixture.addr());
    EXPECT_EQ(simpler::comm::async::rdma::poll(token, io).state, CompletionPollState::FAILED);
}

TEST(A5RdmaCompletionScheduler, MissingQueueStateFails) {
    SchedulerWorkspaceFixture fixture;
    fixture.ws.sq[1].stateAddr = 0;
    EXPECT_EQ(poll_queue(1, 1, fixture.addr()).state, CompletionPollState::FAILED);
}

TEST(A5RdmaCompletionScheduler, InvalidQueueIndexFails) {
    SchedulerWorkspaceFixture fixture;
    auto result = poll_queue(3, 1, fixture.addr());
    EXPECT_EQ(result.state, CompletionPollState::FAILED);
    EXPECT_EQ(result.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
}

TEST(A5RdmaCompletionScheduler, MisalignedSqTailFailsBeforeAnyCompletionIsPublished) {
    SchedulerWorkspaceFixture fixture;
    ++fixture.ws.sq[1].tailAddr;
    set_cqe(fixture.ws.scq_entries[1][0], 0);
    struct NoTailWrites : simpler::comm::async::HostAtomicIo {
        void store_u32(uint64_t, uint32_t) const { ADD_FAILURE() << "invalid SQ tail allowed a queue update"; }
    } io;
    const auto token = simpler::comm::async::rdma::queue_target_token(1, 1, fixture.addr());
    EXPECT_EQ(simpler::comm::async::rdma::poll(token, io).state, CompletionPollState::FAILED);
    EXPECT_EQ(fixture.ws.state[1].completedHead, 0u);
    EXPECT_EQ(fixture.ws.state[1].cqLock, 0u);
}

TEST(A5RdmaCompletionScheduler, SnapshotRejectsMisalignedRequiredQueueArrays) {
    SchedulerWorkspaceFixture fixture;
    for (auto member : {&isa::RdmaInfo::sqPtr, &isa::RdmaInfo::scqPtr}) {
        auto &base = fixture.ws.info.*member;
        ++base;
        const std::string output = fixture.snapshot(1, 1);
        EXPECT_NE(output.find("missing or misaligned SQ/SCQ address"), std::string::npos);
        EXPECT_EQ(output.find("sq wqn="), std::string::npos);
        --base;
    }
}

TEST(A5RdmaCompletionScheduler, SnapshotSkipsMisalignedOptionalArrays) {
    SchedulerWorkspaceFixture fixture;
    auto &info = fixture.ws.info;
    info.rqPtr = info.sqPtr + 1;
    info.rcqPtr = info.scqPtr + 1;
    info.memPtr = fixture.addr() + 1;
    const std::string output = fixture.snapshot(1, 1);
    EXPECT_NE(output.find("scq cqe addr="), std::string::npos);
    EXPECT_EQ(output.find("rq wqn="), std::string::npos);
    EXPECT_EQ(output.find("rcq cqn="), std::string::npos);
    EXPECT_EQ(output.find("mem rank="), std::string::npos);
}

TEST(A5RdmaCompletionScheduler, SnapshotDoesNotDecodeAnUnsupportedCqeStride) {
    SchedulerWorkspaceFixture fixture;
    fixture.ws.scq[1].cqeSize = 48;
    const std::string output = fixture.snapshot(1, 1);
    EXPECT_NE(output.find("valid=0"), std::string::npos);
    EXPECT_EQ(output.find("scq cqe addr="), std::string::npos);
}

TEST(A5RdmaCompletionScheduler, SnapshotReadsTheTargetWqebbAtTheProviderStride) {
    SchedulerWorkspaceFixture fixture;
    alignas(hns::kWqebbSize) uint64_t ring[4][hns::kWqebbSize / sizeof(uint64_t)]{};
    ring[1][0] = 0x1234;
    auto &sq = fixture.ws.sq[1];
    sq.bufAddr = reinterpret_cast<uint64_t>(ring);
    sq.depth = 4;
    sq.wqeSize = 128;

    const std::string output = fixture.snapshot(1, 2);
    EXPECT_NE(output.find("raw64=0x1234,"), std::string::npos);
}

TEST(A5RdmaCompletionScheduler, CompletedHeadAlreadyAtTargetIsReady) {
    SchedulerWorkspaceFixture fixture;
    fixture.ws.state[1].completedHead = 7;
    fixture.ws.state[1].postedHead = 7;
    fixture.ws.cq_tail[1] = 7;

    auto result = poll_queue(1, 7, fixture.addr());
    EXPECT_EQ(result.state, CompletionPollState::READY);
    EXPECT_EQ(result.error_code, SIMPLER_ERROR_NONE);
    EXPECT_EQ(fixture.ws.cq_sw_doorbell[1], 0u);
    EXPECT_EQ(fixture.ws.sq_tail[1], 0u);
}

TEST(A5RdmaCompletionScheduler, ObservesProgressPublishedByTheNativeCqOwner) {
    SchedulerWorkspaceFixture fixture;
    auto &state = fixture.ws.state[1];
    state.cqLock = 1;
    state.postedHead = 2;
    set_cqe(fixture.ws.scq_entries[1][0], 0);
    EXPECT_EQ(poll_queue(1, 1, fixture.addr()).state, CompletionPollState::PENDING);
    EXPECT_EQ(state.cqLock, 1u);
    EXPECT_EQ(state.completedHead, 0u);
    EXPECT_EQ(fixture.ws.cq_sw_doorbell[1], 0u);

    fixture.ws.sq_tail[1] = fixture.ws.cq_tail[1] = 2;
    fixture.ws.cq_sw_doorbell[1] = __builtin_bswap32(2u);
    state.completedHead = 2;
    state.cqLock = 0;
    EXPECT_EQ(poll_queue(1, 1, fixture.addr()).state, CompletionPollState::READY);
    EXPECT_EQ(fixture.ws.cq_sw_doorbell[1], __builtin_bswap32(2u));
    EXPECT_EQ(fixture.ws.sq_tail[1], 2u);
    EXPECT_EQ(fixture.ws.cq_tail[1], 2u);
    EXPECT_EQ(state.completedHead, 2u);
}

TEST(A5RdmaCompletionScheduler, WaitsForPostedHeadBeforeConsumingACqe) {
    SchedulerWorkspaceFixture fixture;
    fixture.ws.state[1].postedHead = 0;
    set_cqe(fixture.ws.scq_entries[1][0], 0);
    EXPECT_EQ(poll_queue(1, 1, fixture.addr()).state, CompletionPollState::PENDING);
    EXPECT_EQ(fixture.ws.cq_tail[1], 0u);
    fixture.ws.state[1].postedHead = 1;
    EXPECT_EQ(poll_queue(1, 1, fixture.addr()).state, CompletionPollState::READY);
}

TEST(A5RdmaCompletionScheduler, OwnerNotReadyReturnsPending) {
    SchedulerWorkspaceFixture fixture;
    set_cqe(fixture.ws.scq_entries[1][0], 0, 0, false);

    auto result = poll_queue(1, 1, fixture.addr());
    EXPECT_EQ(result.state, CompletionPollState::PENDING);
    EXPECT_EQ(result.error_code, SIMPLER_ERROR_NONE);
    EXPECT_EQ(fixture.ws.cq_tail[1], 0u);
    EXPECT_EQ(fixture.ws.cq_sw_doorbell[1], 0u);
    EXPECT_EQ(fixture.ws.sq_tail[1], 0u);
}

TEST(A5RdmaCompletionScheduler, InvalidOpcodeReturnsPending) {
    SchedulerWorkspaceFixture fixture;
    set_cqe(fixture.ws.scq_entries[1][0], 0, simpler::comm::async::rdma::kOpcodeInvalid);

    auto result = poll_queue(1, 1, fixture.addr());
    EXPECT_EQ(result.state, CompletionPollState::PENDING);
    EXPECT_EQ(result.error_code, SIMPLER_ERROR_NONE);
    EXPECT_EQ(fixture.ws.cq_tail[1], 0u);
    EXPECT_EQ(fixture.ws.cq_sw_doorbell[1], 0u);
    EXPECT_EQ(fixture.ws.sq_tail[1], 0u);
}

TEST(A5RdmaCompletionScheduler, ReadyCqeAdvancesCqDoorbellAndSqTail) {
    SchedulerWorkspaceFixture fixture;
    set_cqe(fixture.ws.scq_entries[1][0], 0);

    auto result = poll_queue(1, 1, fixture.addr());
    EXPECT_EQ(result.state, CompletionPollState::READY);
    EXPECT_EQ(result.error_code, SIMPLER_ERROR_NONE);
    EXPECT_EQ(fixture.ws.cq_tail[1], 1u);
    EXPECT_EQ(fixture.ws.cq_sw_doorbell[1], __builtin_bswap32(1u));
    EXPECT_EQ(fixture.ws.sq_tail[1], 1u);
}

TEST(A5RdmaCompletionScheduler, PinnedWorkspaceCompletesOnlyTheSelectedQp) {
    SchedulerWorkspaceFixture fixture(2);
    // Peer 1, QP 1 occupies row 3 in the provider's packed context arrays.
    set_cqe(fixture.ws.scq_entries[3][0], 0);
    auto result = poll_queue(3, 1, fixture.addr());
    EXPECT_EQ(result.state, CompletionPollState::READY);
    EXPECT_EQ(fixture.ws.state[3].completedHead, 1u);
    EXPECT_EQ(fixture.ws.cq_tail[3], 1u);
    EXPECT_EQ(fixture.ws.sq_tail[3], 1u);
    EXPECT_EQ(fixture.ws.cq_sw_doorbell[3], __builtin_bswap32(1u));
    EXPECT_EQ(fixture.ws.cq_sw_doorbell[2], 0u);
}

TEST(A5RdmaCompletionScheduler, PollYieldsBetweenReadyBatches) {
    SchedulerWorkspaceFixture fixture;
    const uint32_t count = hns::kCqProgressBatch + 1;
    fixture.ws.state[1].postedHead = count;
    for (uint32_t i = 0; i < count; ++i)
        set_cqe(fixture.ws.scq_entries[1][i], i);
    EXPECT_EQ(poll_queue(1, count, fixture.addr()).state, CompletionPollState::PENDING);
    EXPECT_EQ(fixture.ws.state[1].completedHead, count - 1);
    EXPECT_EQ(fixture.ws.state[1].cqLock, 0u);
    EXPECT_EQ(poll_queue(1, count, fixture.addr()).state, CompletionPollState::READY);
    EXPECT_EQ(fixture.ws.state[1].completedHead, count);
}

TEST(A5RdmaCompletionScheduler, ReadyCqeAfterWrapAdvancesCqDoorbellAndSqTail) {
    SchedulerWorkspaceFixture fixture;
    fixture.ws.state[1].completedHead = kTestCqDepth;
    fixture.ws.state[1].postedHead = kTestCqDepth + 1;
    fixture.ws.cq_tail[1] = kTestCqDepth;
    fixture.ws.sq_tail[1] = kTestCqDepth;
    set_cqe(fixture.ws.scq_entries[1][0], kTestCqDepth);

    auto result = poll_queue(1, kTestCqDepth + 1, fixture.addr());
    EXPECT_EQ(result.state, CompletionPollState::READY);
    EXPECT_EQ(result.error_code, SIMPLER_ERROR_NONE);
    EXPECT_EQ(fixture.ws.cq_tail[1], kTestCqDepth + 1);
    EXPECT_EQ(fixture.ws.cq_sw_doorbell[1], __builtin_bswap32(kTestCqDepth + 1));
    EXPECT_EQ(fixture.ws.sq_tail[1], kTestCqDepth + 1);
}

TEST(A5RdmaCompletionScheduler, CqeErrorFailsAfterRetiringCqe) {
    SchedulerWorkspaceFixture fixture;
    set_cqe(fixture.ws.scq_entries[1][0], 0, simpler::comm::async::rdma::kOpcodeError);

    auto result = poll_queue(1, 1, fixture.addr());
    EXPECT_EQ(result.state, CompletionPollState::FAILED);
    EXPECT_EQ(result.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    EXPECT_EQ(fixture.ws.cq_tail[1], 1u);
    EXPECT_EQ(fixture.ws.cq_sw_doorbell[1], __builtin_bswap32(1u));
    EXPECT_EQ(fixture.ws.sq_tail[1], 1u);
}

TEST(A5RdmaCompletionScheduler, ErrorRetiresTheCqeAndPreservesOnlyTheSuccessfulPrefix) {
    SchedulerWorkspaceFixture fixture;
    auto &state = fixture.ws.state[1];
    state.postedHead = 3;
    set_cqe(fixture.ws.scq_entries[1][0], 0);
    set_cqe(fixture.ws.scq_entries[1][1], 1, simpler::comm::async::rdma::kOpcodeError);
    set_cqe(fixture.ws.scq_entries[1][2], 2);
    EXPECT_EQ(poll_queue(1, 3, fixture.addr()).state, CompletionPollState::FAILED);
    EXPECT_EQ(state.completedHead, 1u);
    EXPECT_EQ(state.error, 9u);
    EXPECT_EQ(fixture.ws.cq_tail[1], 2u);
    EXPECT_EQ(fixture.ws.sq_tail[1], 2u);
    EXPECT_EQ(fixture.ws.cq_sw_doorbell[1], __builtin_bswap32(2u));
    EXPECT_EQ(poll_queue(1, 2, fixture.addr()).state, CompletionPollState::FAILED);
    EXPECT_EQ(poll_queue(1, 1, fixture.addr()).state, CompletionPollState::READY);
    EXPECT_EQ(state.cqLock, 0u);
}

TEST(A5RdmaCompletionScheduler, RepeatedPollKeepsSqTailAlignedAcrossWrap) {
    SchedulerWorkspaceFixture fixture;
    fixture.ws.state[1].postedHead = 3;
    // Consume several ready CQEs in one poll: the SQ tail mirror must follow
    // the CQ consumer index, so a reused workspace does not see a stale
    // near-full SQ that keeps re-entering the AICore drain path.
    set_cqe(fixture.ws.scq_entries[1][0], 0);
    set_cqe(fixture.ws.scq_entries[1][1], 1);
    set_cqe(fixture.ws.scq_entries[1][2], 2);

    auto result = poll_queue(1, 3, fixture.addr());
    EXPECT_EQ(result.state, CompletionPollState::READY);
    EXPECT_EQ(fixture.ws.cq_tail[1], 3u);
    EXPECT_EQ(fixture.ws.sq_tail[1], 3u);

    // Reuse the same workspace from a near-wrap tail, crossing the ring depth.
    fixture.ws.state[1].completedHead = kTestCqDepth - 1;
    fixture.ws.state[1].postedHead = kTestCqDepth + 1;
    fixture.ws.cq_tail[1] = kTestCqDepth - 1;
    fixture.ws.sq_tail[1] = kTestCqDepth - 1;
    set_cqe(fixture.ws.scq_entries[1][kTestCqDepth - 1], kTestCqDepth - 1);
    set_cqe(fixture.ws.scq_entries[1][0], kTestCqDepth);

    result = poll_queue(1, kTestCqDepth + 1, fixture.addr());
    EXPECT_EQ(result.state, CompletionPollState::READY);
    EXPECT_EQ(fixture.ws.cq_tail[1], kTestCqDepth + 1);
    EXPECT_EQ(fixture.ws.sq_tail[1], kTestCqDepth + 1);
}

static_assert(sizeof(TestRdmaCqe) == kCqeBytes);
