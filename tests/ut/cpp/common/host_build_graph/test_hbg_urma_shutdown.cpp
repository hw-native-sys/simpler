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
#include <cstring>
#include <stdexcept>
#include <vector>

#include "aicpu/urma_shutdown_drain.h"
#include "common/host_build_graph/hbg_urma_shutdown_fixture.h"

namespace {

constexpr uint64_t kDrainTimeoutCycles = 100;
unsigned drain_clock_reads = 0;

}  // namespace

uint64_t get_sys_cnt_aicpu() {
    if (++drain_clock_reads > 2) throw std::runtime_error("URMA drain read the clock again after the deadline");
    return drain_clock_reads == 1 ? 0 : kDrainTimeoutCycles;
}

namespace {

using simpler::comm::async::urma::DrainCq;
using simpler::comm::async::urma::DrainSq;
using simpler::comm::async::urma::DrainWorkspace;
using simpler::percounter::inspect_shutdown_urma;
using simpler::percounter::PercounterControl;

struct QueueMemory {
    uint64_t cqe_address{0};
    int pending_reads{0};
    mutable int cqe_reads{0};
    mutable unsigned reads{0};
    mutable std::vector<uint64_t> writes;

    template <typename T>
    bool read(uint64_t address, T &value) const {
        ++reads;
        if (address == cqe_address && cqe_reads++ < pending_reads) {
            std::memset(&value, 0, sizeof(value));
            return true;
        }
        std::memcpy(&value, reinterpret_cast<const void *>(address), sizeof(value));
        return true;
    }

    template <typename T>
    bool write(uint64_t address, T value) const {
        writes.push_back(address);
        std::memcpy(reinterpret_cast<void *>(address), &value, sizeof(value));
        return true;
    }
};

class HbgUrmaShutdown : public ::testing::Test,
                        protected HbgUrmaShutdownQueueFixture {
protected:
    QueueMemory memory;

    void SetUp() override {
        init();
        memory.cqe_address = address(cqe);
    }

    UrmaDrainReport finish(bool stopped = true) {
        return inspect_shutdown_urma(image.control, stopped, memory, [] {
            return false;
        });
    }
};

TEST_F(HbgUrmaShutdown, RejectsMissingOrMisalignedLeaseReport) {
    const auto verdict = finish();
    ASSERT_EQ(verdict.state, UrmaDrainState::READY);
    image.control.urma_report_address = 0;
    EXPECT_EQ(publish_shutdown_urma_report(image.control, verdict), UrmaDrainState::FAILED);
    image.control.urma_report_address = address(&report) + 1;
    EXPECT_EQ(publish_shutdown_urma_report(image.control, verdict), UrmaDrainState::FAILED);
    EXPECT_EQ(report.published, 0u);
    EXPECT_EQ(report.state, UrmaDrainState::UNPROVEN);
}

TEST_F(HbgUrmaShutdown, RejectsQueueAccessBeforeCoreRetirement) {
    post();
    const auto result = finish(false);
    EXPECT_EQ(result.state, UrmaDrainState::CORES_NOT_RETIRED);
    EXPECT_EQ(memory.reads, 0u);
    EXPECT_TRUE(memory.writes.empty());
}

TEST_F(HbgUrmaShutdown, ClearsAbandonedInspectionOnAnEmptyRow) {
    owners[1].value = UrmaRowOwner::inspecting;
    const auto result = finish();
    EXPECT_EQ(result.state, UrmaDrainState::READY);
    EXPECT_EQ(owners[1].value, 0u);
    EXPECT_EQ(memory.writes, (std::vector<uint64_t>{address(&owners[1].value)}));
}

TEST_F(HbgUrmaShutdown, LateCqePublishesCountersInOrder) {
    post();
    memory.pending_reads = 1;
    const auto result = finish();
    EXPECT_EQ(result.state, UrmaDrainState::READY);
    EXPECT_EQ(memory.cqe_reads, 2);
    EXPECT_EQ(sq_tail, 1u);
    EXPECT_EQ(cq_tail, 1u);
    EXPECT_EQ(cq_db, 1u);
    EXPECT_EQ(sq_db, 0u);
    EXPECT_EQ(owners[1].value, 0u);
    EXPECT_EQ(
        memory.writes, (std::vector<uint64_t>{
                           address(&owners[1].verified_targets), address(&owners[1].value), address(&cq_db),
                           address(&sq_tail), address(&cq_tail), address(&owners[1].value)
                       })
    );
}

TEST_F(HbgUrmaShutdown, ResumesAfterTheCorePublishedOnlyTheSqTail) {
    post();
    sq_tail = cq_db = 1;
    owners[1].verified_targets = (uint64_t{1} << 32) | 1;
    owners[1].value = UrmaRowOwner::publishing;
    const auto result = finish();
    EXPECT_EQ(result.state, UrmaDrainState::READY);
    EXPECT_EQ(memory.cqe_reads, 0);
    EXPECT_EQ(sq_tail, 1u);
    EXPECT_EQ(cq_tail, 1u);
    EXPECT_EQ(cq_db, 1u);
    EXPECT_EQ(owners[1].value, 0u);
}

TEST_F(HbgUrmaShutdown, MismatchedPostCountersAndCqeErrorsKeepTheRowHeld) {
    workspace.sq[1].submitted_cqes = 1;
    auto result = finish();
    EXPECT_EQ(result.state, UrmaDrainState::FAILED);
    EXPECT_EQ(result.reason, UrmaDrainReason::QUEUE_COUNTERS);
    EXPECT_TRUE(memory.writes.empty());

    post();
    cqe[0][0] |= uint64_t{7} << 16;
    result = finish();
    EXPECT_EQ(result.state, UrmaDrainState::FAILED);
    EXPECT_EQ(result.reason, UrmaDrainReason::CQE_ERROR);
    EXPECT_EQ(result.cqe_error, 7);
    EXPECT_TRUE(memory.writes.empty());
}

TEST_F(HbgUrmaShutdown, UnpostedDoorbellTimesOutWithoutPublishingADifferentRequest) {
    post();
    memory.pending_reads = 3;
    const auto result = inspect_shutdown_urma(image.control, true, memory, [&] {
        return memory.cqe_reads >= 3;
    });
    EXPECT_EQ(result.state, UrmaDrainState::TIMED_OUT);
    EXPECT_EQ(result.reason, UrmaDrainReason::CQE_PENDING);
    EXPECT_EQ(result.row, 1u);
    EXPECT_TRUE(memory.writes.empty());
}

TEST_F(HbgUrmaShutdown, BudgetExpirationDuringCqScanLeavesTailsUnchanged) {
    constexpr uint32_t kDepth = 32;
    alignas(64) uint64_t entries[kDepth][8]{};
    sq_tail = cq_tail = cq_db = 2;
    sq_head = sq_tail + 17;
    auto &sq = workspace.sq[1];
    sq.depth = kDepth;
    sq.submitted_cqes = sq_head;
    auto &cq = workspace.cq[1];
    cq.buffer = address(entries);
    cq.depth = kDepth;
    for (uint32_t seq = cq_tail; seq < sq.submitted_cqes; ++seq) {
        entries[seq][0] = (uint64_t{seq} << 32) | 4;
    }

    drain_clock_reads = 0;
    const auto result =
        simpler::percounter::inspect_shutdown_urma_device_partition(image.control, true, kDrainTimeoutCycles, 1, 2);

    EXPECT_EQ(result.state, UrmaDrainState::TIMED_OUT);
    EXPECT_EQ(result.reason, UrmaDrainReason::BUDGET);
    EXPECT_EQ(result.row, 1u);
    EXPECT_EQ(result.sq_head, 19u);
    EXPECT_EQ(sq_tail, 2u);
    EXPECT_EQ(cq_tail, 2u);
    EXPECT_EQ(cq_db, 2u);
}

TEST_F(HbgUrmaShutdown, CqePrefixAccountsForAllBasicBlocksAcrossWrap) {
    sq_head = 1;
    sq_tail = UINT32_MAX;
    cq_tail = UINT32_MAX;
    cqe[3][0] = 0;
    const auto result = finish();
    EXPECT_EQ(result.state, UrmaDrainState::READY);
    EXPECT_EQ(sq_tail, 1u);
    EXPECT_EQ(cq_tail, 0u);
    EXPECT_EQ(cq_db, 0u);
}

TEST_F(HbgUrmaShutdown, AdvancedSqHeadWithZeroSubmittedCqesFailsWithoutSpinning) {
    sq_head = 1;
    workspace.sq[1].submitted_cqes = 0;
    unsigned expired_calls = 0;
    const auto result = inspect_shutdown_urma(image.control, true, memory, [&] {
        ++expired_calls;
        return false;
    });
    EXPECT_EQ(result.state, UrmaDrainState::FAILED);
    EXPECT_EQ(result.reason, UrmaDrainReason::QUEUE_COUNTERS);
    EXPECT_EQ(expired_calls, 1u);
    EXPECT_TRUE(memory.writes.empty());
}

TEST_F(HbgUrmaShutdown, ResumesPublishingAfterBothTailsMatchedTarget) {
    post();
    sq_tail = cq_tail = cq_db = 1;
    owners[1].verified_targets = (uint64_t{1} << 32) | 1;
    owners[1].value = UrmaRowOwner::publishing;
    const auto result = finish();
    EXPECT_EQ(result.state, UrmaDrainState::READY);
    EXPECT_EQ(owners[1].value, 0u);
    EXPECT_EQ(memory.writes, (std::vector<uint64_t>{address(&owners[1].value)}));
}

TEST_F(HbgUrmaShutdown, CqePrefixMismatchFailsAndKeepsRowHeld) {
    post();
    cqe[0][0] = uint64_t{1} << 32 | 4;  // entry_idx=1 gives bb step=2 vs target_bb=1
    const auto result = finish();
    EXPECT_EQ(result.state, UrmaDrainState::FAILED);
    EXPECT_EQ(result.reason, UrmaDrainReason::CQE_PREFIX);
    EXPECT_TRUE(memory.writes.empty());
}

TEST_F(HbgUrmaShutdown, ReportsSecondDomainIndexWhenMultiDomainFails) {
    struct TwoDomainImage {
        PercounterControl control{};
        UrmaRunBinding bindings[2]{};
    } two{};
    two.control.urma = {offsetof(TwoDomainImage, bindings), 2, 0};
    two.control.image_bytes = sizeof(two);
    two.bindings[0] = image.binding;
    two.bindings[1] = {0, sizeof(workspace), address(owners.data()), 0, 1, 2, 1};
    const auto result = inspect_shutdown_urma(two.control, true, memory, [] {
        return false;
    });
    EXPECT_EQ(result.state, UrmaDrainState::FAILED);
    EXPECT_EQ(result.reason, UrmaDrainReason::BINDING);
    EXPECT_EQ(result.domain_index, 1u);
}

TEST_F(HbgUrmaShutdown, InvalidBindingOffsetFailsWithoutReadingMemory) {
    image.control.urma.offset = sizeof(PercounterControl) - 8;
    const auto result = finish();
    EXPECT_EQ(result.state, UrmaDrainState::FAILED);
    EXPECT_EQ(result.reason, UrmaDrainReason::BINDING);
    EXPECT_EQ(memory.reads, 0u);
}

TEST(HbgUrmaShutdownParallel, PartitionedDrainRepairsDisjointRowsAndMergesEarliestFailure) {
    constexpr auto address = HbgUrmaShutdownQueueFixture::address;
    constexpr uint32_t kRanks = 8;
    constexpr uint32_t kRowsPerPeer = 4;
    constexpr uint32_t kJetties = kRanks * kRowsPerPeer;
    struct ParallelImage {
        PercounterControl control{};
        UrmaRunBinding binding{};
    } img{};
    struct ParallelWorkspace {
        DrainWorkspace info{};
        std::array<DrainSq, kJetties> sq{};
        std::array<DrainCq, kJetties> cq{};
    } ws{};
    std::array<UrmaRowOwner, kJetties> owners{};
    alignas(64) uint64_t cqes[kJetties][4][8]{};
    std::array<uint32_t, kJetties> sq_heads{};
    std::array<uint32_t, kJetties> sq_tails{};
    std::array<uint32_t, kJetties> cq_tails{};
    std::array<uint32_t, kJetties> cq_dbs{};

    img.control.urma = {offsetof(ParallelImage, binding), 1, 0};
    img.control.image_bytes = sizeof(img);
    img.binding = {address(&ws), sizeof(ws), address(owners.data()), 0, kRowsPerPeer, kRanks, 1};
    ws.info.rows_per_peer = kRowsPerPeer;
    ws.info.rank_count = kRanks;
    ws.info.sq = address(ws.sq.data());
    ws.info.scq = address(ws.cq.data());
    ws.info.jetty_count = kJetties;
    ws.info.jetties_per_core = 1;
    for (uint32_t r = 0; r < kJetties; ++r) {
        ws.sq[r].head = address(&sq_heads[r]);
        ws.sq[r].tail = address(&sq_tails[r]);
        ws.sq[r].depth = 4;
        ws.cq[r].buffer = address(cqes[r]);
        ws.cq[r].tail = address(&cq_tails[r]);
        ws.cq[r].doorbell = address(&cq_dbs[r]);
        ws.cq[r].shift = 6;
        ws.cq[r].depth = 4;
        ws.cq[r].doorbell_mode = 1;
        if (r / kRowsPerPeer != 0 && (r % 3 == 0)) {
            sq_heads[r] = 1;
            ws.sq[r].submitted_cqes = 1;
            cqes[r][0][0] = 4;
        }
    }

    QueueMemory mem;
    constexpr int32_t kParts = 5;
    std::array<UrmaDrainReport, kParts> reports{};
    for (int32_t p = 0; p < kParts; ++p) {
        reports[p] = simpler::percounter::inspect_shutdown_urma_partition(
            img.control, true, mem,
            [] {
                return false;
            },
            p, kParts
        );
        EXPECT_EQ(reports[p].state, UrmaDrainState::READY);
    }
    const auto merged_ok = simpler::percounter::merge_shutdown_urma_reports(reports.data(), kParts);
    EXPECT_EQ(merged_ok.state, UrmaDrainState::READY);
    for (uint32_t r = 0; r < kJetties; ++r) {
        if (r / kRowsPerPeer != 0 && (r % 3 == 0)) {
            EXPECT_EQ(sq_tails[r], 1u);
            EXPECT_EQ(cq_tails[r], 1u);
        }
    }

    // Inject two counter mismatches on different partitions; merge must pick the lower row.
    sq_heads[9] = 2;
    ws.sq[9].submitted_cqes = 1;
    sq_heads[27] = 2;
    ws.sq[27].submitted_cqes = 1;
    for (int32_t p = 0; p < kParts; ++p) {
        reports[p] = simpler::percounter::inspect_shutdown_urma_partition(
            img.control, true, mem,
            [] {
                return false;
            },
            p, kParts
        );
    }
    const auto merged_fail = simpler::percounter::merge_shutdown_urma_reports(reports.data(), kParts);
    EXPECT_EQ(merged_fail.state, UrmaDrainState::FAILED);
    EXPECT_EQ(merged_fail.reason, UrmaDrainReason::QUEUE_COUNTERS);
    EXPECT_EQ(merged_fail.row, 9u);
}

}  // namespace
