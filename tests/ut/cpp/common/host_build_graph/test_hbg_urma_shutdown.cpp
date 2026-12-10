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

#include <cstring>
#include <vector>

#include "aicpu/urma_shutdown_drain.h"
#include "common/host_build_graph/hbg_urma_shutdown_fixture.h"

namespace {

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
        init(43);
        memory.cqe_address = address(cqe);
    }

    UrmaDrainReport finish(bool stopped = true) {
        return inspect_shutdown_urma(image.control, stopped, memory, [] {
            return false;
        });
    }
};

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
                           address(&owners[1].verified_targets), address(&owners[1].value), address(&cq_tail),
                           address(&cq_db), address(&sq_tail), address(&owners[1].value)
                       })
    );
}

TEST_F(HbgUrmaShutdown, ResumesAfterTheCorePublishedOnlyTheCqTail) {
    post();
    cq_tail = 1;
    owners[1].verified_targets = (uint64_t{1} << 32) | 1;
    owners[1].value = UrmaRowOwner::publishing;
    const auto result = finish();
    EXPECT_EQ(result.state, UrmaDrainState::READY);
    EXPECT_EQ(memory.cqe_reads, 0);
    EXPECT_EQ(sq_tail, 1u);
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

TEST_F(HbgUrmaShutdown, ResumesPublishingAfterSqTailMatchedTarget) {
    post();
    sq_tail = 1;
    cq_tail = 1;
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
    two.control.async_run_epoch = 44;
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

}  // namespace
