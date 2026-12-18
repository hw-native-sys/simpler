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
#include <algorithm>
#include <cstring>
#include <functional>
#include <memory>
#include <vector>

#include "comm/async/backends/rdma/detail/cursor.h"
#include "comm/async/backends/rdma/detail/submission.h"
#include "orchestrator.h"
#include "scheduler/scheduler.h"

namespace {

using pto::comm::rdma::in_die::Queue;
using simpler::rdma::InDieCompletionCursor;
using simpler::rdma::InDiePollState;
using simpler::rdma::poll_in_die_completion;

struct MemoryReader {
    void write32(uint64_t address, uint32_t value) {
        std::memcpy(reinterpret_cast<void *>(address), &value, sizeof(value));
    }
    void write64(uint64_t address, uint64_t value) {
        std::memcpy(reinterpret_cast<void *>(address), &value, sizeof(value));
    }
    std::function<void(uint64_t)> after_read;
    uint32_t read32(uint64_t address) {
        uint32_t value;
        std::memcpy(&value, reinterpret_cast<const void *>(address), sizeof(value));
        if (after_read) after_read(address);
        return value;
    }
    uint64_t read64(uint64_t address) {
        uint64_t value;
        std::memcpy(&value, reinterpret_cast<const void *>(address), sizeof(value));
        return value;
    }
};

struct InDieFixture : testing::Test {
    struct Workspace {
        pto::comm::rdma::RdmaInfo info{};
        Queue queues[2]{};
        pto::comm::rdma::RdmaMemInfo memory[3]{};
    } workspace;
    std::array<std::array<uint32_t, 8>, 64> cqe{};
    alignas(128) uint32_t tail = 0;
    alignas(128) uint32_t head = 1;
    alignas(128) uint32_t sq_tail = 0;
    uint64_t doorbell = 0;
    MemoryReader reader;
    InDieCompletionCursor cursor;

    InDieFixture() {
        auto &info = workspace.info;
        info.magic = pto::comm::rdma::kRdmaWorkspaceMagic;
        info.version = pto::comm::rdma::kRdmaWorkspaceVersion;
        info.backend = pto::comm::RdmaBackend::IN_DIE;
        info.rankCount = 2;
        info.qpNum = 1;
        info.sqPtr = reinterpret_cast<uint64_t>(workspace.queues);
        info.scqPtr = info.sqPtr;
        info.memPtr = reinterpret_cast<uint64_t>(workspace.memory);
        for (auto &queue : workspace.queues) {
            queue.cq.buffer = reinterpret_cast<uint64_t>(cqe.data());
            queue.cq.tail = reinterpret_cast<uint64_t>(&tail);
            queue.cq.depth = 64;
            queue.cq.stride = 32;
            queue.cq.number = 17;
            queue.cq.doorbell = reinterpret_cast<uint64_t>(&doorbell);
            queue.sq.head = reinterpret_cast<uint64_t>(&head);
            queue.sq.tail = reinterpret_cast<uint64_t>(&sq_tail);
            queue.sq.depth = 64;
        }
    }

    auto poll(uint32_t target = 1, uint32_t queue = 1, uint64_t epoch = 7) {
        return poll_in_die_completion(
            (uint64_t(queue) << 32) | target, reinterpret_cast<uint64_t>(&workspace), epoch, cursor, reader
        );
    }
};

TEST_F(InDieFixture, PendingOwnerDoesNotCompleteTheTransfer) {
    EXPECT_EQ(poll().state, InDiePollState::Pending);
    cqe[0][0] = 0x80;
    EXPECT_EQ(poll().state, InDiePollState::Ready);
    EXPECT_EQ(tail, 1U);
    EXPECT_EQ(sq_tail, 1U);
    EXPECT_EQ(doorbell, 0x100000103000011ULL);
}

TEST_F(InDieFixture, InvalidReclaimedTailCannotProveSuccess) {
    tail = 2;
    head = 1;
    EXPECT_EQ(poll().state, InDiePollState::Failed);
}

TEST_F(InDieFixture, RealTaskCompletionRequiresBothFinAndCq) {
    DeviceArena shared_arena, runtime_arena;
    SharedMemoryHandle shared{};
    constexpr int window = 8;
    constexpr uint64_t heap_bytes = 4096;
    const auto size = SharedMemoryHandle::calculate_size(window);
    const auto offset = shared_arena.reserve(size, CHIP_ALIGN_SIZE);
    ASSERT_NE(shared_arena.commit(), nullptr);
    auto *base = shared_arena.region_ptr(offset);
    std::memset(base, 0, size);
    ASSERT_TRUE(shared.init(base, size, window, heap_bytes));
    auto orch = std::make_unique<OrchestratorState>();
    auto sched = std::make_unique<SchedulerState>();
    std::vector<char> heap(heap_bytes * CHIP_MAX_RING_DEPTH);
    int32_t windows[CHIP_MAX_RING_DEPTH];
    std::fill(std::begin(windows), std::end(windows), window);
    const auto orch_layout = OrchestratorState::reserve_layout(runtime_arena, windows, 128);
    const auto sched_layout = SchedulerState::reserve_layout(runtime_arena, 128);
    ASSERT_NE(runtime_arena.commit(), nullptr);
    ASSERT_TRUE(
        orch->init_data_from_layout(orch_layout, runtime_arena, shared.sm_base, heap.data(), heap_bytes, window)
    );
    ASSERT_TRUE(sched->init_data_from_layout(sched_layout, runtime_arena, shared.sm_base));
    sched->wire_arena_pointers(sched_layout, runtime_arena);
    orch->wire_arena_pointers(orch_layout, runtime_arena, sched.get());
    orch->begin_scope();
    for (const bool cq_first : {false, true}) {
        tail = sq_tail = 0;
        CoreTaskArgs args;
        const auto token = orch->submit_dummy_task(args).task_id();
        ASSERT_TRUE(token.is_valid());
        auto *slot = &shared.header->rings[token.ring()].get_slot_state_by_task_id(token.local_id());
        auto &waits = sched->async_wait_list;
        waits.reset_for_reuse();  // Each iteration models a fresh queue starting at sequence one.
        auto &entry = waits.entries[0];
        entry = {};
        entry.task_token = token;
        entry.slot_state = slot;
        entry.normal_done = !cq_first;
        waits.count.store(1);
        int error = SIMPLER_ERROR_NONE;
        ASSERT_TRUE(waits.append_condition_locked(
            entry, (uint64_t{1} << 32) | 1, reinterpret_cast<uint64_t>(&workspace), 0, ASYNC_ENGINE_ROCE,
            COMPLETION_TYPE_RDMA_IN_DIE_EVENT_HANDLE, error
        ));
        cqe[0][0] = cq_first ? 0x80 : 0;
        ChipTaskSlotState *released[2]{};
        int release_count = 0;
        auto check = [&] {
            return waits.poll_and_complete<false>(
                nullptr, sched.get(), released, release_count, 2
#if SIMPLER_SCHED_PROFILING
                ,
                0
#endif
            );
        };
        EXPECT_EQ(check().completed, 0);
        EXPECT_LT(slot->task_state.load(), CHIP_TASK_COMPLETED);
        EXPECT_EQ(waits.count.load(), 1);
        entry.normal_done = true;
        cqe[0][0] = 0x80;
        const auto completed = check();
        EXPECT_EQ(completed.error_code, SIMPLER_ERROR_NONE);
        EXPECT_EQ(completed.completed, 1);
        EXPECT_GE(slot->task_state.load(), CHIP_TASK_COMPLETED);
        EXPECT_EQ(waits.count.load(), 0);
        EXPECT_EQ(release_count, 1);
        EXPECT_EQ(released[0], slot);
        EXPECT_EQ(tail, 1U);
    }
    orch->destroy();
    sched->destroy();
}

TEST_F(InDieFixture, ErrorBeforeTheTargetIsNotHiddenByLastSuccessfulCqe) {
    head = 2;
    cqe[0][0] = 0x780;
    cqe[1][0] = 0x80;
    auto result = poll(2);
    EXPECT_EQ(result.state, InDiePollState::Failed);
    EXPECT_EQ(result.error, 7U);
    cqe[0][0] = 0x80;
    EXPECT_EQ(poll(2).error, 7U);
}

TEST_F(InDieFixture, ReclaimedPrefixWinsOverARecycledCqe) {
    tail = 1;
    cqe[0][0] = 0x980;
    EXPECT_EQ(poll().state, InDiePollState::Ready);
}

TEST_F(InDieFixture, FailureDoesNotReclaimTheFailedSlot) {
    cqe[0][0] = 0x980;
    EXPECT_EQ(poll().state, InDiePollState::Failed);
    EXPECT_EQ(tail, 0U);
    EXPECT_EQ(sq_tail, 0U);
    EXPECT_EQ(doorbell, 0U);
}

TEST_F(InDieFixture, OwnerPolarityChangesAtTheRingBoundary) {
    tail = 64;
    head = 65;
    cqe[0][0] = 0x80;
    EXPECT_EQ(poll(65).state, InDiePollState::Pending);
    cqe[0][0] = 0;
    EXPECT_EQ(poll(65).state, InDiePollState::Ready);
}

TEST_F(InDieFixture, EachPollHasABoundedScanBudget) {
    head = 40;
    for (auto &entry : cqe)
        entry[0] = 0x80;
    EXPECT_EQ(poll(40).state, InDiePollState::Pending);
    EXPECT_EQ(cursor.prefix, 32U);
    EXPECT_EQ(poll(40).state, InDiePollState::Ready);
    EXPECT_EQ(tail, 40U);
}

TEST_F(InDieFixture, QueueFailureDoesNotInvalidateEarlierProvenSuccess) {
    head = 2;
    cqe[0][0] = 0x80;
    workspace.queues[1].error = 12;
    EXPECT_EQ(poll().state, InDiePollState::Ready);
    EXPECT_EQ(poll(2).state, InDiePollState::Failed);
    EXPECT_EQ(poll().state, InDiePollState::Ready);
}

TEST_F(InDieFixture, ANewOwnerEpochCannotReuseAnOldSuccessCursor) {
    cqe[0][0] = 0x80;
    EXPECT_EQ(poll().state, InDiePollState::Ready);
    tail = sq_tail = 0;
    cqe[0][0] = 0;
    EXPECT_EQ(poll(1, 1, 8).state, InDiePollState::Pending);
}

TEST_F(InDieFixture, SequentialTasksReuseTheVerifiedQueuePrefix) {
    simpler::rdma::InDieCompletionCache cache;
    std::vector<std::array<uint32_t, 8>> entries(8192);
    for (auto &entry : entries)
        entry[0] = 0x80;
    workspace.queues[1].cq.buffer = reinterpret_cast<uint64_t>(entries.data());
    workspace.queues[1].cq.depth = 8192;
    uint32_t reads = 0;
    reader.after_read = [&](uint64_t address) {
        const auto first = reinterpret_cast<uint64_t>(entries.data());
        if (address >= first && address < first + entries.size() * 32) ++reads;
    };
    for (uint32_t target = 1; target <= 4096; ++target) {
        head = target;
        auto &progress = cache.cursor_for(reinterpret_cast<uint64_t>(&workspace), 1, 7);
        ASSERT_EQ(
            poll_in_die_completion(
                (uint64_t{1} << 32) | target, reinterpret_cast<uint64_t>(&workspace), 7, progress, reader
            )
                .state,
            InDiePollState::Ready
        );
    }
    EXPECT_EQ(reads, 4096U);
    EXPECT_EQ(tail, 4096U);
    cache.reset();
    tail = sq_tail = 0;
    entries[0][0] = 0;
    auto &fresh = cache.cursor_for(reinterpret_cast<uint64_t>(&workspace), 1, 8);
    EXPECT_EQ(
        poll_in_die_completion((uint64_t{1} << 32) | 1, reinterpret_cast<uint64_t>(&workspace), 8, fresh, reader).state,
        InDiePollState::Pending
    );
}

TEST_F(InDieFixture, SharedProgressNeverCrossesWorkspaceEpochOrQueue) {
    simpler::rdma::InDieCompletionCache cache;
    const auto address = reinterpret_cast<uint64_t>(&workspace);
    cache.cursor_for(address, 1, 7).prefix = 10;
    EXPECT_EQ(cache.cursor_for(address, 1, 7).prefix, 10U);
    EXPECT_EQ(cache.cursor_for(address, 0, 7).prefix, 0U);
    EXPECT_EQ(cache.cursor_for(address + 128, 1, 7).prefix, 0U);
    EXPECT_EQ(cache.cursor_for(address, 1, 8).prefix, 0U);
}

TEST_F(InDieFixture, WaitListKeepsProgressAfterRetirementAndClearsItAtRunBoundary) {
    auto waits = std::make_unique<AsyncWaitList>();
    AsyncWaitEntry entry;
    int error = SIMPLER_ERROR_NONE;
    auto append = [&](uint32_t target) -> CompletionCondition & {
        entry = {};
        EXPECT_TRUE(waits->append_condition_locked(
            entry, (uint64_t{1} << 32) | target, reinterpret_cast<uint64_t>(&workspace), 0, ASYNC_ENGINE_ROCE,
            COMPLETION_TYPE_RDMA_IN_DIE_EVENT_HANDLE, error
        ));
        return entry.conditions[0];
    };
    cqe[0][0] = 0x80;
    auto &first = append(1);
    ASSERT_EQ(first.test().state, CompletionPollState::READY);
    first.retire();
    head = 2;
    cqe[0][0] = 0x780;  // A verified prefix must not be re-read by the next task.
    cqe[1][0] = 0x80;
    EXPECT_EQ(append(2).test().state, CompletionPollState::READY);
    waits->reset_for_reuse();
    tail = sq_tail = 0;
    head = 1;
    cqe[0][0] = 0;
    EXPECT_EQ(append(1).test().state, CompletionPollState::PENDING);
}

TEST_F(InDieFixture, InvalidLayoutAndErrorHandlesFailClosed) {
    EXPECT_EQ(poll(0).state, InDiePollState::Failed);
    EXPECT_EQ(poll(1, UINT32_MAX).state, InDiePollState::Failed);
    EXPECT_EQ(poll(1, 2).state, InDiePollState::Failed);
    workspace.info.version = 2;
    EXPECT_EQ(poll().state, InDiePollState::Failed);
}

TEST_F(InDieFixture, SuccessfulPrefixIsReclaimedBeforeTheFirstFailure) {
    head = 3;
    cqe[0][0] = 0x80;
    cqe[1][0] = 0x380;
    cqe[2][0] = 0x80;
    EXPECT_EQ(poll(3).state, InDiePollState::Failed);
    EXPECT_EQ(tail, 1U);
    EXPECT_EQ(sq_tail, 1U);
    EXPECT_EQ(poll(1).state, InDiePollState::Ready);
    cursor = {};
    EXPECT_EQ(poll(2).state, InDiePollState::Failed);
    EXPECT_EQ(tail, 1U);
}

TEST_F(InDieFixture, InvalidCounterAlignmentFailsBeforeReclamation) {
    workspace.queues[1].sq.tail = reinterpret_cast<uint64_t>(&head) + 1;
    EXPECT_EQ(poll().state, InDiePollState::Failed);
    EXPECT_EQ(doorbell, 0U);
}

TEST_F(InDieFixture, FullQueueIsUnsubmittedUntilTheAicpuReclaimsIt) {
    using simpler::rdma::InDieSubmitState;
    auto &queue = workspace.queues[1];
    queue.sq.depth = queue.cq.depth = 2;
    uint32_t staged = UINT32_MAX, published = 0;
    bool locked = false;
    struct Producer {
        MemoryReader &memory;
        uint32_t &staged;
        uint32_t &published;
        bool &locked;
        bool lock() {
            locked = true;
            return true;
        }
        void unlock() { locked = false; }
        uint32_t read32(uint64_t address) { return memory.read32(address); }
        uint32_t queue_error() { return 0; }
        void stage(uint32_t value) {
            EXPECT_TRUE(locked);
            staged = value;
        }
        void publish(uint32_t value) {
            EXPECT_TRUE(locked);
            published = value;
        }
    } producer{reader, staged, published, locked};
    cqe[0][0] = 0x80;
    EXPECT_EQ(simpler::rdma::try_submit_in_die(queue, producer).state, InDieSubmitState::NotSubmitted);
    EXPECT_EQ(staged, UINT32_MAX);
    EXPECT_EQ(published, 0U);
    EXPECT_EQ(tail, 0U);
    EXPECT_EQ(doorbell, 0U);
    EXPECT_FALSE(locked);
    tail = 1;  // CQ credit alone cannot override a still-full SQ.
    EXPECT_EQ(simpler::rdma::try_submit_in_die(queue, producer).state, InDieSubmitState::NotSubmitted);
    EXPECT_EQ(staged, UINT32_MAX);
    EXPECT_EQ(doorbell, 0U);
    tail = 0;
    ASSERT_EQ(poll(1).state, InDiePollState::Ready);
    const auto accepted = simpler::rdma::try_submit_in_die(queue, producer);
    EXPECT_EQ(accepted.state, InDieSubmitState::Submitted);
    EXPECT_EQ(accepted.target, 2U);
    EXPECT_EQ(staged, 1U);
    EXPECT_EQ(published, 2U);
    EXPECT_EQ(tail, 1U);
    EXPECT_FALSE(locked);
}

TEST(InDieCompletion, NullWorkspaceIsRejectedBeforeReadingMemory) {
    MemoryReader reader;
    InDieCompletionCursor cursor;
    EXPECT_EQ(poll_in_die_completion(1, 0, 0, cursor, reader).state, InDiePollState::Failed);
}

struct DispatchEnv {
    InDieCompletionCursor cursor{};
    MemoryReader &reader;
    uint64_t epoch{7};
    bool retired{false};

    InDieCompletionCursor &in_die_cursor() { return cursor; }
    uint64_t in_die_epoch() const { return epoch; }
    MemoryReader &in_die_device() { return reader; }
    void in_die_retire() {
        cursor = {};
        retired = true;
    }
};

TEST_F(InDieFixture, DispatcherPollsPendingReadyAndFailed) {
    using simpler::comm::async::Backend;
    using simpler::comm::async::CompletionPollState;
    using simpler::comm::async::CompletionType;
    using simpler::comm::async::make_token;
    simpler::comm::async::HostAtomicIo io;
    DispatchEnv env{cursor, reader, 7, false};
    auto token = make_token(
        Backend::RDMA_IN_DIE, CompletionType::RDMA_IN_DIE_EVENT_HANDLE, (uint64_t{1} << 32) | 1, 0,
        reinterpret_cast<uint64_t>(&workspace)
    );
    EXPECT_EQ(simpler::comm::async::poll_completion(token, io, env).state, CompletionPollState::PENDING);
    cqe[0][0] = 0x80;
    EXPECT_EQ(simpler::comm::async::poll_completion(token, io, env).state, CompletionPollState::READY);

    DispatchEnv failed{cursor, reader, 7, false};
    failed.cursor = {};
    tail = 2;
    head = 1;
    const auto failed_poll = simpler::comm::async::poll_completion(token, io, failed);
    EXPECT_EQ(failed_poll.state, CompletionPollState::FAILED);
    EXPECT_EQ(failed_poll.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
}

TEST_F(InDieFixture, DispatcherRejectsEngineAndExpectedValue) {
    using simpler::comm::async::Backend;
    using simpler::comm::async::CompletionPollState;
    using simpler::comm::async::CompletionType;
    using simpler::comm::async::make_token;
    simpler::comm::async::HostAtomicIo io;
    DispatchEnv env{cursor, reader, 7, false};
    auto token = make_token(
        Backend::RDMA_IN_DIE, CompletionType::RDMA_IN_DIE_EVENT_HANDLE, (uint64_t{1} << 32) | 1, 0,
        reinterpret_cast<uint64_t>(&workspace)
    );
    token.engine = 0;
    const auto wrong_engine = simpler::comm::async::poll_completion(token, io, env);
    EXPECT_EQ(wrong_engine.state, CompletionPollState::FAILED);
    EXPECT_EQ(wrong_engine.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    EXPECT_EQ(env.cursor.depth, 0u);

    token.engine = simpler::comm::async::engine_id(Backend::RDMA_IN_DIE);
    token.expected_value = 1;
    const auto wrong_expected = simpler::comm::async::poll_completion(token, io, env);
    EXPECT_EQ(wrong_expected.state, CompletionPollState::FAILED);
    EXPECT_EQ(wrong_expected.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    EXPECT_EQ(env.cursor.depth, 0u);
}

TEST_F(InDieFixture, DispatcherRetireClearsThePrivateCursor) {
    DispatchEnv env{cursor, reader, 7, false};
    env.cursor.prefix = 9;
    env.cursor.depth = 64;
    env.cursor.workspace = 3;
    auto token = simpler::comm::async::make_token(
        simpler::comm::async::Backend::RDMA_IN_DIE, simpler::comm::async::CompletionType::RDMA_IN_DIE_EVENT_HANDLE, 1,
        0, 2
    );
    simpler::comm::async::HostAtomicIo io;
    (void)io;
    simpler::comm::async::retire_completion(token, env);
    EXPECT_TRUE(env.retired);
    EXPECT_EQ(env.cursor.prefix, 0u);
    EXPECT_EQ(env.cursor.depth, 0u);
    EXPECT_EQ(env.cursor.workspace, 0u);
}

TEST_F(InDieFixture, RejectedSubmissionsCannotPublishOrReclaim) {
    using simpler::rdma::InDieSubmitState;
    for (const int scenario : {0, 1, 2}) {
        struct Producer {
            MemoryReader &memory;
            int scenario;
            bool staged = false, published = false, unlocked = false;
            bool lock() { return scenario != 0; }
            void unlock() { unlocked = true; }
            uint32_t read32(uint64_t address) { return memory.read32(address); }
            uint32_t queue_error() { return scenario == 1 ? 3 : 0; }
            void stage(uint32_t) { staged = true; }
            void publish(uint32_t) { published = true; }
        } producer{reader, scenario};
        head = scenario == 2 ? UINT32_MAX : 1;
        const auto result = simpler::rdma::try_submit_in_die(workspace.queues[1], producer);
        EXPECT_EQ(result.state, scenario == 0 ? InDieSubmitState::NotSubmitted : InDieSubmitState::Failed);
        EXPECT_EQ(result.target, 0U);
        EXPECT_FALSE(producer.staged);
        EXPECT_FALSE(producer.published);
        EXPECT_EQ(producer.unlocked, scenario != 0);
        EXPECT_EQ(tail, 0U);
        EXPECT_EQ(sq_tail, 0U);
        EXPECT_EQ(doorbell, 0U);
    }
}

static_assert(
    sizeof(simpler::rdma::InDieCompletionCache) ==
    simpler::rdma::InDieCompletionCache::kCapacity * sizeof(simpler::rdma::InDieCompletionCursor) + sizeof(uint64_t)
);

TEST_F(InDieFixture, CompletionCacheResetOnEmptyCacheIsNoop) {
    simpler::rdma::InDieCompletionCache cache;
    cache.reset();
    EXPECT_EQ(cache.next, 0U);
    EXPECT_EQ(cache.count, 0U);

    auto &c = cache.cursor_for(0x1000, 1, 7);
    c.depth = 32;
    EXPECT_EQ(cache.next, 1U);
    EXPECT_EQ(cache.count, 1U);
    EXPECT_EQ(&cache.cursor_for(0x1000, 1, 7), &cache.cursors[0]);
    EXPECT_EQ(cache.next, 1U);
    EXPECT_EQ(cache.count, 1U);
}

TEST_F(InDieFixture, CompletionCachePartialFillResetAndPostResetReuse) {
    simpler::rdma::InDieCompletionCache cache;
    for (uint64_t i = 1; i <= 5; ++i) {
        auto &c = cache.cursor_for(0x2000, static_cast<uint32_t>(i), 10 + i);
        c.depth = static_cast<uint32_t>(i * 4);
    }
    EXPECT_EQ(cache.next, 5U);
    EXPECT_EQ(cache.count, 5U);

    // Place a sentinel beyond high-water to verify bounded scan/reset stays within [0, next).
    cache.cursors[10].workspace = 0xDEAD;
    cache.cursors[10].queue_index = 9;
    cache.cursors[10].owner_epoch = 99;
    EXPECT_EQ(cache.cursor_for(0x2000, 1, 11).depth, 4U);

    cache.reset();
    EXPECT_EQ(cache.next, 0U);
    EXPECT_EQ(cache.count, 0U);
    for (size_t i = 0; i < 5; ++i) {
        EXPECT_EQ(cache.cursors[i].workspace, 0U);
        EXPECT_EQ(cache.cursors[i].depth, 0U);
    }
    EXPECT_EQ(cache.cursors[10].workspace, 0xDEADU);

    auto &reused = cache.cursor_for(0x2000, 1, 11);
    EXPECT_EQ(&reused, &cache.cursors[0]);
    EXPECT_EQ(reused.depth, 0U);
    EXPECT_EQ(cache.count, 1U);
    EXPECT_EQ(cache.next, 1U);
}

TEST_F(InDieFixture, CompletionCacheWraparoundAndFullReset) {
    simpler::rdma::InDieCompletionCache cache;
    const size_t cap = simpler::rdma::InDieCompletionCache::kCapacity;
    for (size_t i = 0; i < cap; ++i) {
        auto &c = cache.cursor_for(0x3000, static_cast<uint32_t>(i), i + 1);
        c.depth = static_cast<uint32_t>(100 + i);
    }
    EXPECT_EQ(cache.next, 0U);
    EXPECT_EQ(cache.count, cap);
    EXPECT_EQ(cache.cursor_for(0x3000, 0, 1).depth, 100U);
    EXPECT_EQ(
        cache.cursor_for(0x3000, static_cast<uint32_t>(cap - 1), cap).depth, static_cast<uint32_t>(100 + cap - 1)
    );

    // Distinct entry after full fill overwrites slot 0 and advances next to 1.
    auto &evicted = cache.cursor_for(0x4000, 0, 999);
    EXPECT_EQ(&evicted, &cache.cursors[0]);
    EXPECT_EQ(evicted.depth, 0U);
    for (size_t i = 1; i <= cap; ++i) {
        auto &slot = cache.cursor_for(0x4000, static_cast<uint32_t>(i), 999);
        EXPECT_EQ(&slot, &cache.cursors[i % cap]);
        EXPECT_EQ(cache.count, cap);
    }
    EXPECT_EQ(&cache.cursor_for(0x4000, 1, 999), &cache.cursors[1]);
    EXPECT_EQ(cache.next, 1U);
    EXPECT_EQ(cache.count, cap);

    cache.reset();
    EXPECT_EQ(cache.next, 0U);
    EXPECT_EQ(cache.count, 0U);
    for (size_t i = 0; i < cap; ++i) {
        EXPECT_EQ(cache.cursors[i].workspace, 0U);
        EXPECT_EQ(cache.cursors[i].owner_epoch, 0U);
        EXPECT_EQ(cache.cursors[i].depth, 0U);
    }

    auto &fresh = cache.cursor_for(0x4000, 0, 999);
    EXPECT_EQ(&fresh, &cache.cursors[0]);
    EXPECT_EQ(cache.next, 1U);
    EXPECT_EQ(cache.count, 1U);
}

}  // namespace
