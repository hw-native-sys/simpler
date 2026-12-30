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

#include "inner_kernel.h"
#include "runtime_types.h"
#include "scheduler/profiling_record.h"

namespace simpler::percounter {
namespace {
template <>
struct ProfileCompilation<> {
    static constexpr bool enabled = true;
};
}  // namespace
}  // namespace simpler::percounter

#include "lane_loop.h"
#include "../urma_queue_fixture.h"

#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <vector>

void exercise_unprofiled_memory_helpers();
CompletionPollResult poll_unprofiled_urma(const CompletionToken &token, const UrmaRunBinding &domain);

namespace {
using namespace simpler::percounter;

struct Observation {
    std::array<uint64_t, 256> words{};
    PercounterProfileBuffer header{};
    PercounterScalarTrace trace{};
    PercounterScalarBinding binding;

    Observation() {
        trace.records = words.data();
        trace.buffer = &header;
        trace.window_start = percounter_scalar_clock();
        binding.attach(&trace);
    }

    std::vector<ProfilePhase> phases() const {
        std::vector<ProfilePhase> result;
        uint32_t cursor = 0;
        while (cursor < trace.storage_words) {
            SchedulerScalarRecord record{};
            EXPECT_TRUE(
                percounter_decode_scalar_storage(words.data(), trace.storage_words, cursor, trace.window_start, record)
            );
            result.push_back(static_cast<ProfilePhase>(record.kind & 0xffffU));
        }
        return result;
    }
};

TEST(PercounterScalarMemory, ProfiledCounterReadsKeepTheirTranslationUnitPolicy) {
    Observation observation;
    exercise_unprofiled_memory_helpers();
    EXPECT_TRUE(observation.phases().empty());
    uint32_t value = 7;
    uint32_t (*volatile read)(volatile uint32_t &, int) = &percounter_gm_read;
    EXPECT_EQ(read(value, __ATOMIC_ACQUIRE), 7);
    const CompletionToken token{
        reinterpret_cast<uint64_t>(&value), 7, COMPLETION_ENGINE_SDMA, COMPLETION_TYPE_COUNTER, 0
    };
    CompletionPollResult (*volatile poll)(const CompletionToken &) = &percounter_poll_valid_completion;
    EXPECT_EQ(poll(token).state, CompletionPollState::READY);
    EXPECT_EQ(observation.phases(), (std::vector{ProfilePhase::BypassLoad, ProfilePhase::BypassLoad}));
}

TEST(PercounterScalarMemory, SimulatedSynchronizationTokensRetainEveryAccess) {
    Observation observation;
    uint32_t token = 0;
    percounter_ssbuf_store_release(&token, 11);
    EXPECT_EQ(percounter_ssbuf_load_acquire(&token), 11);
    EXPECT_EQ(observation.phases(), (std::vector{ProfilePhase::SsbufStore, ProfilePhase::SsbufLoad}));
}

TEST(PercounterScalarMemory, UrmaPollingKeepsTheCallersTracePolicy) {
    simpler::test::UrmaQueueFixture queues;
    UrmaRowOwner owners[simpler::test::kRows]{};
    const UrmaRunBinding domain{queues.addr(),           queues.workspace_size(), reinterpret_cast<uint64_t>(owners), 1,
                                queues.info.rowsPerPeer, queues.info.rankCount,   queues.info.jettiesPerCore};
    Observation observation;
    queues.set_cqe(0, 0, true);
    CompletionToken token{1, 1, COMPLETION_ENGINE_URMA, COMPLETION_TYPE_URMA_EVENT_HANDLE, queues.addr()};
    ASSERT_EQ(poll_unprofiled_urma(token, domain).state, CompletionPollState::READY);
    EXPECT_TRUE(observation.phases().empty());

    queues.set_cqe(0, 1, true);
    token.addr = token.expected_value = 2;
    ASSERT_EQ(poll_urma(token, domain, 1).state, CompletionPollState::READY);
    EXPECT_EQ(owners[0].verified_targets, (uint64_t{2} << 32) | 2);
    const auto phases = observation.phases();
    EXPECT_GT(std::count(phases.begin(), phases.end(), ProfilePhase::BypassLoad), 0);
    EXPECT_GT(std::count(phases.begin(), phases.end(), ProfilePhase::AtomicStoreIssue), 0);
}

struct UrmaTargetTrace : testing::Test {
    simpler::test::UrmaQueueFixture queues;
    UrmaRowOwner owners[simpler::test::kRows]{};
    struct Image {
        PercounterControl control;
        UrmaRunBinding domain;
    } image{};
    LaneConfig cfg{};
    PercounterCounter counter{};
    PercounterAsyncCompletion group{};
    alignas(32) uint32_t done = 0;

    UrmaTargetTrace() {
        image.domain = {queues.addr(), queues.workspace_size(), reinterpret_cast<uint64_t>(owners), 1, 4, 2, 2};
        image.control.urma = {offsetof(Image, domain), 1, 0};
        image.control.image_bytes = sizeof(image);
        cfg.control = &image.control;
        cfg.counters = &counter;
        cfg.async_completions = &group;
        cfg.async_completion_capacity = 1;
        group.calendar_defer_owner = percounter_calendar_owner_id(cfg);
        group.urma_sender_plus_one = 1;
        group.completion_add_cmd = percounter_soc_sram_add_address(reinterpret_cast<uint64_t>(&done));
    }
};

TEST_F(UrmaTargetTrace, InterleavedRowsObserveEachEntryLineOnce) {
    group.pending_mask = 15;
    for (uint32_t i = 0; i < 4; ++i) {
        const uint32_t row = i % 2;
        const uint32_t seq = i / 2;
        group.entries[i] = {
            (uint64_t{row} << 32) | (seq + 1),
            queues.addr(),
            seq + 1,
            COMPLETION_ENGINE_URMA,
            COMPLETION_TYPE_URMA_EVENT_HANDLE,
            0
        };
        queues.set_cqe(row, seq, true);
    }
    uint64_t ref = 1;
    Observation observation;
    ASSERT_TRUE(percounter_calendar_service_defer(cfg, 0, &ref));
    const auto phases = observation.phases();
    EXPECT_EQ(std::count(phases.begin(), phases.end(), ProfilePhase::DcciSingle), 2);
    EXPECT_EQ(std::count(phases.begin(), phases.end(), ProfilePhase::AtomicCas), 4);
    EXPECT_EQ(queues.cq_tail[0], 2U);
    EXPECT_EQ(queues.cq_tail[1], 2U);
    EXPECT_EQ(done, 1U);
}

TEST_F(UrmaTargetTrace, SameRowTargetsShareOneClaimAndPublishOneVerifiedPrefix) {
    group.pending_mask = 7;
    for (uint32_t i = 0; i < 3; ++i) {
        group.entries[i] = {i + 1, queues.addr(), i + 1, COMPLETION_ENGINE_URMA, COMPLETION_TYPE_URMA_EVENT_HANDLE, 0};
        queues.set_cqe(0, i, i < 2);
    }

    uint64_t ref = 1;
    CalendarUrmaFastPoll fast{};
    Observation observation;
    ASSERT_TRUE(percounter_calendar_service_defer(cfg, 0, &ref, &fast));
    const auto phases = observation.phases();
    EXPECT_EQ(std::count(phases.begin(), phases.end(), ProfilePhase::AtomicCas), 1);
    EXPECT_EQ(std::count(phases.begin(), phases.end(), ProfilePhase::BypassStoreIssue), 3);
    EXPECT_EQ(queues.cq_tail[0], 2U);
    EXPECT_EQ(queues.sq_tail[0], 2U);
    EXPECT_EQ(queues.cq_doorbell[0], 2U);
    EXPECT_EQ(owners[0].verified_targets, (uint64_t{2} << 32) | 2);
    EXPECT_EQ(owners[0].value, 0U);
    EXPECT_EQ(group.pending_mask, 4U);
    EXPECT_EQ(done, 0U);
    ASSERT_EQ(fast.ref, 1U);
    EXPECT_EQ(fast.urma.target_cqe, 3U);
    queues.set_cqe(0, 2, true);
    ref = 1;
    ASSERT_TRUE(percounter_calendar_service_defer(cfg, 0, &ref, &fast));
    EXPECT_EQ(queues.cq_tail[0], 3U);
    EXPECT_EQ(done, 1U);
}

TEST(PercounterScalarMemory, PacketOwnsOuterSlotsWhileGraphBodyUsesList) {
    PercounterControl control{};
    PercounterCounter counters[2]{};
    CalendarCounterInput input{};
    LaneConfig cfg{};
    cfg.control = &control;
    cfg.counters = counters;
    control.table_task_count = 1;
    counters[0].calendar_slot_base = 5;
    EXPECT_EQ(percounter_defer_slot_base(cfg, 0), 5u);
    input.calendar_slot_base = 7;
    control.packet_counter_inputs = reinterpret_cast<uint64_t>(&input);
    EXPECT_EQ(percounter_defer_slot_base(cfg, 0), 7u);
    EXPECT_EQ(percounter_defer_slot_base(cfg, 1), 0u);
}

TEST(PercounterScalarMemory, BitmapSnapshotOrdersSlotReadsOncePerSweep) {
    PercounterControl control{};
    PercounterCounter counter{};
    PercounterAsyncCompletion groups[2]{};
    LaneConfig cfg{};
    cfg.control = &control;
    cfg.counters = &counter;
    cfg.async_completions = groups;
    cfg.async_completion_capacity = 2;
    control.async_slot_rows = 2;
    counter.calendar_slot_base = 1;
    counter.calendar_defer_head = 3;
    groups[0].calendar_defer_owner = groups[1].calendar_defer_owner = UINT64_MAX;
    uint64_t cursor = 0;
    Observation observation;
    ASSERT_TRUE(percounter_calendar_service_defer(cfg, 0, &cursor));
    ASSERT_EQ(cursor, 2U);
    ASSERT_TRUE(percounter_calendar_service_defer(cfg, 0, &cursor));
    ASSERT_EQ(cursor, 0U);
    ASSERT_TRUE(percounter_calendar_service_defer(cfg, 0, &cursor));
    const auto load = ProfilePhase::BypassLoad;
    const auto fence = ProfilePhase::DsbAll;
    EXPECT_EQ(observation.phases(), (std::vector{load, fence, load, load, load, fence, load}));
}

TEST(PercounterScalarMemory, IdlePollPrecedesLocalRetirementAndObservesExit) {
    using Event = PercounterTaskEventKind;
    for (bool ready : {false, true}) {
        SCOPED_TRACE(ready);
        struct Image {
            PercounterControl control;
            UrmaRunBinding binding;
        } image{};
        struct Program {
            CalendarHeader header;
            CalendarExecutionRow row;
            CalendarDispatch dispatch;
            CalendarExecutionExtra extra;
        } program{};
        simpler::test::UrmaQueueFixture queues;
        UrmaRowOwner owners[simpler::test::kRows]{};
        image.binding = {queues.addr(), queues.workspace_size(), reinterpret_cast<uint64_t>(owners), 0, 4, 2, 2};
        image.control.urma = {offsetof(Image, binding), 1, URMA_RUN_BINDING_EXCLUSIVE_ROWS};
        image.control.image_bytes = sizeof(image);
        queues.sq_head[4] = queues.sq[4].submittedWqeCount = 1;
        queues.set_cqe(4, 0, ready);
        alignas(32) uint32_t done = 0;
        PercounterCounter counter{};
        counter.completion_notify_address = reinterpret_cast<uint64_t>(&done);
        counter.calendar_defer_bit = 1U << 24;
        PercounterSsbufRegion cluster{};
        PercounterAsyncCompletion group{};
        DeferredCompletionEntry entry{};
        std::array<PercounterTaskEvent, 16> events{};
        LaneConfig cfg{};
        std::remove_pointer_t<decltype(cfg.async_group)> scratch{};
        alignas(32) uint32_t lifecycle = ready ? 0 : AICORE_LIFECYCLE_EXIT_BIT;
        cfg.lifecycle_notify = &lifecycle;
        cfg.cluster_lane = 1;
        cfg.bind_ssbuf(&cluster);
        cfg.control = &image.control;
        cfg.counters = &counter;
        cfg.task_count = 1;
        cfg.async_group = &scratch;
        cfg.async_entries = &entry;
        cfg.async_completions = &group;
        cfg.async_completion_capacity = 1;
        cfg.urma_sender_plus_one = 1;
        cfg.task_events = events.data();
        cfg.task_event_capacity = events.size();
        cfg.profile_level = 3;

        DispatchPayload payload{};
        payload.args[0] = reinterpret_cast<uint64_t>(&cfg);
        payload.args[1] = queues.addr();
        const PercounterKernelFunc send = [](int64_t *args) {
            auto &lane = *reinterpret_cast<LaneConfig *>(args[0]);
            *lane.async_entries = {(uint64_t{4} << 32) | 1, static_cast<uint64_t>(args[1]),    1,
                                   COMPLETION_ENGINE_URMA,  COMPLETION_TYPE_URMA_EVENT_HANDLE, 0};
            lane.async_group->count = 1;
            percounter_ssbuf_store_field(&lane.lane_context->async_touched, uint32_t{1});
        };
        program.row.block_count = 1;
        program.row.dispatch_and_barriers = offsetof(Program, dispatch);
        program.dispatch.kernel_entry = reinterpret_cast<uint64_t>(send);
        program.dispatch.args_address = reinterpret_cast<uint64_t>(&payload);
        program.dispatch.done_add_cmd = percounter_soc_sram_add_address(counter.completion_notify_address);
        program.dispatch.extra_offset = offsetof(Program, extra);
        program.extra.may_defer = CALENDAR_MAY_DEFER | CALENDAR_MAY_DEFER_EXCLUSIVE_URMA_ROW;
        CalendarLane lane{};
        lane.rows_offset = offsetof(Program, row);
        lane.row_count = lane.business_end = 1;
        CalendarSyncState boundaries{};
        Observation observation;
        cfg.scalar = &observation.trace;
        // Record the pending loop at the function level, without a record per load.
        if (!ready) observation.binding.attach(nullptr);
        const bool finished = percounter_calendar_execute_lane<true, true>(
            cfg, reinterpret_cast<const uint8_t *>(&program), sizeof(program), lane, boundaries
        );
        ASSERT_EQ(finished, ready);
        EXPECT_EQ(scratch.count, 0U);
        EXPECT_EQ(image.control.async_registered, 1U);
        EXPECT_EQ(image.control.async_settled, ready ? 1U : 0U);
        EXPECT_EQ(done, ready ? 1U : 0U);
        EXPECT_EQ(owners[4].exclusive_span, 0U);
        EXPECT_EQ(observation.trace.poll_loops, ready ? 0U : CALENDAR_EXIT_POLL_INTERVAL);
        const auto phases = observation.phases();
        EXPECT_EQ(std::count(phases.begin(), phases.end(), ProfilePhase::AsyncPoll), 1);
        ASSERT_EQ(cfg.task_event_dropped, 0U);
        const auto event = [&](Event kind) {
            return std::find_if(events.begin(), events.begin() + cfg.task_event_count, [=](const auto &e) {
                return e.kind == kind;
            });
        };
        const auto retired = event(Event::LocalRetired);
        const auto issued = event(Event::CompletionIssue);
        const auto end = events.begin() + cfg.task_event_count;
        EXPECT_EQ(event(Event::DeferRegistered), end);
        if (!ready) {
            EXPECT_EQ(issued, end);
            EXPECT_EQ(retired, end);
            continue;
        }
        ASSERT_NE(issued, end);
        ASSERT_NE(retired, end);
        EXPECT_LT(issued, retired);
        const auto seal = std::find(phases.begin(), phases.end(), ProfilePhase::AsyncSeal);
        ASSERT_NE(seal, phases.end());
        const auto flush = std::find(phases.begin(), seal, ProfilePhase::DcciSingle);
        ASSERT_NE(flush, seal);
        EXPECT_NE(std::find(flush, seal, ProfilePhase::DsbAll), seal);
        const auto poll = std::find(seal, phases.end(), ProfilePhase::AsyncPoll);
        ASSERT_NE(poll, phases.end());
        EXPECT_NE(std::find(seal, poll, ProfilePhase::BypassLoad), poll);
        EXPECT_EQ(std::count(seal, poll, ProfilePhase::DcciSingle), 0);
    }
}

TEST(PercounterScalarMemory, ExclusiveScanKeepsTheProbeAcrossFirstReadyAndBusyPeers) {
    simpler::test::UrmaQueueFixture queues;
    UrmaRowOwner owners[simpler::test::kRows]{};
    struct Image {
        PercounterControl control;
        UrmaRunBinding domain;
    } image{};
    image.domain = {queues.addr(), queues.workspace_size(), reinterpret_cast<uint64_t>(owners), 1, 4, 2, 2};
    image.control.urma = {offsetof(Image, domain), 1, URMA_RUN_BINDING_EXCLUSIVE_ROWS};
    image.control.image_bytes = sizeof(image);
    LaneConfig cfg{};
    cfg.control = &image.control;
    PercounterCounter counter{};
    cfg.counters = &counter;
    PercounterAsyncCompletion groups[3]{};
    cfg.async_completions = groups;
    cfg.async_completion_capacity = 3;
    alignas(32) uint32_t done = 0;
    CalendarTiming timing{};
    for (uint32_t i = 0; i < 3; ++i) {
        auto &g = groups[i];
        g.calendar_defer_owner = percounter_calendar_owner_id(cfg);
        g.pending_mask = 1;
        g.flags = i == 2 ? 0 : PERCOUNTER_ASYNC_EXCLUSIVE_URMA_ROW;
        g.completion_add_cmd = percounter_soc_sram_add_address(reinterpret_cast<uint64_t>(&done));
        g.urma_sender_plus_one = i / 2 + 1;
        g.entries[0] = {
            (uint64_t{i} << 32) | 1, queues.addr(), 1, COMPLETION_ENGINE_URMA, COMPLETION_TYPE_URMA_EVENT_HANDLE, 0
        };
        queues.sq_head[i] = queues.sq[i].submittedWqeCount = 1;
    }
    groups[1].calendar_sample = reinterpret_cast<uint64_t>(&timing);
    CalendarUrmaFastPoll fast{};
    auto visit = [&](uint64_t ref) {
        return percounter_calendar_service_defer(cfg, 0, &ref, &fast);
    };
    ASSERT_TRUE(visit(1));
    ASSERT_TRUE(fast.exclusive);
    for (unsigned i = 1; i < CALENDAR_URMA_PROBE_INTERVAL; ++i)
        ASSERT_EQ(percounter_calendar_probe_urma(cfg, 0, fast), CalendarUrmaStep::Pending);
    ASSERT_EQ(percounter_calendar_probe_urma(cfg, 0, fast), CalendarUrmaStep::Scan);
    ASSERT_TRUE(visit(1));
    owners[1].value = UrmaRowOwner::inspecting;
    ASSERT_TRUE(visit(2));
    EXPECT_EQ(owners[0].exclusive_span, 1U);
    ASSERT_TRUE(fast.exclusive);
    ASSERT_EQ(fast.ref, 1U);
    owners[1].value = 0;
    queues.set_cqe(1, 0, true);
    ASSERT_TRUE(visit(2));
    EXPECT_NE(timing.defer_completion, 0U);
    EXPECT_EQ(owners[0].exclusive_span, 1U);
    EXPECT_EQ(done, 1U);
    ASSERT_EQ(fast.ref, 1U);
    ASSERT_TRUE(fast.exclusive);
    ASSERT_TRUE(visit(3));
    EXPECT_EQ(owners[0].exclusive_span, 0U);
    ASSERT_FALSE(fast.exclusive);
    ASSERT_EQ(fast.ref, 3U);
    queues.set_cqe(2, 0, true);
    ASSERT_EQ(percounter_calendar_probe_urma(cfg, 0, fast), CalendarUrmaStep::Scan);
    EXPECT_NE(owners[2].verified_targets, 0U);
    ASSERT_TRUE(visit(1));
    ASSERT_TRUE(fast.exclusive);
    queues.set_cqe(0, 0, true);
    Observation observation;
    ASSERT_EQ(percounter_calendar_probe_urma(cfg, 0, fast), CalendarUrmaStep::Scan);
    const auto phases = observation.phases();
    EXPECT_EQ(std::count(phases.begin(), phases.end(), ProfilePhase::AtomicCas), 0);
    EXPECT_EQ(std::count(phases.begin(), phases.end(), ProfilePhase::BypassStoreIssue), 3);
    EXPECT_EQ(std::count(phases.begin(), phases.end(), ProfilePhase::DsbDdr), 2);
    EXPECT_EQ(owners[0].verified_targets, 0U);
    const auto add = std::find(phases.begin(), phases.end(), ProfilePhase::SocSramAddIssue);
    ASSERT_NE(add, phases.end());
    const auto fence = std::find(phases.begin(), add, ProfilePhase::DsbDdr);
    ASSERT_NE(fence, add);
    EXPECT_EQ(std::count(phases.begin(), fence, ProfilePhase::BypassStoreIssue), 2);
    EXPECT_EQ(std::count(fence, add, ProfilePhase::BypassStoreIssue), 1);
    EXPECT_NE(std::find(fence + 1, add, ProfilePhase::DsbDdr), add);
    const auto settled = std::find(phases.begin(), phases.end(), ProfilePhase::AtomicFetchAddIssue);
    ASSERT_NE(settled, phases.end());
    ASSERT_LT(add, settled);
    const auto publish = std::find(add, settled, ProfilePhase::DsbAll);
    ASSERT_NE(publish, settled);
    EXPECT_EQ(std::count(phases.begin(), add, ProfilePhase::AtomicStoreIssue), 0);
    // The intent, pending mask and group owner must all be cleared before settlement.
    EXPECT_EQ(std::count(add, publish, ProfilePhase::AtomicStoreIssue), 3);
    EXPECT_EQ(owners[0].exclusive_span, 0U);
    EXPECT_EQ(done, 3U);
    EXPECT_EQ(image.control.async_settled, 3U);
    EXPECT_EQ(groups[0].calendar_defer_owner, UINT64_MAX);
    EXPECT_EQ(groups[0].pending_mask, 0U);
    EXPECT_FALSE(fast.exclusive);
}

TEST(PercounterScalarMemory, BusyUrmaRowSkipsCasAcrossProbeBoundaryAndListRescan) {
    simpler::test::UrmaQueueFixture queues;
    UrmaRowOwner owners[simpler::test::kRows]{};
    const UrmaRunBinding domain{queues.addr(),           queues.workspace_size(), reinterpret_cast<uint64_t>(owners), 1,
                                queues.info.rowsPerPeer, queues.info.rankCount,   queues.info.jettiesPerCore};
    const CompletionToken token{1, 1, COMPLETION_ENGINE_URMA, COMPLETION_TYPE_URMA_EVENT_HANDLE, queues.addr()};
    PercounterControl control{};
    PercounterAsyncCompletion groups[2]{};
    LaneConfig cfg{};
    cfg.control = &control;
    PercounterCounter counter{};
    cfg.counters = &counter;
    cfg.async_completions = groups;
    cfg.async_completion_capacity = 2;
    groups[0].next = 2;
    groups[0].pending_mask = 1;
    groups[0].calendar_defer_owner = percounter_calendar_owner_id(cfg);
    alignas(32) uint32_t done = 0;
    CalendarUrmaFastPoll fast{};
    fast.ref = 1;
    fast.completion = percounter_soc_sram_add_address(reinterpret_cast<uint64_t>(&done));
    ASSERT_EQ(poll_urma(token, domain, 1, &fast.urma).state, CompletionPollState::PENDING);
    ASSERT_TRUE(fast.urma.valid());

    // The publisher advanced CQ tail but still owns the row until SQ tail is visible.
    queues.set_cqe(0, 0, true);
    owners[0].value = UrmaRowOwner::publishing;
    queues.cq_tail[0] = 1;
    fast.polls = CALENDAR_URMA_PROBE_INTERVAL - 2;
    Observation observation;
    auto attempts = [&] {
        const auto phases = observation.phases();
        return std::count(phases.begin(), phases.end(), ProfilePhase::AtomicCas);
    };
    ASSERT_EQ(percounter_calendar_probe_urma(cfg, 0, fast), CalendarUrmaStep::Pending);
    ASSERT_EQ(attempts(), 1);
    ASSERT_EQ(percounter_calendar_probe_urma(cfg, 0, fast), CalendarUrmaStep::Pending);
    ASSERT_EQ(percounter_calendar_probe_urma(cfg, 0, fast), CalendarUrmaStep::Scan);
    uint64_t cursor = 1;
    ASSERT_TRUE(percounter_calendar_service_defer(cfg, 0, &cursor, &fast));
    EXPECT_EQ(cursor, 2U);
    EXPECT_EQ(attempts(), 1);
    EXPECT_EQ(done, 0U);

    queues.cq_doorbell[0] = queues.sq_tail[0] = 1;
    owners[0].value = 0;
    ASSERT_EQ(percounter_calendar_probe_urma(cfg, 0, fast), CalendarUrmaStep::Scan);
    EXPECT_EQ(attempts(), 2);
    EXPECT_EQ(fast.ref, 0U);
    EXPECT_EQ(done, 1U);
    EXPECT_EQ(control.async_settled, 1U);
}

TEST(PercounterScalarMemory, RejectsCompletionTypesTheLaneCannotStore) {
    CompletionToken urma{};
    urma.completion_type = static_cast<int32_t>(simpler::comm::async::CompletionType::URMA_EVENT_HANDLE);
    CompletionToken rdma{};
    rdma.completion_type = static_cast<int32_t>(simpler::comm::async::CompletionType::RDMA_QUEUE_TARGET);
    const auto urma_result = percounter_poll_valid_completion(urma);
    const auto rdma_result = percounter_poll_valid_completion(rdma);
    EXPECT_EQ(urma_result.state, CompletionPollState::FAILED);
    EXPECT_EQ(urma_result.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    EXPECT_EQ(rdma_result.state, CompletionPollState::FAILED);
    EXPECT_EQ(rdma_result.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
}

TEST(PercounterScalarMemory, SimulatedCcuReadAndClearRetainEveryAccess) {
    Observation observation;
    uint64_t event = 9;
    uint64_t (*volatile read)(uint64_t *) = &percounter_ccu_event_read;
    void (*volatile clear)(uint64_t *) = &percounter_ccu_event_clear;
    EXPECT_EQ(read(&event), 9);
    clear(&event);
    EXPECT_EQ(read(&event), 0);
    EXPECT_EQ(
        observation.phases(),
        (std::vector{ProfilePhase::BypassLoad, ProfilePhase::BypassStoreIssue, ProfilePhase::BypassLoad})
    );
}
}  // namespace

volatile uint8_t *sim_get_reg_base() {
    alignas(64) static std::array<uint8_t, 4096> registers{};
    return registers.data();
}
