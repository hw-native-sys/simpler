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

TEST(PercounterScalarMemory, ListSnapshotOrdersRecordReadsOncePerNonemptySweep) {
    PercounterControl control{};
    PercounterCounter counter{};
    PercounterAsyncCompletion groups[3]{};
    LaneConfig cfg{};
    cfg.control = &control;
    cfg.counters = &counter;
    cfg.async_completions = groups;
    cfg.async_completion_capacity = 3;
    groups[2].next = 2;
    groups[1].next = 1;
    for (auto &group : groups)
        group.calendar_defer_owner = UINT64_MAX;

    uint64_t cursor = 0;
    Observation observation;
    const auto load = ProfilePhase::BypassLoad;
    const auto fence = ProfilePhase::DsbAll;
    ASSERT_TRUE(percounter_calendar_service_defer(cfg, 0, &cursor));
    EXPECT_EQ(observation.phases(), (std::vector{load}));

    counter.calendar_defer_head = 2;
    ASSERT_TRUE(percounter_calendar_service_defer(cfg, 0, &cursor));
    ASSERT_EQ(cursor, 1U);
    // A new publisher prepends a record while the observer finishes the old list.
    counter.calendar_defer_head = 3;
    ASSERT_TRUE(percounter_calendar_service_defer(cfg, 0, &cursor));
    ASSERT_EQ(cursor, 0U);
    ASSERT_TRUE(percounter_calendar_service_defer(cfg, 0, &cursor));
    ASSERT_EQ(cursor, 2U);
    EXPECT_EQ(observation.phases(), (std::vector{load, load, fence, load, load, load, load, load, fence, load, load}));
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
