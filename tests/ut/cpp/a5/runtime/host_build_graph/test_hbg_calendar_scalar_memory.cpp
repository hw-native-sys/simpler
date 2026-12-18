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
