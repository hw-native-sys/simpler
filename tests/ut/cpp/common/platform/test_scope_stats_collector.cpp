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

#include "host/scope_stats_collector.h"

#include <gtest/gtest.h>

#include "aicpu/device_run_result_base_aicpu.h"
#include "aicpu/dfx_execution_aicpu.h"
#include "aicpu/scope_stats_collector_aicpu.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>
#include <unistd.h>
#include "profiler_test_allocator.h"

namespace profiling_common {

struct ProfilerBaseTestPeer {
    static bool management_running(const ScopeStatsCollector &collector) {
        return collector.mgmt_running_.load(std::memory_order_acquire);
    }
};

}  // namespace profiling_common

namespace {

void *test_alloc(size_t size) { return profiler_test_calloc(size); }

int test_free(void *ptr) {
    std::free(ptr);
    return 0;
}

void fill_record(ScopeStatsRecord &rec, const char *site, int line, int16_t phase) {
    std::memset(&rec, 0, sizeof(rec));
    std::snprintf(rec.site_file_basename, sizeof(rec.site_file_basename), "%s", site);
    rec.site_line = line;
    rec.phase = phase;
    rec.depth = 1;
    rec.ring_id = 1;
    rec.task_start = 10;
    rec.task_end = 14;
    rec.heap_start = 1024;
    rec.heap_end = 4096;
    rec.dep_pool_start = 2;
    rec.dep_pool_end = 5;
    rec.tensormap_used = 7;
}

std::string read_file(const std::filesystem::path &path) {
    std::ifstream in(path);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

}  // namespace

TEST(ScopeStatsCollectorTest, ReconcileRecoversUnflushedCurrentBuffer) {
    ScopeStatsCollector collector;
    ASSERT_EQ(collector.init(1, test_alloc, nullptr, test_free, 0), 0);

    auto *header = get_scope_stats_header(collector.get_scope_stats_shm_device_ptr());
    auto *state = get_scope_stats_buffer_state(collector.get_scope_stats_shm_device_ptr(), 0);
    ASSERT_EQ(header->num_instances, 1u);

    const uint32_t head = state->free_queue.head;
    const uint32_t tail = state->free_queue.tail;
    ASSERT_LT(head, tail);

    uint64_t buf_dev = state->free_queue.buffer_ptrs[head % PLATFORM_SCOPE_STATS_SLOT_COUNT];
    ASSERT_NE(buf_dev, 0u);
    state->free_queue.head = head + 1;
    state->current_buf_ptr = buf_dev;
    state->current_buf_seq = 7;
    state->total_record_count = 2;

    auto *buf = reinterpret_cast<ScopeStatsBuffer *>(buf_dev);
    buf->count = 2;
    fill_record(buf->records[0], "recover.cpp", 123, SCOPE_STATS_PHASE_BEGIN);
    fill_record(buf->records[1], "recover.cpp", 123, SCOPE_STATS_PHASE_END);

    EXPECT_FALSE(collector.reconcile_counters());
    EXPECT_EQ(collector.total_collected(), 2u);

    std::filesystem::path out_dir = std::filesystem::temp_directory_path() /
                                    ("scope_stats_collector_test_" + std::to_string(::getpid()) + "_recover");
    std::filesystem::remove_all(out_dir);
    ASSERT_EQ(collector.write_jsonl(out_dir.string()), 0);

    std::string jsonl = read_file(out_dir / "scope_stats" / "scope_stats.jsonl");
    ASSERT_FALSE(jsonl.empty());
    EXPECT_NE(jsonl.find("\"total\": 2"), std::string::npos);
    EXPECT_NE(jsonl.find("\"site\": \"recover.cpp:123\""), std::string::npos);
    EXPECT_NE(jsonl.find("\"phase\": \"begin\""), std::string::npos);
    EXPECT_NE(jsonl.find("\"phase\": \"end\""), std::string::npos);

    // A second reconcile on the same un-flushed pointer should not append the
    // same buffer again.
    EXPECT_FALSE(collector.reconcile_counters());
    EXPECT_EQ(collector.total_collected(), 2u);

    // A later abnormal run may reuse the same current_buf_ptr. A changed
    // device total means this is a new in-flight buffer snapshot, not the
    // duplicate reconcile above.
    state->total_record_count = 3;
    buf->count = 1;
    fill_record(buf->records[0], "recover_again.cpp", 456, SCOPE_STATS_PHASE_BEGIN);
    EXPECT_FALSE(collector.reconcile_counters());
    EXPECT_EQ(collector.total_collected(), 3u);

    std::filesystem::remove_all(out_dir);
    collector.finalize(nullptr, test_free);
}

// ---------------------------------------------------------------------------
// Run identity: a buffer carries the run that acquired it, so records stay
// attributed after that buffer has been returned and reused (§2.4 step 1).
//
// Both sides are production code: the device module's own acquire / append /
// flush functions stamp and publish, and the host collector's own reconcile /
// accessors read it back. Consumer lag is simply not collecting between the
// two runs, so nothing here relaxes admission or reorders runs.
//
// What these cannot show is device cache visibility — every store here is
// plain host memory. The stamp's publication ordering comes from the engine's
// fence in claim_free() and is asserted on device separately.
// ---------------------------------------------------------------------------

namespace {

// One run's worth of device-side production: publish identity, append `n`
// begin/end pairs through the real producer, then run-end flush.
void produce_run(uint64_t run_epoch, void *shm_dev, int n, const char *site) {
    set_platform_run_result(/*region_base=*/0, run_epoch);
    simpler::dfx::device_execution::current.recording_key = run_epoch;
    set_scope_stats_enabled(true);
    set_platform_scope_stats_base(reinterpret_cast<uint64_t>(shm_dev));
    scope_stats_aicpu_set_orch_thread_idx(0);
    for (int i = 0; i < n; i++) {
        scope_stats_set_pending_site(site, 100 + i);
        scope_stats_begin(0, 1, 2, 1024, 2048, 1, 2, 3);
        scope_stats_end(0, 1, 3, 1024, 3072, 1, 3, 4);
    }
    scope_stats_aicpu_flush_buffers();
}

uint64_t epoch_of_current_buffer(void *shm) {
    auto *state = get_scope_stats_buffer_state(shm, 0);
    auto *buf = reinterpret_cast<const ScopeStatsBuffer *>(state->current_buf_ptr);
    return buf != nullptr ? buf->run_epoch : 0;
}

uint64_t published_buffer_at(void *shm, uint32_t index) {
    return get_scope_stats_header(shm)->queues[0][index].buffer_ptr;
}

}  // namespace

TEST(ScopeStatsCollectorTest, DeviceFailureJoinsReadersWithoutDrainingPendingDeviceQueue) {
    for (const bool host_handed : {false, true}) {
        SCOPED_TRACE(host_handed);
        ScopeStatsCollector collector;
        ASSERT_EQ(collector.init(1, test_alloc, nullptr, test_free, 0), 0);
        void *shm = collector.get_scope_stats_shm_device_ptr();
        auto *header = get_scope_stats_header(shm);
        std::mutex mutex;
        std::condition_variable changed;
        bool release_threads = false;
        size_t entered = 0;
        collector.start([&](std::function<void()> body) {
            return std::thread([&, body = std::move(body)] {
                {
                    std::unique_lock<std::mutex> lock(mutex);
                    ++entered;
                    changed.notify_all();
                    changed.wait(lock, [&] {
                        return release_threads;
                    });
                }
                body();
            });
        });
        {
            std::unique_lock<std::mutex> lock(mutex);
            EXPECT_TRUE(changed.wait_for(lock, std::chrono::seconds(5), [&] {
                return entered == 3;
            }));
        }
        // The real producer leaves a valid ready entry. None of the real host
        // readers can consume it until the fatal stop has closed device draining.
        if (host_handed) {
            set_platform_run_result(0, 81);
            simpler::dfx::device_execution::current.recording_key = 81;
            set_scope_stats_enabled(true);
            set_platform_scope_stats_base(reinterpret_cast<uint64_t>(shm));
            scope_stats_aicpu_set_orch_thread_idx(0);
            scope_stats_set_pending_site("host_handed.cpp", 101);
            scope_stats_begin(0, 1, 2, 1024, 2048, 1, 2, 3);
            scope_stats_aicpu_flush_buffers();
            ScopeStatsReadyQueueEntry entry{};
            using Algorithms = profiling_common::ProfilerAlgorithms<ScopeStatsModule>;
            auto *host_header = get_scope_stats_header(collector.manager().shared_mem_host());
            EXPECT_TRUE(Algorithms::try_peek_aicpu_entry(collector.manager(), host_header, 0, entry, true));
            EXPECT_EQ(
                Algorithms::process_entry(collector.manager(), host_header, 0, entry, nullptr, false),
                profiling_common::EntryOutcome::kDelivered
            );
            EXPECT_EQ(collector.total_collected(), 0u);
            scope_stats_end(0, 1, 3, 1024, 3072, 1, 3, 4);
            scope_stats_aicpu_flush_buffers();
        } else {
            produce_run(81, shm, 1, "failed_device.cpp");
        }
        const uint32_t head = header->queue_heads[0];
        const uint32_t tail = header->queue_tails[0];
        EXPECT_NE(head, tail);
        bool stop_seen = false;
        std::thread release_after_stop([&] {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (profiling_common::ProfilerBaseTestPeer::management_running(collector) &&
                   std::chrono::steady_clock::now() < deadline) {
                std::this_thread::yield();
            }
            stop_seen = !profiling_common::ProfilerBaseTestPeer::management_running(collector);
            std::lock_guard<std::mutex> lock(mutex);
            release_threads = true;
            changed.notify_all();
        });
        collector.stop_for_device_failure();
        release_after_stop.join();
        EXPECT_TRUE(stop_seen);
        EXPECT_EQ(header->queue_heads[0], head) << "fatal stop read and consumed a device-owned queue";
        EXPECT_EQ(header->queue_tails[0], tail);
        EXPECT_EQ(collector.total_collected(), host_handed ? 1u : 0u);
        // This CPU provider still owns valid backing. Its ordinary cleanup runs
        // only after the no-drain assertion; no physical-device proof is claimed.
        collector.finalize(nullptr, test_free);
    }
}

TEST(ScopeStatsRunIdentityTest, LaggingConsumerKeepsEachRunsTailBufferIntact) {
    ScopeStatsCollector collector;
    ASSERT_EQ(collector.init(1, test_alloc, nullptr, test_free, 0), 0);
    void *shm = collector.get_scope_stats_shm_device_ptr();
    auto *state = get_scope_stats_buffer_state(shm, 0);

    // Run 1 produces one begin/end pair — far short of a full buffer — and
    // flushes it to the ready queue. Nothing consumes it.
    produce_run(/*run_epoch=*/11, shm, /*n=*/1, "run_one.cpp");
    const uint32_t tail_after_first = get_scope_stats_header(shm)->queue_tails[0];
    ASSERT_EQ(tail_after_first, 1u) << "run 1's tail buffer never reached the ready queue";
    const uint64_t first_buf = published_buffer_at(shm, 0);
    ASSERT_NE(first_buf, 0u);
    const auto *published = reinterpret_cast<const ScopeStatsBuffer *>(first_buf);

    EXPECT_EQ(published->run_epoch, 11u);
    EXPECT_EQ(published->count, 2u);
    EXPECT_EQ(state->current_buf_ptr, 0u) << "flush must release the buffer it handed to the consumer";

    // Run 2 acquires while run 1's buffer is still unconsumed, repeating the
    // same site keys on purpose.
    produce_run(/*run_epoch=*/22, shm, /*n=*/1, "run_one.cpp");

    const uint32_t tail_after_second = get_scope_stats_header(shm)->queue_tails[0];
    ASSERT_EQ(tail_after_second, 2u);
    const uint64_t second_buf = published_buffer_at(shm, 1);
    EXPECT_NE(second_buf, first_buf) << "a successor took a buffer the consumer still holds";
    EXPECT_EQ(reinterpret_cast<const ScopeStatsBuffer *>(second_buf)->run_epoch, 22u);
    // Run 1's payload is untouched by run 2.
    EXPECT_EQ(published->run_epoch, 11u);
    EXPECT_EQ(published->count, 2u);

    collector.finalize(nullptr, test_free);
}

TEST(ScopeStatsRunIdentityTest, HostCopyKeepsItsRunAfterTheBufferIsReused) {
    ScopeStatsCollector collector;
    ASSERT_EQ(collector.init(1, test_alloc, nullptr, test_free, 0), 0);
    void *shm = collector.get_scope_stats_shm_device_ptr();

    // Leave a partial buffer as the *current* one (no flush) — the shape
    // reconcile_counters() recovers host-side.
    set_platform_run_result(0, 33);
    simpler::dfx::device_execution::current.recording_key = 33;
    set_scope_stats_enabled(true);
    set_platform_scope_stats_base(reinterpret_cast<uint64_t>(shm));
    scope_stats_aicpu_set_orch_thread_idx(0);
    scope_stats_set_pending_site("reuse.cpp", 7);
    scope_stats_begin(0, 1, 2, 1024, 2048, 1, 2, 3);
    ASSERT_EQ(epoch_of_current_buffer(shm), 33u) << "acquiring a buffer must stamp the acquiring run";

    auto *state = get_scope_stats_buffer_state(shm, 0);
    const uint64_t reused_buf = state->current_buf_ptr;
    EXPECT_FALSE(collector.reconcile_counters());
    ASSERT_EQ(collector.collected_for_run(33), 1u);

    // Hand the storage back and let a later run re-stamp the very same buffer.
    state->current_buf_ptr = 0;
    auto *buf = reinterpret_cast<ScopeStatsBuffer *>(reused_buf);
    buf->count = 0;
    buf->run_epoch = 44;

    EXPECT_EQ(collector.collected_for_run(33), 1u);
    EXPECT_EQ(collector.collected_for_run(44), 0u);
    const auto records = collector.collected_records();
    ASSERT_EQ(records.size(), 1u);
    EXPECT_EQ(records[0].run_epoch, 33u);

    collector.finalize(nullptr, test_free);
}

TEST(ScopeStatsRunIdentityTest, TwoPartialRunsAccountWithoutACapacityTerm) {
    ScopeStatsCollector collector;
    ASSERT_EQ(collector.init(1, test_alloc, nullptr, test_free, 0), 0);
    void *shm = collector.get_scope_stats_shm_device_ptr();
    auto *state = get_scope_stats_buffer_state(shm, 0);

    // One pair per run, so every buffer is far short of capacity — the case a
    // `total - seq * capacity` derivation cannot account for.
    produce_run(/*run_epoch=*/1, shm, /*n=*/1, "count_one.cpp");
    const uint32_t total_after_first = state->total_record_count;
    produce_run(/*run_epoch=*/2, shm, /*n=*/1, "count_two.cpp");

    EXPECT_EQ(total_after_first, 2u);
    EXPECT_EQ(state->total_record_count, 4u);
    EXPECT_EQ(state->dropped_record_count, 0u);

    // published + in-flight + dropped accounts for everything produced, with
    // no capacity term anywhere in the sum.
    const ScopeStatsDataHeader *header = get_scope_stats_header(shm);
    uint32_t published_records = 0;
    for (uint32_t i = 0; i < header->queue_tails[0]; i++) {
        published_records += reinterpret_cast<const ScopeStatsBuffer *>(published_buffer_at(shm, i))->count;
    }
    const uint32_t in_flight =
        state->current_buf_ptr != 0 ? reinterpret_cast<const ScopeStatsBuffer *>(state->current_buf_ptr)->count : 0;
    EXPECT_EQ(published_records + in_flight + state->dropped_record_count, state->total_record_count);

    collector.finalize(nullptr, test_free);
}

TEST(ScopeStatsRunIdentityTest, HostAdmissionLeavesProducerStateAndHeldBufferUntouched) {
    ScopeStatsCollector collector;
    ASSERT_EQ(collector.init(1, test_alloc, nullptr, test_free, 0), 0);
    void *shm = collector.get_scope_stats_shm_device_ptr();
    auto *state = get_scope_stats_buffer_state(shm, 0);
    const uint64_t held = state->free_queue.buffer_ptrs[state->free_queue.head % PLATFORM_SCOPE_STATS_SLOT_COUNT];
    ++state->free_queue.head;
    state->current_buf_ptr = held;
    state->current_buf_seq = 7;
    state->total_record_count = 13;
    state->dropped_record_count = 2;
    state->published_record_count = 8;
    state->published_buffer_count = 3;
    auto *buffer = reinterpret_cast<ScopeStatsBuffer *>(held);
    buffer->count = 3;
    buffer->run_epoch = 11;
    buffer->local_seq = 7;
    std::vector<unsigned char> before(calc_scope_stats_shm_size(1));
    std::memcpy(before.data(), shm, before.size());
    unsigned char header_before[offsetof(ScopeStatsBuffer, records)];
    std::memcpy(header_before, buffer, sizeof(header_before));

    collector.begin_run(22);

    EXPECT_EQ(std::memcmp(shm, before.data(), before.size()), 0);
    EXPECT_EQ(std::memcmp(buffer, header_before, sizeof(header_before)), 0);
    collector.finalize(nullptr, test_free);
}

TEST(ScopeStatsRunIdentityTest, DeviceEntryOwnsAccountingAndHeldBufferWithoutATerminalBank) {
    ScopeStatsCollector collector;
    ASSERT_EQ(collector.init(1, test_alloc, nullptr, test_free, 0), 0);
    void *shm = collector.get_scope_stats_shm_device_ptr();
    auto *state = get_scope_stats_buffer_state(shm, 0);
    const uint64_t held = state->free_queue.buffer_ptrs[state->free_queue.head % PLATFORM_SCOPE_STATS_SLOT_COUNT];
    ++state->free_queue.head;
    state->current_buf_ptr = held;
    state->current_buf_seq = 7;
    state->total_record_count = 13;
    state->dropped_record_count = 2;
    state->published_record_count = 8;
    state->published_buffer_count = 3;
    auto *buffer = reinterpret_cast<ScopeStatsBuffer *>(held);
    buffer->count = 3;
    buffer->run_epoch = 11;
    buffer->local_seq = 5;
    const uint32_t head = state->free_queue.head;
    const uint32_t tail = state->free_queue.tail;
    set_platform_scope_stats_run_terminal(0);
    set_scope_stats_enabled(true);
    set_platform_scope_stats_base(reinterpret_cast<uint64_t>(shm));
    set_platform_run_result(0, 22);
    simpler::dfx::device_execution::current.recording_key = 22;

    scope_stats_aicpu_begin_run();

    EXPECT_EQ(state->total_record_count, 0u);
    EXPECT_EQ(state->dropped_record_count, 0u);
    EXPECT_EQ(state->published_record_count, 0u);
    EXPECT_EQ(state->published_buffer_count, 0u);
    EXPECT_EQ(state->current_buf_ptr, held);
    EXPECT_EQ(state->current_buf_seq, 7u);
    EXPECT_EQ(state->free_queue.head, head);
    EXPECT_EQ(state->free_queue.tail, tail);
    EXPECT_EQ(buffer->count, 0u);
    EXPECT_EQ(buffer->run_epoch, 22u);
    EXPECT_EQ(buffer->local_seq, 7u);
    EXPECT_EQ(state->run_epoch, 22u);
    set_platform_scope_stats_base(0);
    set_platform_run_result(0, 0);
    simpler::dfx::device_execution::current.recording_key = 0;
    collector.finalize(nullptr, test_free);
}

TEST(ScopeStatsRunIdentityTest, AnUnstartedRunCannotRecoverOrExportItsPredecessorsAccounting) {
    ScopeStatsCollector collector;
    ASSERT_EQ(collector.init(1, test_alloc, nullptr, test_free, 0), 0);
    void *shm = collector.get_scope_stats_shm_device_ptr();
    set_platform_scope_stats_base(reinterpret_cast<uint64_t>(shm));
    set_platform_scope_stats_run_terminal(0);
    set_platform_run_result(0, 11);
    simpler::dfx::device_execution::current.recording_key = 11;
    set_scope_stats_enabled(true);
    scope_stats_aicpu_set_orch_thread_idx(0);
    scope_stats_aicpu_begin_run();
    scope_stats_set_pending_site("previous.cpp", 7);
    scope_stats_begin(0, 1, 2, 1024, 2048, 1, 2, 3);
    auto *state = get_scope_stats_buffer_state(shm, 0);
    ASSERT_NE(state->current_buf_ptr, 0u);
    ASSERT_EQ(reinterpret_cast<ScopeStatsBuffer *>(state->current_buf_ptr)->count, 1u);
    collector.begin_run(22);
    const auto root = std::filesystem::temp_directory_path() / ("scope_stats_unstarted_" + std::to_string(::getpid()));
    std::filesystem::remove_all(root);

    EXPECT_FALSE(collector.reconcile_counters());
    EXPECT_EQ(collector.total_collected(), 0u);
    EXPECT_NE(collector.write_jsonl(root.string()), 0);
    EXPECT_FALSE(std::filesystem::exists(root / "scope_stats" / "scope_stats.jsonl"));

    set_platform_scope_stats_base(0);
    set_platform_run_result(0, 0);
    simpler::dfx::device_execution::current.recording_key = 0;
    collector.finalize(nullptr, test_free);
    std::filesystem::remove_all(root);
}

TEST(ScopeStatsRunIdentityTest, FailedTerminalReadInvalidatesAnEarlierSuccessfulSnapshot) {
    ScopeStatsCollector collector;
    ASSERT_EQ(collector.init(1, test_alloc, nullptr, test_free, 0), 0);
    void *shm = collector.get_scope_stats_shm_device_ptr();
    collector.begin_run(11);
    set_scope_stats_enabled(true);
    set_platform_scope_stats_base(reinterpret_cast<uint64_t>(shm));
    set_platform_scope_stats_run_terminal(0);
    set_platform_run_result(0, 11);
    simpler::dfx::device_execution::current.recording_key = 11;
    scope_stats_aicpu_begin_run();
    ASSERT_TRUE(collector.reconcile_counters());
    const auto root =
        std::filesystem::temp_directory_path() / ("scope_stats_failed_read_" + std::to_string(::getpid()));
    std::filesystem::remove_all(root);
    ASSERT_EQ(collector.write_jsonl((root / "before").string()), 0);

    collector.fail_terminal_copy_for_test(true);
    EXPECT_FALSE(collector.reconcile_counters());
    EXPECT_NE(collector.write_jsonl((root / "after").string()), 0);
    EXPECT_FALSE(std::filesystem::exists(root / "after"));

    set_platform_scope_stats_base(0);
    set_platform_run_result(0, 0);
    simpler::dfx::device_execution::current.recording_key = 0;
    collector.finalize(nullptr, test_free);
    std::filesystem::remove_all(root);
}

TEST(ScopeStatsRunIdentityTest, DisabledProducerLifecycleLeavesAResidentPoolUntouched) {
    ScopeStatsCollector collector;
    ASSERT_EQ(collector.init(1, test_alloc, nullptr, test_free, 0), 0);
    void *shm = collector.get_scope_stats_shm_device_ptr();
    set_platform_scope_stats_base(reinterpret_cast<uint64_t>(shm));
    set_platform_scope_stats_run_terminal(0);
    set_platform_run_result(0, 11);
    simpler::dfx::device_execution::current.recording_key = 11;
    set_scope_stats_enabled(true);
    scope_stats_aicpu_set_orch_thread_idx(0);
    scope_stats_aicpu_begin_run();
    scope_stats_set_pending_site("enabled.cpp", 7);
    scope_stats_begin(0, 1, 2, 1024, 2048, 1, 2, 3);
    auto *state = get_scope_stats_buffer_state(shm, 0);
    ASSERT_NE(state->current_buf_ptr, 0u);
    auto *held = reinterpret_cast<ScopeStatsBuffer *>(state->current_buf_ptr);
    ASSERT_EQ(held->count, 1u);
    std::vector<unsigned char> before(calc_scope_stats_shm_size(1));
    std::memcpy(before.data(), shm, before.size());
    unsigned char header_before[offsetof(ScopeStatsBuffer, records)];
    std::memcpy(header_before, held, sizeof(header_before));

    DiagnosticRunTerminal bank{};
    bank.run_epoch = 11;
    bank.total = 1;
    bank.live_at_close = 1;
    unsigned char bank_before[sizeof(bank)];
    std::memcpy(bank_before, &bank, sizeof(bank));
    set_platform_scope_stats_run_terminal(reinterpret_cast<uint64_t>(&bank));

    // Sim retains its resident base across OFF invocations.
    set_scope_stats_enabled(false);
    set_platform_run_result(0, 22);
    simpler::dfx::device_execution::current.recording_key = 22;
    scope_stats_aicpu_begin_run();
    scope_stats_aicpu_flush_buffers();
    scope_stats_aicpu_close_run();

    EXPECT_EQ(std::memcmp(shm, before.data(), before.size()), 0);
    EXPECT_EQ(std::memcmp(held, header_before, sizeof(header_before)), 0);
    EXPECT_EQ(std::memcmp(&bank, bank_before, sizeof(bank)), 0);
    set_platform_scope_stats_run_terminal(0);
    set_platform_scope_stats_base(0);
    set_platform_run_result(0, 0);
    simpler::dfx::device_execution::current.recording_key = 0;
    collector.finalize(nullptr, test_free);
}

TEST(ScopeStatsRunIdentityTest, ProducerlessRuntimeExportsMetadataWithoutADeviceEntry) {
    ScopeStatsCollector collector;
    ASSERT_EQ(collector.init(1, test_alloc, nullptr, test_free, 0), 0);
    const simpler::dfx::scope_stats_runs::CapacityMetadata capacities{false, std::nullopt};
    collector.begin_run(11, &capacities);
    auto *state = get_scope_stats_buffer_state(collector.get_scope_stats_shm_device_ptr(), 0);
    ASSERT_EQ(state->run_epoch, 0u);
    EXPECT_TRUE(collector.reconcile_counters());
    const auto root =
        std::filesystem::temp_directory_path() / ("scope_stats_producerless_" + std::to_string(::getpid()));
    std::filesystem::remove_all(root);
    EXPECT_EQ(collector.write_jsonl(root.string()), 0);
    const std::string metadata = read_file(root / "scope_stats" / "scope_stats.jsonl");
    EXPECT_NE(metadata.find("\"total\": 0"), std::string::npos);
    EXPECT_EQ(metadata.find('\n'), metadata.size() - 1);

    // The exception belongs to this runtime contract, not to the collector's
    // lifetime. Unknown/required producers still need an initialized epoch.
    collector.begin_run(22);
    EXPECT_FALSE(collector.reconcile_counters());
    EXPECT_NE(collector.write_jsonl((root / "required").string()), 0);
    EXPECT_FALSE(std::filesystem::exists(root / "required"));
    collector.finalize(nullptr, test_free);
    std::filesystem::remove_all(root);
}
