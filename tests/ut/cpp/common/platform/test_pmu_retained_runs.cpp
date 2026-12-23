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

/**
 * PMU cross-run retention: a run's host-side receipt and CSV publication
 * continue in the background while the next run owns the device.
 *
 * These drive the real thing — the collector's mgmt and poll threads, the real
 * `pmu_aicpu_init` / `pmu_aicpu_flush_buffers` producer, the per-queue
 * transport cut, the reference-release handshake and the writer that merges and
 * renames — rather than a model of it. Host and device share process memory
 * here, so nothing below is evidence about device cache visibility.
 *
 * **Record contents are a fixture, for the reason test_pmu_run_identity.cpp
 * gives:** PMU records are written through MMIO on a2a3 and validated out of an
 * AICore staging ring on a5, neither of which belongs in a host unit test. What
 * is production here is everything that decides attribution, finality and the
 * flush conclusion.
 */

#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

#include "support/dfx_execution_test.h"
#include "aicpu/platform_regs.h"
#include "aicpu/pmu_collector_aicpu.h"
#include "common/memory_barrier.h"
#include "common/pmu_profiling.h"
#include "host/pmu_collector.h"
#include "support/test_task_id.h"
#include "profiler_test_allocator.h"

// The platform register accessors, for the reason test_pmu_run_identity.cpp
// gives: the two architectures define them in translation units that reach
// further into the runtime than this test needs, and a zero register window
// makes `pmu_aicpu_init` skip the MMIO programming entirely. Reaching any of
// them would mean the test wandered into the counters, so they say so.
extern "C" {
namespace {
uint64_t g_pmu_retained_reg_addrs = 0;
}

void set_platform_pmu_reg_addrs(uint64_t pmu_regs) { g_pmu_retained_reg_addrs = pmu_regs; }
uint64_t get_platform_pmu_reg_addrs() { return g_pmu_retained_reg_addrs; }
uint64_t get_platform_regs() { return 0; }
}

uint64_t read_reg(uint64_t, RegId) {
    ADD_FAILURE() << "the test reached MMIO; PMU registers are out of scope here";
    return 0;
}

uint32_t reg_load_acquire(const volatile uint32_t *) {
    ADD_FAILURE() << "the test reached MMIO; PMU registers are out of scope here";
    return 0;
}

void reg_store_release(volatile uint32_t *, uint32_t) {
    ADD_FAILURE() << "the test reached MMIO; PMU registers are out of scope here";
}

#if defined(SIMPLER_TEST_PMU_ARCH_A5)
void write_reg(uint64_t, RegId, uint64_t) {
    ADD_FAILURE() << "the test reached MMIO; PMU registers are out of scope here";
}
#endif

namespace fs = std::filesystem;
using simpler::dfx::PublishResult;

namespace {

void *retained_alloc(size_t size) { return profiler_test_calloc(size); }

int retained_free(void *ptr) {
    std::free(ptr);
    return 0;
}

std::thread retained_thread_factory(std::function<void()> fn) { return std::thread(std::move(fn)); }

/** A private output root per case, removed at teardown. */
class OutputRoot {
public:
    explicit OutputRoot(const char *name) {
        path_ = fs::temp_directory_path() /
                ("simpler-pmu-retained-" + std::string(name) + "-" + std::to_string(::getpid()));
        std::error_code ec;
        fs::remove_all(path_, ec);
        fs::create_directories(path_, ec);
    }
    ~OutputRoot() {
        std::error_code ec;
        fs::remove_all(path_, ec);
    }
    fs::path path() const { return path_; }
    /** One destination per run, so a case can also reuse one deliberately. */
    fs::path csv(const char *leaf) const {
        fs::path dir = path_ / leaf;
        std::error_code ec;
        fs::create_directories(dir, ec);
        return dir / "pmu.csv";
    }

private:
    fs::path path_;
};

std::string read_file(const fs::path &p) {
    std::ifstream in(p);
    if (!in.is_open()) return {};
    return std::string{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

/** Every data row's value in one named column, in file order. */
std::vector<std::string> csv_column(const std::string &content, const std::string &want) {
    std::vector<std::string> out;
    std::istringstream lines(content);
    std::string header;
    if (!std::getline(lines, header)) return out;
    std::vector<std::string> cols;
    std::istringstream head_cols(header);
    for (std::string col; std::getline(head_cols, col, ',');)
        cols.push_back(col);
    size_t idx = cols.size();
    for (size_t i = 0; i < cols.size(); i++) {
        if (cols[i] == want) idx = i;
    }
    if (idx == cols.size()) return out;
    for (std::string row; std::getline(lines, row);) {
        if (row.empty()) continue;
        std::vector<std::string> fields;
        std::istringstream row_cols(row);
        for (std::string f; std::getline(row_cols, f, ',');)
            fields.push_back(f);
        if (idx < fields.size()) out.push_back(fields[idx]);
    }
    return out;
}

/** Temp files this contract preserves as a failed epoch's evidence. */
std::vector<fs::path> evidence_files(const fs::path &dir) {
    std::vector<fs::path> found;
    std::error_code ec;
    for (const auto &entry : fs::directory_iterator(dir, ec)) {
        const std::string name = entry.path().filename().string();
        if (name.find(".e") != std::string::npos && entry.path().extension() == ".tmp") {
            found.push_back(entry.path());
        }
    }
    return found;
}

/**
 * One collector with its threads running, retaining runs.
 *
 * The reader shards have to be running before the first admission: admitting a
 * run waits for every shard to acknowledge the new epoch table, and a shard
 * that has not been spawned cannot acknowledge anything.
 */
struct RetainedPmuFixture {
    PmuCollector collector;
    OutputRoot root;
    int num_cores;
    int num_threads;
    void *shm = nullptr;
    PmuDataHeader *header = nullptr;
    std::vector<DfxExecutionEndRecord> execution_ends;

    RetainedPmuFixture(const char *name, int cores = 1, int threads = 1, bool retention = true) :
        root(name),
        num_cores(cores),
        num_threads(threads) {
        collector.configure_retained_runs(retention);
        EXPECT_EQ(collector.init(cores, threads, retained_alloc, nullptr, retained_free, /*device_id=*/0), 0);
        shm = collector.get_pmu_shm_device_ptr();
        EXPECT_NE(shm, nullptr);
        header = get_pmu_header(shm);
        collector.start(retained_thread_factory);
        set_pmu_enabled(true);
        set_platform_pmu_base(reinterpret_cast<uint64_t>(shm));
        set_platform_pmu_reg_addrs(0);
    }

    ~RetainedPmuFixture() {
        set_pmu_enabled(false);
        set_platform_pmu_base(0);
        simpler::ut::bind_test_dfx_execution(0, DfxExecutionFeature::Pmu);
        // Ordered teardown, each step idempotent: publish what is left, join the
        // writer and the readers, then free.
        collector.finish_retained_runs();
        collector.stop();
        collector.finalize(nullptr, retained_free);
    }

    PmuBufferState *state(int core) { return get_pmu_buffer_state(shm, core); }

    /** Admit one run. Returns what the collector answered. */
    bool begin(uint64_t epoch, const fs::path &csv, PmuEventType event_type = PmuEventType::PIPE_UTILIZATION) {
        return collector.run_begin(epoch, csv.string(), event_type);
    }

    // Publishing a CSV does not wait for the host to refill the device's free queue.
    // produce() initializes a PMU buffer even when the replay has no records.
    bool wait_for_buffer(int core) {
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::milliseconds(simpler::dfx::pmu::kCutAckBudgetMs);
        const auto *s = state(core);
        do {
            rmb();
            if (s->current_buf_ptr != 0 || s->free_queue.head != s->free_queue.tail) return true;
            std::this_thread::yield();
        } while (std::chrono::steady_clock::now() < deadline);
        return false;
    }

    /** The device side of one run: acquire a buffer, fill it, publish it. */
    void produce(uint64_t epoch, int records, int core = 0, int thread = 0, bool finish = true) {
        simpler::ut::bind_test_dfx_execution(epoch, DfxExecutionFeature::Pmu);
        std::vector<uint32_t> core_ids;
        core_ids.reserve(num_cores);
        for (int c = 0; c < num_cores; c++)
            core_ids.push_back(static_cast<uint32_t>(c));
        pmu_aicpu_init(core_ids.data(), num_cores, PmuEventType::PIPE_UTILIZATION);
        if (records > 0) fill_records(state(core)->current_buf_ptr, records, core);
        const int cores[] = {core};
        pmu_aicpu_flush_buffers(thread, cores, /*core_num=*/1);
        if (finish) remember_execution();
    }

    void remember_execution() {
        const auto end = simpler::ut::finish_test_dfx_execution();
        if (end.execution_sequence != 0) execution_ends.push_back(end);
    }

    PublishResult publish(const DfxExecutionEndRecord &end) {
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::milliseconds(simpler::dfx::pmu::kCutAckBudgetMs);
        auto result = collector.publish_execution(end);
        while (result == PublishResult::Pending && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::yield();
            result = collector.publish_execution(end);
        }
        return result;
    }

    int close_recording(uint64_t key) {
        if (collector.recorded_window_open(key)) {
            remember_execution();
            for (const auto &end : execution_ends) {
                if (end.recording_key == key) EXPECT_NE(publish(end), PublishResult::Pending);
            }
        }
        return collector.close_execution_window(key);
    }

    fs::path execution_csv(const fs::path &root_csv, uint64_t key, size_t index = 0, size_t recording = 0) const {
        for (const auto &end : execution_ends) {
            if (end.recording_key != key) continue;
            if (index-- == 0)
                return root_csv.parent_path() / ("recording_" + std::to_string(recording)) /
                       ("execution_" + std::to_string(end.execution_sequence)) / "pmu.csv";
        }
        ADD_FAILURE() << "No matching Device execution";
        return {};
    }

    /**
     * The fixture half. `recording_key` is deliberately untouched — the stamp is
     * production, written by `pmu_aicpu_init`.
     */
    void fill_records(uint64_t buf_ptr, int n, int core) {
        ASSERT_NE(buf_ptr, 0u);
        auto *buf = reinterpret_cast<PmuBuffer *>(buf_ptr);
        for (int i = 0; i < n; i++) {
            buf->records[i].task_id = simpler::ut::test_task_id(0x900 + i);
            buf->records[i].func_id = static_cast<uint32_t>(i);
            buf->records[i].pmu_total_cycles = 4000 + static_cast<uint64_t>(i);
        }
        buf->count = static_cast<uint32_t>(n);
        state(core)->total_record_count += static_cast<uint32_t>(n);
        wmb();
    }

    void close(uint64_t epoch, bool device_execution_complete = true) {
        collector.run_close(epoch, device_execution_complete);
    }

    /** What the device's own producer accounting stands at, for a case that
     *  needs to know its own fixture landed before the close reads it. */
    uint64_t device_total(int core = 0) { return state(core)->total_record_count; }

    /** One flush, with the budget a caller's own deadline would hand over. */
    bool flush(std::string *error) {
        return collector.flush_retained_runs(simpler::dfx::pmu::kCutAckBudgetMs * 8, error);
    }

    simpler::dfx::pmu::RetainedRunStats stats() const { return collector.retained_run_stats_for_test(); }
};

// ---------------------------------------------------------------------------
// Continuous runs, and each run's own configuration
// ---------------------------------------------------------------------------

/**
 * Three runs back to back, each with its own destination and event type.
 *
 * Publication is asynchronous, so the flush in the middle is what a caller that
 * wants a third run admitted has to do: two unpublished runs is the capacity,
 * and this is the shape that proves the first two both published while the
 * collector kept serving.
 */
TEST(PmuRetainedRuns, ThreeRunsPublishTheirOwnRowsAndColumns) {
    RetainedPmuFixture fx("three-runs");
    const fs::path a = fx.root.csv("run-a");
    const fs::path b = fx.root.csv("run-b");
    const fs::path c = fx.root.csv("run-c");

    ASSERT_TRUE(fx.begin(101, a));
    fx.produce(101, /*records=*/2);
    ASSERT_EQ(fx.device_total(), 2u) << "the fixture's own producer accounting did not land";
    fx.close(101);

    // Admitted while run 101 may still be publishing: two epochs is what the
    // overlap is made of.
    ASSERT_TRUE(fx.begin(102, b, PmuEventType::PIPE_UTILIZATION));
    fx.produce(102, /*records=*/3);
    fx.close(102);

    std::string error;
    ASSERT_TRUE(fx.flush(&error)) << error;

    ASSERT_TRUE(fx.begin(103, c));
    fx.produce(103, /*records=*/1);
    fx.close(103);
    error.clear();
    EXPECT_TRUE(fx.flush(&error)) << error;

    // Each destination holds exactly its own run's rows, under its own header.
    const std::vector<std::string> ea = csv_column(read_file(a), "recording_key");
    const std::vector<std::string> eb = csv_column(read_file(b), "recording_key");
    const std::vector<std::string> ec = csv_column(read_file(c), "recording_key");
    ASSERT_EQ(ea.size(), 2u) << read_file(a);
    ASSERT_EQ(eb.size(), 3u) << read_file(b);
    ASSERT_EQ(ec.size(), 1u) << read_file(c);
    for (const std::string &v : ea)
        EXPECT_EQ(v, "101");
    for (const std::string &v : eb)
        EXPECT_EQ(v, "102");
    for (const std::string &v : ec)
        EXPECT_EQ(v, "103");

    // Published by rename, so no shard or publication temp is left behind.
    EXPECT_TRUE(evidence_files(a.parent_path()).empty());
    EXPECT_TRUE(evidence_files(b.parent_path()).empty());

    const auto st = fx.stats();
    EXPECT_FALSE(st.fatal);
    EXPECT_FALSE(st.errors.has_error);
    EXPECT_EQ(st.errors.published, 3u);
}

/**
 * A run that produced no records leaves no file — and that is a success only
 * because its counters and its cut both proved the zero.
 */
TEST(PmuRetainedRuns, AProvedEmptyRunLeavesNoFileAndStillSucceeds) {
    RetainedPmuFixture fx("empty-run");
    const fs::path a = fx.root.csv("run-a");

    ASSERT_TRUE(fx.begin(201, a));
    fx.produce(201, /*records=*/0);
    fx.close(201);

    std::string error;
    EXPECT_TRUE(fx.flush(&error)) << error;
    EXPECT_FALSE(fs::exists(a)) << "a zero-record run must not write a file";
    EXPECT_EQ(fx.stats().errors.published_empty, 1u);
    EXPECT_FALSE(fx.stats().errors.has_error);
}

/**
 * A run whose device execution never completed cannot be reported as complete,
 * even with every counter at zero: an unvisited ready queue is
 * indistinguishable from a clean one.
 */
TEST(PmuRetainedRuns, AnUnfinishedRunIsNotAnEmptyRun) {
    RetainedPmuFixture fx("unfinished-run");
    const fs::path a = fx.root.csv("run-a");

    ASSERT_TRUE(fx.begin(301, a));
    fx.produce(301, /*records=*/0);
    fx.close(301, /*device_execution_complete=*/false);

    std::string error;
    EXPECT_FALSE(fx.flush(&error)) << "an unproved run must not report success";
    EXPECT_NE(error.find("cut_unproved"), std::string::npos) << error;
    EXPECT_EQ(fx.stats().errors.cut_unproved, 1u);
}

// ---------------------------------------------------------------------------
// Admission refusals
// ---------------------------------------------------------------------------

/** Two unpublished runs is the capacity, and a third is refused before launch. */
TEST(PmuRetainedRuns, AThirdUnpublishedRunIsRefused) {
    RetainedPmuFixture fx("capacity");
    // Both epochs stay open: closing is what hands one to the writer, so a run
    // that is admitted and not closed holds its slot.
    ASSERT_TRUE(fx.begin(401, fx.root.csv("run-a")));
    ASSERT_TRUE(fx.begin(402, fx.root.csv("run-b")));
    EXPECT_EQ(fx.stats().open_epochs, 2u);

    EXPECT_FALSE(fx.begin(403, fx.root.csv("run-c"))) << "capacity must refuse rather than queue";
    // A refusal is not a failure of an earlier run: nothing is recorded against
    // one, and the two open epochs are untouched.
    EXPECT_EQ(fx.stats().open_epochs, 2u);
    EXPECT_FALSE(fx.stats().errors.has_error);

    fx.close(401);
    fx.close(402);
    std::string error;
    EXPECT_TRUE(fx.flush(&error)) << error;
}

/** A destination an open epoch owns cannot be handed to a second run. */
TEST(PmuRetainedRuns, ADestinationAnOpenRunOwnsIsRefused) {
    RetainedPmuFixture fx("destination-owned");
    const fs::path shared = fx.root.csv("shared");
    ASSERT_TRUE(fx.begin(501, shared));
    EXPECT_FALSE(fx.begin(502, shared)) << "two epochs cannot own one publication point";
    fx.close(501);
    std::string error;
    EXPECT_TRUE(fx.flush(&error)) << error;
}

/**
 * A run admitted and never launched gives its slot back, and owes no verdict:
 * it promised no file, so reporting one would make a rolled-back launch read as
 * a lost artifact.
 */
TEST(PmuRetainedRuns, AnUnlaunchedRunIsWithdrawnWithoutAVerdict) {
    RetainedPmuFixture fx("rollback");
    const fs::path a = fx.root.csv("run-a");
    ASSERT_TRUE(fx.begin(601, a));
    EXPECT_EQ(fx.stats().open_epochs, 1u);

    EXPECT_TRUE(fx.collector.abandon_run(601));
    EXPECT_EQ(fx.stats().open_epochs, 0u);
    EXPECT_FALSE(fx.stats().errors.has_error);
    EXPECT_FALSE(fs::exists(a));

    // The slot is genuinely back: a later run takes it and publishes.
    ASSERT_TRUE(fx.begin(602, a));
    fx.produce(602, /*records=*/1);
    fx.close(602);
    std::string error;
    EXPECT_TRUE(fx.flush(&error)) << error;
    EXPECT_EQ(csv_column(read_file(a), "recording_key").size(), 1u);
}

/**
 * A destination still holding a failed epoch's temp files is refused, and the
 * evidence is never removed to make room.
 */
TEST(PmuRetainedRuns, PreservedFailureEvidenceRefusesTheNextRun) {
    RetainedPmuFixture fx("evidence");
    const fs::path a = fx.root.csv("run-a");
    // A previous epoch's preserved shard file, in the shape the writer leaves.
    const fs::path leftover = a.string() + ".e77.shard0.tmp";
    { std::ofstream(leftover) << "thread_id,core_id\n"; }

    EXPECT_FALSE(fx.begin(701, a)) << "evidence must be read before its destination is reused";
    EXPECT_TRUE(fs::exists(leftover)) << "the contract never deletes failure evidence";
}

// ---------------------------------------------------------------------------
// Partial and unattributable collection
// ---------------------------------------------------------------------------

/**
 * Records the device dropped are published — the rows that exist are real — but
 * the flush must not call that a success: a PMU CSV has no field in which to
 * say it is partial.
 */
TEST(PmuRetainedRuns, ADroppedRecordPublishesAndStillFailsTheFlush) {
    RetainedPmuFixture fx("dropped");
    const fs::path a = fx.root.csv("run-a");

    ASSERT_TRUE(fx.begin(801, a));
    fx.produce(801, /*records=*/2);
    // The device's own drop accounting, which its flush path bumps when a queue
    // has no room. Charged before the close snapshot reads it.
    fx.state(0)->dropped_record_count += 1;
    fx.state(0)->total_record_count += 1;
    wmb();
    fx.close(801);

    std::string error;
    EXPECT_FALSE(fx.flush(&error)) << "a short CSV must not report success";
    EXPECT_NE(error.find("published_short"), std::string::npos) << error;
    // The rows that did arrive are published all the same.
    EXPECT_EQ(csv_column(read_file(a), "recording_key").size(), 2u) << read_file(a);
    EXPECT_EQ(fx.stats().errors.published_short, 1u);
}

/**
 * A buffer that arrives for an epoch whose verdict is already published cannot
 * be attributed to it, so it becomes a bounded collector-scoped error rather
 * than a rewritten conclusion or a retained per-run object.
 */
TEST(PmuRetainedRuns, ALateBufferForASealedRunIsABoundedCollectorError) {
    RetainedPmuFixture fx("late-buffer");
    const fs::path a = fx.root.csv("run-a");
    const fs::path b = fx.root.csv("run-b");

    ASSERT_TRUE(fx.begin(901, a));
    fx.produce(901, /*records=*/1);
    fx.close(901);
    std::string error;
    ASSERT_TRUE(fx.flush(&error)) << error;
    const std::string published = read_file(a);
    ASSERT_EQ(csv_column(published, "recording_key").size(), 1u);

    // A second run, and a buffer still carrying the sealed run's identity.
    ASSERT_TRUE(fx.begin(902, b));
    simpler::ut::bind_test_dfx_execution(901, DfxExecutionFeature::Pmu);
    const uint32_t core_ids[] = {0};
    pmu_aicpu_init(core_ids, /*num_cores=*/1, PmuEventType::PIPE_UTILIZATION);
    auto *buf = reinterpret_cast<PmuBuffer *>(fx.state(0)->current_buf_ptr);
    ASSERT_NE(buf, nullptr);
    buf->records[0].task_id = simpler::ut::test_task_id(0x1);
    buf->count = 1;
    ASSERT_EQ(buf->recording_key, 901u);  // the sealed run's identity, on a live buffer
    wmb();
    const int cores[] = {0};
    pmu_aicpu_flush_buffers(/*thread_idx=*/0, cores, /*core_num=*/1);
    fx.close(902);

    error.clear();
    EXPECT_FALSE(fx.flush(&error)) << "an unplaceable record must reach the caller";
    EXPECT_NE(error.find("unknown_recording_records"), std::string::npos) << error;
    EXPECT_GE(fx.stats().errors.unknown_recording_buffers, 1u);
    // The already-published conclusion is not rewritten, and its file stands.
    EXPECT_EQ(read_file(a), published);
    // And it is not a fatal: admission continues.
    EXPECT_FALSE(fx.stats().fatal);
}

// ---------------------------------------------------------------------------
// I/O failure, and the sticky record
// ---------------------------------------------------------------------------

/**
 * A publication that cannot be renamed keeps its temp files, leaves an earlier
 * successful CSV alone, and fails the flush.
 *
 * The destination's directory is replaced by a read-only one after the epoch is
 * admitted, so the merge's own open fails where a real ENOSPC would.
 */
TEST(PmuRetainedRuns, AWriteFailurePreservesEvidenceAndKeepsTheOldFile) {
    // Directory permissions are the failure injection here, and they do not
    // bind a process with root privileges — which many CI containers run as.
    // Under root the shard open would succeed and this case would assert the
    // opposite of what happened, so it reports no result rather than a wrong
    // one.
    if (::geteuid() == 0) GTEST_SKIP() << "directory permissions do not bind root; this case cannot inject its failure";
    RetainedPmuFixture fx("write-failure");
    const fs::path a = fx.root.csv("run-a");

    // An earlier successful run under the same destination.
    ASSERT_TRUE(fx.begin(1001, a));
    fx.produce(1001, /*records=*/1);
    fx.close(1001);
    std::string error;
    ASSERT_TRUE(fx.flush(&error)) << error;
    const std::string first = read_file(a);
    ASSERT_FALSE(first.empty());

    // A second run whose shard files cannot be written: the directory is made
    // unwritable once the epoch has been admitted with its paths frozen.
    ASSERT_TRUE(fx.begin(1002, a));
    fs::permissions(a.parent_path(), fs::perms::owner_read | fs::perms::owner_exec);
    fx.produce(1002, /*records=*/1);
    fx.close(1002);
    error.clear();
    const bool flushed = fx.flush(&error);
    fs::permissions(a.parent_path(), fs::perms::owner_read | fs::perms::owner_write | fs::perms::owner_exec);

    EXPECT_FALSE(flushed) << "a failed write must reach the caller";
    // The earlier file is untouched: rename publication never truncates its
    // destination, unlike the single-run in-place merge.
    EXPECT_EQ(read_file(a), first);
    const auto st = fx.stats();
    EXPECT_GE(st.errors.write_failed + st.errors.published_short, 1u);
    EXPECT_TRUE(st.errors.has_error);
}

/**
 * A recorded failure survives the collector being finalized and re-initialized
 * — a shape change, or PMU being turned off and on — because there is no
 * acknowledgement that could clear it.
 */
TEST(PmuRetainedRuns, AFailureSurvivesACollectorRebuild) {
    OutputRoot root("rebuild");
    PmuCollector collector;
    collector.configure_retained_runs(true);
    ASSERT_EQ(collector.init(1, 1, retained_alloc, nullptr, retained_free, /*device_id=*/0), 0);
    void *shm = collector.get_pmu_shm_device_ptr();
    ASSERT_NE(shm, nullptr);
    collector.start(retained_thread_factory);
    set_pmu_enabled(true);
    set_platform_pmu_base(reinterpret_cast<uint64_t>(shm));
    set_platform_pmu_reg_addrs(0);

    const fs::path a = root.csv("run-a");
    ASSERT_TRUE(collector.run_begin(1101, a.string(), PmuEventType::PIPE_UTILIZATION));
    // A run the device never finished, which cannot be proved complete.
    collector.run_close(1101, /*device_execution_complete=*/false);
    std::string error;
    ASSERT_FALSE(collector.flush_retained_runs(simpler::dfx::pmu::kCutAckBudgetMs * 8, &error)) << "expected failure";
    ASSERT_TRUE(collector.retained_run_stats_for_test().errors.has_error);

    // The rebuild: exactly what a shape change does — finalize, then init and
    // start the same object again.
    collector.finish_retained_runs();
    collector.stop();
    collector.finalize(nullptr, retained_free);
    ASSERT_EQ(collector.init(1, 1, retained_alloc, nullptr, retained_free, /*device_id=*/0), 0);
    shm = collector.get_pmu_shm_device_ptr();
    ASSERT_NE(shm, nullptr);
    set_platform_pmu_base(reinterpret_cast<uint64_t>(shm));
    collector.start(retained_thread_factory);

    // A flush across the rebuild still reports the earlier failure, and it does
    // so before any new run is admitted.
    error.clear();
    EXPECT_FALSE(collector.flush_retained_runs(simpler::dfx::pmu::kCutAckBudgetMs, &error))
        << "a rebuild must not clear an unreported failure";
    EXPECT_NE(error.find("cut_unproved"), std::string::npos) << error;
    EXPECT_TRUE(collector.retained_run_stats_for_test().errors.has_error);

    // A later successful run does not clear it either.
    const fs::path b = root.csv("run-b");
    ASSERT_TRUE(collector.run_begin(1102, b.string(), PmuEventType::PIPE_UTILIZATION));
    collector.run_close(1102, /*device_execution_complete=*/true);
    error.clear();
    EXPECT_FALSE(collector.flush_retained_runs(simpler::dfx::pmu::kCutAckBudgetMs * 8, &error));

    set_pmu_enabled(false);
    set_platform_pmu_base(0);
    simpler::ut::bind_test_dfx_execution(0, DfxExecutionFeature::Pmu);
    collector.finish_retained_runs();
    collector.stop();
    collector.finalize(nullptr, retained_free);
}

/**
 * Retention off is the default and changes nothing: the single-run window, its
 * in-place merge and its per-run reconcile are what a run gets.
 */
TEST(PmuRetainedRuns, RetentionOffKeepsTheSingleRunPath) {
    OutputRoot root("default-path");
    PmuCollector collector;
    // configure_retained_runs is never called, which is the default.
    EXPECT_FALSE(collector.retains_runs());
    ASSERT_EQ(collector.init(1, 1, retained_alloc, nullptr, retained_free, /*device_id=*/0), 0);
    void *shm = collector.get_pmu_shm_device_ptr();
    ASSERT_NE(shm, nullptr);
    const fs::path a = root.csv("run-a");
    collector.begin_run(a.string(), PmuEventType::PIPE_UTILIZATION);

    set_pmu_enabled(true);
    set_platform_pmu_base(reinterpret_cast<uint64_t>(shm));
    set_platform_pmu_reg_addrs(0);
    simpler::ut::bind_test_dfx_execution(1201, DfxExecutionFeature::Pmu);
    const uint32_t core_ids[] = {0};
    pmu_aicpu_init(core_ids, /*num_cores=*/1, PmuEventType::PIPE_UTILIZATION);
    auto *state = get_pmu_buffer_state(shm, 0);
    auto *buf = reinterpret_cast<PmuBuffer *>(state->current_buf_ptr);
    ASSERT_NE(buf, nullptr);
    buf->records[0].task_id = simpler::ut::test_task_id(0x5);
    buf->count = 1;
    state->total_record_count += 1;
    wmb();
    const int cores[] = {0};
    pmu_aicpu_flush_buffers(/*thread_idx=*/0, cores, /*core_num=*/1);

    // The single-run receive path, driven directly: no retained epoch exists to
    // route into, and none is created.
    PmuDataHeader *header = get_pmu_header(shm);
    const uint32_t tail = header->queue_tails[0];
    ASSERT_GT(tail, 0u);
    for (uint32_t i = 0; i < tail; i++) {
        const PmuReadyQueueEntry &entry = header->queues[0][i];
        PmuReadyBufferInfo info{};
        info.core_index = entry.core_index;
        info.thread_index = 0;
        info.dev_buffer_ptr = reinterpret_cast<void *>(entry.buffer_ptr);
        info.host_buffer_ptr = reinterpret_cast<void *>(entry.buffer_ptr);
        info.buffer_seq = entry.buffer_seq;
        info.recording_key = entry.recording_key;
        info.execution_sequence = entry.execution_sequence;
        info.record_count = entry.record_count;
        collector.on_buffer_collected(info, /*collector_shard=*/0);
    }
    collector.reconcile_counters();

    // Merged in place under the final name, with no epoch in any temp name.
    EXPECT_EQ(csv_column(read_file(a), "recording_key").size(), 1u) << read_file(a);
    EXPECT_TRUE(evidence_files(a.parent_path()).empty());
    // And a flush has nothing to report, because nothing was retained.
    std::string error;
    EXPECT_TRUE(collector.flush_retained_runs(simpler::dfx::pmu::kCutAckBudgetMs, &error)) << error;

    set_pmu_enabled(false);
    set_platform_pmu_base(0);
    simpler::ut::bind_test_dfx_execution(0, DfxExecutionFeature::Pmu);
    collector.finalize(nullptr, retained_free);
}

}  // namespace

// ---------------------------------------------------------------------------
// Per-run terminal banks, mapped
// ---------------------------------------------------------------------------

namespace {

/**
 * A retained collector whose cores publish their own per-run accounting.
 *
 * The bank address normally reaches the cores through the launching run's
 * kernel arguments, which this collector does not own, so this pushes it and
 * calls each core's close — exactly where the runner will. `pmu_aicpu_init`
 * already runs per run and is what starts this run's counters.
 */
struct MappedPmuFixture : RetainedPmuFixture {
    MappedPmuFixture(const char *name, int cores = 1, int threads = 1) :
        RetainedPmuFixture(name, cores, threads) {
        EXPECT_TRUE(collector.open_run_terminal_banks(cores));
        EXPECT_NE(collector.run_terminal_device_address(), 0u);
    }

    ~MappedPmuFixture() { set_platform_pmu_run_terminal(0); }

    /**
     * Admit a run and push the bank its admission reserved, which is what the
     * host does at launch: the device is handed one resolved address per run,
     * so a successor publishes into its own bank rather than deriving one.
     */
    bool begin(uint64_t epoch, const fs::path &csv, PmuEventType event_type = PmuEventType::PIPE_UTILIZATION) {
        if (!RetainedPmuFixture::begin(epoch, csv, event_type)) return false;
        const uint64_t bank = collector.run_terminal_bank_address(epoch);
        EXPECT_NE(bank, 0u) << "an admitted run resolved no terminal bank";
        set_platform_pmu_run_terminal(bank);
        return true;
    }

    /** One run's device side, closed through every core's own entry. */
    void produce_run(uint64_t epoch, int records, int core = 0, int thread = 0) {
        produce(epoch, records, core, thread, /*finish=*/false);
        for (int c = 0; c < num_cores; c++)
            pmu_aicpu_close_run(c);
        remember_execution();
    }
};

}  // namespace

TEST(PmuRunTerminal, AMappedRunIsSettledFromItsOwnCoreAccounting) {
    MappedPmuFixture fx("pmu-mapped-settled");
    const fs::path csv = fx.root.csv("run-a");
    ASSERT_TRUE(fx.begin(8001, csv));
    fx.produce_run(8001, /*records=*/3);
    fx.close(8001);

    std::string error;
    ASSERT_TRUE(fx.flush(&error)) << error;
    EXPECT_TRUE(fs::exists(csv)) << "a run whose cores reported produced no csv";
}

TEST(PmuRunTerminal, ACoreThatNeverPublishedLeavesTheRunUnknown) {
    MappedPmuFixture fx("pmu-mapped-missing", /*cores=*/2);
    const fs::path csv = fx.root.csv("run-a");
    ASSERT_TRUE(fx.begin(8101, csv));
    // Core 0 records and publishes; core 1 is a participant this collector
    // brought up and never closes. The survivors must not be read as the run.
    fx.produce(8101, /*records=*/2, /*core=*/0, /*thread=*/0, /*finish=*/false);
    pmu_aicpu_close_run(0);
    fx.remember_execution();
    fx.close(8101);

    std::string error;
    (void)fx.flush(&error);
    const auto stats = fx.collector.retained_run_stats_for_test();
    EXPECT_GT(stats.errors.counts_unknown + stats.errors.published_short, 0u)
        << "a partial core set was reported as a complete run";
}

TEST(PmuRunTerminal, TheHostDoesNotResetCountersWhenACoreOwnsThem) {
    MappedPmuFixture fx("pmu-mapped-no-host-reset");
    const fs::path csv = fx.root.csv("run-a");
    // The producer's own init is the only thing that zeroes these, so a value
    // standing before admission survives it and is cleared by the device side.
    fx.state(0)->total_record_count = 7;
    ASSERT_TRUE(fx.begin(8201, csv));
    EXPECT_EQ(fx.state(0)->total_record_count, 7u) << "the host reset counters a core owns";

    fx.produce_run(8201, /*records=*/1);
    fx.close(8201);
    std::string error;
    (void)fx.flush(&error);
}

TEST(PmuRunTerminal, AFatalOnlyRunIsNotPublishedEmpty) {
    // The shape the review names: a producer that recorded nothing and latched
    // a fatal. Every count balances — total 0, published 0, dropped 0, live 0 —
    // so the only thing distinguishing it from an ordinary empty run is the
    // fatal, and dropping it on the way out of the terminal publishes the run
    // as empty and successful.
    //
    // Exercised through `classify` directly rather than through the fixture:
    // `fatal_latched` is a field of the shared per-run terminal, and this
    // collector's producer has no device-side fatal latch to set it from. The
    // adapter carries it so that a producer which gains one is not silently
    // dropped, which is what this holds in place.
    simpler::dfx::pmu::CutProofs cut;
    cut.cut_known = true;
    cut.stage2_done = true;

    simpler::dfx::pmu::RecordProofs clean;
    clean.device_execution_complete = true;
    clean.snapshot_readable = true;
    EXPECT_EQ(
        simpler::dfx::pmu::classify(cut, clean, /*collected=*/0, /*io_failed=*/false),
        simpler::dfx::pmu::Verdict::PublishedEmpty
    );

    simpler::dfx::pmu::RecordProofs fatal = clean;
    fatal.fatal_latched = true;
    EXPECT_EQ(
        simpler::dfx::pmu::classify(cut, fatal, /*collected=*/0, /*io_failed=*/false),
        simpler::dfx::pmu::Verdict::PublishedShort
    ) << "a latched fatal was lost and the run published as empty";

    // And with records, where the counts also balance on their own.
    simpler::dfx::pmu::RecordProofs fatal_with_records = clean;
    fatal_with_records.fatal_latched = true;
    fatal_with_records.total_device = 4;
    EXPECT_EQ(
        simpler::dfx::pmu::classify(cut, fatal_with_records, /*collected=*/4, /*io_failed=*/false),
        simpler::dfx::pmu::Verdict::PublishedShort
    );
}

TEST(PmuRetainedRuns, FatalStopReportsAnUnpublishedRunOnceWithoutReleasingIt) {
    RetainedPmuFixture fx("fatal-held");
    ASSERT_TRUE(fx.begin(9201, fx.root.csv("run-a")));
    const auto before = fx.stats();
    ASSERT_EQ(before.open_epochs, 1u);
    fx.collector.stop_for_device_failure();
    EXPECT_EQ(fx.stats().open_epochs, before.open_epochs);
    EXPECT_EQ(fx.stats().errors.abandoned, 1u);
    std::string error;
    EXPECT_FALSE(fx.flush(&error));
    EXPECT_NE(error.find("abandoned=1"), std::string::npos) << error;
    fx.collector.stop_for_device_failure();
    EXPECT_EQ(fx.stats().errors.abandoned, 1u);
    fx.collector.finalize(nullptr, retained_free);
    EXPECT_EQ(fx.stats().errors.abandoned, 1u);
}

TEST(PmuRetainedRuns, FatalLossSurvivesConfirmedResetWithoutInvokingReleaseCallbacks) {
    OutputRoot root("fatal-reset");
    // The fixture owns host backing across the simulated device reset.
    std::vector<std::unique_ptr<void, decltype(&std::free)>> backing;
    size_t releases = 0;
    PmuCollector collector;
    auto alloc = [&](size_t bytes) {
        void *ptr = profiler_test_calloc(bytes);
        backing.emplace_back(ptr, &std::free);
        return ptr;
    };
    auto release = [&](void *) {
        ++releases;
        return 0;
    };
    collector.configure_retained_runs(true);
    ASSERT_EQ(collector.init(1, 1, alloc, nullptr, release, 0), 0);
    collector.start(retained_thread_factory);
    ASSERT_TRUE(collector.run_begin(9301, root.csv("run-a").string(), PmuEventType::PIPE_UTILIZATION));
    const auto allocations = backing.size();
    collector.stop_for_device_failure();
    collector.stop_for_device_failure();
    EXPECT_EQ(collector.retained_run_stats_for_test().errors.abandoned, 1u);
    EXPECT_EQ(releases, 0u);
    EXPECT_EQ(backing.size(), allocations);
    collector.abandon_after_device_reset();
    collector.finalize(nullptr, release);
    EXPECT_EQ(releases, 0u);
    EXPECT_EQ(collector.retained_run_stats_for_test().errors.abandoned, 1u);
    std::string error;
    EXPECT_FALSE(collector.flush_retained_runs(100, &error));
    EXPECT_NE(error.find("abandoned=1"), std::string::npos) << error;
}

TEST(PmuRetainedRuns, ProgramCannotPublishWithoutEnd) {
    for (bool retained : {false, true}) {
        RetainedPmuFixture fx("missing-end", 1, 1, retained);
        const auto csv = fx.root.csv("program");
        constexpr uint64_t key = DFX_RECORDING_KEY_TAG | 1971;
        if (retained) ASSERT_TRUE(fx.begin(key, csv));
        else ASSERT_TRUE(fx.collector.begin_run(csv.string(), PmuEventType::MEMORY, key));
        fx.produce(key, 1);
        if (retained) fx.close(key);
        else {
            fx.collector.quiesce();
            fx.collector.reconcile_counters();
        }
        std::string error;
        EXPECT_FALSE(fx.flush(&error));
        EXPECT_FALSE(fs::exists(csv));
    }
}

TEST(PmuRetainedRuns, OrdinaryMergeRetriesUseTheSameExecutionDirectory) {
    RetainedPmuFixture fx("retry-csv", 1, 1, false);
    const auto csv = fx.root.csv("program");
    constexpr uint64_t key = DFX_RECORDING_KEY_TAG | 1972;
    ASSERT_TRUE(fx.collector.begin_run(csv.string(), PmuEventType::MEMORY, key));
    fx.produce(key, 1);
    fx.collector.quiesce();
    const auto &end = fx.execution_ends.back();
    ASSERT_TRUE(fx.collector.settle_execution_end(key, end));
    const auto execution = "execution_" + std::to_string(end.execution_sequence);
    const auto directory = csv.parent_path() / execution;
    const auto target = directory / "pmu.csv";
    ASSERT_TRUE(fs::create_directories(target));
    fx.collector.reconcile_counters();
    std::string error;
    EXPECT_FALSE(fx.flush(&error));
    ASSERT_TRUE(fs::remove(target));
    fx.collector.reconcile_counters();
    EXPECT_FALSE(fs::exists(directory / execution));
    EXPECT_EQ(csv_column(read_file(target), "task_id").size(), 1u);
}

TEST(PmuRecordedWindow, ReplaysPublishAndReleaseShardsBeforeClose) {
    RetainedPmuFixture fx("recorded-live", 1, 1, false);
    const auto csv = fx.root.csv("capture");
    fx.collector.set_recorded_receipt_limit_for_test(1);
    ASSERT_TRUE(fx.collector.begin_recorded_window(1800, csv.string(), PmuEventType::MEMORY, "held"));
    for (size_t replay = 0; replay < 32; ++replay) {
        const int rows = static_cast<int>(replay % 3);
        ASSERT_TRUE(fx.wait_for_buffer(0)) << "No PMU buffer for replay " << replay;
        fx.produce(1800, rows);
        ASSERT_EQ(fx.publish(fx.execution_ends.back()), PublishResult::Published);
        const auto output = fx.execution_csv(csv, 1800, replay);
        ASSERT_TRUE(fs::exists(output.parent_path() / "pmu.collection.json"));
        EXPECT_EQ(csv_column(read_file(output), "task_id").size(), static_cast<size_t>(rows));
        EXPECT_TRUE(evidence_files(output.parent_path()).empty());
        EXPECT_TRUE(fx.collector.recorded_window_open(1800));
    }
    ASSERT_EQ(fx.collector.close_execution_window(1800), 0);
    std::string error;
    ASSERT_TRUE(fx.flush(&error)) << error;
}

TEST(PmuRecordedWindow, EndBeforeDataWaitsForTheBufferAndRejectsLateTraffic) {
    RetainedPmuFixture fx("recorded-pending", 1, 1, false);
    const auto csv = fx.root.csv("capture");
    ASSERT_TRUE(fx.collector.begin_recorded_window(1803, csv.string(), PmuEventType::MEMORY, "held"));
    simpler::ut::bind_test_dfx_execution(1803, DfxExecutionFeature::Pmu);
    simpler::dfx::device_execution::count_ready(DfxExecutionFeature::Pmu);
    fx.remember_execution();
    const auto &end = fx.execution_ends.back();
    const auto output = fx.execution_csv(csv, 1803);
    EXPECT_EQ(fx.collector.publish_execution(end), PublishResult::Pending);
    EXPECT_FALSE(fs::exists(output.parent_path()));

    auto buffer = std::make_unique<PmuBuffer>();
    buffer->recording_key = 1803;
    buffer->execution_sequence = end.execution_sequence;
    buffer->count = 1;
    fx.collector.deliver_buffer_for_test(buffer.get(), 0, 0, 0);
    ASSERT_EQ(fx.collector.publish_execution(end), PublishResult::Published);
    const auto published = read_file(output);
    ASSERT_EQ(csv_column(published, "task_id").size(), 1u);
    fx.collector.deliver_buffer_for_test(buffer.get(), 0, 0, 0);
    EXPECT_TRUE(evidence_files(output.parent_path()).empty());
    EXPECT_EQ(fx.collector.publish_execution(end), PublishResult::Failed);
    EXPECT_EQ(read_file(output), published);
    ASSERT_EQ(fx.collector.close_execution_window(1803), 0);
    std::string error;
    EXPECT_FALSE(fx.flush(&error));
}

TEST(PmuRecordedWindow, ExtraPayloadFailsWithoutBlockingTheNextReplay) {
    RetainedPmuFixture fx("recorded-extra", 1, 1, false);
    const auto csv = fx.root.csv("capture");
    fx.collector.set_recorded_receipt_limit_for_test(1);
    ASSERT_TRUE(fx.collector.begin_recorded_window(1804, csv.string(), PmuEventType::MEMORY, "held"));
    fx.produce(1804, 1);
    fx.collector.quiesce();
    dfx_feature_end(fx.execution_ends.back(), DfxExecutionFeature::Pmu).published_buffers = 0;
    EXPECT_EQ(fx.collector.publish_execution(fx.execution_ends.back()), PublishResult::Failed);
    EXPECT_FALSE(fs::exists(fx.execution_csv(csv, 1804)));
    fx.produce(1804, 2);
    fx.collector.quiesce();
    ASSERT_EQ(fx.collector.publish_execution(fx.execution_ends.back()), PublishResult::Published);
    EXPECT_EQ(csv_column(read_file(fx.execution_csv(csv, 1804, 1)), "task_id").size(), 2u);
    ASSERT_EQ(fx.collector.close_execution_window(1804), 0);
    std::string error;
    EXPECT_FALSE(fx.flush(&error));
}

TEST(PmuRecordedWindow, ExistingRecordingIsSkippedEvenForAnEmptyReplay) {
    for (const int records : {0, 1}) {
        SCOPED_TRACE(records);
        RetainedPmuFixture fx("recorded-collision", 1, 1, false);
        const auto csv = fx.root.csv("capture");
        ASSERT_TRUE(fx.collector.begin_recorded_window(1805, csv.string(), PmuEventType::MEMORY, "held"));
        simpler::ut::bind_test_dfx_execution(1805, DfxExecutionFeature::Pmu);
        const uint64_t sequence = simpler::dfx::device_execution::sequence();
        const auto previous = csv.parent_path() / "recording_0" / ("execution_" + std::to_string(sequence));
        ASSERT_TRUE(fs::create_directories(previous));
        std::ofstream(previous / "pmu.csv") << "previous CSV";
        std::ofstream(previous / "pmu.collection.json") << "previous metadata";
        if (records != 0) {
            simpler::dfx::device_execution::count_ready(DfxExecutionFeature::Pmu);
            auto buffer = std::make_unique<PmuBuffer>();
            buffer->recording_key = 1805;
            buffer->execution_sequence = sequence;
            buffer->count = records;
            fx.collector.deliver_buffer_for_test(buffer.get(), 0, 0, 0);
        }
        fx.remember_execution();
        EXPECT_EQ(fx.collector.publish_execution(fx.execution_ends.back()), PublishResult::Published);
        EXPECT_TRUE(fs::exists(fx.execution_csv(csv, 1805, 0, 1)));
        EXPECT_EQ(read_file(previous / "pmu.csv"), "previous CSV");
        EXPECT_EQ(read_file(previous / "pmu.collection.json"), "previous metadata");
        EXPECT_TRUE(evidence_files(previous).empty());

        fx.produce(1805, 2);
        ASSERT_EQ(fx.publish(fx.execution_ends.back()), PublishResult::Published);
        EXPECT_EQ(csv_column(read_file(fx.execution_csv(csv, 1805, 1, 1)), "task_id").size(), 2u);
        ASSERT_EQ(fx.collector.close_execution_window(1805), 0);
        std::string error;
        EXPECT_TRUE(fx.flush(&error)) << error;
    }
}

TEST(PmuRecordedWindow, ConcurrentCollectorsCannotAppendToEachOthersShards) {
    RetainedPmuFixture first("recorded-owner", 1, 1, false);
    RetainedPmuFixture second("recorded-contender", 1, 1, false);
    const auto csv = first.root.csv("capture");
    for (auto *collector : {&first.collector, &second.collector}) {
        ASSERT_TRUE(collector->begin_recorded_window(1806, csv.string(), PmuEventType::MEMORY, "held"));
    }

    simpler::ut::bind_test_dfx_execution(1806, DfxExecutionFeature::Pmu);
    simpler::dfx::device_execution::count_ready(DfxExecutionFeature::Pmu);
    first.remember_execution();
    const auto &end = first.execution_ends.back();
    auto buffer = std::make_unique<PmuBuffer>();
    buffer->recording_key = 1806;
    buffer->execution_sequence = end.execution_sequence;
    buffer->count = 1;
    buffer->records[0].pmu_total_cycles = 101;
    first.collector.deliver_buffer_for_test(buffer.get(), 0, 0, 0);
    buffer->records[0].pmu_total_cycles = 202;
    second.collector.deliver_buffer_for_test(buffer.get(), 0, 0, 0);
    ASSERT_EQ(second.collector.publish_execution(end), PublishResult::Published);
    EXPECT_EQ(
        csv_column(read_file(first.execution_csv(csv, 1806, 0, 1)), "pmu_total_cycles"),
        std::vector<std::string>({"202"})
    );

    // A second append by the owner must reuse the claim and retain its earlier rows.
    auto owner_end = end;
    ++dfx_feature_end(owner_end, DfxExecutionFeature::Pmu).published_buffers;
    buffer->records[0].pmu_total_cycles = 303;
    first.collector.deliver_buffer_for_test(buffer.get(), 0, 0, 0);
    ASSERT_EQ(first.collector.publish_execution(owner_end), PublishResult::Published);
    const auto output = first.execution_csv(csv, 1806);
    EXPECT_EQ(csv_column(read_file(output), "pmu_total_cycles"), std::vector<std::string>({"101", "303"}));
    ASSERT_EQ(first.collector.close_execution_window(1806), 0);
    ASSERT_EQ(second.collector.close_execution_window(1806), 0);
    std::string error;
    EXPECT_TRUE(first.flush(&error)) << error;
    EXPECT_TRUE(second.flush(&error)) << error;
}

TEST(PmuRecordedWindow, ReplaysKeepEachExecutionAndItsFrozenColumns) {
    RetainedPmuFixture fx("recorded-replays", 1, 1, false);
    const auto csv = fx.root.csv("capture");
    constexpr uint64_t key = DFX_RECORDING_KEY_TAG | 1801;
    ASSERT_TRUE(fx.collector.begin_recorded_window(key, csv.string(), PmuEventType::MEMORY, "held"));
    EXPECT_FALSE(fx.collector.retains_runs());
    EXPECT_FALSE(fx.collector.retained_runs_idle());
    for (int replay = 0; replay < 2; ++replay) {
        fx.produce(key, 2);
        fx.collector.quiesce();
        EXPECT_EQ(fx.device_total(), 2u) << "device accounting resets at each replay entry";
    }
    // Reopening ordinary host state must not steal the recorded window's columns.
    const auto eager = fx.root.csv("eager");
    ASSERT_TRUE(fx.collector.begin_run(eager.string(), PmuEventType::PIPE_UTILIZATION, 1802));
    fx.collector.start(retained_thread_factory);
    fx.produce(1802, 1);
    fx.collector.quiesce();
    fx.collector.reconcile_counters();
    fx.produce(key, 2);
    fx.collector.quiesce();
    ASSERT_EQ(fx.close_recording(key), 0);
    std::string error;
    ASSERT_TRUE(fx.flush(&error)) << error;
    EXPECT_FALSE(fs::exists(csv));
    std::string first_task;
    for (size_t replay = 0; replay < 3; ++replay) {
        const auto output = fx.execution_csv(csv, key, replay);
        const auto tasks = csv_column(read_file(output), "task_id");
        ASSERT_EQ(tasks.size(), 2u);
        if (replay == 0) first_task = tasks[0];
        EXPECT_EQ(tasks[0], first_task);
        EXPECT_EQ(csv_column(read_file(output), "event_type"), std::vector<std::string>(2, "4"));
        const auto sequence = output.parent_path().filename().string().substr(std::strlen("execution_"));
        EXPECT_EQ(csv_column(read_file(output), "execution_sequence"), std::vector<std::string>(2, sequence));
        EXPECT_EQ(csv_column(read_file(output), "recording_key"), std::vector<std::string>(2, "1801"));
        const auto metadata = read_file(output.parent_path() / "pmu.collection.json");
        EXPECT_NE(metadata.find("\"written_records\": 2"), std::string::npos);
        EXPECT_NE(metadata.find("\"device_total_records\": 2"), std::string::npos);
        EXPECT_NE(metadata.find("\"recording_key\": 1801"), std::string::npos);
        EXPECT_NE(metadata.find("\"published_buffers\": 1},\n  \"pmu_protection\""), std::string::npos);
    }
    EXPECT_EQ(csv_column(read_file(eager), "recording_key"), std::vector<std::string>({"1802"}));
    const auto eager_end = std::find_if(fx.execution_ends.begin(), fx.execution_ends.end(), [](const auto &end) {
        return end.recording_key == 1802;
    });
    ASSERT_NE(eager_end, fx.execution_ends.end());
    EXPECT_EQ(
        csv_column(read_file(eager), "execution_sequence"),
        std::vector<std::string>({std::to_string(eager_end->execution_sequence)})
    );
    EXPECT_FALSE(fs::exists(eager.parent_path() / "pmu.collection.json"));
}

TEST(PmuRecordedWindow, ZeroReplayAndDestinationReuseCannotPublishStaleRecordedSuccess) {
    RetainedPmuFixture fx("recorded-reuse", 1, 1, false);
    const auto csv = fx.root.csv("same-destination");
    ASSERT_TRUE(fx.collector.begin_recorded_window(1811, csv.string(), PmuEventType::MEMORY, "absent"));
    fx.produce(1811, 1);
    ASSERT_EQ(fx.close_recording(1811), 0);
    std::string error;
    ASSERT_TRUE(fx.flush(&error)) << error;
    const auto previous = fx.execution_csv(csv, 1811);
    const auto metadata = previous.parent_path() / "pmu.collection.json";
    const auto previous_content = read_file(metadata);
    ASSERT_FALSE(previous_content.empty());
    ASSERT_TRUE(fx.collector.begin_run(csv.string(), PmuEventType::PIPE_UTILIZATION, 1812));
    fx.produce(1812, 1);
    fx.collector.quiesce();
    fx.collector.reconcile_counters();
    ASSERT_TRUE(fx.collector.begin_recorded_window(1813, csv.string(), PmuEventType::MEMORY, "absent"));
    ASSERT_EQ(fx.close_recording(1813), 0);
    ASSERT_TRUE(fx.flush(&error)) << error;
    EXPECT_EQ(read_file(metadata), previous_content);
    EXPECT_EQ(csv_column(read_file(csv), "event_type"), std::vector<std::string>(1, "2"));
    EXPECT_FALSE(fs::exists(csv.parent_path() / "pmu.collection.json"));
}

TEST(PmuRecordedWindow, MissingAcceptedPayloadIsNotPublishedAsACompleteExecution) {
    RetainedPmuFixture fx("recorded-missing-payload", 1, 1, false);
    const auto csv = fx.root.csv("capture");
    ASSERT_TRUE(fx.collector.begin_recorded_window(1814, csv.string(), PmuEventType::MEMORY, "held"));
    fx.produce(1814, 1);
    ++dfx_feature_end(fx.execution_ends.back(), DfxExecutionFeature::Pmu).published_buffers;
    fx.collector.quiesce();
    EXPECT_EQ(fx.collector.publish_execution(fx.execution_ends.back()), PublishResult::Pending);
    ASSERT_EQ(fx.collector.close_execution_window(1814), 0);
    std::string error;
    EXPECT_FALSE(fx.flush(&error));
    EXPECT_FALSE(fs::exists(fx.execution_csv(csv, 1814)));
}

TEST(PmuRecordedWindow, FinalCutRejectsEndWithNoPayloadAndPayloadWithNoEnd) {
    for (bool end_only : {true, false}) {
        SCOPED_TRACE(end_only);
        RetainedPmuFixture fx("recorded-orphan", 1, 1, false);
        const auto csv = fx.root.csv("capture");
        ASSERT_TRUE(fx.collector.begin_recorded_window(1815, csv.string(), PmuEventType::MEMORY, "held"));
        if (end_only) {
            simpler::ut::bind_test_dfx_execution(1815, DfxExecutionFeature::Pmu);
            simpler::dfx::device_execution::count_ready(DfxExecutionFeature::Pmu);
            fx.remember_execution();
            ASSERT_EQ(fx.collector.publish_execution(fx.execution_ends.back()), PublishResult::Pending);
        } else {
            fx.produce(1815, 1);
        }
        ASSERT_EQ(fx.collector.close_execution_window(1815), 0);
        std::string error;
        EXPECT_FALSE(fx.flush(&error));
        EXPECT_FALSE(fs::exists(fx.execution_csv(csv, 1815)));
    }
}

TEST(PmuRecordedWindow, ConcurrentWindowsShareAPrefixWithoutInvalidatingUnrelatedMetadata) {
    RetainedPmuFixture fx("recorded-destination", 1, 1, false);
    const auto csv = fx.root.csv("owned");
    ASSERT_TRUE(fx.collector.begin_recorded_window(1821, csv.string(), PmuEventType::MEMORY, "held"));
    const auto metadata = csv.parent_path() / "pmu.collection.json";
    {
        std::ofstream old(metadata);
        old << "owner evidence";
    }
    ASSERT_TRUE(fx.collector.begin_recorded_window(1822, csv.string(), PmuEventType::MEMORY, "held"));
    EXPECT_TRUE(fx.collector.abandon_run(1822));
    EXPECT_EQ(read_file(metadata), "owner evidence");
    EXPECT_TRUE(fx.collector.abandon_run(1821));
}

TEST(PmuRecordedWindow, TwoIndependentWindowsDoNotChangeOrdinaryRetention) {
    RetainedPmuFixture fx("recorded-two", 1, 1, false);
    const auto a = fx.root.csv("a"), b = fx.root.csv("b"), c = fx.root.csv("c");
    ASSERT_TRUE(fx.collector.begin_recorded_window(1831, a.string(), PmuEventType::MEMORY, "held"));
    ASSERT_TRUE(fx.collector.begin_recorded_window(1832, b.string(), PmuEventType::PIPE_UTILIZATION, "held"));
    EXPECT_FALSE(fx.collector.begin_recorded_window(1833, c.string(), PmuEventType::MEMORY, "held"));
    fx.produce(1831, 1);
    fx.collector.quiesce();
    fx.produce(1832, 2);
    fx.collector.quiesce();
    ASSERT_EQ(fx.close_recording(1831), 0);
    EXPECT_TRUE(fx.collector.recorded_window_open(1832));
    fx.produce(1832, 2);
    fx.collector.quiesce();
    ASSERT_EQ(fx.close_recording(1832), 0);
    std::string error;
    ASSERT_TRUE(fx.flush(&error)) << error;
    EXPECT_EQ(csv_column(read_file(fx.execution_csv(a, 1831)), "event_type"), std::vector<std::string>(1, "4"));
    for (size_t replay = 0; replay < 2; ++replay)
        EXPECT_EQ(
            csv_column(read_file(fx.execution_csv(b, 1832, replay)), "event_type"), std::vector<std::string>(2, "2")
        );
    EXPECT_FALSE(fx.collector.retains_runs());
}

TEST(PmuRecordedWindow, WriterFailureDoesNotReopenSettledResourceRelease) {
    RetainedPmuFixture fx("recorded-writer-failure", 1, 1, false);
    const auto csv = fx.root.csv("capture");
    ASSERT_TRUE(fx.collector.begin_recorded_window(1841, csv.string(), PmuEventType::MEMORY, "refused"));
    // An incompatible destination guarantees rename failure without root-sensitive permissions.
    fx.produce(1841, 1);
    fx.collector.quiesce();
    const auto metadata = fx.execution_csv(csv, 1841).parent_path() / "pmu.collection.json";
    ASSERT_TRUE(fs::create_directory(metadata));
    ASSERT_EQ(fx.close_recording(1841), 0);
    std::string error;
    EXPECT_FALSE(fx.flush(&error));
    EXPECT_TRUE(fs::is_directory(metadata));
    EXPECT_FALSE(evidence_files(metadata.parent_path()).empty());
    EXPECT_EQ(fx.close_recording(1841), 0);
}

TEST(PmuRecordedWindow, RefusedReceiptStorageRetiresWindowAndFailsFlush) {
    RetainedPmuFixture fx("recorded-receipt-budget", 1, 1, false);
    const auto csv = fx.root.csv("refused");
    fx.collector.set_recorded_receipt_limit_for_test(0);
    ASSERT_TRUE(fx.collector.begin_recorded_window(1842, csv.string(), PmuEventType::MEMORY, "held"));
    fx.produce(1842, 1);
    fx.collector.quiesce();
    EXPECT_EQ(fx.collector.publish_execution(fx.execution_ends.back()), PublishResult::Failed);
    ASSERT_EQ(fx.collector.close_execution_window(1842), 0);
    std::string error;
    EXPECT_FALSE(fx.flush(&error));
    EXPECT_NE(error.find("PMU execution receipt storage failed"), std::string::npos) << error;
    EXPECT_FALSE(fs::exists(fx.execution_csv(csv, 1842)));
    EXPECT_FALSE(fx.collector.recorded_window_open(1842));
    EXPECT_TRUE(fx.collector.retained_runs_idle());
    EXPECT_EQ(fx.close_recording(1842), 0);
}

TEST(PmuRecordedWindow, UnattributedLateTrafficCannotBecomeHealthyEmptyExecution) {
    RetainedPmuFixture fx("recorded-unknown-traffic", 1, 1, true);
    const auto csv = fx.root.csv("capture");
    ASSERT_TRUE(fx.collector.begin_recorded_window(1851, csv.string(), PmuEventType::MEMORY, "occupied"));
    fx.produce(9999, 1);
    fx.collector.quiesce();
    ASSERT_EQ(fx.close_recording(1851), 0);
    std::string error;
    EXPECT_FALSE(fx.flush(&error));
    EXPECT_FALSE(fs::exists(csv));
    EXPECT_EQ(fx.stats().errors.unknown_recording_buffers, 1u);
}

TEST(PmuRecordedWindow, IdentifiedTransportRetirementFailsThisExecution) {
    RetainedPmuFixture fx("recorded-transport-retirement", 1, 1, false);
    const auto csv = fx.root.csv("capture");
    ASSERT_TRUE(fx.collector.begin_recorded_window(1861, csv.string(), PmuEventType::MEMORY, "held"));
    simpler::ut::bind_test_dfx_execution(1861, DfxExecutionFeature::Pmu);
    uint64_t unmapped = 0;
    const uint32_t tail = fx.header->queue_tails[0];
    auto &entry = fx.header->queues[0][tail % PLATFORM_PMU_READYQUEUE_SIZE];
    entry.core_index = 0;
    entry.buffer_ptr = reinterpret_cast<uint64_t>(&unmapped);
    entry.buffer_seq = 0;
    entry.recording_key = 1861;
    entry.execution_sequence = simpler::dfx::device_execution::sequence();
    entry.record_count = 2;
    simpler::dfx::device_execution::count_ready(DfxExecutionFeature::Pmu);
    wmb();
    fx.header->queue_tails[0] = tail + 1;
    wmb();
    ASSERT_EQ(fx.close_recording(1861), 0);
    std::string error;
    EXPECT_FALSE(fx.flush(&error));
    const auto metadata = read_file(fx.execution_csv(csv, 1861).parent_path() / "pmu.collection.json");
    EXPECT_NE(metadata.find("\"transport_retired_buffers\": 1"), std::string::npos);
    EXPECT_NE(metadata.find("\"transport_retired_records\": 2"), std::string::npos);
    EXPECT_NE(metadata.find("published_short"), std::string::npos);
}

TEST(PmuRecordedWindow, ClampedProducerBufferIsLossRatherThanExpectedUnknownAccounting) {
    RetainedPmuFixture fx("recorded-clamped", 1, 1, false);
    const auto csv = fx.root.csv("capture");
    ASSERT_TRUE(fx.collector.begin_recorded_window(1871, csv.string(), PmuEventType::MEMORY, "held"));
    simpler::ut::bind_test_dfx_execution(1871, DfxExecutionFeature::Pmu);
    const uint32_t physical[] = {0};
    pmu_aicpu_init(physical, 1, PmuEventType::MEMORY);
    fx.fill_records(fx.state(0)->current_buf_ptr, PLATFORM_PMU_RECORDS_PER_BUFFER, 0);
    reinterpret_cast<PmuBuffer *>(fx.state(0)->current_buf_ptr)->count = PLATFORM_PMU_RECORDS_PER_BUFFER + 1;
    const int core[] = {0};
    pmu_aicpu_flush_buffers(0, core, 1);
    ASSERT_EQ(fx.close_recording(1871), 0);
    std::string error;
    EXPECT_FALSE(fx.flush(&error));
    const auto metadata = read_file(fx.execution_csv(csv, 1871).parent_path() / "pmu.collection.json");
    EXPECT_NE(metadata.find("\"clamped_buffers\": 1"), std::string::npos);
    EXPECT_NE(metadata.find("published_short"), std::string::npos);
}

TEST(PmuRecordedWindow, TerminalBankRefusalPreservesPreviouslyPublishedMetadata) {
    MappedPmuFixture fx("recorded-bank-refusal");
    const auto csv = fx.root.csv("previous");
    ASSERT_TRUE(fx.collector.begin_recorded_window(1900, csv.string(), PmuEventType::MEMORY, "held"));
    fx.produce(1900, 0);
    ASSERT_EQ(fx.close_recording(1900), 0);
    std::string error;
    ASSERT_TRUE(fx.flush(&error)) << error;
    const auto previous = fx.execution_csv(csv, 1900);
    const auto metadata = previous.parent_path() / "pmu.collection.json";
    const auto previous_csv = read_file(previous), previous_metadata = read_file(metadata);
    ASSERT_FALSE(previous_metadata.empty());
    for (size_t bank = 0; bank < PLATFORM_DIAGNOSTIC_TERMINAL_BANKS; bank++) {
        const auto epoch = 1901 + bank;
        ASSERT_TRUE(fx.begin(epoch, fx.root.csv(("unproved-" + std::to_string(bank)).c_str())));
        fx.close(epoch, false);
        EXPECT_FALSE(fx.flush(&error));
        ASSERT_EQ(fx.collector.run_terminal_banks_in_use(), bank + 1);
    }
    simpler::dfx::runs::AdmissionRefusal why{};
    EXPECT_FALSE(fx.collector.run_begin(1910, csv.string(), PmuEventType::MEMORY, &why));
    EXPECT_EQ(why, simpler::dfx::runs::AdmissionRefusal::Capacity);
    EXPECT_EQ(read_file(previous), previous_csv);
    EXPECT_EQ(read_file(metadata), previous_metadata);
}

TEST(PmuRecordedWindow, AliasedPrefixesReserveIndependentRecordings) {
    for (int alias_kind = 0; alias_kind < 3; alias_kind++) {
        SCOPED_TRACE(alias_kind);
        RetainedPmuFixture fx("recorded-alias", 1, 1, false);
        const auto csv = fx.root.csv("owned");
        ASSERT_TRUE(fx.collector.begin_recorded_window(1920, csv.string(), PmuEventType::MEMORY, "held"));
        const auto metadata = csv.parent_path() / "pmu.collection.json";
        {
            std::ofstream previous(metadata);
            previous << "owner evidence";
        }
        fs::path alias;
        if (alias_kind == 0) {
            alias = csv.parent_path() / "." / csv.filename();
        } else if (alias_kind == 1) {
            ASSERT_TRUE(fs::create_directory(csv.parent_path() / "child"));
            alias = csv.parent_path() / "child" / ".." / csv.filename();
        } else {
            const auto link = fx.root.path() / "linked";
            fs::create_directory_symlink(csv.parent_path(), link);
            alias = link / csv.filename();
        }

        ASSERT_TRUE(fx.collector.begin_recorded_window(1922, alias.string(), PmuEventType::MEMORY, "held"));
        EXPECT_EQ(read_file(metadata), "owner evidence");
        EXPECT_TRUE(fx.collector.recorded_window_open(1920));

        EXPECT_TRUE(fx.collector.begin_run(fx.root.csv("distinct").string(), PmuEventType::PIPE_UTILIZATION, 1923));
        fx.produce(1920, 1);
        ASSERT_EQ(fx.close_recording(1920), 0);
        fx.produce(1922, 2);
        ASSERT_EQ(fx.close_recording(1922), 0);
        EXPECT_EQ(csv_column(read_file(fx.execution_csv(csv, 1922, 0, 1)), "task_id").size(), 2u);
        std::string error;
        ASSERT_TRUE(fx.flush(&error)) << error;
        const auto output = fx.execution_csv(csv, 1920);
        EXPECT_EQ(csv_column(read_file(output), "event_type"), std::vector<std::string>({"4"}));
        EXPECT_EQ(csv_column(read_file(output), "recording_key"), std::vector<std::string>({"1920"}));
        EXPECT_EQ(csv_column(read_file(output), "pmu_total_cycles"), std::vector<std::string>({"4000"}));
    }
}

TEST(PmuRecordedWindow, MetadataRefusalReturnsTheReservedTerminalBank) {
    MappedPmuFixture fx("recorded-bank-rollback");
    const auto csv = fx.root.csv("refused");
    ASSERT_TRUE(fs::create_directory(csv.parent_path() / "pmu.collection.json"));
    EXPECT_FALSE(fx.collector.run_begin(1930, csv.string(), PmuEventType::MEMORY));
    EXPECT_EQ(fx.collector.run_terminal_banks_in_use(), 0u);
    ASSERT_TRUE(fx.begin(1931, fx.root.csv("accepted")));
    EXPECT_EQ(fx.collector.run_terminal_banks_in_use(), 1u);
    EXPECT_TRUE(fx.collector.abandon_run(1931));
    EXPECT_EQ(fx.collector.run_terminal_banks_in_use(), 0u);
}

TEST(PmuRecordedWindow, PublicationReplacesTheFinalSymlinkRatherThanItsTarget) {
    RetainedPmuFixture fx("recorded-final-symlink", 1, 1, false);
    const auto csv = fx.root.csv("published");
    const auto target = fx.root.path() / "target.csv";
    {
        std::ofstream previous(target);
        previous << "unrelated target";
    }
    ASSERT_TRUE(fx.collector.begin_recorded_window(1940, csv.string(), PmuEventType::MEMORY, "held"));
    fx.produce(1940, 1);
    fx.collector.quiesce();
    const auto output = fx.execution_csv(csv, 1940);
    ASSERT_TRUE(fs::is_directory(output.parent_path()));
    fs::create_symlink(target, output);
    ASSERT_EQ(fx.close_recording(1940), 0);
    std::string error;
    ASSERT_TRUE(fx.flush(&error)) << error;
    EXPECT_FALSE(fs::is_symlink(output));
    EXPECT_EQ(read_file(target), "unrelated target");
    EXPECT_NE(read_file(output).find("thread_id,core_id"), std::string::npos);
}

TEST(PmuRecordedWindow, AdmittedRelativeDestinationsSurviveWorkingDirectoryChanges) {
    for (bool recorded : {false, true}) {
        SCOPED_TRACE(recorded);
        RetainedPmuFixture fx("frozen-relative-destination", 1, 1, false);
        const auto csv = fx.root.csv("published");
        const auto other = fx.root.path() / "other-working-directory";
        ASSERT_TRUE(fs::create_directories(other / "published"));
        {
            struct RestoreDirectory {
                fs::path previous{fs::current_path()};
                ~RestoreDirectory() {
                    std::error_code error;
                    fs::current_path(previous, error);
                }
            } restore;
            fs::current_path(fx.root.path());
            const auto relative = fs::path("published") / "pmu.csv";
            if (recorded) {
                ASSERT_TRUE(fx.collector.begin_recorded_window(1950, relative.string(), PmuEventType::MEMORY, "held"));
            } else {
                ASSERT_TRUE(fx.collector.begin_run(relative.string(), PmuEventType::MEMORY, 1950));
            }
            fs::current_path(other);
            fx.produce(1950, 1);
            if (recorded) {
                EXPECT_EQ(fx.close_recording(1950), 0);
                std::string error;
                EXPECT_TRUE(fx.flush(&error)) << error;
            } else {
                fx.collector.quiesce();
                fx.collector.reconcile_counters();
            }
        }
        const auto output = recorded ? fx.execution_csv(csv, 1950) : csv;
        EXPECT_EQ(csv_column(read_file(output), "event_type"), std::vector<std::string>({"4"}));
        EXPECT_EQ(csv_column(read_file(output), "recording_key"), std::vector<std::string>({"1950"}));
        EXPECT_EQ(csv_column(read_file(output), "pmu_total_cycles"), std::vector<std::string>({"4000"}));
        EXPECT_FALSE(fs::exists(other / "published" / "pmu.csv"));
    }
}
