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
 * Retained runs: a run's host-side receipt, sealing and file
 * write continue while the next run executes.
 *
 * These drive the real thing — the collector's mgmt and poll threads, the
 * device-side producer, the per-queue transport cut and the writer
 * that publishes — rather than a model of it. Host and device share process
 * memory here, so nothing below is evidence about device cache visibility.
 */

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "aicpu/chip_swimlane_collector_aicpu.h"
#include "aicpu/device_run_result_base_aicpu.h"
#include "aicpu/dfx_execution_aicpu.h"
#include "host/dfx_execution_coordinator.h"
#include "common/chip_swimlane_profiling.h"
#include "common/memory_barrier.h"
#include "host/chip_swimlane_collector.h"
#include "support/test_task_id.h"
#include "host/run_boundary.h"
#include "host/raii_scope_guard.h"
#include "profiler_test_allocator.h"

#if defined(__linux__)
#include "support/frequency_driver.h"

namespace {
struct PublicationGate {
    std::mutex mutex;
    std::condition_variable cv;
    bool entered{false};
    bool released{false};
    void arrive() {
        std::unique_lock<std::mutex> lock(mutex);
        entered = true;
        cv.notify_all();
        cv.wait(lock, [this] {
            return released;
        });
    }
    bool wait_entered() {
        std::unique_lock<std::mutex> lock(mutex);
        return cv.wait_for(lock, std::chrono::seconds(8), [this] {
            return entered;
        });
    }
    void release() {
        std::lock_guard<std::mutex> lock(mutex);
        released = true;
        cv.notify_all();
    }
};
std::atomic<PublicationGate *> publication_gate{nullptr};
std::atomic<PublicationGate *> retirement_gate{nullptr};
std::atomic<void *> retirement_storage{nullptr};
std::atomic<pthread_mutex_t *> retirement_mutex{nullptr};
thread_local pthread_mutex_t *inspect_mutex = nullptr;
thread_local PublicationGate *inspect_gate = nullptr;
thread_local size_t fail_merge_allocation_bytes = 0;
thread_local size_t failed_merge_allocation_bytes = 0;
}  // namespace
struct ChipSwimlaneCollectorTestPeer {
    static void *preparation_storage(ChipSwimlaneCollector &collector, uint64_t epoch) {
        std::lock_guard<std::mutex> lock(collector.retained_mu_);
        const int slot = collector.find_run_slot(epoch);
        if (slot < 0) return nullptr;
        return collector.retained_runs_[static_cast<size_t>(slot)].pending.host_submit_records.data();
    }
    static std::mutex &admission_mutex(ChipSwimlaneCollector &collector) { return collector.retained_mu_; }
    static void stop_writer(ChipSwimlaneCollector &collector) { collector.stop_run_writer(); }
    static void start_writer(ChipSwimlaneCollector &collector) { collector.start_run_writer(); }
    static void service_writer(ChipSwimlaneCollector &collector) { collector.service_retained_runs(); }
};
extern "C" int __real_pthread_mutex_lock(pthread_mutex_t *mutex);
extern "C" int __wrap_pthread_mutex_lock(pthread_mutex_t *mutex) {
    if (mutex == inspect_mutex && inspect_gate != nullptr) {
        auto *gate = inspect_gate;
        inspect_gate = nullptr;
        gate->arrive();
    }
    return __real_pthread_mutex_lock(mutex);
}
extern "C" void *__real__ZnwmSt11align_val_t(size_t size, std::align_val_t alignment);
extern "C" void *__wrap__ZnwmSt11align_val_t(size_t size, std::align_val_t alignment) {
    if (fail_merge_allocation_bytes != 0 && size == fail_merge_allocation_bytes) {
        fail_merge_allocation_bytes = 0;
        failed_merge_allocation_bytes = size;
        throw std::bad_alloc{};
    }
    return __real__ZnwmSt11align_val_t(size, alignment);
}
extern "C" void __real__ZdlPv(void *storage) noexcept;
extern "C" void __wrap__ZdlPv(void *storage) noexcept {
    auto *gate = retirement_gate.load(std::memory_order_acquire);
    if (gate != nullptr && storage == retirement_storage.load(std::memory_order_acquire)) gate->arrive();
    __real__ZdlPv(storage);
}
extern "C" void __real__ZdlPvm(void *storage, size_t size) noexcept;
extern "C" void __wrap__ZdlPvm(void *storage, size_t size) noexcept {
    auto *gate = retirement_gate.load(std::memory_order_acquire);
    if (gate != nullptr && storage == retirement_storage.load(std::memory_order_acquire)) gate->arrive();
    __real__ZdlPvm(storage, size);
}
extern "C" int __real_link(const char *oldpath, const char *newpath);
extern "C" int __wrap_link(const char *oldpath, const char *newpath) {
    auto *gate = publication_gate.load(std::memory_order_acquire);
    if (gate != nullptr && std::filesystem::path(newpath).filename() == "records_e57001.json") gate->arrive();
    const bool failure_case = std::filesystem::path(newpath).filename() == "records_e9401.json";
    const int result = __real_link(oldpath, newpath);
    if (result != 0 && failure_case) {
        // The writer next takes this mutex when publishing the slot as Free.
        inspect_mutex = retirement_mutex.load(std::memory_order_acquire);
        inspect_gate = retirement_gate.load(std::memory_order_acquire);
    }
    return result;
}
#endif

namespace fs = std::filesystem;

namespace {

void *retained_alloc(size_t size) { return profiler_test_calloc(size); }

// An allocator that runs out after a fixed number of successful calls, so a
// collector's `init()` fails part-way and its rollback guard runs.
int g_alloc_budget = -1;

void *retained_alloc_limited(size_t size) {
    if (g_alloc_budget == 0) return nullptr;
    if (g_alloc_budget > 0) g_alloc_budget--;
    return profiler_test_calloc(size);
}

int retained_free(void *ptr) {
    std::free(ptr);
    return 0;
}

// A free that reports failure while still reclaiming the memory, so the case
// leaks nothing and the collector sees only the status a real failure carries.
int retained_free_failing(void *ptr) {
    std::free(ptr);
    return -1;
}

// A host-mapping registration that refuses, which is what drives `init()` into
// the cleanup path for a device pointer it never registered with the manager.
int retained_register_failing(void *dev_ptr, size_t size, int device_id, void **host_ptr_out) {
    (void)dev_ptr;
    (void)size;
    (void)device_id;
    if (host_ptr_out != nullptr) *host_ptr_out = nullptr;
    return -1;
}

std::thread retained_thread_factory(std::function<void()> fn) { return std::thread(std::move(fn)); }

/** A private output root per case, removed at teardown. */
class ArtifactRoot {
public:
    explicit ArtifactRoot(const char *name) {
        path_ = fs::temp_directory_path() /
                ("simpler-dfx-retained-" + std::string(name) + "-" + std::to_string(::getpid()));
        std::error_code ec;
        fs::remove_all(path_, ec);
        fs::create_directories(path_, ec);
    }
    ~ArtifactRoot() {
        std::error_code ec;
        fs::remove_all(path_, ec);
    }
    std::string str() const { return path_.string(); }
    fs::path path() const { return path_; }

private:
    fs::path path_;
};

fs::path execution_file(const fs::path &recording, uint64_t sequence) {
    return recording / ("execution_" + std::to_string(sequence)) / "chip_swimlane_records.json";
}

size_t execution_files(const fs::path &root) {
    size_t count = 0;
    for (const auto &entry : fs::recursive_directory_iterator(root)) {
        if (entry.path().filename() == "chip_swimlane_records.json") ++count;
    }
    return count;
}

/** Non-END exports use the collector's own reserved artifact directories. */
std::vector<fs::path> published_files(const fs::path &root) {
    std::vector<fs::path> found;
    std::error_code ec;
    for (const auto &dir : fs::directory_iterator(root, ec)) {
        if (!dir.is_directory()) continue;
        for (const auto &entry : fs::directory_iterator(dir.path(), ec)) {
            const std::string name = entry.path().filename().string();
            if (name.rfind("records_e", 0) == 0 && entry.path().extension() == ".json") found.push_back(entry.path());
        }
    }
    return found;
}

std::string read_file(const fs::path &p) {
    std::ifstream in(p);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

/**
 * The one file a given epoch published, wherever its run reserved a directory.
 *
 * Found by the per-run file name rather than by a directory index: which
 * `swimlane-<k>` a run took is a reservation detail, and a case that asserted
 * one would be asserting the layout instead of the ownership it cares about.
 */
fs::path published_file_for_epoch(const fs::path &root, uint64_t epoch) {
    const std::string wanted = "records_e" + std::to_string(epoch) + ".json";
    for (const auto &path : published_files(root)) {
        if (path.filename().string() == wanted) return path;
    }
    return {};
}

/**
 * Ordered teardown for a collector a case started for itself.
 *
 * A failed `ASSERT_*` returns from the case body, so this belongs on a
 * destructor rather than at the end of the function: stop admitting, join the
 * writer, then join the readers and free. Every step is idempotent, so a case
 * that tears its collector down explicitly — with a free callback of its own,
 * say — leaves this with nothing to do.
 */
class RetainedRunsTeardown {
public:
    RetainedRunsTeardown(ChipSwimlaneCollector &collector, ChipSwimlaneFreeCallback free_cb) :
        collector_(collector),
        free_cb_(std::move(free_cb)) {}
    RetainedRunsTeardown(const RetainedRunsTeardown &) = delete;
    RetainedRunsTeardown &operator=(const RetainedRunsTeardown &) = delete;
    ~RetainedRunsTeardown() {
        collector_.finish_retained_runs();
        collector_.stop();
        collector_.finalize(nullptr, free_cb_);
    }

private:
    ChipSwimlaneCollector &collector_;
    ChipSwimlaneFreeCallback free_cb_;
};

/**
 * One collector with its threads running and a retained run.
 *
 * `aicpu_thread_num` is what gives the run more than one device ready queue,
 * which the cross-queue case needs: a queue is owned by exactly one drain
 * thread and its target may only ever be discharged by its own traffic.
 */
struct RetainedRunsFixture {
    ChipSwimlaneCollector collector;
    ArtifactRoot dir;
    int num_aicore;
    ChipSwimlaneLevel level;

    RetainedRunsFixture(
        const char *name, int cores, int threads, size_t budget_bytes = 0,
        ChipSwimlaneLevel collection_level = ChipSwimlaneLevel::TASK_TIMING, bool host_orchestrated = false,
        simpler::dfx::SocFrequency::Factory frequency = nullptr, simpler::dfx::DeviceFrequencyConfig device = {},
        ChipSwimlaneAllocCallback alloc = retained_alloc
    ) :
        dir(name),
        num_aicore(cores),
        level(collection_level) {
        collector.configure_retained_runs(
            /*retain_across_runs=*/true, budget_bytes != 0 ? budget_bytes : simpler::dfx::runs::kDefaultBudgetBytes
        );
        // Before init, as the runner publishes it: initialize() reads this when
        // it decides whether to size a device orch-phase pool.
        if (host_orchestrated) collector.set_host_orchestrated(true);
        EXPECT_EQ(
            collector.initialize(
                cores, threads, /*device_id=*/0, level, alloc, nullptr, retained_free, nullptr, frequency,
                std::move(device)
            ),
            0
        );
        collector.start(retained_thread_factory);
    }

    ~RetainedRunsFixture() {
        collector.finish_retained_runs();
        collector.stop();
        collector.finalize(nullptr, retained_free);
    }

    void *shm() { return collector.get_chip_swimlane_setup_device_ptr(); }

    /**
     * Admit the epoch the way the lane does.
     *
     * `run_begin` does not park for capacity: it runs under the caller's lane
     * mutex, where waiting would stop the very retirement that frees a bucket,
     * so a full bucket table is reported as a refusal and the caller
     * re-attempts outside both locks. This is that caller. A refusal naming
     * anything other than capacity is final and is returned as one.
     */
    bool admit(uint64_t epoch, const CoreType *types = nullptr) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (true) {
            auto why = simpler::dfx::runs::AdmissionRefusal::None;
            if (collector.run_begin(epoch, dir.str(), level, types, types ? num_aicore : 0, false, nullptr, &why))
                return true;
            if (why != simpler::dfx::runs::AdmissionRefusal::Capacity) return false;
            if (std::chrono::steady_clock::now() >= deadline) return false;
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
    }

    /** Open a run: arm its bank, admit the epoch, bring the device side up. */
    void begin(uint64_t epoch, const CoreType *types = nullptr) {
        ASSERT_NE(shm(), nullptr);
        EXPECT_TRUE(admit(epoch, types)) << "epoch " << epoch << " was never admitted";
        simpler::dfx::device_execution::current.recording_key = epoch;
        set_chip_swimlane_enabled(true);
        set_platform_chip_swimlane_base(reinterpret_cast<uint64_t>(shm()));
        set_platform_chip_swimlane_aicore_rotation_table(0);
        // Taken by epoch, then armed — the order the runner uses. A bank is held by whichever
        // epoch acquired it, and `run_close` resolves the one to read back from that mapping, so
        // arming an index the collector never handed out leaves the run with no bank and its
        // close with no terminal to prove completion from. Arming alone was enough only while the
        // caller named the index at close.
        const int bank = collector.acquire_run_terminal_bank(epoch);
        ASSERT_GE(bank, 0) << "no terminal bank was free for epoch " << epoch;
        set_platform_chip_swimlane_run_terminal_bank(
            reinterpret_cast<uint64_t>(collector.arm_run_terminal_bank(static_cast<uint32_t>(bank), epoch))
        );
        chip_swimlane_aicpu_init(num_aicore, level);
    }

    /** Dispatch AICore records on `core_id`, writing each slot the host keeps. */
    void dispatch(int core_id, int records) {
        auto *ac_state = get_aicore_buffer_state(shm(), core_id);
        for (int i = 0; i < records; i++) {
            chip_swimlane_aicpu_on_aicore_dispatch(core_id, /*thread_idx=*/0, static_cast<uint32_t>(i + 1));
            auto *buf = reinterpret_cast<ChipSwimlaneAicoreTaskBuffer *>(ac_state->head.current_buf_ptr);
            if (buf == nullptr) continue;
            const uint32_t slot = ac_state->head.live_record_count > 0 ? ac_state->head.live_record_count - 1 : 0;
            if (slot >= static_cast<uint32_t>(PLATFORM_AICORE_BUFFER_SIZE)) continue;
            buf->records[slot].start_time = 1000 + static_cast<uint64_t>(i);
            buf->records[slot].end_time = 2000 + static_cast<uint64_t>(i);
            buf->records[slot].reg_task_id = static_cast<uint32_t>(i + 1);
            if constexpr (std::string_view{CHIP_SWIMLANE_ARCHITECTURE_NAME} == "a5" &&
                          std::string_view{SIMPLER_RUNTIME_NAME} == "host_build_graph") {
                buf->records[slot].percounter_block_shape = 1u << 16;
            }
        }
    }

    /** Close the device side of a run, then hand the run to the writer. */
    void close(uint64_t epoch, const int *cores, int core_num, int thread_idx = 0) {
        chip_swimlane_aicpu_flush(thread_idx, cores, core_num);
        collector.run_close(epoch, /*device_execution_complete=*/true);
    }

    /**
     * Close a run the way both runner bases do: whatever this run produced on
     * the host reaches the collector through the shared boundary helper, which
     * is what orders it against the epoch's metadata snapshot.
     */
    template <typename PublishHostState>
    void close_through_boundary(uint64_t epoch, const int *cores, int core_num, PublishHostState &&publish) {
        chip_swimlane_aicpu_flush(/*thread_idx=*/0, cores, core_num);
        simpler::dfx::runs::close_run_boundary(
            collector, epoch, /*device_execution_complete=*/true, /*device_producers_stopped=*/false,
            std::forward<PublishHostState>(publish)
        );
    }

    bool wait_for_files(size_t count, int timeout_ms = 8000) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        while (std::chrono::steady_clock::now() < deadline) {
            if (published_files(dir.path()).size() >= count) return true;
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        return published_files(dir.path()).size() >= count;
    }
};

/** Count only the compact row arrays in the two task streams. */
size_t task_rows(std::string_view body) {
    auto count = [&](std::string_view section) {
        const auto begin = body.find(section);
        if (begin == std::string_view::npos) return size_t{0};
        const auto open = body.find('[', begin);
        if (open == std::string_view::npos) return size_t{0};
        size_t rows = 0;
        size_t depth = 1;
        for (auto i = open + 1; i < body.size() && depth != 0; ++i) {
            if (body[i] == '[' && ++depth == 2) ++rows;
            if (body[i] == ']') --depth;
        }
        return rows;
    };
    return count("\"aicore_tasks\": [") + count("\"scheduler_tasks\": {\n    \"producer\":");
}

/**
 * `count` host submit records, the shape a run hands the collector at its
 * boundary. The count is what tells two runs' publications apart in the
 * artifact: the writer reports it as `recorded_records`, in a metadata block
 * every level emits, where the rows themselves are rendered only from
 * SCHED_PHASES up.
 */
std::vector<HostPhaseRecord> host_submit_rows(size_t count) {
    std::vector<HostPhaseRecord> rows(count);
    for (size_t i = 0; i < count; i++) {
        rows[i].start_ns = 100 + i;
        rows[i].end_ns = 200 + i;
        rows[i].payload = 4000 + i;
        rows[i].kind = 0;
        rows[i].index = static_cast<uint32_t>(i + 1);
        rows[i].thread_id = 7;
        rows[i]._pad = 0;
    }
    return rows;
}

/** The writer's rendering of how many host submit records an epoch carries. */
std::string recorded_records_field(size_t count) { return "\"recorded_records\": " + std::to_string(count); }

/**
 * A collector with a retained run but no reader threads started.
 *
 * This is the shape every unprovable close has: with no collector shard
 * polling, no reference-release acknowledgement can ever land, so the collector
 * reaches its fatal and quarantine paths through production code rather than
 * through an injected failure.
 */
struct ReaderlessCollector {
    ChipSwimlaneCollector collector;
    ArtifactRoot dir;

    explicit ReaderlessCollector(const char *name) :
        dir(name) {
        EXPECT_EQ(
            collector.initialize(
                /*cores=*/1, /*threads=*/1, /*device_id=*/0, ChipSwimlaneLevel::TASK_TIMING, retained_alloc, nullptr,
                retained_free
            ),
            0
        );
        collector.configure_retained_runs(/*retain_across_runs=*/true, simpler::dfx::runs::kDefaultBudgetBytes);
    }

    /**
     * Wait until a seal has marked storage as held pending the reader join.
     *
     * The seal happens on the writer's own thread, and a `finish` or a `flush`
     * on a collector that is already fatal returns on that fatal rather than
     * waiting for it — which is the right contract, because nothing the writer
     * could still do would change a fatal answer. So a case that is about the
     * verdict has to await the verdict itself.
     *
     * The deferral flag and not the verdict count: `finish_retained_run`
     * records the row first and raises the flag after retiring the cut, so a
     * wait on the count could observe the flag still unset. This is the last
     * thing the quarantine branch publishes before the fatal, so everything
     * that branch does is visible once it is true.
     *
     * Bounded, and an expired deadline fails the caller: the writer is alive
     * here and `run_close` has already bumped its progress counter, so a
     * verdict that never arrives is a defect and not a slow machine.
     */
    bool wait_for_deferred_release(int timeout_ms = 8000) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        while (std::chrono::steady_clock::now() < deadline) {
            if (collector.retained_run_stats_for_test().release_deferred) return true;
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        return collector.retained_run_stats_for_test().release_deferred;
    }
};

}  // namespace

// Three runs in a row, with nobody calling flush. The writer is what frees a
// bucket, so if publication were only a caller's job the third admission would
// be refused for capacity until its deadline against a two-bucket cap.
TEST(ChipSwimlaneRetainedRunsTest, ThreeRunsProgressWithoutAnyFlush) {
    RetainedRunsFixture fx("progress", /*cores=*/1, /*threads=*/1);
    const int cores[] = {0};
    for (uint64_t epoch = 9001; epoch <= 9003; epoch++) {
        fx.begin(epoch);
        fx.dispatch(/*core_id=*/0, 4);
        fx.close(epoch, cores, 1);
    }
    EXPECT_TRUE(fx.wait_for_files(3)) << "the writer did not publish on its own";

    std::string error;
    EXPECT_TRUE(fx.collector.flush_retained_runs(4000, &error)) << error;
    const auto files = published_files(fx.dir.path());
    ASSERT_EQ(files.size(), 3u);
    for (const auto &f : files) {
        const std::string body = read_file(f);
        EXPECT_NE(body.find("\"collection\""), std::string::npos) << f.string();
        EXPECT_NE(body.find("\"session_id\""), std::string::npos);
    }
}

// A predecessor's records survive a successor's admission. This is the whole
// point of the per-epoch store: the legacy `begin_run` wipes one shared set,
// which would take N's buffers away while they are still arriving.
TEST(ChipSwimlaneRetainedRunsTest, PredecessorRecordsSurviveSuccessorAdmission) {
    RetainedRunsFixture fx("overlap", /*cores=*/1, /*threads=*/1);
    const int cores[] = {0};
    constexpr uint64_t kFirst = 9101;
    constexpr uint64_t kSecond = 9102;

    fx.begin(kFirst);
    fx.dispatch(/*core_id=*/0, 6);
    chip_swimlane_aicpu_flush(0, cores, 1);
    // The successor is admitted before the predecessor is sealed.
    fx.collector.run_close(kFirst, true);
    fx.begin(kSecond);
    fx.dispatch(/*core_id=*/0, 2);
    fx.close(kSecond, cores, 1);

    ASSERT_TRUE(fx.wait_for_files(2));
    bool saw_first = false;
    for (const auto &f : published_files(fx.dir.path())) {
        if (f.filename().string() == "records_e" + std::to_string(kFirst) + ".json") {
            saw_first = true;
            const std::string body = read_file(f);
            EXPECT_EQ(task_rows(body), 6u) << "the predecessor's records did not reach its artifact";
        }
    }
    EXPECT_TRUE(saw_first);
}

// The refusal side of the same invariant: a run the collector will not admit
// must leave the predecessor's store untouched. `run_begin` returning false is
// an admission result, so the runner fails the run on it rather than falling
// back to `begin_run` — whose reset is what would take the predecessor's
// records away. Nothing here calls `begin_run`, which is the point: the
// predecessor's record count is what proves no reset happened.
TEST(ChipSwimlaneRetainedRunsTest, ARefusedAdmissionKeepsThePredecessorsRecords) {
    RetainedRunsFixture fx("refusal", /*cores=*/1, /*threads=*/1);
    constexpr uint64_t kFirst = 9121;
    constexpr uint64_t kSecond = 9122;

    fx.begin(kFirst);
    // Handed straight to the collector: no producer is running on this shard,
    // so this thread is its only writer, and the count is then exact rather
    // than a wait.
    ChipSwimlaneAicoreTaskBuffer held{};
    held.recording_key = kFirst;
    held.count = 3;
    for (uint32_t i = 0; i < held.count; i++) {
        held.records[i].start_time = 4000 + i;
        held.records[i].end_time = 5000 + i;
    }
    ReadyBufferInfo info{};
    info.type = ProfBufferType::AICORE_TASK;
    info.index = 0;
    info.dev_buffer_ptr = &held;
    info.host_buffer_ptr = &held;
    fx.collector.on_buffer_collected(info, /*collector_shard=*/0);
    ASSERT_EQ(fx.collector.collected_aicore_records_for_test()[0].size(), 3u);

    // Joining the reader shards is what makes the next admission unprovable:
    // no shard is left to acknowledge the run table, so the collector refuses
    // the successor and records its own fatal — a refusal reached through
    // production code rather than an injected failure.
    fx.collector.stop();
    EXPECT_FALSE(fx.collector.run_begin(kSecond, fx.dir.str(), ChipSwimlaneLevel::TASK_TIMING, nullptr, 0, false));
    EXPECT_TRUE(fx.collector.retained_run_stats_for_test().fatal);

    EXPECT_EQ(fx.collector.collected_aicore_records_for_test()[0].size(), 3u)
        << "the refused admission dropped the predecessor's records";
    EXPECT_TRUE(published_files(fx.dir.path()).empty()) << "a run that was never admitted published an artifact";
}

// A run the collectors admitted and nothing submitted for gives its slot back.
// Left in place it is invisible to both the writer and a flush — it has no
// target — so it would hold retained capacity for the collector's whole life.
// Two rollbacks through the same single free slot are what prove the capacity
// actually comes back, and a predecessor open across both must come through
// untouched. The slot count is asserted before the second admission, because a
// capacity wait is what an unreleased slot would produce.
TEST(ChipSwimlaneRetainedRunsTest, UnlaunchedRunsGiveTheirSlotsBackAndKeepAPredecessor) {
    RetainedRunsFixture fx("abandon", /*cores=*/1, /*threads=*/1);
    const int cores[] = {0};
    constexpr uint64_t kKept = 9601;
    constexpr uint64_t kFirstRolled = 9602;
    constexpr uint64_t kSecondRolled = 9603;

    // A predecessor that stays open across every rollback below, with records
    // handed straight to the collector: no producer runs on this shard, so
    // this thread is its only writer and the count is exact.
    fx.begin(kKept);
    ChipSwimlaneAicoreTaskBuffer held{};
    held.recording_key = kKept;
    held.count = 4;
    for (uint32_t i = 0; i < held.count; i++) {
        held.records[i].start_time = 7000 + i;
        held.records[i].end_time = 8000 + i;
    }
    ReadyBufferInfo info{};
    info.type = ProfBufferType::AICORE_TASK;
    info.index = 0;
    info.dev_buffer_ptr = &held;
    info.host_buffer_ptr = &held;
    fx.collector.on_buffer_collected(info, /*collector_shard=*/0);
    ASSERT_EQ(fx.collector.collected_aicore_records_for_test()[0].size(), 4u);

    // Admitted, then withdrawn without a launch — the shape a transaction that
    // ends at `NotStarted` leaves behind.
    ASSERT_TRUE(fx.collector.run_begin(kFirstRolled, fx.dir.str(), ChipSwimlaneLevel::TASK_TIMING, nullptr, 0, false));
    ASSERT_EQ(fx.collector.retained_run_stats_for_test().open_slots, 2u);
    ASSERT_TRUE(fx.collector.abandon_run(kFirstRolled)) << "the withdrawal could not prove the references released";
    ASSERT_EQ(fx.collector.retained_run_stats_for_test().open_slots, 1u)
        << "the unlaunched run kept its slot, so retained capacity is gone for good";

    // The same free slot again: only a rollback that really released it can
    // admit this one without waiting for capacity.
    ASSERT_TRUE(fx.collector.run_begin(kSecondRolled, fx.dir.str(), ChipSwimlaneLevel::TASK_TIMING, nullptr, 0, false));
    ASSERT_TRUE(fx.collector.abandon_run(kSecondRolled));
    EXPECT_EQ(fx.collector.retained_run_stats_for_test().open_slots, 1u);

    EXPECT_EQ(fx.collector.collected_aicore_records_for_test()[0].size(), 4u)
        << "a rollback took the predecessor's records";
    EXPECT_TRUE(published_files(fx.dir.path()).empty()) << "a run that submitted nothing published an artifact";
    EXPECT_FALSE(fx.collector.retained_run_stats_for_test().fatal);

    // And no rollback is remembered as a lost artifact: the predecessor
    // publishes and the flush is clean.
    fx.close(kKept, cores, 1);
    ASSERT_TRUE(fx.wait_for_files(1));
    std::string error;
    EXPECT_TRUE(fx.collector.flush_retained_runs(4000, &error)) << error;
    EXPECT_EQ(published_files(fx.dir.path()).size(), 1u) << "a withdrawn run left an artifact of its own";
}

// The other half of the same rollback: a withdrawal whose acknowledgement
// cannot land must publish that it failed before it reports anything. The
// deferral flag, the sticky fatal and the waiter wakeup are what a capacity
// claim and a flush barrier read, and this path runs where an allocation may
// have just failed — so the slot stays occupied and every one of those is set,
// rather than the bucket being left mid-withdrawal with nothing said about it.
TEST(ChipSwimlaneRetainedRunsTest, AnUnprovableWithdrawalQuarantinesAndPublishesItsFailure) {
    RetainedRunsFixture fx("abandonfail", /*cores=*/1, /*threads=*/1);
    constexpr uint64_t kEpoch = 9611;

    fx.begin(kEpoch);
    ASSERT_FALSE(fx.collector.retained_run_stats_for_test().fatal);

    // Joining the reader shards is what makes the withdrawal unprovable: no
    // shard is left to acknowledge that it dropped its reference.
    fx.collector.stop();
    EXPECT_FALSE(fx.collector.abandon_run(kEpoch)) << "a withdrawal no shard acknowledged reported success";

    const auto stats = fx.collector.retained_run_stats_for_test();
    EXPECT_EQ(stats.open_slots, 1u) << "storage was released without proof that its readers had let go";
    EXPECT_EQ(stats.quarantined, 1u) << "the unprovable withdrawal reached no quarantine verdict";
    EXPECT_TRUE(stats.release_deferred) << "storage was not marked as held pending the reader join";
    EXPECT_TRUE(stats.fatal) << "a waiter would have no way to learn the withdrawal failed";
    EXPECT_TRUE(published_files(fx.dir.path()).empty()) << "a withdrawn run published an artifact";

    // A flush reports the failure rather than reading the empty per-epoch rows
    // as a clean collector.
    std::string error;
    EXPECT_FALSE(fx.collector.flush_retained_runs(200, &error));
    EXPECT_NE(error.find("fatal"), std::string::npos) << error;
}

// A predecessor's AICore buffer that arrives *after* the successor was armed is
// still the predecessor's. The arm moves the collector's "most recently armed
// run", so comparing a record's stamp against that field classifies every late
// predecessor buffer as foreign — the normal case here, not an exception — and
// publishes an artifact that lists the rows while reporting none collected.
// AICore is its own path: it is the only producer class whose records carry a
// per-buffer identity decision, so the AICPU-record cases above do not cover
// it.
TEST(ChipSwimlaneRetainedRunsTest, LatePredecessorAicoreBufferCountsAsItsOwnEpochsRecords) {
    RetainedRunsFixture fx("lateaicore", /*cores=*/1, /*threads=*/1);
    const int cores[] = {0};
    constexpr uint64_t kFirst = 9111;
    constexpr uint64_t kSecond = 9112;

    fx.begin(kFirst);
    // Admitting and arming the successor is what moves the armed epoch off the
    // predecessor while the predecessor is still open.
    fx.begin(kSecond);

    // The predecessor's buffer, delivered now. Handed straight to the collector
    // so the arrival is ordered after the successor's arm by construction
    // rather than by timing; no producer is running on this shard, so this
    // thread is its only writer.
    ChipSwimlaneAicoreTaskBuffer late{};
    late.recording_key = kFirst;
    late.count = 2;
    late.records[0].start_time = 4000;
    late.records[0].end_time = 5000;
    late.records[1].start_time = 4001;
    late.records[1].end_time = 5001;
    ReadyBufferInfo info{};
    info.type = ProfBufferType::AICORE_TASK;
    info.index = 0;
    info.dev_buffer_ptr = &late;
    info.host_buffer_ptr = &late;
    fx.collector.on_buffer_collected(info, /*collector_shard=*/0);

    fx.close(kFirst, cores, 1);
    fx.close(kSecond, cores, 1);
    ASSERT_TRUE(fx.wait_for_files(2));

    const auto stats = fx.collector.retained_run_stats_for_test();
    EXPECT_EQ(stats.aicore_collected, 2u) << "the late buffer's records were not counted as their epoch's";
    EXPECT_EQ(stats.aicore_foreign, 0u) << "a record was charged to an identity its own epoch did not have";
    EXPECT_EQ(stats.unknown_recording, 0u);
    EXPECT_EQ(stats.late_after_seal, 0u);

    // And the rows are in the predecessor's file, so the count above describes
    // the same records the artifact publishes.
    bool saw_first = false;
    for (const auto &f : published_files(fx.dir.path())) {
        if (f.filename().string() != "records_e" + std::to_string(kFirst) + ".json") continue;
        saw_first = true;
        EXPECT_EQ(task_rows(read_file(f)), 2u);
    }
    EXPECT_TRUE(saw_first);
}

// Two device ready queues, one owner each. A queue's target may only be
// discharged by its own traffic: sustained work on queue 0 must not settle a
// run whose buffer is still sitting on queue 1.
TEST(ChipSwimlaneRetainedRunsTest, OneQueuesTrafficDoesNotDischargeAnother) {
    RetainedRunsFixture fx("twoqueue", /*cores=*/2, /*threads=*/2);
    const int all_cores[] = {0, 1};
    constexpr uint64_t kEpoch = 9201;

    fx.begin(kEpoch);
    // Core 0 is served by thread 0's queue, core 1 by thread 1's.
    fx.dispatch(/*core_id=*/0, 3);
    fx.dispatch(/*core_id=*/1, 5);
    chip_swimlane_aicpu_flush(/*thread_idx=*/0, &all_cores[0], 1);
    chip_swimlane_aicpu_flush(/*thread_idx=*/1, &all_cores[1], 1);
    fx.collector.run_close(kEpoch, true);

    ASSERT_TRUE(fx.wait_for_files(1));
    const auto files = published_files(fx.dir.path());
    ASSERT_EQ(files.size(), 1u);
    const std::string body = read_file(files[0]);
    // Both queues' records are in the one artifact, which is only true if the
    // cut waited for both targets.
    EXPECT_NE(body.find("\"processing_complete\": true"), std::string::npos) << body.substr(0, 400);
}

// A run whose device execution never completed has no terminal to read. It
// still has to reach a verdict and release its slot, or two such runs would
// strand the capacity for the rest of the process.
TEST(ChipSwimlaneRetainedRunsTest, RunWithoutTerminalStillPublishesAndReleasesItsSlot) {
    RetainedRunsFixture fx("noterminal", /*cores=*/1, /*threads=*/1);
    const int cores[] = {0};
    constexpr uint64_t kEpoch = 9301;

    fx.begin(kEpoch);
    fx.dispatch(/*core_id=*/0, 2);
    chip_swimlane_aicpu_flush(0, cores, 1);
    // device_execution_complete = false: the recovery path, where the bank says
    // nothing about this run.
    fx.collector.run_close(kEpoch, /*device_execution_complete=*/false);

    ASSERT_TRUE(fx.wait_for_files(1));
    const std::string body = read_file(published_files(fx.dir.path())[0]);
    EXPECT_NE(body.find("\"processing_complete\": false"), std::string::npos) << body.substr(0, 400);
    EXPECT_NE(body.find("partial_cut_unknown"), std::string::npos);

    // The artifact exists one step before the slot does: the writer publishes
    // the file, then records the verdict, retires the cut and only then hands
    // the slot back. So the release is waited for on its own, on the barrier the
    // writer wakes when a slot goes free — and a cut-unknown run leaves a
    // readable artifact, which is a verdict and not a flush failure.
    std::string error;
    ASSERT_TRUE(fx.collector.flush_retained_runs(8000, &error)) << error;

    // The slot came back: a further run is admitted without waiting.
    const auto stats = fx.collector.retained_run_stats_for_test();
    EXPECT_EQ(stats.open_slots, 0u);
    EXPECT_FALSE(stats.fatal);
}

// The same failed run, with the producer-stop proof its simulated device can
// give: the snapshot is still not read — the run never reached its terminal
// publication — but the bank goes back instead of being withdrawn, because
// nothing can be writing into it. A retained close has to agree with the
// non-retaining one here, since the capacity it consumes is the same table.
TEST(ChipSwimlaneRetainedRunsTest, AFailedRunWhoseProducersStoppedReturnsItsBankUnread) {
    RetainedRunsFixture fx("stoppedproducers", /*cores=*/1, /*threads=*/1);
    const int cores[] = {0};
    constexpr uint64_t kEpoch = 9311;

    fx.begin(kEpoch);
    fx.dispatch(/*core_id=*/0, 2);
    chip_swimlane_aicpu_flush(0, cores, 1);
    ASSERT_GE(fx.collector.run_terminal_bank_of(kEpoch), 0) << "this run never held a bank to settle";

    fx.collector.run_close(kEpoch, /*device_execution_complete=*/false, /*device_producers_stopped=*/true);

    EXPECT_EQ(fx.collector.run_terminal_bank_of(kEpoch), -1) << "a settled run still holds its bank";
    EXPECT_EQ(fx.collector.quarantined_run_terminal_banks(), 0)
        << "a failure with its producers proved stopped withdrew the bank anyway";
    // Unread, not reported as this run's accounting: the artifact still carries
    // the incomplete verdict a run that never finished must carry.
    ASSERT_TRUE(fx.wait_for_files(1));
    const std::string body = read_file(published_files(fx.dir.path())[0]);
    EXPECT_NE(body.find("\"processing_complete\": false"), std::string::npos) << body.substr(0, 400);
    EXPECT_NE(body.find("partial_cut_unknown"), std::string::npos);
}

// A publication that cannot happen must not be silently forgotten: no file, an
// error from flush, and the slot still released so the collector keeps running.
TEST(ChipSwimlaneRetainedRunsTest, WriteFailureIsReportedAndStillReleasesTheSlot) {
#if defined(__linux__)
    PublicationGate retirement;
    PublicationGate observation;
    std::thread waiter;
    bool returned = false;
#endif
    std::string error;
    std::chrono::steady_clock::time_point deadline;
    bool reported = false;
    RetainedRunsFixture fx("writefail", /*cores=*/1, /*threads=*/1);
#if defined(__linux__)
    struct ReleaseWaiter {
        PublicationGate &retirement;
        PublicationGate &observation;
        std::thread &waiter;
        ~ReleaseWaiter() {
            retirement_mutex.store(nullptr, std::memory_order_release);
            retirement_gate.store(nullptr, std::memory_order_release);
            retirement.release();
            observation.release();
            if (waiter.joinable()) waiter.join();
        }
    } release{retirement, observation, waiter};
    retirement_gate.store(&retirement, std::memory_order_release);
    retirement_mutex.store(
        ChipSwimlaneCollectorTestPeer::admission_mutex(fx.collector).native_handle(), std::memory_order_release
    );
#endif
    const int cores[] = {0};
    constexpr uint64_t kEpoch = 9401;

    fx.begin(kEpoch);
    fx.dispatch(/*core_id=*/0, 2);

    // Occupy the exact path this run will publish to. `link` refuses to
    // replace, so the run reports a collision instead of overwriting.
    fs::path taken;
    for (const auto &entry : fs::directory_iterator(fx.dir.path())) {
        if (entry.is_directory()) taken = entry.path() / ("records_e" + std::to_string(kEpoch) + ".json");
    }
    ASSERT_FALSE(taken.empty());
    {
        std::ofstream squatter(taken);
        squatter << "not this run's artifact";
    }

    fx.close(kEpoch, cores, 1);

    deadline = std::chrono::steady_clock::now() + std::chrono::seconds(8);
    auto wait_for_failure_and_retirement = [&] {
#if defined(__linux__)
        bool observed = false;
#endif
        while (std::chrono::steady_clock::now() < deadline) {
            if (!fx.collector.flush_retained_runs(200, &error)) {
                reported = true;
                if (fx.collector.retained_run_stats_for_test().open_slots == 0) break;
            }
#if defined(__linux__)
            if (!observed) {
                observed = true;
                observation.arrive();
            }
#endif
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
#if defined(__linux__)
        returned = true;
        if (!observed) observation.arrive();
#endif
    };
#if defined(__linux__)
    auto wait_entered = [&deadline](PublicationGate &gate) {
        std::unique_lock<std::mutex> lock(gate.mutex);
        return gate.cv.wait_until(lock, deadline, [&gate] {
            return gate.entered;
        });
    };
    ASSERT_TRUE(wait_entered(retirement)) << "the failed publisher did not reach slot retirement";
    waiter = std::thread(wait_for_failure_and_retirement);
    ASSERT_TRUE(wait_entered(observation)) << "the flush waiter did not report its decision";
    EXPECT_TRUE(reported);
    EXPECT_NE(error.find("write_failed"), std::string::npos) << error;
    EXPECT_EQ(fx.collector.retained_run_stats_for_test().open_slots, 1u);
    EXPECT_FALSE(returned) << "a failure report is not a slot-retirement acknowledgment";
    retirement.release();
    observation.release();
    waiter.join();
#else
    wait_for_failure_and_retirement();
#endif
    EXPECT_TRUE(reported) << "a run that produced no file was reported as a clean flush";
    EXPECT_NE(error.find("write_failed"), std::string::npos) << error;
    EXPECT_EQ(read_file(taken), "not this run's artifact") << "an existing artifact was overwritten";
    EXPECT_EQ(fx.collector.retained_run_stats_for_test().open_slots, 0u);
}

// The tombstone ring holds 16 epochs and exists to classify late buffers. A
// failure from further back than that must still be reported, which it is only
// because the collector's error summary is separate and never evicted.
TEST(ChipSwimlaneRetainedRunsTest, FailureIsRememberedPastTheTombstoneRing) {
    RetainedRunsFixture fx("memory", /*cores=*/1, /*threads=*/1);
    const int cores[] = {0};
    constexpr uint64_t kFailing = 9501;

    fx.begin(kFailing);

    // The artifact directory is reserved by the first admission, so it exists
    // only from here. The squatter occupies the name this epoch will publish
    // under, and publication is a `link` that cannot replace — so planting it
    // any time before the seal is what makes the write fail.
    fs::path taken;
    for (const auto &entry : fs::directory_iterator(fx.dir.path())) {
        if (entry.is_directory()) taken = entry.path() / ("records_e" + std::to_string(kFailing) + ".json");
    }
    ASSERT_FALSE(taken.empty());
    {
        std::ofstream squatter(taken);
        squatter << "occupied";
    }

    fx.dispatch(0, 1);
    fx.close(kFailing, cores, 1);

    // Cumulative, so every epoch below is actually awaited: a fixed count
    // stays satisfied after the first clean run and the loop would wait for
    // nothing. The squatter already matches the published-file predicate and
    // the failing epoch adds no file of its own, so the baseline is read from
    // the directory rather than assumed to be zero.
    size_t expected = published_files(fx.dir.path()).size();

    // More than a tombstone ring's worth of clean runs after the failure.
    for (uint64_t epoch = 9502; epoch <= 9522; epoch++) {
        fx.begin(epoch);
        fx.dispatch(0, 1);
        fx.close(epoch, cores, 1);
        ASSERT_TRUE(fx.wait_for_files(++expected)) << "epoch " << epoch << " never published";
    }

    std::string error;
    EXPECT_FALSE(fx.collector.flush_retained_runs(4000, &error)) << "the old failure was forgotten";
    EXPECT_NE(error.find("write_failed"), std::string::npos) << error;
    EXPECT_NE(error.find(std::to_string(kFailing)), std::string::npos) << error;
}

// A buffer whose run the collector has already sealed is counted and dropped.
// It must never append to a slot the writer has moved, and never reopen one.
TEST(ChipSwimlaneRetainedRunsTest, LateBufferForASealedEpochIsCountedNotAppended) {
    RetainedRunsFixture fx("late", /*cores=*/1, /*threads=*/1);
    const int cores[] = {0};
    constexpr uint64_t kEpoch = 9601;

    fx.begin(kEpoch);
    fx.dispatch(0, 2);
    fx.close(kEpoch, cores, 1);
    ASSERT_TRUE(fx.wait_for_files(1));

    ChipSwimlaneAicoreTaskBuffer late{};
    late.recording_key = kEpoch;
    late.count = 3;
    ReadyBufferInfo info{};
    info.type = ProfBufferType::AICORE_TASK;
    info.index = 0;
    info.dev_buffer_ptr = &late;
    info.host_buffer_ptr = &late;
    fx.collector.on_buffer_collected(info, /*collector_shard=*/0);

    const auto stats = fx.collector.retained_run_stats_for_test();
    EXPECT_EQ(stats.late_after_seal, 1u);
    EXPECT_EQ(stats.unknown_recording, 0u);
    EXPECT_EQ(published_files(fx.dir.path()).size(), 1u) << "a late buffer produced a second artifact";
}

// An epoch nobody opened is counted separately from one that was sealed: the
// two are different facts and the tombstone ring is what tells them apart.
TEST(ChipSwimlaneRetainedRunsTest, BufferForAnUnknownEpochIsCountedSeparately) {
    RetainedRunsFixture fx("unknown", /*cores=*/1, /*threads=*/1);
    fx.begin(9701);

    ChipSwimlaneAicoreTaskBuffer stray{};
    stray.recording_key = 424242;
    stray.count = 1;
    ReadyBufferInfo info{};
    info.type = ProfBufferType::AICORE_TASK;
    info.index = 0;
    info.dev_buffer_ptr = &stray;
    info.host_buffer_ptr = &stray;
    fx.collector.on_buffer_collected(info, /*collector_shard=*/0);

    const auto stats = fx.collector.retained_run_stats_for_test();
    EXPECT_EQ(stats.unknown_recording, 1u);
    EXPECT_EQ(stats.late_after_seal, 0u);
}

// A collector reserves its artifact directory by exclusive creation, so a
// second collector over the same output root cannot land on the first's files.
TEST(ChipSwimlaneRetainedRunsTest, TwoCollectorsOverOneRootReserveDistinctDirectories) {
    ArtifactRoot root("reserve");
    ChipSwimlaneCollector first;
    ChipSwimlaneCollector second;
    // Declared after both collectors, so each is torn down before it is
    // destroyed and a failed assertion below still joins their threads.
    RetainedRunsTeardown teardown_first(first, retained_free);
    RetainedRunsTeardown teardown_second(second, retained_free);
    ASSERT_EQ(first.initialize(1, 1, 0, ChipSwimlaneLevel::TASK_TIMING, retained_alloc, nullptr, retained_free), 0);
    ASSERT_EQ(second.initialize(1, 1, 0, ChipSwimlaneLevel::TASK_TIMING, retained_alloc, nullptr, retained_free), 0);
    first.configure_retained_runs(true, simpler::dfx::runs::kDefaultBudgetBytes);
    second.configure_retained_runs(true, simpler::dfx::runs::kDefaultBudgetBytes);
    // Reader shards before the first admission, the order both runner bases
    // take: admitting a run waits for every collector shard to acknowledge the
    // run table, and `initialize()` creates no shard to acknowledge it.
    first.start(retained_thread_factory);
    second.start(retained_thread_factory);
    EXPECT_TRUE(first.run_begin(1, root.str(), ChipSwimlaneLevel::TASK_TIMING, nullptr, 0, false));
    EXPECT_TRUE(second.run_begin(1, root.str(), ChipSwimlaneLevel::TASK_TIMING, nullptr, 0, false));

    int dirs = 0;
    for (const auto &entry : fs::directory_iterator(root.path())) {
        if (entry.is_directory()) dirs++;
    }
    EXPECT_EQ(dirs, 2) << "the second collector reused the first one's directory";
}

// A budget that cannot hold the fixed overhead plus a working set is refused
// when the first run asks to be retained, rather than discovered as emptiness
// later.
TEST(ChipSwimlaneRetainedRunsTest, AnUnworkableBudgetIsRefusedAtOpen) {
    ArtifactRoot root("budget");
    ChipSwimlaneCollector collector;
    ASSERT_EQ(collector.initialize(1, 1, 0, ChipSwimlaneLevel::TASK_TIMING, retained_alloc, nullptr, retained_free), 0);
    // Below the minimum working set by construction.
    collector.configure_retained_runs(/*retain_across_runs=*/true, /*budget_bytes=*/1024);
    EXPECT_FALSE(collector.run_begin(1, root.str(), ChipSwimlaneLevel::TASK_TIMING, nullptr, 0, false));
    // A refusal costs the collector nothing: the single-run path it would have
    // taken with retention off still works on it.
    collector.begin_run(root.str(), ChipSwimlaneLevel::TASK_TIMING);
    collector.finalize(nullptr, retained_free);
}

// Readiness is one latch, taken only after every step of the preparation has
// succeeded — so a preparation that failed leaves nothing a later run could
// mistake for a prepared collector, and no directory behind either. The retry
// then prepares for real, and the two idempotent exits can each be called
// twice without releasing anything a second time.
TEST(ChipSwimlaneRetainedRunsTest, AFailedPreparationLeavesNothingReadyAndRetries) {
    ArtifactRoot root("retry");
    ChipSwimlaneCollector collector;
    // The explicit exits below are this case's subject; this one only covers an
    // early return on a failed assertion, and finds nothing left to do
    // otherwise.
    RetainedRunsTeardown teardown(collector, retained_free);
    ASSERT_EQ(collector.initialize(1, 1, 0, ChipSwimlaneLevel::TASK_TIMING, retained_alloc, nullptr, retained_free), 0);

    auto artifact_dirs = [&root]() {
        int dirs = 0;
        std::error_code ec;
        for (const auto &entry : fs::directory_iterator(root.path(), ec)) {
            if (entry.is_directory()) dirs++;
        }
        return dirs;
    };

    // Reader shards before the first admission, which is the order both runner
    // bases take: admitting a run waits for every shard to acknowledge the run
    // table.
    collector.configure_retained_runs(/*retain_across_runs=*/true, /*budget_bytes=*/1024);
    collector.start(retained_thread_factory);

    // The budget is taken before the directory, so a budget this small refuses
    // before anything is reserved.
    EXPECT_FALSE(collector.run_begin(1, root.str(), ChipSwimlaneLevel::TASK_TIMING, nullptr, 0, false));
    EXPECT_EQ(artifact_dirs(), 0) << "a failed preparation left a directory that reads as this collector's";

    // The same collector, a budget that works: the retry prepares and reserves
    // exactly one directory.
    collector.configure_retained_runs(/*retain_across_runs=*/true, simpler::dfx::runs::kDefaultBudgetBytes);
    ASSERT_TRUE(collector.run_begin(2, root.str(), ChipSwimlaneLevel::TASK_TIMING, nullptr, 0, false));
    EXPECT_EQ(artifact_dirs(), 1) << "the retry did not reserve its own directory";

    collector.run_close(2, /*device_execution_complete=*/true);

    // Both exits twice. The first pair publishes and stops admitting; the
    // second finds the watermark already set and the resources already gone.
    collector.finish_retained_runs();
    collector.finish_retained_runs();
    EXPECT_EQ(published_files(root.path()).size(), 1u) << "the retried run did not publish exactly one artifact";
    collector.stop();
    collector.finalize(nullptr, retained_free);
    collector.finalize(nullptr, retained_free);
    EXPECT_EQ(published_files(root.path()).size(), 1u) << "a second finalize changed what had been published";
}

// The per-kind paired cap is twice the bytes `init()` seeded, so the
// seed has to mean one initialization's allocations and nothing else. Two
// lifecycle events would otherwise inflate it: an aborted init whose rollback
// frees everything it charged, and the pool's own growth. Both are
// reachable — the rollback guard runs on any late init failure, and `finalize`
// permits re-initialization on the same collector.
TEST(ChipSwimlaneRetainedRunsTest, PairedSeedIsPerInitAndUnmovedByGrowth) {
    ArtifactRoot root("pairedseed");
    constexpr int kKind = static_cast<int>(ProfBufferType::AICPU_TASK);

    // What one clean initialization seeds, and what a finalize leaves behind.
    size_t clean_seed = 0;
    {
        ChipSwimlaneCollector control;
        ASSERT_EQ(
            control.initialize(1, 1, 0, ChipSwimlaneLevel::TASK_TIMING, retained_alloc, nullptr, retained_free), 0
        );
        clean_seed = control.manager().paired_initial(kKind);
        control.finalize(nullptr, retained_free);
        EXPECT_EQ(control.manager().paired_initial(kKind), 0u) << "finalize left a seed behind for a re-init to add to";
        EXPECT_EQ(control.manager().paired_charged(kKind), 0u);
    }
    ASSERT_GT(clean_seed, 0u) << "this kind seeds nothing, so the case cannot discriminate";

    ChipSwimlaneCollector collector;
    // Enough allocations to charge some of this kind's buffers, not enough to
    // finish: the shm block comes first and is charged to no kind.
    g_alloc_budget = 3;
    EXPECT_NE(
        collector.initialize(1, 1, 0, ChipSwimlaneLevel::TASK_TIMING, retained_alloc_limited, nullptr, retained_free), 0
    );
    g_alloc_budget = -1;
    ASSERT_EQ(collector.initialize(1, 1, 0, ChipSwimlaneLevel::TASK_TIMING, retained_alloc, nullptr, retained_free), 0);
    EXPECT_EQ(collector.manager().paired_initial(kKind), clean_seed)
        << "the aborted init's charges outlived the rollback that freed them";

    // Growth moves the live total and leaves the seed alone, so a collector
    // opened after it derives the same cap as one opened before.
    const size_t live_before = collector.manager().paired_charged(kKind);
    const size_t published =
        collector.manager().allocate_recycled_batch(kKind, sizeof(ChipSwimlaneAicpuTaskBuffer), 4, /*shard_index=*/0);
    ASSERT_GT(published, 0u);
    EXPECT_GT(collector.manager().paired_charged(kKind), live_before) << "growth was not charged";
    EXPECT_EQ(collector.manager().paired_initial(kKind), clean_seed) << "growth redefined the seed a cap comes from";

    collector.finalize(nullptr, retained_free);
}

// The device-side bound is a byte figure, so an emptied mapping table
// is not enough to reconcile it: the release surface reports a status per
// pointer and carries no size, and a release that did not succeed leaves bytes
// the pool may still hold. Occupancy therefore stays charged, and the collector
// refuses rather than admitting against a figure it cannot state.
TEST(ChipSwimlaneRetainedRunsTest, UnprovedReleaseKeepsOccupancyAndRefusesRetention) {
    ArtifactRoot root("unproved");
    constexpr int kKind = static_cast<int>(ProfBufferType::AICPU_TASK);

    ChipSwimlaneCollector collector;
    // Declared before the first assertion, so an early return still joins.
    RetainedRunsTeardown teardown(collector, retained_free);
    ASSERT_EQ(collector.initialize(1, 1, 0, ChipSwimlaneLevel::TASK_TIMING, retained_alloc, nullptr, retained_free), 0);
    const size_t seeded = collector.manager().paired_initial(kKind);
    ASSERT_GT(seeded, 0u);
    EXPECT_FALSE(collector.manager().release_unproven());

    // Retention is prepared against a proved-clean pool, and releasing it
    // leaves the seed a later preparation's cap comes from untouched. The
    // reader shards start first, the order both runner bases take: admitting a
    // run waits for every collector shard to acknowledge the run table.
    collector.configure_retained_runs(true, simpler::dfx::runs::kDefaultBudgetBytes);
    collector.start(retained_thread_factory);
    ASSERT_TRUE(collector.run_begin(1, root.str(), ChipSwimlaneLevel::TASK_TIMING, nullptr, 0, false));
    collector.finish_retained_runs();
    EXPECT_EQ(collector.manager().paired_initial(kKind), seeded) << "preparing retention moved the seed";

    // Finalize with a free that reports failure. The mapping table empties
    // either way, which is exactly why emptiness cannot be the proof. This
    // joins the writer and the reader shards before it frees, as production
    // does.
    collector.finalize(nullptr, retained_free_failing);
    EXPECT_TRUE(collector.manager().release_unproven());
    EXPECT_GT(collector.manager().paired_charged(kKind), 0u) << "occupancy was erased without proof of release";
    EXPECT_GT(collector.manager().paired_initial(kKind), 0u);

    // And no further run is retained against that occupancy. This refusal is
    // on the unproved release, which the preparation tests before it takes the
    // budget and before it publishes anything for a shard to acknowledge — so
    // it needs no reader shard, and starting one would prove nothing about it.
    ASSERT_EQ(collector.initialize(1, 1, 0, ChipSwimlaneLevel::TASK_TIMING, retained_alloc, nullptr, retained_free), 0);
    collector.configure_retained_runs(true, simpler::dfx::runs::kDefaultBudgetBytes);
    EXPECT_FALSE(collector.run_begin(2, root.str(), ChipSwimlaneLevel::TASK_TIMING, nullptr, 0, false))
        << "a run was retained while an unproved release was outstanding";
    // The single-run path stays usable, as it does for every other refusal.
    collector.begin_run(root.str(), ChipSwimlaneLevel::TASK_TIMING);
}

// The same admission rule has to hold for a buffer that never reached the
// manager's mapping table. `alloc_paired_buffer` cleans up its own device
// pointer when registration or the initial copy fails, and returns before
// registering it — so the rollback guard never sees that pointer, and this is
// the only place the outcome of its release can be recorded. A cleanup that did
// not report success leaves memory held just the same.
TEST(ChipSwimlaneRetainedRunsTest, UnregisteredInitCleanupFailureAlsoRefusesRetention) {
    ArtifactRoot root("initcleanup");
    ChipSwimlaneCollector collector;

    // Registration refuses on the very first paired allocation, and the free
    // that follows reports failure while still reclaiming the memory.
    EXPECT_NE(
        collector.initialize(
            1, 1, 0, ChipSwimlaneLevel::TASK_TIMING, retained_alloc, retained_register_failing, retained_free_failing,
            +[](void *, int) {
                ADD_FAILURE() << "a failed registration has no mapping to unregister";
                return 0;
            }
        ),
        0
    );
    EXPECT_TRUE(collector.manager().release_unproven())
        << "a cleanup the rollback guard cannot see reported nothing at all";

    // A later initialization succeeds, and the run is still not retained: the
    // unproved occupancy belongs to the pool, not to the failed attempt.
    ASSERT_EQ(collector.initialize(1, 1, 0, ChipSwimlaneLevel::TASK_TIMING, retained_alloc, nullptr, retained_free), 0);
    collector.configure_retained_runs(true, simpler::dfx::runs::kDefaultBudgetBytes);
    EXPECT_FALSE(collector.run_begin(1, root.str(), ChipSwimlaneLevel::TASK_TIMING, nullptr, 0, false))
        << "a run was retained after an unregistered buffer's cleanup failed";
    collector.begin_run(root.str(), ChipSwimlaneLevel::TASK_TIMING);
    collector.finalize(nullptr, retained_free);
}

// With retention off nothing about the existing path moves: the legacy
// artifact name, the legacy location, and no `collection` object.
TEST(ChipSwimlaneRetainedRunsTest, RetentionOffKeepsTheLegacyArtifactExactly) {
    ArtifactRoot root("legacy");
    ChipSwimlaneCollector collector;
    ASSERT_EQ(collector.initialize(1, 1, 0, ChipSwimlaneLevel::TASK_TIMING, retained_alloc, nullptr, retained_free), 0);
    EXPECT_FALSE(collector.retains_runs());

    collector.begin_run(root.str(), ChipSwimlaneLevel::TASK_TIMING);
    simpler::dfx::device_execution::current.recording_key = 9801;
    set_chip_swimlane_enabled(true);
    set_platform_chip_swimlane_base(reinterpret_cast<uint64_t>(collector.get_chip_swimlane_setup_device_ptr()));
    set_platform_chip_swimlane_aicore_rotation_table(0);
    set_platform_chip_swimlane_run_terminal_bank(reinterpret_cast<uint64_t>(collector.arm_run_terminal_bank(0, 9801)));
    chip_swimlane_aicpu_init(1, ChipSwimlaneLevel::TASK_TIMING);
    chip_swimlane_aicpu_on_aicore_dispatch(0, 0, 1);
    auto *ac_state = get_aicore_buffer_state(collector.get_chip_swimlane_setup_device_ptr(), 0);
    auto *buf = reinterpret_cast<ChipSwimlaneAicoreTaskBuffer *>(ac_state->head.current_buf_ptr);
    ASSERT_NE(buf, nullptr);
    buf->records[0].start_time = 10;
    buf->records[0].end_time = 20;
    buf->records[0].reg_task_id = 1;
    const int cores[] = {0};
    chip_swimlane_aicpu_flush(0, cores, 1);

    collector.start(retained_thread_factory);
    collector.quiesce();
    collector.stop();
    collector.reconcile_counters();
    EXPECT_EQ(collector.export_swimlane_json(), 0);

    const fs::path legacy = root.path() / "chip_swimlane_records.json";
    ASSERT_TRUE(fs::exists(legacy)) << "the legacy artifact name or location changed";
    EXPECT_EQ(read_file(legacy).find("\"collection\""), std::string::npos)
        << "the default path emitted the retained-run metadata object";
    EXPECT_TRUE(published_files(root.path()).empty()) << "the default path created an artifact directory";

    collector.finalize(nullptr, retained_free);
}

// Six runs over two slots, so every slot is armed, retired and armed again
// three times while the drain owners and collector shards keep running. A cut
// slot handed back before its readers had left it would be reinitialized under
// one of them, and the run whose arrays were overwritten would have its records
// land in the wrong artifact or in none. Each run's own count in its own file is
// what rules that out.
TEST(ChipSwimlaneRetainedRunsTest, SlotReuseAcrossRunsKeepsEachRunsRecordsInItsOwnFile) {
    RetainedRunsFixture fx("reuse", /*cores=*/1, /*threads=*/1);
    const int cores[] = {0};
    constexpr uint64_t kBase = 9901;
    constexpr int kRuns = 6;

    for (int i = 0; i < kRuns; i++) {
        const uint64_t epoch = kBase + static_cast<uint64_t>(i);
        fx.begin(epoch);
        fx.dispatch(/*core_id=*/0, i + 1);
        fx.close(epoch, cores, 1);
    }
    ASSERT_TRUE(fx.wait_for_files(kRuns)) << "the collector did not publish every run";

    std::string error;
    EXPECT_TRUE(fx.collector.flush_retained_runs(8000, &error)) << error;
    for (int i = 0; i < kRuns; i++) {
        const uint64_t epoch = kBase + static_cast<uint64_t>(i);
        const fs::path expected = published_file_for_epoch(fx.dir.path(), epoch);
        ASSERT_FALSE(expected.empty()) << "epoch " << epoch << " published no artifact of its own";
        EXPECT_EQ(task_rows(read_file(expected)), static_cast<size_t>(i + 1))
            << "epoch " << epoch << " did not carry exactly its own records";
    }
    EXPECT_EQ(fx.collector.retained_run_stats_for_test().open_slots, 0u);
}

// The host budget is a bound on retained records, not a number in a log line.
// Past it the epoch stops retaining, keeps its receipts, and publishes an
// artifact that says its content is incomplete — and the charge never goes
// beyond the limit retention was configured with.
TEST(ChipSwimlaneRetainedRunsTest, BudgetExhaustionStopsRetentionAndPublishesAPartial) {
    // Fixed overhead plus a little over the minimum working set.
    constexpr size_t kBudget = 18ull * 1024 * 1024;
    RetainedRunsFixture fx("exhaust", /*cores=*/1, /*threads=*/1, kBudget);
    const int cores[] = {0};
    constexpr uint64_t kEpoch = 9801;
    fx.begin(kEpoch);

    // Fed straight to the collector rather than through the device queues: the
    // charge follows the records either way, and this keeps the volume
    // independent of how fast the pools recycle. Nothing else produces on
    // shard 0 here, so this thread is its only writer.
    const size_t per_buffer = static_cast<size_t>(PLATFORM_AICORE_BUFFER_SIZE) * sizeof(ChipSwimlaneAicoreTaskRecord);
    const size_t cap = (kBudget / per_buffer) * 2 + 16;
    ChipSwimlaneAicoreTaskBuffer buf{};
    buf.recording_key = kEpoch;
    buf.count = static_cast<uint32_t>(PLATFORM_AICORE_BUFFER_SIZE);
    for (int i = 0; i < PLATFORM_AICORE_BUFFER_SIZE; i++) {
        buf.records[i].start_time = 1000 + static_cast<uint64_t>(i);
        buf.records[i].end_time = 2000 + static_cast<uint64_t>(i);
    }
    ReadyBufferInfo info{};
    info.type = ProfBufferType::AICORE_TASK;
    info.index = 0;
    info.dev_buffer_ptr = &buf;
    info.host_buffer_ptr = &buf;

    size_t fed = 0;
    for (; fed < cap; fed++) {
        fx.collector.on_buffer_collected(info, /*collector_shard=*/0);
        if (fx.collector.retained_run_stats_for_test().budget_refusals > 0) break;
    }
    const auto stats = fx.collector.retained_run_stats_for_test();
    ASSERT_GT(stats.budget_refusals, 0u) << "fed " << fed << " buffers of " << per_buffer << " B without a refusal";
    EXPECT_LE(stats.host_charged, kBudget) << "the charge went past the budget it was opened with";
    EXPECT_FALSE(stats.fatal);

    fx.close(kEpoch, cores, 1);
    ASSERT_TRUE(fx.wait_for_files(1));
    const std::string body = read_file(published_files(fx.dir.path())[0]);
    EXPECT_NE(body.find("partial_safe"), std::string::npos) << body.substr(0, 600);
}

// A collector whose control handshake never completes is fatal before any epoch
// has a verdict of its own. Flush has to fail on the fatal itself: the
// per-epoch rows are empty, and reading empty as clean would report a
// successful flush over a collector that wrote nothing.
TEST(ChipSwimlaneRetainedRunsTest, FatalWithNoEpochVerdictStillFailsFlush) {
    ReaderlessCollector rs("fatalflush");

    // No collector shard is polling, so the epoch table can never be
    // acknowledged and admission ends in the collector's fatal.
    EXPECT_FALSE(rs.collector.run_begin(9001, rs.dir.str(), ChipSwimlaneLevel::TASK_TIMING, nullptr, 0, false));
    ASSERT_TRUE(rs.collector.retained_run_stats_for_test().fatal);
    EXPECT_EQ(rs.collector.retained_run_stats_for_test().published, 0u);

    std::string error;
    EXPECT_FALSE(rs.collector.flush_retained_runs(200, &error)) << "a fatal collector reported a successful flush";
    EXPECT_NE(error.find("fatal"), std::string::npos) << error;
    EXPECT_TRUE(published_files(rs.dir.path()).empty());

    rs.collector.finish_retained_runs();
    rs.collector.stop();
    rs.collector.finalize(nullptr, retained_free);
}

// A close cannot prove a stalled reader has let go, so it must not free that
// epoch's storage. The publisher's join says nothing about the collector
// shards, and the production close path runs before they are joined at all —
// so the release waits for `finalize()`, which joins them first.
//
// The shape: no shard ever polls, which is what makes every acknowledgement
// unprovable. That also makes admission itself end in the collector's fatal,
// so this case names that state rather than assuming a clean admission, and it
// awaits the seal's verdict on its own observable rather than through a
// `finish` that returns on the fatal.
TEST(ChipSwimlaneRetainedRunsTest, CloseDefersQuarantinedStorageUntilReadersAreJoined) {
    ReaderlessCollector rs("deferred");
    constexpr uint64_t kEpoch = 9002;

    // Admission publishes the fatal, because the epoch table can never be
    // acknowledged. The slot is claimed either way, which is what gives the
    // writer something to seal below.
    EXPECT_FALSE(rs.collector.run_begin(kEpoch, rs.dir.str(), ChipSwimlaneLevel::TASK_TIMING, nullptr, 0, false));
    ASSERT_TRUE(rs.collector.retained_run_stats_for_test().fatal);
    ASSERT_EQ(rs.collector.retained_run_stats_for_test().open_slots, 1u);

    // The epoch now has a target, so the writer seals it and cannot prove the
    // reference released. `finish_retained_runs` is still called, because that
    // is what production does, but its flush returns on the fatal — so the
    // verdict is awaited directly.
    rs.collector.run_close(kEpoch, /*device_execution_complete=*/true);
    rs.collector.finish_retained_runs();
    ASSERT_TRUE(rs.wait_for_deferred_release()) << "the unprovable seal never reached a quarantine verdict";

    // Reached that verdict without freeing anything: the slot is still
    // occupied, the verdict says the reference was never proved released, and
    // no file was written. The verdict row is recorded before the flag waited
    // on above, so reading it here cannot race the seal.
    const auto after_close = rs.collector.retained_run_stats_for_test();
    EXPECT_EQ(after_close.open_slots, 1u) << "the seal freed storage a stalled reader may still hold";
    EXPECT_EQ(after_close.quarantined, 1u) << "the storage was held on something other than a quarantine";
    EXPECT_TRUE(published_files(rs.dir.path()).empty());

    // stop() joins every reader; only then may the storage go back.
    rs.collector.stop();
    rs.collector.finalize(nullptr, retained_free);
    const auto after_join = rs.collector.retained_run_stats_for_test();
    EXPECT_EQ(after_join.open_slots, 0u) << "the deferred release did not happen after the readers were joined";
    EXPECT_FALSE(after_join.release_deferred);
}

// `run_begin` blocks on the epoch table being acknowledged by every
// collector shard, and a shard with an empty ready ring is asleep in a 100 ms
// cv tick. Notifying that ring is not enough on its own: the notification
// advances no ready shard's state epoch, so a predicate that knows nothing
// about control re-tests false and the shard sleeps out the rest of its tick.
// With the control condition in the predicate, each handshake costs a wakeup
// instead of a timer. Timed with the ring deliberately empty and each epoch
// published before the next admission, so the interval measured contains the
// handshake and not a wait for capacity.
TEST(ChipSwimlaneRetainedRunsTest, ControlHandshakeWakesAnIdleCollectorWithoutItsRingTick) {
    RetainedRunsFixture fx("ctrlwake", /*cores=*/1, /*threads=*/1);
    const int cores[] = {0};
    constexpr uint64_t kBase = 9951;
    constexpr int kCycles = 8;
    // Eight wakeups against eight 100 ms ticks. Loose enough that ordinary load
    // cannot reach it, and a timer-bound handshake cannot come near it.
    constexpr int kBudgetMs = 200;

    std::chrono::nanoseconds admitting{0};
    for (int i = 0; i < kCycles; i++) {
        const uint64_t epoch = kBase + static_cast<uint64_t>(i);
        const auto started = std::chrono::steady_clock::now();
        ASSERT_TRUE(fx.collector.run_begin(epoch, fx.dir.str(), ChipSwimlaneLevel::TASK_TIMING, nullptr, 0, false));
        admitting += std::chrono::steady_clock::now() - started;

        simpler::dfx::device_execution::current.recording_key = epoch;
        set_chip_swimlane_enabled(true);
        set_platform_chip_swimlane_base(reinterpret_cast<uint64_t>(fx.shm()));
        set_platform_chip_swimlane_aicore_rotation_table(0);
        set_platform_chip_swimlane_run_terminal_bank(
            reinterpret_cast<uint64_t>(fx.collector.arm_run_terminal_bank(/*bank_index=*/0, epoch))
        );
        chip_swimlane_aicpu_init(fx.num_aicore, ChipSwimlaneLevel::TASK_TIMING);
        fx.close(epoch, cores, 1);
        // Published before the next admission, so no `run_begin` below is
        // refused for capacity and the measurement stays about the handshake.
        ASSERT_TRUE(fx.wait_for_files(static_cast<size_t>(i) + 1)) << "epoch " << epoch << " was not published";
    }

    const auto total_ms = std::chrono::duration_cast<std::chrono::milliseconds>(admitting).count();
    EXPECT_LT(total_ms, kBudgetMs) << kCycles << " control handshakes took " << total_ms
                                   << " ms, which is the ready-ring tick rather than a wakeup";
}

// Metadata a caller can size arbitrarily is charged at its sources *before* it
// is copied. A refusal discovered after the copy could only answer by keeping
// storage the budget said it could not pay for, or by freeing records whose
// readers have not been released — so the copy never happens, the artifact
// says its metadata is incomplete, and the charge stays inside the limit.
TEST(ChipSwimlaneRetainedRunsTest, OversizedRunMetadataIsRefusedBeforeItIsCopied) {
    constexpr size_t kBudget = 18ull * 1024 * 1024;
    RetainedRunsFixture fx("metabudget", /*cores=*/1, /*threads=*/1, kBudget);
    const int cores[] = {0};
    constexpr uint64_t kEpoch = 9851;

    fx.begin(kEpoch);
    fx.dispatch(/*core_id=*/0, 3);

    // One extension bigger than the whole budget, so its admission cannot be
    // paid whatever else this epoch holds. A lifecycle-records payload, which
    // no other section of this artifact can be confused with.
    const std::string marker = "\"ZZrefusedmetadataZZ\"";
    std::string oversized = "[";
    oversized.reserve(kBudget + 4096);
    while (oversized.size() < kBudget + 1024) {
        oversized += marker;
        oversized += ",";
    }
    oversized += "0]";
    // Refused where the charge is taken: at the publication, before any copy
    // exists. The run keeps everything else it holds.
    EXPECT_FALSE(fx.collector.set_json_extension(
        kEpoch, ChipSwimlaneExtensionSection::AicpuLifecycleRecords, oversized.c_str(), oversized.size()
    ));

    fx.close(kEpoch, cores, 1);
    ASSERT_TRUE(fx.wait_for_files(1));
    const std::string body = read_file(published_files(fx.dir.path())[0]);
    EXPECT_NE(body.find("\"metadata_complete\": false"), std::string::npos) << body.substr(0, 700);
    EXPECT_EQ(body.find(marker), std::string::npos) << "the refused metadata was copied into the artifact anyway";
    EXPECT_NE(body.find("partial_safe"), std::string::npos) << "an incomplete artifact was reported as settled";

    const auto stats = fx.collector.retained_run_stats_for_test();
    EXPECT_LE(stats.host_charged, kBudget) << "the refused charge was taken anyway";
    EXPECT_GT(stats.budget_refusals, 0u);
    // The epoch's own records survived the refusal: only the metadata was
    // declined, and nothing was freed ahead of its reference proof.
    EXPECT_EQ(task_rows(body), 3u) << "the refusal took this epoch's records with it";
}

// Two retained runs, each publishing host phase records of its own. The epoch's
// metadata snapshot copies whatever the collector holds when the run closes,
// and the collector holds one copy of it across every run it serves — so the
// artifact describes its own run only when the publication precedes the
// snapshot. Driven through the boundary helper both runner bases call, which
// is where that order lives. The two runs publish different counts, which is
// what the metadata reports at every level.
TEST(ChipSwimlaneRetainedRunsTest, HostPhaseRecordsReachTheEpochThatProducedThem) {
    RetainedRunsFixture fx("host-phase-own-epoch", /*cores=*/1, /*threads=*/1);
    const int cores[] = {0};
    constexpr uint64_t kFirst = 700;
    constexpr uint64_t kSecond = 701;

    fx.begin(kFirst);
    fx.dispatch(0, 1);
    fx.close_through_boundary(kFirst, cores, 1, [&fx] {
        fx.collector.set_host_phase_records(host_submit_rows(1), {}, 1, 1, 0);
    });

    fx.begin(kSecond);
    fx.dispatch(0, 1);
    fx.close_through_boundary(kSecond, cores, 1, [&fx] {
        fx.collector.set_host_phase_records(host_submit_rows(2), {}, 2, 2, 0);
    });

    ASSERT_TRUE(fx.wait_for_files(2));
    size_t seen = 0;
    for (const auto &f : published_files(fx.dir.path())) {
        const std::string name = f.filename().string();
        const std::string body = read_file(f);
        if (name == "records_e700.json") {
            seen++;
            EXPECT_NE(body.find(recorded_records_field(1)), std::string::npos)
                << "epoch 700 did not carry the host phase records it produced";
            EXPECT_EQ(body.find(recorded_records_field(2)), std::string::npos)
                << "epoch 700 carried its successor's host phase records";
        } else if (name == "records_e701.json") {
            seen++;
            EXPECT_NE(body.find(recorded_records_field(2)), std::string::npos)
                << "epoch 701 did not carry the host phase records it produced";
            EXPECT_EQ(body.find(recorded_records_field(1)), std::string::npos)
                << "epoch 701 carried its predecessor's host phase records";
        }
    }
    EXPECT_EQ(seen, 2u) << "one of the two epochs published no artifact";
}

// Two runs open at once, each publishing a host-side section of its own.
//
// This is the ordering a joined launch produces and the only one in which the
// defect appears: the successor is admitted while the predecessor is still
// executing, so the predecessor publishes *after* the admission that would have
// cleared a resident slot, and a shared slot then belongs to neither run. With
// the publication addressed by its run, the first run's section goes into the
// first run's bucket, the second's is not refused by the first's leftovers, and
// neither artifact carries the other's section.
TEST(ChipSwimlaneRetainedRunsTest, EachOpenRunPublishesItsOwnExtension) {
    RetainedRunsFixture fx("extension-own-epoch", /*cores=*/1, /*threads=*/1);
    const int cores[] = {0};
    constexpr uint64_t kFirst = 820;
    constexpr uint64_t kSecond = 821;
    const std::string first_marker = "\"ZZfirstrunZZ\"";
    const std::string second_marker = "\"ZZsecondrunZZ\"";
    const std::string first_payload = "[" + first_marker + "]";
    const std::string second_payload = "[" + second_marker + "]";
    static constexpr char kOverwrite[] = "[\"ZZoverwriteZZ\"]";
    static constexpr char kStray[] = "[\"ZZstrayZZ\"]";
    constexpr auto kSection = ChipSwimlaneExtensionSection::AicpuLifecycleRecords;

    // Both admitted before either publishes.
    fx.begin(kFirst);
    fx.begin(kSecond);

    ASSERT_TRUE(fx.collector.set_json_extension(kFirst, kSection, first_payload.c_str(), first_payload.size()));
    // The same run publishing the same section twice is still refused, and the
    // first copy is what it keeps.
    EXPECT_FALSE(fx.collector.set_json_extension(kFirst, kSection, kOverwrite, sizeof(kOverwrite) - 1));
    // A publication naming a run this collector does not hold open lands
    // nowhere: the only slots available are other runs'.
    EXPECT_FALSE(fx.collector.set_json_extension(kSecond + 7, kSection, kStray, sizeof(kStray) - 1));
    fx.close(kFirst, cores, 1);

    // Accepted rather than refused: this section's slot is this run's, and the
    // predecessor's payload is in the predecessor's bucket.
    ASSERT_TRUE(fx.collector.set_json_extension(kSecond, kSection, second_payload.c_str(), second_payload.size()));
    fx.close(kSecond, cores, 1);

    ASSERT_TRUE(fx.wait_for_files(2));
    size_t seen = 0;
    for (const auto &f : published_files(fx.dir.path())) {
        const std::string name = f.filename().string();
        const std::string body = read_file(f);
        if (name == "records_e820.json") {
            seen++;
            EXPECT_NE(body.find(first_marker), std::string::npos) << "epoch 820 lost the section it published";
            EXPECT_EQ(body.find(second_marker), std::string::npos) << "epoch 820 carried its successor's section";
            EXPECT_EQ(body.find("ZZoverwriteZZ"), std::string::npos) << "the refused second publication was kept";
        } else if (name == "records_e821.json") {
            seen++;
            EXPECT_NE(body.find(second_marker), std::string::npos)
                << "epoch 821 published no section of its own; its predecessor's slot refused it";
            EXPECT_EQ(body.find(first_marker), std::string::npos) << "epoch 821 carried its predecessor's section";
        }
        EXPECT_EQ(body.find("ZZstrayZZ"), std::string::npos) << "a section naming no open run reached an artifact";
    }
    EXPECT_EQ(seen, 2u) << "one of the two epochs published no artifact";
}

// A run that produces no host phase records at all. The collector's copy is
// per run, so this one contributes none rather than inheriting what its
// predecessor left in the same fields.
TEST(ChipSwimlaneRetainedRunsTest, ARetainedRunWithoutHostPhaseRecordsInheritsNone) {
    RetainedRunsFixture fx("host-phase-empty-successor", /*cores=*/1, /*threads=*/1);
    const int cores[] = {0};
    constexpr uint64_t kFirst = 710;
    constexpr uint64_t kSecond = 711;

    fx.begin(kFirst);
    fx.dispatch(0, 1);
    fx.close_through_boundary(kFirst, cores, 1, [&fx] {
        fx.collector.set_host_phase_records(host_submit_rows(1), {}, 1, 1, 0);
    });

    // Nothing published: the production path skips the publication entirely
    // when a run's host phase store never finished a pass.
    fx.begin(kSecond);
    fx.dispatch(0, 1);
    fx.close_through_boundary(kSecond, cores, 1, [] {});

    ASSERT_TRUE(fx.wait_for_files(2));
    size_t seen = 0;
    for (const auto &f : published_files(fx.dir.path())) {
        const std::string name = f.filename().string();
        const std::string body = read_file(f);
        if (name == "records_e710.json") {
            seen++;
            EXPECT_NE(body.find(recorded_records_field(1)), std::string::npos)
                << "epoch 710 lost the host phase records it produced";
        } else if (name == "records_e711.json") {
            seen++;
            EXPECT_EQ(body.find("\"orchestrator_source\": \"host\""), std::string::npos)
                << "epoch 711 produced no host phase records but reported its predecessor's";
            EXPECT_EQ(body.find("\"host_capture\""), std::string::npos)
                << "epoch 711 reported a host capture it never made";
        }
    }
    EXPECT_EQ(seen, 2u) << "one of the two epochs published no artifact";
}

// The close is what hands an epoch to the writer and releases its
// slot, so a publication that throws must not skip it: two slots exist, and an
// run left open holds one for the collector's whole life. The failure still
// reaches the caller, and the epoch reports no host capture it did not make.
TEST(ChipSwimlaneRetainedRunsTest, AFailedHostPublicationStillClosesItsEpoch) {
    RetainedRunsFixture fx("host-phase-failed-publication", /*cores=*/1, /*threads=*/1);
    const int cores[] = {0};
    constexpr uint64_t kFirst = 720;
    constexpr uint64_t kSecond = 721;

    fx.begin(kFirst);
    fx.dispatch(0, 1);
    EXPECT_THROW(
        fx.close_through_boundary(
            kFirst, cores, 1,
            [] {
                throw std::runtime_error("host phase publication failed");
            }
        ),
        std::runtime_error
    );
    ASSERT_TRUE(fx.wait_for_files(1)) << "the epoch was never closed, so it never published";

    // The slot came back, so a later run is still admissible and publishes its
    // own host phase records.
    fx.begin(kSecond);
    fx.dispatch(0, 1);
    fx.close_through_boundary(kSecond, cores, 1, [&fx] {
        fx.collector.set_host_phase_records(host_submit_rows(1), {}, 1, 1, 0);
    });
    ASSERT_TRUE(fx.wait_for_files(2)) << "the failed publication's slot was never released";
    size_t seen = 0;
    for (const auto &f : published_files(fx.dir.path())) {
        const std::string name = f.filename().string();
        const std::string body = read_file(f);
        if (name == "records_e720.json") {
            seen++;
            EXPECT_EQ(body.find("\"host_capture\""), std::string::npos)
                << "the epoch whose publication threw reported a host capture anyway";
        } else if (name == "records_e721.json") {
            seen++;
            EXPECT_NE(body.find(recorded_records_field(1)), std::string::npos)
                << "the run after the failed publication lost its own host phase records";
        }
    }
    EXPECT_EQ(seen, 2u) << "one of the two epochs published no artifact";
}

// A publication that writes part of its host state and then fails — the shape
// the sim base has, where the phase records land and the runtime extensions
// throw part-way. What it published is kept, and the epoch says it is
// incomplete: a partial verdict rather than a publication, so a reader is
// never told a half-written capture is the whole run. The collector carries on,
// and the next epoch settles complete.
TEST(ChipSwimlaneRetainedRunsTest, APartialHostPublicationMarksItsEpochIncomplete) {
    RetainedRunsFixture fx("host-phase-partial-publication", /*cores=*/1, /*threads=*/1);
    const int cores[] = {0};
    constexpr uint64_t kPartial = 730;
    constexpr uint64_t kWhole = 731;

    fx.begin(kPartial);
    fx.dispatch(0, 1);
    EXPECT_THROW(
        fx.close_through_boundary(
            kPartial, cores, 1,
            [&fx] {
                fx.collector.set_host_phase_records(host_submit_rows(1), {}, 1, 1, 0);
                throw std::runtime_error("runtime extension publication failed");
            }
        ),
        std::runtime_error
    );

    fx.begin(kWhole);
    fx.dispatch(0, 1);
    fx.close_through_boundary(kWhole, cores, 1, [&fx] {
        fx.collector.set_host_phase_records(host_submit_rows(2), {}, 2, 2, 0);
    });

    ASSERT_TRUE(fx.wait_for_files(2)) << "the partial epoch stopped the collector from making progress";
    size_t seen = 0;
    for (const auto &f : published_files(fx.dir.path())) {
        const std::string name = f.filename().string();
        const std::string body = read_file(f);
        if (name == "records_e730.json") {
            seen++;
            EXPECT_NE(body.find("\"metadata_complete\": false"), std::string::npos)
                << "a publication that failed part-way was sealed as complete";
            EXPECT_NE(body.find("partial_safe"), std::string::npos)
                << "an epoch with incomplete metadata settled as a publication";
            // What did land is kept rather than discarded: the artifact
            // reports the one record the publication managed.
            EXPECT_NE(body.find(recorded_records_field(1)), std::string::npos)
                << "the part that published was thrown away with the part that did not";
        } else if (name == "records_e731.json") {
            seen++;
            EXPECT_NE(body.find("\"metadata_complete\": true"), std::string::npos)
                << "the epoch after a partial one inherited its incompleteness";
            EXPECT_NE(body.find(recorded_records_field(2)), std::string::npos)
                << "the epoch after a partial one lost its own host phase records";
        }
    }
    EXPECT_EQ(seen, 2u) << "one of the two epochs published no artifact";
}

namespace {
/** A failure the boundary's report cannot describe: it carries no message. */
struct UnnameableFailure {};
}  // namespace

// The boundary sets its state before it describes anything, so a failure the
// report cannot name costs neither the epoch's verdict nor its close. This one
// throws an object with no message at all, which is the shape every step of
// the diagnostic gives up on — and the epoch is still marked incomplete, still
// closed, still published, and its slot still comes back for the next run.
TEST(ChipSwimlaneRetainedRunsTest, AnUnnameableHostPublicationFailureStillClosesItsEpoch) {
    RetainedRunsFixture fx("host-phase-unnameable-failure", /*cores=*/1, /*threads=*/1);
    const int cores[] = {0};
    constexpr uint64_t kUnnameable = 740;
    constexpr uint64_t kNext = 741;

    fx.begin(kUnnameable);
    fx.dispatch(0, 1);
    EXPECT_THROW(
        fx.close_through_boundary(
            kUnnameable, cores, 1,
            [&fx] {
                fx.collector.set_host_phase_records(host_submit_rows(1), {}, 1, 1, 0);
                throw UnnameableFailure{};
            }
        ),
        UnnameableFailure
    );

    fx.begin(kNext);
    fx.dispatch(0, 1);
    fx.close_through_boundary(kNext, cores, 1, [&fx] {
        fx.collector.set_host_phase_records(host_submit_rows(2), {}, 2, 2, 0);
    });

    ASSERT_TRUE(fx.wait_for_files(2)) << "an unnameable failure cost the run its close or the collector its slot";
    size_t seen = 0;
    for (const auto &f : published_files(fx.dir.path())) {
        const std::string name = f.filename().string();
        const std::string body = read_file(f);
        if (name == "records_e740.json") {
            seen++;
            EXPECT_NE(body.find("\"metadata_complete\": false"), std::string::npos)
                << "a failure the report could not name was sealed as complete";
            EXPECT_NE(body.find("partial_safe"), std::string::npos);
            EXPECT_NE(body.find(recorded_records_field(1)), std::string::npos)
                << "the part that published before the failure was discarded";
        } else if (name == "records_e741.json") {
            seen++;
            EXPECT_NE(body.find("\"metadata_complete\": true"), std::string::npos)
                << "the epoch after an unnameable failure inherited its incompleteness";
        }
    }
    EXPECT_EQ(seen, 2u) << "one of the two epochs published no artifact";
    // The collector is still usable: a run-scoped failure is not a
    // collector-level one, so nothing here may have raised the sticky fatal.
    EXPECT_FALSE(fx.collector.retained_run_stats_for_test().fatal)
        << "a run's publication failure was escalated to a collector fatal";
}

// ---------------------------------------------------------------------------
// ORCH_PHASES across retained runs
// ---------------------------------------------------------------------------

namespace {

int g_orch_alloc_calls = 0;

void *counting_alloc(size_t size) {
    g_orch_alloc_calls++;
    return profiler_test_calloc(size);
}

/** Emit `count` orchestrator-phase records through the production entries. */
void record_orch_phases(int count, int base = 0) {
    chip_swimlane_aicpu_set_orch_thread_idx(/*thread_idx=*/0);
    for (int i = 0; i < count; i++) {
        chip_swimlane_aicpu_record_orch_phase(
            /*start_time=*/300 + i, /*end_time=*/400 + i,
            /*task_id=*/simpler::ut::test_task_id(base + i), /*submit_idx=*/i
        );
    }
}

size_t orch_rows(const std::string &body) {
    const std::string needle = "\"submit_idx\": ";
    size_t rows = 0;
    for (size_t at = body.find(needle); at != std::string::npos; at = body.find(needle, at + 1)) {
        rows++;
    }
    return rows;
}

const ChipSwimlaneAicpuTaskPool *orch_pool(void *shm) { return get_orch_phase_buffer_state(shm, 0); }

}  // namespace

// Two ORCH_PHASES runs against one resident collector: each run's orchestrator
// records reach its own file, and the second run reuses the pool the first one
// built rather than drawing a new one.
TEST(ChipSwimlaneRetainedRunsTest, OrchPhaseRecordsGoToTheRunThatProducedThem) {
    RetainedRunsFixture fx(
        "orch-two-runs", /*cores=*/1, /*threads=*/1, /*budget_bytes=*/0, ChipSwimlaneLevel::ORCH_PHASES
    );
    constexpr int kOrchKind = static_cast<int>(ProfBufferType::AICPU_ORCH_PHASE);
    ASSERT_NE(orch_pool(fx.shm())->free_queue.tail, 0u)
        << "a first ORCH_PHASES run must build the device orch pool on the full init path";
    // What one seeding of this kind recorded. A second seeding — another full
    // init path for the same kind — would add to it; the free queue's `tail` is
    // no such witness, because it also advances every time the host recycles a
    // published buffer back into the queue.
    const size_t seeded_paired = fx.collector.manager().paired_initial(kOrchKind);
    ASSERT_GT(seeded_paired, 0u) << "the orch pool was not seeded, so this case cannot discriminate";

    const int cores[] = {0};
    constexpr uint64_t kFirst = 41100;
    constexpr uint64_t kSecond = 41200;

    fx.begin(kFirst);
    chip_swimlane_aicpu_init_phase(/*worker_count=*/1, /*num_sched_phase_threads=*/1, /*num_orch_phase_threads=*/1);
    record_orch_phases(3);
    chip_swimlane_aicpu_flush_orch_phase_buffer(/*thread_idx=*/0);
    fx.close(kFirst, cores, 1);

    fx.begin(kSecond);
    chip_swimlane_aicpu_init_phase(/*worker_count=*/1, /*num_sched_phase_threads=*/1, /*num_orch_phase_threads=*/1);
    record_orch_phases(5, 100);
    chip_swimlane_aicpu_flush_orch_phase_buffer(/*thread_idx=*/0);
    fx.close(kSecond, cores, 1);

    ASSERT_TRUE(fx.wait_for_files(2));
    size_t seen = 0;
    for (const auto &f : published_files(fx.dir.path())) {
        const std::string name = f.filename().string();
        const std::string body = read_file(f);
        if (name == "records_e41100.json") {
            seen++;
            EXPECT_EQ(orch_rows(body), 3u) << "epoch 41100 lost the phases it produced";
            EXPECT_EQ(body.find("\"task_id\": 100,"), std::string::npos)
                << "epoch 41100 carried its successor's phases";
        } else if (name == "records_e41200.json") {
            seen++;
            EXPECT_EQ(orch_rows(body), 5u) << "epoch 41200 lost the phases it produced";
            EXPECT_EQ(body.find("\"task_id\": 0,"), std::string::npos)
                << "epoch 41200 carried its predecessor's phases";
        }
    }
    EXPECT_EQ(seen, 2u) << "one of the two epochs published no artifact";
    EXPECT_NE(orch_pool(fx.shm())->free_queue.tail, 0u) << "the pool stopped being stocked while runs were using it";
    EXPECT_EQ(fx.collector.manager().paired_initial(kOrchKind), seeded_paired)
        << "the orch pool was seeded a second time, so a later run did not reuse the first run's";
    EXPECT_FALSE(fx.collector.retained_run_stats_for_test().fatal);
}

// A collector whose pools were built for a lower level refuses an ORCH_PHASES
// run at the point it would have had to build the orch pool: nothing is
// allocated, nothing is published into the pool, and the predecessor's artifact
// and the collector itself are untouched.
TEST(ChipSwimlaneRetainedRunsTest, EscalatingARetainedCollectorToOrchPhasesIsRefusedWithoutAllocating) {
    RetainedRunsFixture fx("orch-escalate", /*cores=*/1, /*threads=*/1);
    const int cores[] = {0};
    constexpr uint64_t kFirst = 41300;
    constexpr uint64_t kLater = 41400;

    fx.begin(kFirst);
    fx.dispatch(0, 2);
    fx.close(kFirst, cores, 1);
    ASSERT_TRUE(fx.wait_for_files(1));
    const fs::path first_file = published_files(fx.dir.path()).front();
    const std::string first_body = read_file(first_file);
    ASSERT_EQ(orch_pool(fx.shm())->free_queue.tail, 0u) << "a TASK_TIMING collector holds no orch pool";

    // What a later run's arm does: publish this run's orchestration source,
    // then initialize for its own level. The allocator handed in here is the
    // case's own, so a refusal that still allocated would be visible.
    g_orch_alloc_calls = 0;
    EXPECT_NE(
        fx.collector.initialize(
            /*cores=*/1, /*threads=*/1, /*device_id=*/0, ChipSwimlaneLevel::ORCH_PHASES, counting_alloc, nullptr,
            retained_free
        ),
        0
    ) << "a retained collector built for a lower level must refuse to serve ORCH_PHASES";
    EXPECT_EQ(g_orch_alloc_calls, 0) << "the refusal allocated device buffers anyway";
    EXPECT_EQ(orch_pool(fx.shm())->free_queue.tail, 0u) << "the refusal published free-queue state anyway";
    EXPECT_EQ(read_file(first_file), first_body) << "the refusal disturbed a predecessor's published artifact";
    EXPECT_FALSE(fx.collector.retained_run_stats_for_test().fatal) << "a refused run raised a collector fatal";

    // The collector still serves the level it was built for.
    fx.begin(kLater);
    fx.dispatch(0, 1);
    fx.close(kLater, cores, 1);
    EXPECT_TRUE(fx.wait_for_files(2)) << "the refusal left the collector unable to serve its own level";
}

// The shape change a runner detects at arm releases the collector and publishes
// what it held first; the collector the next run initializes is a new one and
// takes the full path, so it can serve ORCH_PHASES.
TEST(ChipSwimlaneRetainedRunsTest, AShapeRebuildLetsTheNextCollectorServeOrchPhases) {
    RetainedRunsFixture fx("orch-rebuild", /*cores=*/1, /*threads=*/1);
    const int cores[] = {0};
    constexpr uint64_t kFirst = 41500;

    fx.begin(kFirst);
    fx.dispatch(0, 1);
    fx.close(kFirst, cores, 1);
    ASSERT_TRUE(fx.wait_for_files(1));

    // `collector_shape_is_stale` → `finalize_collectors()`, which for a
    // retained collector publishes and joins before it releases.
    fx.collector.finish_retained_runs();
    fx.collector.stop();
    ASSERT_EQ(fx.collector.finalize(nullptr, retained_free), 0);
    EXPECT_EQ(published_files(fx.dir.path()).size(), 1u) << "the release dropped what the collector held";

    // The next run's init, at the new shape and its own level.
    ASSERT_EQ(
        fx.collector.initialize(
            /*cores=*/2, /*threads=*/1, /*device_id=*/0, ChipSwimlaneLevel::ORCH_PHASES, retained_alloc, nullptr,
            retained_free
        ),
        0
    ) << "a rebuilt collector must be able to serve ORCH_PHASES from its full init path";
    EXPECT_NE(orch_pool(fx.collector.get_chip_swimlane_setup_device_ptr())->free_queue.tail, 0u)
        << "the rebuilt collector serves the level without an orch pool";
}

// A host-orchestrated run needs no device orch pool at any level, so the
// escalation refusal must not reach it: this is the runner's own order —
// `publish_host_phase_run_to_collector` precedes `init_chip_swimlane`.
TEST(ChipSwimlaneRetainedRunsTest, AHostOrchestratedRetainedRunNeedsNoDeviceOrchPool) {
    ChipSwimlaneCollector collector;
    ArtifactRoot dir("orch-host-source");
    collector.configure_retained_runs(/*retain_across_runs=*/true, simpler::dfx::runs::kDefaultBudgetBytes);
    collector.set_host_orchestrated(true);
    ASSERT_EQ(
        collector.initialize(
            /*cores=*/1, /*threads=*/1, /*device_id=*/0, ChipSwimlaneLevel::SCHED_PHASES, retained_alloc, nullptr,
            retained_free
        ),
        0
    );
    RetainedRunsTeardown teardown(collector, retained_free);
    void *shm = collector.get_chip_swimlane_setup_device_ptr();
    ASSERT_NE(shm, nullptr);
    EXPECT_EQ(orch_pool(shm)->free_queue.tail, 0u) << "a host-orchestrated collector built a device orch pool";

    collector.set_host_orchestrated(true);
    EXPECT_EQ(
        collector.initialize(
            /*cores=*/1, /*threads=*/1, /*device_id=*/0, ChipSwimlaneLevel::ORCH_PHASES, retained_alloc, nullptr,
            retained_free
        ),
        0
    ) << "a host-orchestrated ORCH_PHASES run was refused a pool it never needed";
    EXPECT_EQ(orch_pool(shm)->free_queue.tail, 0u) << "an admitted host-orchestrated run built a device orch pool";
}

// The host-produced half of the capability: two ORCH_PHASES runs whose
// orchestrator records come from the host each publish their own.
TEST(ChipSwimlaneRetainedRunsTest, HostOrchestratedRunsPublishTheirOwnPhasesAtOrchPhases) {
    RetainedRunsFixture fx(
        "orch-host-two-runs", /*cores=*/1, /*threads=*/1, /*budget_bytes=*/0, ChipSwimlaneLevel::ORCH_PHASES,
        /*host_orchestrated=*/true
    );
    ASSERT_EQ(orch_pool(fx.shm())->free_queue.tail, 0u) << "a host-orchestrated collector built a device orch pool";
    const int cores[] = {0};
    constexpr uint64_t kFirst = 41600;
    constexpr uint64_t kSecond = 41700;

    fx.begin(kFirst);
    fx.dispatch(0, 1);
    fx.close_through_boundary(kFirst, cores, 1, [&fx] {
        fx.collector.set_host_phase_records(host_submit_rows(2), {}, 2, 2, 0);
    });

    fx.begin(kSecond);
    fx.dispatch(0, 1);
    fx.close_through_boundary(kSecond, cores, 1, [&fx] {
        fx.collector.set_host_phase_records(host_submit_rows(4), {}, 4, 4, 0);
    });

    ASSERT_TRUE(fx.wait_for_files(2));
    size_t seen = 0;
    for (const auto &f : published_files(fx.dir.path())) {
        const std::string name = f.filename().string();
        const std::string body = read_file(f);
        if (name == "records_e41600.json" || name == "records_e41700.json") {
            seen++;
            const bool first = name == "records_e41600.json";
            EXPECT_NE(body.find("\"orchestrator_source\": \"host\""), std::string::npos)
                << name << " does not name its orchestration source";
            EXPECT_NE(body.find(recorded_records_field(first ? 2 : 4)), std::string::npos)
                << name << " lost the host phases it produced";
            EXPECT_EQ(body.find(recorded_records_field(first ? 4 : 2)), std::string::npos)
                << name << " carried the other run's host phases";
            EXPECT_NE(body.find("\"host_orchestrator_phases\""), std::string::npos)
                << name << " renders no host orchestrator section at ORCH_PHASES";
        }
    }
    EXPECT_EQ(seen, 2u) << "one of the two epochs published no artifact";
}

// ---------------------------------------------------------------------------
// Which submission an artifact belongs to, and where it is published
// ---------------------------------------------------------------------------
//
// A retained artifact is only useful if a reader can tell which of a Worker's
// submissions produced it. The identity travels by value from the run's
// descriptor into the bucket's export, and the artifact is published into a
// directory reserved under that run's own output prefix — so a Worker that
// changes its prefix between submissions writes each run where that run asked.

/** The submission identity a run of the staged or serial route carries. */
NativeRunArtifactIdentity named_submission(uint64_t run_id, uint64_t dispatch_id, uint32_t rank) {
    NativeRunArtifactIdentity who{};
    who.run_id = run_id;
    who.dispatch_id = dispatch_id;
    who.generation = 1;
    // A full-width draw, as `mint_owner_instance_id` makes: all-zero is the
    // "nothing stated" value and must not be mistaken for an identity.
    const uint8_t nonce[8] = {0x0f, 0x1e, 0x2d, 0x3c, 0x4b, 0x5a, 0x69, 0x78};
    std::memcpy(who.owner_instance_id, nonce, sizeof(nonce));
    who.pipeline_slot = 0;
    who.chip_rank = rank;
    who.capture_index = 0;
    who.task_slot = 5;
    who.group_index = 0;
    who.group_size = 1;
    return who;
}

TEST(ChipSwimlaneRetainedRunsTest, AnArtifactNamesTheSubmissionThatProducedIt) {
    RetainedRunsFixture fx("named", /*cores=*/1, /*threads=*/1);
    const int cores[] = {0};
    constexpr uint64_t kEpoch = 7701;
    const NativeRunArtifactIdentity who = named_submission(/*run_id=*/17, /*dispatch_id=*/4, /*rank=*/2);

    ASSERT_NE(fx.shm(), nullptr);
    ASSERT_TRUE(fx.collector.run_begin(kEpoch, fx.dir.str(), fx.level, nullptr, 0, false, &who));
    simpler::dfx::device_execution::current.recording_key = kEpoch;
    set_chip_swimlane_enabled(true);
    set_platform_chip_swimlane_base(reinterpret_cast<uint64_t>(fx.shm()));
    set_platform_chip_swimlane_aicore_rotation_table(0);
    set_platform_chip_swimlane_run_terminal_bank(
        reinterpret_cast<uint64_t>(fx.collector.arm_run_terminal_bank(/*bank_index=*/0, kEpoch))
    );
    chip_swimlane_aicpu_init(fx.num_aicore, fx.level);
    fx.dispatch(/*core_id=*/0, 1);
    fx.close(kEpoch, cores, 1);
    ASSERT_TRUE(fx.wait_for_files(1));

    const std::string body = read_file(published_files(fx.dir.path()).front());
    EXPECT_NE(body.find("\"status\": \"identified\""), std::string::npos) << body;
    EXPECT_NE(body.find("\"owner_instance_id\": \"0f1e2d3c4b5a6978\""), std::string::npos) << body;
    EXPECT_NE(body.find("\"run_id\": 17"), std::string::npos) << body;
    EXPECT_NE(body.find("\"endpoint_dispatch_id\": 4"), std::string::npos) << body;
    EXPECT_NE(body.find("\"chip_rank\": 2"), std::string::npos) << body;
    // The acceptance sink is the caller's pointer and its sentinel, and never
    // reaches output metadata.
    EXPECT_EQ(body.find("accepted_state"), std::string::npos) << body;
}

TEST(ChipSwimlaneRetainedRunsTest, ARunThatNamedNoSubmissionSaysSoRatherThanPublishingZeros) {
    RetainedRunsFixture fx("unnamed", /*cores=*/1, /*threads=*/1);
    const int cores[] = {0};
    constexpr uint64_t kEpoch = 7801;

    // The admission a low-level caller makes: no identity to state at all.
    fx.begin(kEpoch);
    fx.dispatch(/*core_id=*/0, 1);
    fx.close(kEpoch, cores, 1);
    ASSERT_TRUE(fx.wait_for_files(1));

    const std::string body = read_file(published_files(fx.dir.path()).front());
    EXPECT_NE(body.find("\"status\": \"unidentified\""), std::string::npos) << body;
    // Null, not zero: zero is a value a reader could match, and nothing was
    // stated to match against.
    EXPECT_NE(body.find("\"run_id\": null"), std::string::npos) << body;
    EXPECT_NE(body.find("\"owner_instance_id\": null"), std::string::npos) << body;
    // The resource position is a fact about the run whatever was stated.
    EXPECT_NE(body.find("\"pipeline_slot\": 0"), std::string::npos) << body;
}

TEST(ChipSwimlaneRetainedRunsTest, ARunUnderANewPrefixPublishesUnderThatPrefix) {
    RetainedRunsFixture fx("prefix-first", /*cores=*/1, /*threads=*/1);
    ArtifactRoot second("prefix-second");
    const int cores[] = {0};
    constexpr uint64_t kFirst = 7901;
    constexpr uint64_t kSecond = 7902;

    fx.begin(kFirst);
    fx.dispatch(/*core_id=*/0, 1);
    fx.close(kFirst, cores, 1);
    ASSERT_TRUE(fx.wait_for_files(1));

    // The same collector, the same run table, a different output prefix: no
    // rebuild happens, and the artifact must still land where this run asked.
    ASSERT_TRUE(fx.collector.run_begin(kSecond, second.str(), fx.level, nullptr, 0, false));
    simpler::dfx::device_execution::current.recording_key = kSecond;
    set_platform_chip_swimlane_run_terminal_bank(
        reinterpret_cast<uint64_t>(fx.collector.arm_run_terminal_bank(/*bank_index=*/0, kSecond))
    );
    fx.dispatch(/*core_id=*/0, 1);
    fx.close(kSecond, cores, 1);

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(8000);
    while (published_files(second.path()).empty() && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    ASSERT_EQ(published_files(second.path()).size(), 1u) << "the second run did not publish under its own prefix";
    EXPECT_EQ(published_files(fx.dir.path()).size(), 1u) << "the first run's prefix gained a file it never asked for";
    EXPECT_NE(
        published_files(second.path()).front().filename().string().find(std::to_string(kSecond)), std::string::npos
    );
}

TEST(ChipSwimlaneRetainedRunsTest, AWithdrawnRunGivesBackTheDirectoryItReserved) {
    RetainedRunsFixture fx("withdraw-dir", /*cores=*/1, /*threads=*/1);
    constexpr uint64_t kEpoch = 8001;

    ASSERT_TRUE(fx.collector.run_begin(kEpoch, fx.dir.str(), fx.level, nullptr, 0, false));
    bool reserved = false;
    std::error_code ec;
    for (const auto &entry : fs::directory_iterator(fx.dir.path(), ec)) {
        if (entry.is_directory()) reserved = true;
    }
    ASSERT_TRUE(reserved) << "admission did not reserve a directory for this run";

    // A launch that submitted nothing: the slot goes back, and so does the
    // empty directory this run created for an artifact it never promised.
    ASSERT_TRUE(fx.collector.abandon_run(kEpoch));
    bool left_behind = false;
    for (const auto &entry : fs::directory_iterator(fx.dir.path(), ec)) {
        if (entry.is_directory()) left_behind = true;
    }
    EXPECT_FALSE(left_behind) << "a withdrawn run kept an empty artifact directory";
    EXPECT_EQ(fx.collector.retained_run_stats_for_test().open_slots, 0u);
}

TEST(ChipSwimlaneRetainedRunsTest, RunsUnderOnePrefixEachOwnTheirOwnDirectory) {
    RetainedRunsFixture fx("owned-dir", /*cores=*/1, /*threads=*/1);
    const int cores[] = {0};
    constexpr uint64_t kBase = 8101;

    for (int i = 0; i < 3; i++) {
        const uint64_t epoch = kBase + static_cast<uint64_t>(i);
        fx.begin(epoch);
        fx.dispatch(/*core_id=*/0, i + 1);
        fx.close(epoch, cores, 1);
    }
    // The retirement barrier rather than the files' appearance: publication
    // links the final name beside a `.tmp` it unlinks straight after, so a
    // directory listing taken the moment the last file exists can still hold
    // both. A flush returns once every run has been retired.
    std::string error;
    ASSERT_TRUE(fx.collector.flush_retained_runs(8000, &error)) << error;

    // One reservation per run, so no two runs ever name the same directory and
    // a withdrawal can give one back without consulting the others.
    size_t directories = 0;
    std::error_code ec;
    for (const auto &entry : fs::directory_iterator(fx.dir.path(), ec)) {
        if (!entry.is_directory()) continue;
        directories++;
        size_t files = 0;
        for (const auto &inner : fs::directory_iterator(entry.path(), ec)) {
            if (inner.is_regular_file()) files++;
        }
        EXPECT_EQ(files, 1u) << entry.path().string() << " holds more than its own run's artifact";
    }
    EXPECT_EQ(directories, 3u);
    EXPECT_EQ(published_files(fx.dir.path()).size(), 3u);
    EXPECT_EQ(fx.collector.retained_run_stats_for_test().open_slots, 0u);
}

// The reason a reservation is per run rather than per prefix. Two runs are
// admitted under one prefix and neither has published yet, so a shared
// directory would be empty and `rmdir` would succeed on it — taking the
// surviving run's destination with it. Owning one directory each is what makes
// the withdrawal's cleanup local.
TEST(ChipSwimlaneRetainedRunsTest, AWithdrawnRunLeavesAnotherAdmittedRunsDirectoryAlone) {
    RetainedRunsFixture fx("withdraw-peer", /*cores=*/1, /*threads=*/1);
    const int cores[] = {0};
    constexpr uint64_t kKept = 8201;
    constexpr uint64_t kWithdrawn = 8202;

    fx.begin(kKept);
    fx.dispatch(/*core_id=*/0, 1);
    ASSERT_TRUE(fx.collector.run_begin(kWithdrawn, fx.dir.str(), fx.level, nullptr, 0, false));
    std::error_code ec;
    size_t admitted_dirs = 0;
    for (const auto &entry : fs::directory_iterator(fx.dir.path(), ec)) {
        if (entry.is_directory()) admitted_dirs++;
    }
    ASSERT_EQ(admitted_dirs, 2u) << "two admitted runs did not reserve two directories";

    ASSERT_TRUE(fx.collector.abandon_run(kWithdrawn));
    fx.close(kKept, cores, 1);
    // The retirement barrier, not the file's appearance: `seal_and_publish_run`
    // publishes and only then finishes the run, so the artifact is visible
    // while the writer still owns the bucket. A flush waits for the slot to come
    // back, and reports the write failure a removed directory would have caused
    // instead of leaving it to a file count.
    std::string error;
    ASSERT_TRUE(fx.collector.flush_retained_runs(8000, &error))
        << "the surviving run lost the directory it was going to publish into: " << error;
    EXPECT_EQ(published_files(fx.dir.path()).size(), 1u);
    EXPECT_EQ(fx.collector.retained_run_stats_for_test().open_slots, 0u);
}

struct ProbeFrequency final : simpler::dfx::SocFrequency {
    static inline std::weak_ptr<ProbeFrequency> active;
    static inline int calls = 0;

    static std::shared_ptr<SocFrequency> start(int device) noexcept {
        EXPECT_EQ(device, 0);
        ++calls;
        if (auto existing = active.lock()) return existing;
        auto sampler = std::make_shared<ProbeFrequency>();
        active = sampler;
        return sampler;
    }

    simpler::dfx::FrequencyWindow window(uint64_t start, uint64_t, uint64_t) noexcept override {
        return {{{start, 1850}}, {}, {}};
    }
};

#if defined(__linux__)
TEST(ChipSwimlaneRetainedRunsTest, FatalStopJoinsAllPollersBeforeResetAndKeepsUnpublishedSlots) {
    using namespace std::chrono_literals;
    using namespace frequency_driver;
    const char *visible = std::getenv("ASCEND_RT_VISIBLE_DEVICES");
    const std::string previous = visible ? visible : "";
    const bool was_set = visible != nullptr;
    auto restore = RAIIScopeGuard([&] {
        if (was_set) setenv("ASCEND_RT_VISIBLE_DEVICES", previous.c_str(), 1);
        else unsetenv("ASCEND_RT_VISIBLE_DEVICES");
    });
    ASSERT_EQ(setenv("ASCEND_RT_VISIBLE_DEVICES", "5", 1), 0);
    const auto factory = std::string_view{CHIP_SWIMLANE_ARCHITECTURE_NAME} == "a5" ? simpler::dfx::start_a5_frequency :
                                                                                     simpler::dfx::start_a2a3_frequency;
    RetainedRunsFixture fx("fatal-frequency", 1, 1, 0, ChipSwimlaneLevel::SCHEDULE_TIMING, false, factory);
    simpler::dfx::ExecutionService keys;
    const auto admit = [&] {
        return fx.collector.run_begin_execution(
            keys.allocate_recording_key(), fx.dir.str(), fx.level, nullptr, 0, false, nullptr, nullptr
        );
    };
    ASSERT_TRUE(admit());
    ASSERT_TRUE(admit());
    const auto deadline = std::chrono::steady_clock::now() + 2s;
    while (live_pollers.load() < 3 && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(1ms);
    ASSERT_EQ(live_pollers.load(), 3);
    fx.collector.stop_for_device_failure();
    EXPECT_EQ(fx.collector.retained_run_stats_for_test().open_slots, 2u);
    fx.collector.stop_for_device_failure();
    const auto reset = [] {
        EXPECT_EQ(live_pollers.load(), 0);
        const auto before = calls.load();
        std::this_thread::sleep_for(15ms);
        EXPECT_EQ(calls.load(), before);
    };
    reset();
    ASSERT_EQ(fx.collector.finalize(nullptr, retained_free), 0);
    ASSERT_EQ(fx.collector.initialize(1, 1, 0, fx.level, retained_alloc, nullptr, retained_free, nullptr, factory), 0);
    fx.collector.start(retained_thread_factory);
    ASSERT_TRUE(admit());
    fx.collector.stop_for_device_failure();
    EXPECT_EQ(live_pollers.load(), 0);
}
#endif

TEST(ChipSwimlaneRetainedRunsTest, FatalStopReportsUnpublishedOutputWithoutReleasingItsBucket) {
    RetainedRunsFixture fx("fatal-held", 1, 1);
    ASSERT_TRUE(fx.admit(9203));
    const auto before = fx.collector.retained_run_stats_for_test();
    ASSERT_EQ(before.open_slots, 1u);
    fx.collector.stop_for_device_failure();
    const auto stopped = fx.collector.retained_run_stats_for_test();
    EXPECT_EQ(stopped.open_slots, before.open_slots);
    EXPECT_EQ(stopped.host_charged, before.host_charged);
    EXPECT_TRUE(stopped.fatal);
    std::string error;
    EXPECT_FALSE(fx.collector.flush_retained_runs(100, &error));
    EXPECT_NE(error.find("9203"), std::string::npos) << error;
    const auto first_error = error;
    fx.collector.stop_for_device_failure();
    error.clear();
    EXPECT_FALSE(fx.collector.flush_retained_runs(100, &error));
    EXPECT_EQ(error, first_error);
}

TEST(ChipSwimlaneRetainedRunsTest, FatalLossSurvivesConfirmedResetWithoutInvokingReleaseCallbacks) {
    ArtifactRoot dir("fatal-reset");
    // The fixture owns host backing across the simulated device reset.
    std::vector<std::unique_ptr<void, decltype(&std::free)>> backing;
    size_t releases = 0;
    ChipSwimlaneCollector collector;
    auto alloc = [&](size_t bytes) {
        void *ptr = profiler_test_calloc(bytes);
        backing.emplace_back(ptr, &std::free);
        return ptr;
    };
    auto release = [&](void *) {
        ++releases;
        return 0;
    };
    collector.configure_retained_runs(true, simpler::dfx::runs::kDefaultBudgetBytes);
    ASSERT_EQ(collector.initialize(1, 1, 0, ChipSwimlaneLevel::TASK_TIMING, alloc, nullptr, release), 0);
    collector.start(retained_thread_factory);
    ASSERT_TRUE(collector.run_begin(9303, dir.str(), ChipSwimlaneLevel::TASK_TIMING, nullptr, 0, false));
    const auto allocations = backing.size();
    collector.stop_for_device_failure();
    collector.stop_for_device_failure();
    EXPECT_EQ(collector.retained_run_stats_for_test().open_slots, 1u);
    EXPECT_TRUE(collector.retained_run_stats_for_test().fatal);
    EXPECT_EQ(releases, 0u);
    EXPECT_EQ(backing.size(), allocations);
    collector.abandon_after_device_reset();
    EXPECT_EQ(collector.finalize(nullptr, release), 0);
    EXPECT_EQ(releases, 0u);
    std::string error;
    EXPECT_FALSE(collector.flush_retained_runs(100, &error));
    EXPECT_NE(error.find("9303"), std::string::npos) << error;
    EXPECT_NE(error.find("collector fatal (1)"), std::string::npos) << error;
}

TEST(ChipSwimlaneRetainedRunsTest, RecordedWindowKeepsRepeatedProducerRowsAndOnePreparation) {
    RetainedRunsFixture fx("recorded-window", 1, 1, 0, ChipSwimlaneLevel::SCHED_PHASES, true);
    const int cores[] = {0};
    constexpr uint64_t kEpoch = 52001;
    fx.collector.configure_retained_runs(false, simpler::dfx::runs::kDefaultBudgetBytes);
    ChipSwimlaneCollector::RunExport metadata;
    metadata.output_prefix = fx.dir.str();
    metadata.level = ChipSwimlaneLevel::SCHED_PHASES;
    metadata.num_aicore = 1;
    metadata.core_types = {CoreType::AIV};
    metadata.host_orchestrated = true;
    metadata.host_phase_records_present = true;
    metadata.host_submit_records = host_submit_rows(1);
    metadata.host_phase_submitted_tasks = 1;
    metadata.host_phase_total_records = 1;
    ASSERT_TRUE(fx.collector.begin_recorded_window(kEpoch, metadata));
    EXPECT_FALSE(fx.collector.retains_runs());
    EXPECT_FALSE(fx.collector.retained_runs_idle());
    simpler::dfx::device_execution::current.recording_key = kEpoch;
    set_chip_swimlane_enabled(true);
    set_platform_chip_swimlane_base(reinterpret_cast<uint64_t>(fx.shm()));
    set_platform_chip_swimlane_aicore_rotation_table(0);
    set_platform_chip_swimlane_run_terminal_bank(0);
    for (int count : {2, 3}) {
        chip_swimlane_aicpu_init(1, ChipSwimlaneLevel::SCHED_PHASES);
        chip_swimlane_aicpu_init_phase(1, 1, 0);
        fx.dispatch(0, count);
        for (int i = 0; i < count; ++i) {
            chip_swimlane_aicpu_complete_task(0, 0, static_cast<uint32_t>(i + 1), 900 + i, 2100 + i);
        }
        chip_swimlane_aicpu_record_sched_phase(0, SchedPhaseKind::Dispatch, 800, 2200, 0, count);
        chip_swimlane_aicpu_flush_sched_phase_buffer(0);
        chip_swimlane_aicpu_flush(0, cores, 1);
    }
    fx.collector.set_host_phase_records(host_submit_rows(2), {}, 2, 2, 0);
    ASSERT_TRUE(fx.collector.close_recorded_window(kEpoch, 8000));
    std::string error;
    ASSERT_TRUE(fx.collector.flush_retained_runs(8000, &error)) << error;
    const auto path = published_file_for_epoch(fx.dir.path(), kEpoch);
    ASSERT_FALSE(path.empty());
    const std::string body = read_file(path);
    EXPECT_EQ(task_rows(body), 10u);
    EXPECT_NE(body.find("\"recorded_window\": true"), std::string::npos);
    EXPECT_NE(body.find("\"counts_unknown\": true"), std::string::npos);
    EXPECT_NE(body.find("\"device_total\": null"), std::string::npos);
    EXPECT_NE(body.find(recorded_records_field(1)), std::string::npos);
    EXPECT_EQ(body.find(recorded_records_field(2)), std::string::npos);
    EXPECT_NE(body.find("\"dropped\": null, \"truncated\": null"), std::string::npos);
    // The existing Python exporter roundtrip reads this real writer output.
    const auto export_dir =
        fs::path("chip_swimlane_recorded_window") / CHIP_SWIMLANE_ARCHITECTURE_NAME / SIMPLER_RUNTIME_NAME;
    fs::create_directories(export_dir);
    fs::copy_file(path, export_dir / "records.json", fs::copy_options::overwrite_existing);
}

TEST(ChipSwimlaneRetainedRunsTest, LiveDeviceEndsReleaseBuffersAndKeepEmptyExecutions) {
    RetainedRunsFixture fx("recorded-device-ends", 1, 1, 0, ChipSwimlaneLevel::SCHEDULE_TIMING, true);
    fx.collector.configure_retained_runs(false, simpler::dfx::runs::kDefaultBudgetBytes);
    const int cores[] = {0};
    constexpr uint64_t kUnregisteredKey = 52100;
    simpler::dfx::ExecutionCoordinator execution_service;
    ASSERT_TRUE(execution_service.start(nullptr, {}, {}, retained_thread_factory));
    const uint32_t features = dfx_feature_bit(DfxExecutionFeature::ChipSwimlane);
    const uint64_t recording_key = execution_service.allocate_recording_key();
    ASSERT_TRUE(execution_service.open_live(
        recording_key, features, [&fx](DfxExecutionFeature feature, const DfxExecutionEndRecord &end) {
            EXPECT_EQ(feature, DfxExecutionFeature::ChipSwimlane);
            return fx.collector.publish_execution(end);
        }
    ));
    ASSERT_NE(recording_key, 0u);
    ASSERT_NE(recording_key, kUnregisteredKey);
    EXPECT_NE(execution_service.allocate_recording_key(), recording_key);
    ChipSwimlaneCollector::RunExport metadata;
    metadata.output_prefix = fx.dir.str();
    metadata.level = ChipSwimlaneLevel::SCHEDULE_TIMING;
    metadata.num_aicore = 1;
    metadata.core_types = {CoreType::AIV};
    metadata.host_orchestrated = true;
    metadata.device_execution_ends = true;
    metadata.host_phase_records_present = true;
    metadata.host_submit_records = host_submit_rows(1);
    metadata.host_phase_submitted_tasks = 1;
    metadata.host_phase_total_records = 1;
    const simpler::dfx::RecordingOutput output(fx.dir.path());
    EXPECT_FALSE(fx.collector.begin_recorded_window(kUnregisteredKey, metadata));
    ASSERT_TRUE(fx.collector.begin_recorded_window(recording_key, metadata, nullptr, 0, nullptr, nullptr, output));
    EXPECT_TRUE(fs::is_empty(fx.dir.path()));
    EXPECT_FALSE(fx.collector.recorded_window_open(kUnregisteredKey));
    set_chip_swimlane_enabled(true);
    set_platform_chip_swimlane_base(reinterpret_cast<uint64_t>(fx.shm()));
    set_platform_chip_swimlane_aicore_rotation_table(0);
    set_platform_chip_swimlane_run_terminal_bank(0);

    const size_t prepared_bytes = fx.collector.retained_run_stats_for_test().host_charged;
    const int counts[] = {2, 0, 3, 1, 1, 2, 0, 3, 1, 2};
    static_assert(std::size(counts) > DFX_EXECUTION_END_CAPACITY);
    for (size_t execution = 0; execution < std::size(counts); ++execution) {
        const int count = counts[execution];
        const auto ready = [&fx] {
            const auto &tasks = *get_perf_buffer_state(fx.shm(), 0);
            const auto &cores = *get_aicore_buffer_state(fx.shm(), 0);
            return (tasks.head.current_buf_ptr != 0 || tasks.free_queue.head != tasks.free_queue.tail) &&
                   (cores.head.current_buf_ptr != 0 || cores.free_queue.head != cores.free_queue.tail);
        };
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(8);
        while (!ready() && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
        ASSERT_TRUE(ready());
        set_chip_swimlane_recorded_window(true);
        const int started = simpler::dfx::device_execution::begin(
            reinterpret_cast<uint64_t>(execution_service.device_pointer()), recording_key, features
        );
        set_chip_swimlane_recorded_window(false);
        ASSERT_EQ(started, 0);
        chip_swimlane_aicpu_init(1, ChipSwimlaneLevel::SCHEDULE_TIMING);
        fx.dispatch(0, count);
        for (int i = 0; i < count; ++i) {
            chip_swimlane_aicpu_complete_task(0, 0, static_cast<uint32_t>(i + 1), 900 + i, 2100 + i);
        }
        chip_swimlane_aicpu_flush(0, cores, 1);
        aicpu_finish_dfx_execution(0);
        if (execution == 0 || execution + 1 == std::size(counts)) {
            ASSERT_TRUE(execution_service.flush(8000));
            EXPECT_TRUE(fx.collector.recorded_window_open(recording_key));
            EXPECT_EQ(execution_files(fx.dir.path()), execution + 1);
            EXPECT_EQ(fx.collector.retained_run_stats_for_test().host_charged, prepared_bytes);
        }
    }

    bool complete = false;
    ASSERT_TRUE(execution_service.seal_live(recording_key, 8000, complete));
    ASSERT_TRUE(complete);
    ASSERT_TRUE(fx.collector.close_recorded_window(recording_key, 8000));
    std::string error;
    ASSERT_TRUE(fx.collector.flush_retained_runs(8000, &error)) << error;
    ASSERT_EQ(execution_files(fx.dir.path()), std::size(counts));
    const auto recording = output.directory();
    ASSERT_EQ(std::distance(fs::directory_iterator(fx.dir.path()), fs::directory_iterator{}), 1);
    for (size_t i = 0; i < std::size(counts); ++i) {
        const uint64_t sequence = i + 1;
        const auto path = execution_file(recording, sequence);
        ASSERT_TRUE(fs::exists(path)) << path;
        const auto preparation = recording / "host_preparation.json";
        const auto host_body = read_file(preparation);
        EXPECT_NE(host_body.find(recorded_records_field(1)), std::string::npos);
        EXPECT_NE(host_body.find("\"host_orchestrator_phases\": [["), std::string::npos);
        EXPECT_NE(host_body.find("\"recording_key\": 1,"), std::string::npos);
        EXPECT_EQ(host_body.find("\"run_epoch\""), std::string::npos);
        const auto body = read_file(path);
        EXPECT_EQ(task_rows(body), 2u * counts[i]) << path;
        EXPECT_NE(body.find("\"execution_end\": {\"sequence\": " + std::to_string(sequence)), std::string::npos);
        EXPECT_NE(body.find("\"recording_key\": 1,"), std::string::npos);
        EXPECT_EQ(body.find("run_epoch"), std::string::npos);
        EXPECT_EQ(body.find("\"host_invocation\""), std::string::npos);
        EXPECT_NE(body.find("\"host_preparation_file\": \"../host_preparation.json\""), std::string::npos);
        EXPECT_EQ(body.find(recorded_records_field(1)), std::string::npos);
    }
}

// Drive the two readers in a deliberate order without relying on a race
// between the END queue and the Chip Swimlane ready queue.
struct LiveRecording : RetainedRunsFixture {
    simpler::dfx::ExecutionService keys;
    const uint64_t key = keys.allocate_recording_key();
    const simpler::dfx::RecordingOutput output{dir.path()};
    size_t prepared_bytes = 0;

    explicit LiveRecording(const char *name) :
        RetainedRunsFixture(name, 1, 1) {
        ChipSwimlaneCollector::RunExport metadata;
        metadata.output_prefix = dir.str();
        metadata.level = ChipSwimlaneLevel::TASK_TIMING;
        metadata.num_aicore = 1;
        metadata.device_execution_ends = true;
        EXPECT_TRUE(collector.begin_recorded_window(key, metadata, nullptr, 0, nullptr, nullptr, output));
        prepared_bytes = collector.retained_run_stats_for_test().host_charged;
    }

    fs::path artifact(uint64_t sequence) const { return execution_file(output.directory(), sequence); }

    simpler::dfx::PublishResult publish(uint64_t sequence, uint64_t buffers) {
        constexpr auto feature = DfxExecutionFeature::ChipSwimlane;
        DfxExecutionEndRecord end{sequence, key, 100, 200, 0, dfx_feature_bit(feature), {}};
        dfx_feature_end(end, feature).published_buffers = buffers;
        return collector.publish_execution(end);
    }

    void deliver(uint64_t sequence, uint32_t count, uint64_t payload_sequence = 0) {
        ChipSwimlaneAicoreTaskBuffer buffer{};
        buffer.recording_key = key;
        buffer.execution_sequence = payload_sequence == 0 ? sequence : payload_sequence;
        buffer.count = count;
        for (uint32_t i = 0; i < count; ++i) {
            buffer.records[i].start_time = 110 + i;
            buffer.records[i].end_time = 130 + i;
        }
        ReadyBufferInfo info{};
        info.type = ProfBufferType::AICORE_TASK;
        info.dev_buffer_ptr = &buffer;
        info.host_buffer_ptr = &buffer;
        info.recording_key = key;
        info.execution_sequence = sequence;
        info.record_count = count;
        collector.on_buffer_collected(info, 0);
    }
};

TEST(ChipSwimlaneRetainedRunsTest, LiveEndWaitsForItsOwnBuffersAndRejectsLateDelivery) {
    using simpler::dfx::PublishResult;
    LiveRecording fx("live-end-order");
    EXPECT_EQ(fx.publish(1, 1), PublishResult::Pending);
    fx.deliver(2, 3);
    EXPECT_EQ(fx.publish(1, 1), PublishResult::Pending);
    EXPECT_TRUE(fs::is_empty(fx.dir.path()));
    fx.deliver(1, 2);
    ASSERT_EQ(fx.publish(1, 1), PublishResult::Published);
    EXPECT_EQ(fx.publish(1, 1), PublishResult::Failed);
    fx.deliver(1, 4);
    ASSERT_EQ(fx.publish(2, 1), PublishResult::Published);
    EXPECT_EQ(task_rows(read_file(fx.artifact(1))), 2u);
    EXPECT_EQ(task_rows(read_file(fx.artifact(2))), 3u);
    EXPECT_EQ(fx.collector.retained_run_stats_for_test().host_charged, fx.prepared_bytes);
    ASSERT_TRUE(fx.collector.close_recorded_window(fx.key, 8000));
    std::string error;
    EXPECT_FALSE(fx.collector.flush_retained_runs(8000, &error));
    EXPECT_TRUE(fx.collector.retained_runs_idle());
}

TEST(ChipSwimlaneRetainedRunsTest, LiveMismatchRetiresTheDescriptorWithoutChargingThePayloadOwner) {
    using simpler::dfx::PublishResult;
    LiveRecording fx("live-mismatch");
    EXPECT_EQ(fx.publish(1, 1), PublishResult::Pending);
    fx.deliver(1, 3, /*payload_sequence=*/2);
    EXPECT_EQ(fx.publish(1, 1), PublishResult::Failed);
    const auto first = read_file(fx.artifact(1));
    EXPECT_EQ(task_rows(first), 0u);
    EXPECT_NE(first.find("\"transport_retired_records\": 3"), std::string::npos);
    fx.deliver(2, 1);
    ASSERT_EQ(fx.publish(2, 1), PublishResult::Published);
    EXPECT_EQ(task_rows(read_file(fx.artifact(2))), 1u);
    ASSERT_TRUE(fx.collector.close_recorded_window(fx.key, 8000));
    std::string error;
    EXPECT_FALSE(fx.collector.flush_retained_runs(8000, &error));
    EXPECT_TRUE(fx.collector.retained_runs_idle());
}

TEST(ChipSwimlaneRetainedRunsTest, LiveTransportLossSettlesOnlyItsExecution) {
    using simpler::dfx::PublishResult;
    LiveRecording fx("live-retired");
    fx.deliver(1, 2);
    EXPECT_EQ(fx.publish(1, 2), PublishResult::Pending);
    profiling_common::RetiredHandoff<ChipSwimlaneModule> retired;
    retired.identified = true;
    retired.info.type = ProfBufferType::AICORE_TASK;
    retired.info.recording_key = fx.key;
    retired.info.execution_sequence = 1;
    retired.info.record_count = 7;
    fx.collector.on_handoff_retired(retired);
    EXPECT_EQ(fx.publish(1, 2), PublishResult::Failed);
    const auto first = read_file(fx.artifact(1));
    EXPECT_EQ(task_rows(first), 2u);
    EXPECT_NE(first.find("\"transport_retired_records\": 7"), std::string::npos);
    ASSERT_EQ(fx.publish(2, 0), PublishResult::Published);
    const auto second = read_file(fx.artifact(2));
    EXPECT_NE(second.find("\"transport_retired\": 0"), std::string::npos);
    EXPECT_EQ(fx.collector.retained_run_stats_for_test().host_charged, fx.prepared_bytes);
    ASSERT_TRUE(fx.collector.close_recorded_window(fx.key, 8000));
    std::string error;
    EXPECT_FALSE(fx.collector.flush_retained_runs(8000, &error));
    EXPECT_TRUE(fx.collector.retained_runs_idle());
}

TEST(ChipSwimlaneRetainedRunsTest, LiveWriteFailureReleasesRowsAndKeepsTheRecordingOpen) {
    using simpler::dfx::PublishResult;
    LiveRecording fx("live-write-failure");
    ASSERT_FALSE(fx.output.execution(1).empty());
    const auto occupied = fx.artifact(1);
    std::ofstream(occupied) << "keep";
    fx.deliver(1, 2);
    EXPECT_EQ(fx.publish(1, 1), PublishResult::Failed);
    EXPECT_EQ(read_file(occupied), "keep");
    EXPECT_EQ(fx.collector.retained_run_stats_for_test().host_charged, fx.prepared_bytes);

    fx.deliver(2, 1);
    EXPECT_EQ(fx.publish(2, 0), PublishResult::Failed);
    EXPECT_FALSE(fs::exists(fx.artifact(2)));
    EXPECT_EQ(fx.collector.retained_run_stats_for_test().host_charged, fx.prepared_bytes);

    fx.deliver(3, 2);
    ASSERT_EQ(fx.publish(3, 1), PublishResult::Published);
    EXPECT_EQ(task_rows(read_file(fx.artifact(3))), 2u);
    ASSERT_TRUE(fx.collector.close_recorded_window(fx.key, 8000));
    std::string error;
    EXPECT_FALSE(fx.collector.flush_retained_runs(8000, &error));
    EXPECT_TRUE(fx.collector.retained_runs_idle());
}

TEST(ChipSwimlaneRetainedRunsTest, LiveCloseRejectsOrphanBuffers) {
    LiveRecording fx("live-orphan");
    fx.deliver(1, 2);
    ASSERT_TRUE(fx.collector.close_recorded_window(fx.key, 8000));
    std::string error;
    EXPECT_FALSE(fx.collector.flush_retained_runs(8000, &error));
    EXPECT_TRUE(fs::is_empty(fx.dir.path()));
    EXPECT_TRUE(fx.collector.retained_runs_idle());
}

TEST(ChipSwimlaneRetainedRunsTest, IdleKernelRecordingReservesNoOutput) {
    LiveRecording fx("idle-recording");
    ASSERT_TRUE(fx.collector.close_recorded_window(fx.key, 8000));
    std::string error;
    ASSERT_TRUE(fx.collector.flush_retained_runs(8000, &error)) << error;
    EXPECT_TRUE(fs::is_empty(fx.dir.path()));
}

static void check_program_execution_output(
    bool retain, simpler::dfx::SocFrequency::Factory factory = nullptr, simpler::dfx::DeviceFrequencyConfig device = {},
    ChipSwimlaneAllocCallback alloc = retained_alloc
) {
    RetainedRunsFixture fx(
        "program-device-ends", 1, 1, 0, ChipSwimlaneLevel::SCHED_PHASES, false, factory, std::move(device),
        std::move(alloc)
    );
    fx.collector.configure_retained_runs(retain, simpler::dfx::runs::kDefaultBudgetBytes);
    std::vector<fs::path> recordings;
    constexpr simpler::dfx::HostInvocation kHostSpans[] = {{43, 67102}, {43, 67101}};
    simpler::dfx::ExecutionCoordinator execution_service;
    ASSERT_TRUE(execution_service.start(nullptr, {}, {}, retained_thread_factory));
    const uint32_t features = dfx_feature_bit(DfxExecutionFeature::ChipSwimlane);
    const uint64_t keys[] = {execution_service.allocate_recording_key(), execution_service.allocate_recording_key()};
    const CoreType types[] = {CoreType::AIV};
    const int cores[] = {0};
    for (size_t i = 0; i < std::size(keys); ++i) {
        ASSERT_TRUE(execution_service.open(keys[i], features));
        NativeRunArtifactIdentity identity{};
        identity.owner_instance_id[0] = 42;
        identity.dispatch_id = i + 100;
        recordings.push_back(simpler::dfx::RecordingOutput(fx.dir.path()).directory());
        ASSERT_FALSE(recordings.back().empty());
        ASSERT_TRUE(fx.collector.run_begin_execution(
            keys[i], recordings.back().string(), ChipSwimlaneLevel::SCHED_PHASES, types, 1, false, &identity, nullptr,
            kHostSpans[i]
        ));
        EXPECT_TRUE(fs::is_empty(recordings.back()));
    }

    set_chip_swimlane_enabled(true);
    set_platform_chip_swimlane_base(reinterpret_cast<uint64_t>(fx.shm()));
    set_platform_chip_swimlane_aicore_rotation_table(0);
    set_chip_swimlane_recorded_window(false);
    for (size_t i = 0; i < std::size(keys); ++i) {
        const int bank = fx.collector.acquire_run_terminal_bank(keys[i]);
        ASSERT_GE(bank, 0);
        set_platform_chip_swimlane_run_terminal_bank(
            reinterpret_cast<uint64_t>(fx.collector.arm_run_terminal_bank(static_cast<uint32_t>(bank), keys[i]))
        );
        ASSERT_EQ(
            simpler::dfx::device_execution::begin(
                reinterpret_cast<uint64_t>(execution_service.device_pointer()), keys[i], features
            ),
            0
        );
        chip_swimlane_aicpu_init(1, ChipSwimlaneLevel::SCHED_PHASES);
        chip_swimlane_aicpu_init_phase(1, 1, 0);
        const int count = static_cast<int>(i) + 1;
        fx.dispatch(0, count);
        for (int task = 0; task < count; ++task) {
            chip_swimlane_aicpu_complete_task(0, 0, static_cast<uint32_t>(task + 1), 900 + task, 2100 + task);
        }
        chip_swimlane_aicpu_record_sched_phase(0, SchedPhaseKind::Dispatch, 800, 2200, 0, count);
        chip_swimlane_aicpu_flush_sched_phase_buffer(0);
        chip_swimlane_aicpu_flush(0, cores, 1);
        aicpu_finish_dfx_execution(0);
    }

    // The successor has already published when the predecessor closes.
    for (uint64_t key : keys) {
        std::vector<DfxExecutionEndRecord> ends;
        ASSERT_TRUE(execution_service.seal(key, 8000, ends));
        ASSERT_EQ(ends.size(), 1u);
        ASSERT_TRUE(fx.collector.accept_execution_end(ends.front()));
    }
    fx.collector.run_close(keys[0], true);
    fx.collector.run_close(keys[1], true);
    std::string error;
    ASSERT_TRUE(fx.collector.flush_retained_runs(8000, &error)) << error;
    ASSERT_EQ(execution_files(fx.dir.path()), std::size(keys));
    for (size_t i = 0; i < std::size(keys); ++i) {
        const uint64_t sequence = i + 1;
        const auto body = read_file(execution_file(recordings[i], sequence));
        if (factory) {
            EXPECT_NE(body.find(R"("aicore_mhz": [[)"), std::string::npos);
            EXPECT_NE(body.find(", 1850]]"), std::string::npos);
        }
        EXPECT_EQ(task_rows(body), 2 * (i + 1));
        EXPECT_NE(body.find("\"execution_end\": {\"sequence\": " + std::to_string(sequence)), std::string::npos);
        EXPECT_NE(
            body.find("\"host_invocation\": {\"pid\": 43, \"inv\": " + std::to_string(kHostSpans[i].inv) + "}"),
            std::string::npos
        );
        EXPECT_EQ(body.find("run_epoch"), std::string::npos);
        EXPECT_NE(body.find("\"endpoint_dispatch_id\": " + std::to_string(i + 100)), std::string::npos);
        EXPECT_NE(body.find("\"scheduler_records\": {"), std::string::npos);
        EXPECT_EQ(body.find("\"recorded_window\""), std::string::npos);
    }
}

TEST(ChipSwimlaneRetainedRunsTest, OneShotEndAndRowsFollowTheirOwnProgramOwner) {
    check_program_execution_output(true);
}

TEST(ChipSwimlaneRetainedRunsTest, MissingCpuAndFailedFrequencyRingUseHostForBothExecutions) {
    for (const bool have_cpu : {false, true}) {
        bool attempted = false;
        auto alloc = [&](size_t size) -> void * {
            if (size == sizeof(simpler::dfx::FrequencyRing)) {
                attempted = true;
                return nullptr;
            }
            return retained_alloc(size);
        };
        simpler::dfx::FrequencyRing *ring = nullptr;
        simpler::dfx::DeviceFrequencyConfig device;
        device.chip_ring = &ring;
        if (have_cpu) {
            device.cpu = 4;
            device.copy = [](void *, const void *, size_t) {
                ADD_FAILURE() << "unavailable ring was read";
                return -1;
            };
        }
        ProbeFrequency::calls = 0;
        check_program_execution_output(true, ProbeFrequency::start, std::move(device), alloc);
        EXPECT_EQ(attempted, have_cpu);
        EXPECT_EQ(ProbeFrequency::calls, 2);
        EXPECT_TRUE(ProbeFrequency::active.expired());
    }
}

static void occupy_graph_budget(RetainedRunsFixture &fx, uint64_t key, size_t bytes) {
    ASSERT_GT(bytes, sizeof(std::string) + 3);
    std::string pad(bytes - sizeof(std::string) - 1, ' ');
    constexpr std::string_view row = "[[0, 1, 1, 101, 102, 1]";
    ASSERT_GT(pad.size(), row.size());
    pad.replace(0, row.size(), row);
    pad.back() = ']';
    ASSERT_TRUE(
        fx.collector.set_json_extension(key, ChipSwimlaneExtensionSection::AicoreTasks, pad.data(), pad.size())
    );
}

TEST(ChipSwimlaneRetainedRunsTest, FrequencyHistoryRespectsTheMinimumTaskWorkingSet) {
    RetainedRunsFixture base("frequency-base", 1, 1);
    const size_t fixed = base.collector.retained_fixed_overhead_for_test();
    ProbeFrequency::calls = 0;
    RetainedRunsFixture fx(
        "frequency-min", 1, 1, fixed + simpler::dfx::runs::kMinWorkingSetBytes, ChipSwimlaneLevel::TASK_TIMING, false,
        ProbeFrequency::start
    );
    simpler::dfx::ExecutionService keys;
    const auto key = keys.allocate_recording_key();
    ASSERT_TRUE(fx.admit(key));
    EXPECT_EQ(ProbeFrequency::calls, 0);
    ASSERT_TRUE(fx.collector.abandon_run(key));
}

TEST(ChipSwimlaneRetainedRunsTest, FullFrequencyRingChargesWriterOrSkipsOnlyCounters) {
    using namespace simpler::dfx;
    constexpr size_t budget = 18ull * 1024 * 1024;
    constexpr size_t scratch = FrequencyRing::capacity * (sizeof(DeviceFrequencyPoint) + sizeof(FrequencyPoint));
    FrequencyRing *chip_ring = nullptr;
    for (bool fits : {false, true}) {
        size_t charged_at_copy = 0;
        ChipSwimlaneCollector *owner = nullptr;
        DeviceFrequencyConfig device{
            4,
            [&](void *dst, const void *src, size_t bytes) {
                charged_at_copy = owner->retained_run_stats_for_test().host_charged;
                std::memcpy(dst, src, bytes);
                return 0;
            },
            &chip_ring
        };
        ProbeFrequency::calls = 0;
        RetainedRunsFixture fx(
            "frequency-full", 1, 1, budget, ChipSwimlaneLevel::TASK_TIMING, false, ProbeFrequency::start,
            std::move(device)
        );
        owner = &fx.collector;
        ExecutionService keys;
        const auto key = keys.allocate_recording_key();
        const CoreType type = CoreType::AIC;
        fx.begin(key, &type);
        ASSERT_EQ(ProbeFrequency::calls, 0);
        auto *ring = reinterpret_cast<FrequencyRing *>(get_chip_swimlane_header(fx.shm())->frequency_ring);
        ASSERT_NE(ring, nullptr);
        ASSERT_EQ(chip_ring, ring);
        EXPECT_EQ(ring->cursor, fits ? FrequencyRing::capacity : 0u);
        for (uint64_t i = 0; i < FrequencyRing::capacity; ++i)
            ring->push({100 + i, 1650, FrequencySource::AiCore});
        const int cores[] = {0};
        chip_swimlane_aicpu_flush(0, cores, 1);
        const auto charged = [&] {
            return fx.collector.retained_run_stats_for_test().host_charged;
        };
        const size_t leave = scratch - (fits ? 0 : 1);
        occupy_graph_budget(fx, key, budget - charged() - leave);
        DfxExecutionEndRecord end{
            1, key, 100, 100 + FrequencyRing::capacity, 0, dfx_feature_bit(DfxExecutionFeature::ChipSwimlane), {}
        };
        dfx_feature_end(end, DfxExecutionFeature::ChipSwimlane).resource = ring->seal(0);
        ASSERT_TRUE(fx.collector.accept_execution_end(end));
        ASSERT_EQ(budget - charged(), leave);
        fx.collector.run_close(key, true);
        std::string error;
        ASSERT_TRUE(fx.collector.flush_retained_runs(8000, &error)) << error;
        const auto body = read_file(execution_file(fx.dir.path(), 1));
        EXPECT_EQ(task_rows(body), 1u);
        EXPECT_EQ(body.find("[65635, 1650]") != std::string::npos, fits);
        EXPECT_EQ(charged_at_copy, fits ? budget : 0u);
        EXPECT_EQ(charged(), fx.collector.retained_fixed_overhead_for_test());
    }
    retained_free(chip_ring);
}

static void check_graph_timing_budget(bool exact_fit) {
    constexpr size_t budget = 18ull * 1024 * 1024;
    RetainedRunsFixture fx("program-late-graph-timing", 3, 1, budget);
    const auto charged = [&] {
        return fx.collector.retained_run_stats_for_test().host_charged;
    };
    simpler::dfx::ExecutionService keys;
    const auto predecessor = keys.allocate_recording_key();
    ASSERT_TRUE(fx.admit(predecessor));
    const auto key = keys.allocate_recording_key();
    const CoreType types[] = {CoreType::AIC, CoreType::AIV, CoreType::AIV};
    fx.begin(key, types);
    const auto deliver = [&](int core) {
        ChipSwimlaneAicoreTaskBuffer buf{};
        buf.recording_key = key;
        buf.execution_sequence = 1;
        buf.count = 1;
        buf.records[0].start_time = 110 + core;
        buf.records[0].end_time = 130 + core;
        buf.records[0].percounter_block_shape = 1u << 16;
        ReadyBufferInfo info{};
        info.type = ProfBufferType::AICORE_TASK;
        info.index = core;
        info.dev_buffer_ptr = &buf;
        info.host_buffer_ptr = &buf;
        info.recording_key = key;
        info.execution_sequence = 1;
        info.record_count = 1;
        fx.collector.on_buffer_collected(info, 0);
    };
    deliver(0);
    deliver(1);
    using Section = ChipSwimlaneExtensionSection;
    const auto publish = [&](Section section, const std::string &json) {
        return fx.collector.set_json_extension(key, section, json.data(), json.size());
    };
    // Leave exactly enough for the last lane's first timing row, or one byte less.
    const std::string instances = R"([[0,"body/0",0]])";
    const std::string kernels = "[[[11,12,13]]]";
    const size_t remaining = 2 * sizeof(ChipSwimlaneAicoreTaskRecord) - (exact_fit ? 0 : 1);
    const size_t reserved = remaining + instances.size() + kernels.size() + 3 * (sizeof(std::string) + 1);
    const std::string ranges = "[[0,1,4611686018427387904]]";
    ASSERT_GT(budget - charged(), reserved + ranges.size());
    occupy_graph_budget(fx, predecessor, budget - charged() - reserved - ranges.size());
    ASSERT_TRUE(publish(Section::CalendarTaskIdRanges, ranges));
    ASSERT_TRUE(publish(Section::GraphInstances, instances));
    ASSERT_TRUE(publish(Section::GraphKernelIds, kernels));
    ASSERT_EQ(budget - charged(), remaining);
    deliver(2);
    ASSERT_TRUE(fx.collector.abandon_run(predecessor));
    // The reclaimed section stays closed even when the predecessor releases its space.
    EXPECT_FALSE(publish(Section::GraphKernelIds, kernels));
    const int cores[] = {0, 1, 2};
    chip_swimlane_aicpu_flush(0, cores, 3);
    DfxExecutionEndRecord end{1, key, 100, 200, 0, dfx_feature_bit(DfxExecutionFeature::ChipSwimlane), {}};
    dfx_feature_end(end, DfxExecutionFeature::ChipSwimlane).published_buffers = 3;
    ASSERT_TRUE(fx.collector.accept_execution_end(end));
    fx.collector.run_close(key, true);
    std::string error;
    ASSERT_TRUE(fx.collector.flush_retained_runs(8000, &error)) << error;
    const auto body = read_file(execution_file(fx.dir.path(), 1));
    EXPECT_EQ(task_rows(body), 3u);
    EXPECT_NE(body.find(R"("core_types": ["aic", "aiv", "aiv"])"), std::string::npos);
    EXPECT_NE(body.find("\"graph_instances\": " + instances), std::string::npos);
    EXPECT_NE(body.find("\"calendar_task_id_ranges\": " + ranges), std::string::npos);
    EXPECT_EQ(body.find("\"graph_kernel_ids\": " + kernels) != std::string::npos, exact_fit);
    EXPECT_NE(body.find(exact_fit ? "\"metadata_complete\": true" : "\"metadata_complete\": false"), std::string::npos);
    EXPECT_EQ(charged(), fx.collector.retained_fixed_overhead_for_test());
}

TEST(ChipSwimlaneRetainedRunsTest, ProgramEndSurvivesGraphKernelTableBudgetRefusal) {
    check_graph_timing_budget(true);
    check_graph_timing_budget(false);

    // With runtime-only timing there is no buffer to create the receipt before END.
    constexpr size_t kBudget = 18ull * 1024 * 1024;
    RetainedRunsFixture fx("program-graph-budget", 3, 1, kBudget, ChipSwimlaneLevel::SCHEDULE_TIMING);
    simpler::dfx::ExecutionService keys;
    const uint64_t predecessor = keys.allocate_recording_key();
    ASSERT_TRUE(fx.admit(predecessor));
    const auto fixed = fx.collector.retained_fixed_overhead_for_test();
    const size_t held_by_first = fx.collector.retained_run_stats_for_test().host_charged;
    const size_t receipt = held_by_first - fixed;
    ASSERT_GT(receipt, 0u);
    // Leave the successor one byte short of its receipt and core types.
    const CoreType types[] = {CoreType::AIC, CoreType::AIV, CoreType::AIV};
    const size_t leave = receipt + sizeof(types) - 1;
    ASSERT_GT(kBudget - held_by_first, leave);
    occupy_graph_budget(fx, predecessor, kBudget - held_by_first - leave);
    const uint64_t key = keys.allocate_recording_key();
    auto why = simpler::dfx::runs::AdmissionRefusal::None;
    ASSERT_FALSE(fx.collector.run_begin(key, fx.dir.str(), fx.level, types, 3, false, nullptr, &why));
    EXPECT_EQ(why, simpler::dfx::runs::AdmissionRefusal::Capacity);
    EXPECT_EQ(fx.collector.retained_run_stats_for_test().host_charged, kBudget - leave);
    ASSERT_TRUE(fx.collector.abandon_run(predecessor));
    EXPECT_EQ(fx.collector.retained_run_stats_for_test().host_charged, fixed);

    fx.begin(key, types);
    EXPECT_EQ(fx.collector.retained_run_stats_for_test().host_charged, fixed + receipt + sizeof(types));
    const int cores[] = {0, 1, 2};
    chip_swimlane_aicpu_flush(0, cores, 3);
    using Section = ChipSwimlaneExtensionSection;
    const auto publish = [&](Section section, const std::string &json) {
        return fx.collector.set_json_extension(key, section, json.data(), json.size());
    };

    // Leave one byte less than the kernel table needs after the timing and invocation sections.
    const std::string instances = "[[7,\"body/1\",0]]";
    const std::string kernels = "[[[0,-1,-1]]]";
    const size_t remaining = kBudget - fx.collector.retained_run_stats_for_test().host_charged;
    const size_t overhead = 3 * (sizeof(std::string) + 1) + instances.size() + kernels.size();
    ASSERT_GT(remaining, overhead + 2);
    std::string timing(remaining - overhead + 1, ' ');
    timing.front() = '[';
    timing.back() = ']';
    ASSERT_TRUE(publish(Section::AicoreTasks, timing));
    ASSERT_TRUE(publish(Section::GraphInstances, instances));
    EXPECT_FALSE(publish(Section::GraphKernelIds, kernels));
    const size_t held = fx.collector.retained_run_stats_for_test().host_charged;
    DfxExecutionEndRecord end{1, key, 100, 200, 0, dfx_feature_bit(DfxExecutionFeature::ChipSwimlane), {}};
    ASSERT_TRUE(fx.collector.accept_execution_end(end));
    EXPECT_EQ(fx.collector.retained_run_stats_for_test().host_charged, held);
    fx.collector.run_close(key, true);
    std::string error;
    ASSERT_TRUE(fx.collector.flush_retained_runs(8000, &error)) << error;
    const auto body = read_file(execution_file(fx.dir.path(), 1));
    EXPECT_NE(body.find(R"("core_types": ["aic", "aiv", "aiv"])"), std::string::npos);
    EXPECT_NE(body.find("partial_safe"), std::string::npos);
    EXPECT_NE(body.find("\"graph_instances\": " + instances), std::string::npos);
    EXPECT_EQ(body.find("\"graph_kernel_ids\""), std::string::npos);
    EXPECT_NE(body.find("\"execution_end\": {\"sequence\": 1"), std::string::npos);
    EXPECT_NE(body.find("\"metadata_complete\": false"), std::string::npos);
    EXPECT_EQ(fx.collector.retained_run_stats_for_test().open_slots, 0u);
    EXPECT_EQ(fx.collector.retained_run_stats_for_test().host_charged, fixed);
}

TEST(ChipSwimlaneRetainedRunsTest, ProgramWithoutRetentionUsesTheSameExecutionLayout) {
    check_program_execution_output(false);
}

TEST(ChipSwimlaneRetainedRunsTest, RecordedWindowWithNoDeviceEndHasNoExecutionArtifact) {
    RetainedRunsFixture fx("recorded-no-device-end", 1, 1);
    fx.collector.configure_retained_runs(false, simpler::dfx::runs::kDefaultBudgetBytes);
    ChipSwimlaneCollector::RunExport metadata;
    metadata.output_prefix = fx.dir.str();
    metadata.level = ChipSwimlaneLevel::TASK_TIMING;
    metadata.device_execution_ends = true;
    metadata.host_phase_records_present = true;
    metadata.host_phase_submitted_tasks = 1;
    metadata.host_submit_records = host_submit_rows(1);
    simpler::dfx::ExecutionCoordinator execution_service;
    ASSERT_TRUE(execution_service.start(nullptr, {}, {}, retained_thread_factory));
    const uint32_t features = dfx_feature_bit(DfxExecutionFeature::ChipSwimlane);
    const uint64_t recording_key = execution_service.allocate_recording_key();
    ASSERT_TRUE(execution_service.open_live(
        recording_key, features, [&fx](DfxExecutionFeature feature, const DfxExecutionEndRecord &end) {
            EXPECT_EQ(feature, DfxExecutionFeature::ChipSwimlane);
            return fx.collector.publish_execution(end);
        }
    ));
    ASSERT_NE(recording_key, 0u);
    ASSERT_TRUE(fx.collector.begin_recorded_window(recording_key, metadata));
    bool complete = false;
    ASSERT_TRUE(execution_service.seal_live(recording_key, 8000, complete));
    ASSERT_TRUE(complete);
    ASSERT_TRUE(fx.collector.close_recorded_window(recording_key, 8000));
    std::string error;
    ASSERT_TRUE(fx.collector.flush_retained_runs(8000, &error)) << error;
    const auto directory = fs::directory_iterator(fx.dir.path());
    ASSERT_NE(directory, fs::directory_iterator{});
    EXPECT_EQ(directory->path().filename().string().find("recording_"), 0u);
    EXPECT_EQ(std::distance(fs::directory_iterator(directory->path()), fs::directory_iterator{}), 1);
    const auto preparation = directory->path() / "host_preparation.json";
    EXPECT_NE(read_file(preparation).find(recorded_records_field(1)), std::string::npos);
}

TEST(ChipSwimlaneRetainedRunsTest, ExecutionEndAckRetriesWhenDeviceHeadStaysOld) {
    DfxExecutionEndQueue device{};
    std::atomic<bool> pending_refusal{true};
    simpler::dfx::ExecutionCoordinator execution_service;
    ASSERT_TRUE(execution_service.start(
        &device,
        [&](void *dst, const void *src, size_t bytes) {
            if (bytes == sizeof(device.head) && dst == &device && pending_refusal.exchange(false)) return -1;
            std::memcpy(dst, src, bytes);
            return 0;
        },
        [](void *dst, const void *src, size_t bytes) {
            std::memcpy(dst, src, bytes);
            return 0;
        },
        retained_thread_factory
    ));
    const uint64_t key = execution_service.allocate_recording_key();
    const uint32_t features = dfx_feature_bit(DfxExecutionFeature::ChipSwimlane);
    device.records[0] = DfxExecutionEndRecord{1, key, 100, 200, 0, features, {}};
    wmb();
    device.tail = 1;
    ASSERT_TRUE(execution_service.open(key, features));

    std::vector<DfxExecutionEndRecord> ends;
    ASSERT_TRUE(execution_service.seal(key, 8000, ends));
    EXPECT_FALSE(pending_refusal.load());
    EXPECT_EQ(device.head, 1u);
    ASSERT_EQ(ends.size(), 1u);
    EXPECT_EQ(ends[0].execution_sequence, 1u);
}

TEST(ChipSwimlaneRetainedRunsTest, FailedExecutionEndQueuePreservesCommittedReceipts) {
    simpler::dfx::ExecutionCoordinator execution_service;
    ASSERT_TRUE(execution_service.start(nullptr, {}, {}, retained_thread_factory));
    const uint64_t key = execution_service.allocate_recording_key();
    const uint32_t features = dfx_feature_bit(DfxExecutionFeature::ChipSwimlane);
    auto &queue = *static_cast<DfxExecutionEndQueue *>(execution_service.device_pointer());
    queue.records[0] = DfxExecutionEndRecord{1, key, 100, 200, 0, features, {}};
    queue.tail = 1;
    queue.failed = 1;
    ASSERT_TRUE(execution_service.open(key, features));

    std::vector<DfxExecutionEndRecord> ends;
    bool complete = true;
    ASSERT_TRUE(execution_service.seal(key, 8000, ends, &complete));
    EXPECT_FALSE(complete);
    ASSERT_EQ(ends.size(), 1u);
    EXPECT_EQ(ends.front().execution_sequence, 1u);
    EXPECT_EQ(queue.head, 1u);
    EXPECT_NE(execution_service.error(), nullptr);
}

TEST(ChipSwimlaneRetainedRunsTest, RecordedWindowsKeepPolicyOffAndUseOnlyExistingCredits) {
    RetainedRunsFixture fx("recorded-credits", 1, 1);
    fx.collector.configure_retained_runs(false, simpler::dfx::runs::kDefaultBudgetBytes);
    ChipSwimlaneCollector::RunExport metadata;
    metadata.output_prefix = fx.dir.str();
    metadata.level = ChipSwimlaneLevel::TASK_TIMING;
    metadata.num_aicore = 1;
    ASSERT_TRUE(fx.collector.begin_recorded_window(53001, metadata));
    ASSERT_TRUE(fx.collector.begin_recorded_window(53002, metadata));
    EXPECT_EQ(fx.collector.retained_run_stats_for_test().open_slots, 2u);
    auto recorded_refusal = simpler::dfx::runs::AdmissionRefusal::None;
    EXPECT_FALSE(fx.collector.begin_recorded_window(53004, metadata, nullptr, 0, nullptr, &recorded_refusal));
    EXPECT_EQ(recorded_refusal, simpler::dfx::runs::AdmissionRefusal::Capacity);
    EXPECT_FALSE(fx.collector.retains_runs());
    EXPECT_FALSE(fx.collector.retained_runs_idle());
    auto why = simpler::dfx::runs::AdmissionRefusal::None;
    EXPECT_FALSE(fx.collector.run_begin(53003, fx.dir.str(), metadata.level, nullptr, 0, false, nullptr, &why));
    EXPECT_EQ(why, simpler::dfx::runs::AdmissionRefusal::Capacity);
    // Closing without any replay still detaches readers and publishes unknown totals.
    ASSERT_TRUE(fx.collector.close_recorded_window(53001, 8000));
    std::string error;
    ASSERT_TRUE(fx.collector.flush_retained_runs(8000, &error)) << error;
    const auto first_path = published_file_for_epoch(fx.dir.path(), 53001);
    ASSERT_FALSE(first_path.empty());
    const auto first = read_file(first_path);
    EXPECT_NE(first.find("\"received_records\": 0"), std::string::npos);
    EXPECT_NE(first.find("\"device_total\": null"), std::string::npos);
    // A diagnostics-requesting ordinary run uses a returned credit and its legacy destination.
    const int cores[] = {0};
    fx.begin(53003);
    fx.dispatch(0, 1);
    fx.close(53003, cores, 1);
    ASSERT_TRUE(fx.collector.flush_retained_runs(8000, &error)) << error;
    const auto ordinary = fx.dir.path() / "chip_swimlane_records.json";
    ASSERT_TRUE(fs::exists(ordinary));
    EXPECT_EQ(task_rows(read_file(ordinary)), 1u);
    EXPECT_EQ(read_file(ordinary).find("\"recorded_window\""), std::string::npos);
    EXPECT_EQ(read_file(first_path), first);
    EXPECT_EQ(fx.collector.retained_run_stats_for_test().open_slots, 1u);
    ASSERT_TRUE(fx.collector.close_recorded_window(53002, 8000));
    ASSERT_TRUE(fx.collector.close_recorded_window(53002, 8000));
    ASSERT_TRUE(fx.collector.flush_retained_runs(8000, &error)) << error;
    EXPECT_TRUE(fx.collector.retained_runs_idle());
    EXPECT_FALSE(fx.collector.retains_runs());
    EXPECT_EQ(published_files(fx.dir.path()).size(), 2u);
}

TEST(ChipSwimlaneRetainedRunsTest, RecordedCloseRetriesMissingAndFailedCutsWithoutRepublishing) {
    struct CutProbe : ChipSwimlaneCollector {
        using Base::cut_arm;
        using Base::cut_release;
        std::atomic<bool> refuse_head{false};

        void install_cursor_fault() {
            auto *head = &ChipSwimlaneModule::header_from_shm(shm_dev_)->queue_heads[0];
            copy_from_device_ = [this, head, copy = copy_from_device_](void *dst, const void *src, size_t size) {
                if (src == head && refuse_head.load()) return -1;
                return copy ? copy(dst, src, size) : 0;
            };
            bind_manager_memory_context();
        }
    } collector;
    ArtifactRoot root("live-cut-retry");
    RetainedRunsTeardown teardown(collector, retained_free);
    ASSERT_EQ(collector.initialize(1, 1, 0, ChipSwimlaneLevel::TASK_TIMING, retained_alloc, nullptr, retained_free), 0);
    collector.install_cursor_fault();
    collector.start(retained_thread_factory);
    simpler::dfx::ExecutionService keys;
    const uint64_t key = keys.allocate_recording_key();
    ChipSwimlaneCollector::RunExport metadata;
    metadata.output_prefix = root.str();
    metadata.level = ChipSwimlaneLevel::TASK_TIMING;
    metadata.device_execution_ends = true;
    ASSERT_TRUE(collector.begin_recorded_window(key, metadata));
    const uint32_t features = dfx_feature_bit(DfxExecutionFeature::ChipSwimlane);
    DfxExecutionEndRecord end{1, key, 100, 200, 0, features, {}};
    ASSERT_EQ(collector.publish_execution(end), simpler::dfx::PublishResult::Published);

    // Only one slot becomes free. A failed capture has to retire its readers
    // before the drained recording can try that slot again.
    std::array<int, ChipSwimlaneModule::kMaxCutSlots> slots{};
    for (auto &slot : slots) {
        uint64_t request = 0;
        slot = collector.cut_arm(&request);
        ASSERT_GE(slot, 0);
    }
    EXPECT_FALSE(collector.close_recorded_window(key, 8000));
    ASSERT_TRUE(collector.cut_release(slots[0], 8000));
    collector.refuse_head.store(true);
    EXPECT_FALSE(collector.close_recorded_window(key, 8000));
    collector.refuse_head.store(false);
    EXPECT_TRUE(collector.close_recorded_window(key, 8000));
    for (size_t i = 1; i < slots.size(); ++i)
        EXPECT_TRUE(collector.cut_release(slots[i], 8000));
    std::string error;
    ASSERT_TRUE(collector.flush_retained_runs(8000, &error)) << error;
    EXPECT_TRUE(collector.retained_runs_idle());
    EXPECT_EQ(execution_files(root.path()), 1u);
}

TEST(ChipSwimlaneRetainedRunsTest, RecordedWriteFailureDoesNotHoldDetachedPoolReferences) {
    RetainedRunsFixture fx("recorded-write-failure", 1, 1);
    ChipSwimlaneCollector::RunExport metadata;
    metadata.output_prefix = fx.dir.str();
    metadata.level = ChipSwimlaneLevel::TASK_TIMING;
    ASSERT_TRUE(fx.collector.begin_recorded_window(54001, metadata));
    fs::path taken;
    for (const auto &entry : fs::directory_iterator(fx.dir.path())) {
        if (entry.is_directory()) taken = entry.path() / "records_e54001.json";
    }
    ASSERT_FALSE(taken.empty());
    {
        std::ofstream file(taken);
        file << "existing artifact";
    }
    EXPECT_TRUE(fx.collector.close_recorded_window(54001, 8000));
    std::string error;
    EXPECT_FALSE(fx.collector.flush_retained_runs(8000, &error));
    EXPECT_NE(error.find("write_failed"), std::string::npos);
    EXPECT_EQ(fx.collector.retained_run_stats_for_test().open_slots, 0u);
    EXPECT_TRUE(fx.collector.close_recorded_window(54001, 8000));
    EXPECT_EQ(read_file(taken), "existing artifact");
}

TEST(ChipSwimlaneRetainedRunsTest, RecordedReaderUnknownKeepsTheOwnerUntilJoin) {
    ReaderlessCollector fx("recorded-reader-unknown");
    ChipSwimlaneCollector::RunExport metadata;
    metadata.output_prefix = fx.dir.str();
    metadata.level = ChipSwimlaneLevel::TASK_TIMING;
    EXPECT_FALSE(fx.collector.begin_recorded_window(55001, metadata));
    EXPECT_FALSE(fx.collector.close_recorded_window(55001, 8000));
    EXPECT_FALSE(fx.collector.close_recorded_window(55001, 8000));
    EXPECT_EQ(fx.collector.retained_run_stats_for_test().open_slots, 1u);
    EXPECT_TRUE(fx.collector.retained_run_stats_for_test().release_deferred);
    EXPECT_TRUE(published_files(fx.dir.path()).empty());
    fx.collector.stop();
    fx.collector.finalize(nullptr, retained_free);
    EXPECT_EQ(fx.collector.retained_run_stats_for_test().open_slots, 0u);
}

TEST(ChipSwimlaneRetainedRunsTest, RecordedWindowKeepsEveryOrchestratorPhaseAcrossResets) {
    RetainedRunsFixture fx("recorded-orch", 1, 1, 0, ChipSwimlaneLevel::ORCH_PHASES);
    ChipSwimlaneCollector::RunExport metadata;
    metadata.output_prefix = fx.dir.str();
    metadata.level = ChipSwimlaneLevel::ORCH_PHASES;
    metadata.num_orch_phase_threads = 1;
    ASSERT_TRUE(fx.collector.begin_recorded_window(56001, metadata));
    simpler::dfx::device_execution::current.recording_key = 56001;
    set_chip_swimlane_enabled(true);
    set_platform_chip_swimlane_base(reinterpret_cast<uint64_t>(fx.shm()));
    set_platform_chip_swimlane_run_terminal_bank(0);
    for (int count : {2, 3}) {
        chip_swimlane_aicpu_init(1, ChipSwimlaneLevel::ORCH_PHASES);
        chip_swimlane_aicpu_init_phase(1, 1, 1);
        record_orch_phases(count);
        chip_swimlane_aicpu_flush_orch_phase_buffer(0);
        const int cores[] = {0};
        chip_swimlane_aicpu_flush(0, cores, 1);
    }
    ASSERT_TRUE(fx.collector.close_recorded_window(56001, 8000));
    std::string error;
    ASSERT_TRUE(fx.collector.flush_retained_runs(8000, &error)) << error;
    const auto path = published_file_for_epoch(fx.dir.path(), 56001);
    ASSERT_FALSE(path.empty());
    const auto body = read_file(path);
    EXPECT_EQ(orch_rows(body), 5u);
    EXPECT_NE(
        body.find("\"aicpu_orchestrator_phases\": {\"received_records\": 5, \"retained_records\": 5,"),
        std::string::npos
    );
}

#if defined(__linux__)
TEST(ChipSwimlaneRetainedRunsTest, ABlockedPublicationDoesNotHoldAnotherRecordedWindowsReaders) {
    PublicationGate gate;
    RetainedRunsFixture fx("recorded-independent-close", 1, 1);
    struct ReleaseGate {
        PublicationGate &gate;
        ~ReleaseGate() {
            publication_gate.store(nullptr, std::memory_order_release);
            gate.release();
        }
    } release{gate};
    fx.collector.configure_retained_runs(false, simpler::dfx::runs::kDefaultBudgetBytes);
    ChipSwimlaneCollector::RunExport metadata;
    metadata.output_prefix = fx.dir.str();
    metadata.level = ChipSwimlaneLevel::TASK_TIMING;
    metadata.num_aicore = 1;
    ASSERT_TRUE(fx.collector.begin_recorded_window(57001, metadata));
    ASSERT_TRUE(fx.collector.begin_recorded_window(57002, metadata));
    publication_gate.store(&gate, std::memory_order_release);
    ASSERT_TRUE(fx.collector.close_recorded_window(57001, 8000));
    ASSERT_TRUE(gate.wait_entered()) << "the actual first file publication did not reach link";

    simpler::dfx::device_execution::current.recording_key = 57002;
    set_chip_swimlane_enabled(true);
    set_platform_chip_swimlane_base(reinterpret_cast<uint64_t>(fx.shm()));
    set_platform_chip_swimlane_aicore_rotation_table(0);
    set_platform_chip_swimlane_run_terminal_bank(0);
    chip_swimlane_aicpu_init(1, ChipSwimlaneLevel::TASK_TIMING);
    fx.dispatch(0, 2);
    const int cores[] = {0};
    chip_swimlane_aicpu_flush(0, cores, 1);
    EXPECT_TRUE(fx.collector.close_recorded_window(57002, 8000))
        << "the second window's cut and reader acknowledgements must not require the first file";
    {
        std::lock_guard<std::mutex> lock(gate.mutex);
        EXPECT_FALSE(gate.released) << "the file gate must still hold the first publisher";
    }
    EXPECT_FALSE(fx.collector.retained_run_stats_for_test().release_deferred);
    gate.release();
    std::string error;
    ASSERT_TRUE(fx.collector.flush_retained_runs(8000, &error)) << error;
    const auto second = published_file_for_epoch(fx.dir.path(), 57002);
    ASSERT_FALSE(second.empty());
    EXPECT_EQ(task_rows(read_file(second)), 2u);
}
#endif

#if defined(__linux__)
TEST(ChipSwimlaneRetainedRunsTest, ARecordedSealAllocationFailureRemainsAnExplicitOwnedFailure) {
    RetainedRunsFixture fx("recorded-seal-allocation", 1, 1);
    struct ResetFault {
        ChipSwimlaneCollector &collector;
        ~ResetFault() {
            fail_merge_allocation_bytes = 0;
            // Keep teardown finite if an assertion leaves a failed boundary
            // unreported. This runs after the checked behavior, never as part
            // of the close under test.
            if (!collector.retained_run_stats_for_test().fatal) collector.note_boundary_close_failed();
        }
    } reset{fx.collector};
    ChipSwimlaneCollector::RunExport metadata;
    metadata.output_prefix = fx.dir.str();
    metadata.level = ChipSwimlaneLevel::TASK_TIMING;
    ASSERT_TRUE(fx.collector.begin_recorded_window(58009, metadata));
    simpler::dfx::device_execution::current.recording_key = 58009;
    set_chip_swimlane_enabled(true);
    set_platform_chip_swimlane_base(reinterpret_cast<uint64_t>(fx.shm()));
    set_platform_chip_swimlane_aicore_rotation_table(0);
    set_platform_chip_swimlane_run_terminal_bank(0);
    chip_swimlane_aicpu_init(1, ChipSwimlaneLevel::TASK_TIMING);
    fx.dispatch(0, 2);
    const int cores[] = {0};
    chip_swimlane_aicpu_flush(0, cores, 1);
    constexpr size_t kMergeBytes = 2 * sizeof(ChipSwimlaneAicoreTaskRecord);
    failed_merge_allocation_bytes = 0;
    fail_merge_allocation_bytes = kMergeBytes;
    bool closed = false;
    bool escaped = false;
    try {
        closed = fx.collector.close_recorded_window(58009, 8000);
    } catch (const std::bad_alloc &) {
        escaped = true;
    }
    fail_merge_allocation_bytes = 0;
    RecordProperty("injected_allocation_bytes", std::to_string(failed_merge_allocation_bytes));
    ASSERT_EQ(failed_merge_allocation_bytes, kMergeBytes) << "the actual caller-side merge must hit the fault";
    EXPECT_FALSE(escaped);
    EXPECT_FALSE(closed);
    const auto stats = fx.collector.retained_run_stats_for_test();
    EXPECT_TRUE(stats.fatal);
    EXPECT_TRUE(stats.release_deferred);
    EXPECT_EQ(stats.open_slots, 1u);
    EXPECT_GT(stats.host_charged, 0u);
    EXPECT_TRUE(fx.collector.recorded_window_open(58009));
    if (stats.fatal) {
        EXPECT_FALSE(fx.collector.close_recorded_window(58009, 8000));
        EXPECT_TRUE(fx.collector.recorded_window_open(58009));
        std::string error;
        EXPECT_FALSE(fx.collector.flush_retained_runs(8000, &error));
        EXPECT_NE(error.find("recorded window sealing failed"), std::string::npos) << error;
        EXPECT_EQ(error.find("timed out"), std::string::npos) << error;
        std::string repeated;
        EXPECT_FALSE(fx.collector.flush_retained_runs(8000, &repeated));
        EXPECT_EQ(error, repeated);
    }
}

TEST(ChipSwimlaneRetainedRunsTest, RetiringMetadataIsExcludedFromAdmissionInspection) {
    PublicationGate gate;
    RetainedRunsFixture fx("recorded-retirement-lock", 1, 1);
    struct ReleaseGate {
        PublicationGate &gate;
        ~ReleaseGate() {
            retirement_gate.store(nullptr, std::memory_order_release);
            gate.release();
            retirement_storage.store(nullptr, std::memory_order_release);
        }
    } release{gate};
    ChipSwimlaneCollector::RunExport metadata;
    metadata.output_prefix = fx.dir.str();
    metadata.level = ChipSwimlaneLevel::SCHED_PHASES;
    metadata.host_phase_records_present = true;
    metadata.host_phase_submitted_tasks = 1;
    metadata.host_submit_records = host_submit_rows(1);
    ASSERT_TRUE(fx.collector.begin_recorded_window(58008, metadata));
    void *storage = ChipSwimlaneCollectorTestPeer::preparation_storage(fx.collector, 58008);
    ASSERT_NE(storage, nullptr);
    retirement_storage.store(storage, std::memory_order_release);
    retirement_gate.store(&gate, std::memory_order_release);
    ASSERT_TRUE(fx.collector.close_recorded_window(58008, 8000));
    ASSERT_TRUE(gate.wait_entered()) << "the actual detached metadata must reach deallocation";
    auto &mutex = ChipSwimlaneCollectorTestPeer::admission_mutex(fx.collector);
    const bool admission_can_inspect = mutex.try_lock();
    if (admission_can_inspect) mutex.unlock();
    EXPECT_FALSE(admission_can_inspect) << "admission must not inspect a metadata object being destroyed";
    gate.release();
    std::string error;
    EXPECT_TRUE(fx.collector.flush_retained_runs(8000, &error)) << error;
}
#endif

TEST(ChipSwimlaneRetainedRunsTest, RecordedPreparationBudgetRefusesBeforeCopyingBorrowedHostRows) {
    constexpr size_t kBudget = 18ull * 1024 * 1024;
    RetainedRunsFixture fx("recorded-preparation-budget", 1, 1, kBudget);
    fx.collector.configure_retained_runs(false, kBudget);
    ChipSwimlaneCollector::RunExport metadata;
    metadata.output_prefix = fx.dir.str();
    metadata.level = ChipSwimlaneLevel::TASK_TIMING;
    metadata.host_phase_records_present = true;
    metadata.host_phase_submitted_tasks = 1;
    auto &source = metadata.host_submit_records;
    source.reserve(kBudget / sizeof(HostPhaseRecord) + 1);
    source.push_back(HostPhaseRecord{});
    ASSERT_TRUE(fx.collector.begin_recorded_window(58001, metadata));
    EXPECT_LE(fx.collector.retained_run_stats_for_test().host_charged, kBudget);
    ASSERT_TRUE(fx.collector.close_recorded_window(58001, 8000));
    std::string error;
    EXPECT_FALSE(fx.collector.flush_retained_runs(8000, &error));
    const auto path = published_file_for_epoch(fx.dir.path(), 58001);
    ASSERT_FALSE(path.empty());
    const auto body = read_file(path);
    EXPECT_NE(body.find("\"metadata_complete\": false"), std::string::npos);
    EXPECT_EQ(body.find("\"host_orchestrator_phases\""), std::string::npos);
    EXPECT_EQ(fx.collector.retained_run_stats_for_test().open_slots, 0u);
    EXPECT_LE(fx.collector.retained_run_stats_for_test().host_charged, kBudget);
}

TEST(ChipSwimlaneRetainedRunsTest, RecordedKnownPreparationLossFailsQualityWithoutHoldingResources) {
    RetainedRunsFixture fx("recorded-host-loss", 1, 1);
    ChipSwimlaneCollector::RunExport metadata;
    metadata.output_prefix = fx.dir.str();
    metadata.level = ChipSwimlaneLevel::TASK_TIMING;
    metadata.host_phase_records_present = true;
    metadata.host_phase_submitted_tasks = 2;
    metadata.host_phase_dropped_records = 1;
    metadata.host_submit_records = host_submit_rows(1);
    ASSERT_TRUE(fx.collector.begin_recorded_window(58002, metadata));
    ASSERT_TRUE(fx.collector.close_recorded_window(58002, 8000));
    std::string error;
    EXPECT_FALSE(fx.collector.flush_retained_runs(8000, &error));
    const auto path = published_file_for_epoch(fx.dir.path(), 58002);
    ASSERT_FALSE(path.empty());
    EXPECT_NE(read_file(path).find("\"metadata_complete\": false"), std::string::npos);
    EXPECT_TRUE(fx.collector.retained_runs_idle());
}

TEST(ChipSwimlaneRetainedRunsTest, RecordedTransportLossSurvivesAnOrdinarySuccessor) {
    RetainedRunsFixture fx("recorded-transport-loss", 1, 1);
    fx.collector.configure_retained_runs(false, simpler::dfx::runs::kDefaultBudgetBytes);
    ChipSwimlaneCollector::RunExport metadata;
    metadata.output_prefix = fx.dir.str();
    metadata.level = ChipSwimlaneLevel::TASK_TIMING;
    ASSERT_TRUE(fx.collector.begin_recorded_window(58004, metadata));
    // Exercise the real transport retirement callback with the identity that
    // survives an unreadable payload. The transport protocol itself is tested
    // separately by the handoff identity cases.
    profiling_common::RetiredHandoff<ChipSwimlaneModule> retired;
    retired.identified = true;
    retired.info.type = ProfBufferType::AICORE_TASK;
    retired.info.recording_key = 58004;
    retired.info.record_count = 7;
    fx.collector.on_handoff_retired(retired);
    fx.begin(58005);
    fx.dispatch(0, 1);
    const int cores[] = {0};
    fx.close(58005, cores, 1);
    std::string error;
    ASSERT_TRUE(fx.collector.flush_retained_runs(8000, &error)) << error;
    ASSERT_TRUE(fx.collector.close_recorded_window(58004, 8000));
    EXPECT_FALSE(fx.collector.flush_retained_runs(8000, &error));
    EXPECT_FALSE(fx.collector.flush_retained_runs(8000, &error)) << "known loss must remain sticky";
    const auto path = published_file_for_epoch(fx.dir.path(), 58004);
    ASSERT_FALSE(path.empty());
    const auto body = read_file(path);
    EXPECT_NE(body.find("\"transport_retired\": 1"), std::string::npos);
    EXPECT_NE(body.find("\"transport_retired_records\": 7"), std::string::npos);
    EXPECT_TRUE(fx.collector.retained_runs_idle());
    EXPECT_FALSE(fx.collector.retained_run_stats_for_test().release_deferred);
}

TEST(ChipSwimlaneRetainedRunsTest, RecordedOutputDirectoryIsFrozenAcrossCallerWorkingDirectoryChanges) {
    RetainedRunsFixture fx("recorded-frozen-directory", 1, 1);
    const auto original = fs::current_path();
    const auto first = fx.dir.path() / "first";
    const auto second = fx.dir.path() / "second";
    fs::create_directories(first);
    fs::create_directories(second);
    struct RestoreDirectory {
        fs::path original;
        ~RestoreDirectory() { fs::current_path(original); }
    } restore{original};
    fs::current_path(first);
    ChipSwimlaneCollector::RunExport metadata;
    metadata.output_prefix = "relative-output";
    metadata.level = ChipSwimlaneLevel::TASK_TIMING;
    ASSERT_TRUE(fx.collector.begin_recorded_window(58003, metadata));
    fs::current_path(second);
    ASSERT_TRUE(fx.collector.close_recorded_window(58003, 8000));
    std::string error;
    ASSERT_TRUE(fx.collector.flush_retained_runs(8000, &error)) << error;
    EXPECT_FALSE(published_file_for_epoch(first / "relative-output", 58003).empty());
    EXPECT_FALSE(fs::exists(second / "relative-output"));
}

TEST(ChipSwimlaneRetainedRunsTest, OrdinaryPublicationReleasesItsUnusedDirectory) {
    RetainedRunsFixture fx("legacy-directory-release", 1, 1);
    fx.collector.configure_retained_runs(false, simpler::dfx::runs::kDefaultBudgetBytes);
    ChipSwimlaneCollector::RunExport metadata;
    metadata.output_prefix = fx.dir.str();
    metadata.level = ChipSwimlaneLevel::TASK_TIMING;
    metadata.num_aicore = 1;
    ASSERT_TRUE(fx.collector.begin_recorded_window(59001, metadata));
    ASSERT_TRUE(fx.collector.close_recorded_window(59001, 8000));
    std::string error;
    ASSERT_TRUE(fx.collector.flush_retained_runs(8000, &error)) << error;
    const int cores[] = {0};
    for (uint64_t epoch : {59002, 59003}) {
        fx.begin(epoch);
        fx.dispatch(0, 1);
        fx.close(epoch, cores, 1);
        ASSERT_TRUE(fx.collector.flush_retained_runs(8000, &error)) << error;
        EXPECT_FALSE(fs::exists(fx.dir.path() / "swimlane-1"));
        EXPECT_EQ(task_rows(read_file(fx.dir.path() / "chip_swimlane_records.json")), 1u);
    }
}

#if defined(__linux__)
TEST(ChipSwimlaneRetainedRunsTest, WriterInspectsReusedSlotUnderTheAdmissionMutex) {
    RetainedRunsFixture fx("writer-slot-reuse", 1, 1);
    const int cores[] = {0};
    fx.begin(59011);
    ChipSwimlaneCollectorTestPeer::stop_writer(fx.collector);
    PublicationGate inspected;
    std::thread writer([&] {
        inspect_mutex = ChipSwimlaneCollectorTestPeer::admission_mutex(fx.collector).native_handle();
        inspect_gate = &inspected;
        ChipSwimlaneCollectorTestPeer::service_writer(fx.collector);
        inspect_gate = nullptr;
        inspect_mutex = nullptr;
    });
    auto join = RAIIScopeGuard([&] {
        inspected.release();
        writer.join();
    });
    ASSERT_TRUE(inspected.wait_entered());
    ASSERT_TRUE(fx.collector.abandon_run(59011));
    ChipSwimlaneCollector::RunExport metadata;
    metadata.output_prefix = fx.dir.str();
    metadata.level = ChipSwimlaneLevel::TASK_TIMING;
    metadata.num_aicore = 1;
    ASSERT_TRUE(fx.collector.begin_recorded_window(59012, metadata));
    simpler::dfx::device_execution::current.recording_key = 59012;
    set_platform_chip_swimlane_run_terminal_bank(0);
    chip_swimlane_aicpu_init(1, metadata.level);
    fx.dispatch(0, 1);
    chip_swimlane_aicpu_flush(0, cores, 1);
    ASSERT_TRUE(fx.collector.close_recorded_window(59012, 8000));
    inspected.release();
    writer.join();
    join.dismiss();
    std::string error;
    ASSERT_TRUE(fx.collector.flush_retained_runs(8000, &error)) << error;
    const auto artifact = published_file_for_epoch(fx.dir.path(), 59012);
    ASSERT_FALSE(artifact.empty());
    EXPECT_EQ(task_rows(read_file(artifact)), 1u);
}
#endif

#if defined(__linux__)
TEST(ChipSwimlaneRetainedRunsTest, OrdinaryPublicationWaitsOnlyForItsOwnClosedEpoch) {
    PublicationGate gate;
    RetainedRunsFixture fx("ordinary-publication-identity", 1, 1);
    auto cleanup = RAIIScopeGuard([&] {
        publication_gate.store(nullptr);
        gate.release();
    });
    fx.collector.configure_retained_runs(false, simpler::dfx::runs::kDefaultBudgetBytes);
    ChipSwimlaneCollector::RunExport metadata;
    metadata.output_prefix = fx.dir.str();
    metadata.level = ChipSwimlaneLevel::TASK_TIMING;
    metadata.num_aicore = 1;
    ASSERT_TRUE(fx.collector.begin_recorded_window(57001, metadata));
    ChipSwimlaneCollectorTestPeer::stop_writer(fx.collector);
    fx.begin(59021);
    fx.dispatch(0, 1);
    const int cores[] = {0};
    fx.close(59021, cores, 1);
    std::string error;
    EXPECT_FALSE(fx.collector.flush_retained_runs(0, &error, 59021));
    EXPECT_FALSE(fs::exists(fx.dir.path() / "chip_swimlane_records.json"));
    ChipSwimlaneCollectorTestPeer::start_writer(fx.collector);
    ASSERT_TRUE(fx.collector.flush_retained_runs(8000, &error, 59021)) << error;
    EXPECT_EQ(task_rows(read_file(fx.dir.path() / "chip_swimlane_records.json")), 1u);
    publication_gate.store(&gate);
    ASSERT_TRUE(fx.collector.close_recorded_window(57001, 8000));
    ASSERT_TRUE(gate.wait_entered());
    EXPECT_TRUE(fx.collector.flush_retained_runs(0, &error, 59021)) << error;
    EXPECT_TRUE(fx.collector.recorded_window_open(57001));
    publication_gate.store(nullptr);
    gate.release();
    ASSERT_TRUE(fx.collector.flush_retained_runs(8000, &error)) << error;
}
#endif

#if defined(__linux__)
TEST(ChipSwimlaneRetainedRunsTest, SealedWindowKeepsItsReleaseProofAfterAnotherWindowFails) {
    PublicationGate gate;
    RetainedRunsFixture fx("sealed-before-sibling-fatal", 1, 1);
    auto cleanup = RAIIScopeGuard([&] {
        fail_merge_allocation_bytes = 0;
        publication_gate.store(nullptr);
        gate.release();
    });
    ChipSwimlaneCollector::RunExport metadata;
    metadata.output_prefix = fx.dir.str();
    metadata.level = ChipSwimlaneLevel::TASK_TIMING;
    metadata.num_aicore = 1;
    ASSERT_TRUE(fx.collector.begin_recorded_window(57001, metadata));
    ASSERT_TRUE(fx.collector.begin_recorded_window(59032, metadata));
    publication_gate.store(&gate);
    ASSERT_TRUE(fx.collector.close_recorded_window(57001, 8000));
    ASSERT_TRUE(gate.wait_entered());
    simpler::dfx::device_execution::current.recording_key = 59032;
    set_chip_swimlane_enabled(true);
    set_platform_chip_swimlane_base(reinterpret_cast<uint64_t>(fx.shm()));
    set_platform_chip_swimlane_aicore_rotation_table(0);
    set_platform_chip_swimlane_run_terminal_bank(0);
    chip_swimlane_aicpu_init(1, ChipSwimlaneLevel::TASK_TIMING);
    fx.dispatch(0, 2);
    const int cores[] = {0};
    chip_swimlane_aicpu_flush(0, cores, 1);
    constexpr size_t bytes = 2 * sizeof(ChipSwimlaneAicoreTaskRecord);
    failed_merge_allocation_bytes = 0;
    fail_merge_allocation_bytes = bytes;
    ASSERT_FALSE(fx.collector.close_recorded_window(59032, 8000));
    fail_merge_allocation_bytes = 0;
    ASSERT_EQ(failed_merge_allocation_bytes, bytes);
    ASSERT_TRUE(fx.collector.retained_run_stats_for_test().fatal);
    EXPECT_TRUE(fx.collector.close_recorded_window(57001, 8000));
    EXPECT_FALSE(fx.collector.close_recorded_window(59032, 8000));
    std::string error;
    EXPECT_FALSE(fx.collector.flush_retained_runs(0, &error));
    EXPECT_NE(error.find("recorded window sealing failed"), std::string::npos);
}
#endif
