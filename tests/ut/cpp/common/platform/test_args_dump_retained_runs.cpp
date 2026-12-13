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
 * ArgsDump across repeated runs, end to end through production code: the real
 * host collector allocates the pool and runs its own drain, collector and
 * writer threads; the real AICPU producer records args and publishes buffers;
 * and each run's payload file and manifest are published by the background
 * writer against that run's own exclusively owned name pair.
 *
 * `flush_retained_runs` is the synchronization point every case uses, because
 * it is the same barrier a caller has: after it returns, the runs closed before
 * it either have their files or have failed.
 */

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

#include "aicpu/args_dump_aicpu.h"
#include "aicpu/dfx_execution_aicpu.h"
#include "common/args_dump.h"
#include "common/memory_barrier.h"
#include "host/args_dump_collector.h"
#include "host/raii_scope_guard.h"
#include "support/test_task_id.h"
#include "profiler_test_allocator.h"

namespace fs = std::filesystem;

namespace {

using simpler::dfx::PublishResult;

void *retained_alloc(size_t size) { return profiler_test_calloc(size); }

int retained_free(void *ptr) {
    std::free(ptr);
    return 0;
}

std::thread retained_thread_factory(std::function<void()> fn) { return std::thread(std::move(fn)); }

std::string read_file(const fs::path &path) {
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) return {};
    return std::string{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

/** The value of one `"key": <number>` in a manifest, or -1 when absent. */
long manifest_number(const std::string &json, const std::string &key) {
    const std::string needle = "\"" + key + "\": ";
    const size_t at = json.find(needle);
    if (at == std::string::npos) return -1;
    return std::strtol(json.c_str() + at + needle.size(), nullptr, 10);
}

/** The value of one `"key": "<string>"` in a manifest, or "" when absent. */
std::string manifest_string(const std::string &json, const std::string &key) {
    const std::string needle = "\"" + key + "\": \"";
    const size_t at = json.find(needle);
    if (at == std::string::npos) return {};
    const size_t begin = at + needle.size();
    const size_t end = json.find('"', begin);
    if (end == std::string::npos) return {};
    return json.substr(begin, end - begin);
}

size_t count_occurrences(const std::string &haystack, const std::string &needle) {
    size_t n = 0;
    for (size_t at = haystack.find(needle); at != std::string::npos; at = haystack.find(needle, at + 1))
        n++;
    return n;
}

/** One output root per case, removed with the fixture. */
struct OutputRoot {
    fs::path base;

    explicit OutputRoot(const char *name) {
        base =
            fs::temp_directory_path() / ("args_dump_retained_" + std::string(name) + "_" + std::to_string(::getpid()));
        fs::remove_all(base);
        EXPECT_TRUE(fs::create_directories(base));
    }
    ~OutputRoot() { fs::remove_all(base); }

    /** A per-run output prefix; the collector puts `args_dump/` under it. */
    fs::path prefix(const char *run) const { return base / run; }
    fs::path run_dir(const char *run) const { return prefix(run) / "args_dump"; }
    fs::path manifest(const char *run) const { return run_dir(run) / "args_dump.json"; }
};

constexpr int kLane = 0;
constexpr uint64_t kTensorElements = 64;
constexpr uint64_t kTensorBytes = kTensorElements * sizeof(int32_t);

/**
 * The collector, its threads, and the AICPU producer's globals, wired the way a
 * retaining runner wires them.
 */
struct RetainedArgsDumpFixture {
    ArgsDumpCollector collector;
    OutputRoot root;
    void *shm = nullptr;
    DumpDataHeader *header = nullptr;
    std::vector<int32_t> tensor;

    explicit RetainedArgsDumpFixture(const char *name, size_t budget_bytes = simpler::dfx::runs::kDefaultBudgetBytes) :
        root(name),
        tensor(kTensorElements) {
        for (size_t i = 0; i < tensor.size(); i++)
            tensor[i] = static_cast<int32_t>(i + 1);
        collector.configure_retained_runs(true, budget_bytes);
        EXPECT_EQ(
            collector.initialize(
                /*num_dump_threads=*/1, /*device_id=*/0, DumpArgsLevel::FULL, retained_alloc, nullptr, retained_free
            ),
            0
        );
        shm = collector.get_dump_shm_device_ptr();
        EXPECT_NE(shm, nullptr);
        header = get_dump_header(shm);
        collector.start(retained_thread_factory);
        set_dump_args_enabled(true);
        set_platform_dump_base(reinterpret_cast<uint64_t>(shm));
    }

    ~RetainedArgsDumpFixture() {
        set_dump_args_enabled(false);
        set_platform_dump_base(0);
        simpler::dfx::device_execution::current.recording_key = 0;
        // Ordered teardown, each step idempotent: publish what is left, join the
        // writer and the readers, then free.
        collector.finish_retained_runs();
        collector.stop();
        (void)collector.finalize(nullptr, retained_free);
    }

    DumpBufferState *state(int lane = kLane) { return get_dump_buffer_state(shm, lane); }

    bool begin(uint64_t epoch, const fs::path &prefix) {
        return collector.run_begin(epoch, prefix.string(), DumpArgsLevel::FULL);
    }

    void close(uint64_t epoch, bool device_execution_complete = true) {
        collector.run_close(epoch, device_execution_complete);
    }

    bool flush(std::string *error) {
        return collector.flush_retained_runs(simpler::dfx::runs::kCutAckBudgetMs * 8, error);
    }

    ArgsDumpCollector::RetainedRunStats stats() const { return collector.retained_run_stats_for_test(); }

    /** The device side of one run: init, record `args` tensors, flush. */
    void produce(uint64_t epoch, int args, bool flush_device = true) {
        simpler::dfx::device_execution::current.recording_key = epoch;
        dump_args_init(/*num_dump_threads=*/1, DumpArgsLevel::FULL);
        for (int i = 0; i < args; i++)
            record_tensor(0x700 + i, static_cast<uint32_t>(i));
        if (flush_device) dump_args_flush(kLane);
    }

    ArgsDumpInfo tensor_info(int32_t task_id, uint32_t arg_index, uint64_t elements) {
        ArgsDumpInfo info{};
        info.task_id = simpler::ut::test_task_id(task_id);
        info.role = ArgsDumpRole::INPUT;
        info.stage = ArgsDumpStage::BEFORE_DISPATCH;
        info.arg_index = arg_index;
        info.kind = static_cast<uint8_t>(ArgsDumpKind::TENSOR);
        info.dtype = static_cast<uint8_t>(DataType::INT32);
        info.capture_payload = 1;
        info.buffer_addr = reinterpret_cast<uint64_t>(tensor.data());
        info.func_count = 1;
        info.func_ids[0] = 5;
        info.ndims = 1;
        info.shapes[0] = static_cast<uint32_t>(elements);
        info.strides[0] = 1;
        return info;
    }

    void record_tensor(int32_t task_id, uint32_t arg_index, uint64_t elements = kTensorElements) {
        ASSERT_EQ(dump_arg_record(kLane, tensor_info(task_id, arg_index, elements)), 0);
    }

    /**
     * Wait until the open runs have received `records`, which is what a case
     * that must act *after* a receipt needs; the drain and collector threads
     * choose the instant otherwise.
     */
    bool wait_for_collected(uint64_t records, int timeout_ms = 5000) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        while (std::chrono::steady_clock::now() < deadline) {
            if (stats().open_collected_records >= records) return true;
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        return stats().open_collected_records >= records;
    }

    void replay(DfxExecutionEndQueue &queue, uint64_t key, uint32_t args) {
        auto reset_device = RAIIScopeGuard([] {
            simpler::dfx::device_execution::current = {};
        });

        ASSERT_EQ(
            simpler::dfx::device_execution::begin(
                reinterpret_cast<uint64_t>(&queue), key, dfx_feature_bit(DfxExecutionFeature::ArgsDump)
            ),
            0
        );
        dump_args_init(1, DumpArgsLevel::FULL);
        for (uint32_t i = 0; i < args; ++i)
            record_tensor(750, i);
        dump_args_flush(kLane);
        finish_dfx_execution_aicpu(0);
    }

    PublishResult publish(const DfxExecutionEndRecord &end) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (std::chrono::steady_clock::now() < deadline) {
            const auto result = collector.publish_execution(end);
            if (result != PublishResult::Pending) return result;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return PublishResult::Pending;
    }
};

}  // namespace

// ---------------------------------------------------------------------------
// Two runs, their own files, and the capacity between them
// ---------------------------------------------------------------------------

/**
 * Two runs publish to two destinations, each naming and holding only its own
 * payload, and each run's offsets start at its own file's beginning.
 */
TEST(ArgsDumpRetainedRuns, TwoRunsKeepTheirOwnPayloadFileAndManifest) {
    RetainedArgsDumpFixture fx("two-runs");

    ASSERT_TRUE(fx.begin(201, fx.root.prefix("run-a")));
    fx.produce(201, /*args=*/2);
    fx.close(201);

    // Admitted while run 201 may still be publishing: two unpublished runs is
    // the capacity this overlap is made of.
    ASSERT_TRUE(fx.begin(202, fx.root.prefix("run-b")));
    fx.produce(202, /*args=*/1);
    fx.close(202);

    std::string error;
    ASSERT_TRUE(fx.flush(&error)) << error;

    const std::string manifest_a = read_file(fx.root.manifest("run-a"));
    const std::string manifest_b = read_file(fx.root.manifest("run-b"));
    ASSERT_FALSE(manifest_a.empty());
    ASSERT_FALSE(manifest_b.empty());
    EXPECT_EQ(manifest_number(manifest_a, "total_args"), 2);
    EXPECT_EQ(manifest_number(manifest_b, "total_args"), 1);
    EXPECT_EQ(manifest_string(manifest_a, "collection_verdict"), "published");
    EXPECT_EQ(manifest_string(manifest_b, "collection_verdict"), "published");
    EXPECT_NE(manifest_a.find("\"counts_unknown\": false"), std::string::npos);

    // Each manifest names its own payload file, and that file holds exactly its
    // own run's bytes.
    const std::string bin_a = manifest_string(manifest_a, "bin_file");
    const std::string bin_b = manifest_string(manifest_b, "bin_file");
    ASSERT_FALSE(bin_a.empty());
    ASSERT_FALSE(bin_b.empty());
    EXPECT_EQ(fs::file_size(fx.root.run_dir("run-a") / bin_a), 2 * kTensorBytes);
    EXPECT_EQ(fs::file_size(fx.root.run_dir("run-b") / bin_b), kTensorBytes);

    // Per-run offsets: B's only payload starts at 0 in B's own file.
    EXPECT_NE(manifest_b.find("\"bin_offset\": 0"), std::string::npos);
    EXPECT_EQ(count_occurrences(manifest_a, "\"bin_offset\": 0"), 1u);
    EXPECT_EQ(count_occurrences(manifest_a, "\"bin_offset\": " + std::to_string(kTensorBytes)), 1u);

    // Published by rename, so no temporary manifest is left at either.
    EXPECT_FALSE(fs::exists(fx.root.run_dir("run-a") / "args_dump.json.tmp"));
    EXPECT_FALSE(fs::exists(fx.root.run_dir("run-b") / "args_dump.json.tmp"));

    const auto st = fx.stats();
    EXPECT_FALSE(st.fatal);
    EXPECT_EQ(st.errors.published, 2u);
    EXPECT_EQ(st.errors.counts_unknown, 0u);
    // Both runs' charges came back with their slots.
    EXPECT_EQ(st.open_epochs, 0u);
    EXPECT_EQ(st.open_collected_records, 0u);
}

// The Python replay test consumes this artifact from the test's private working directory.
TEST(ArgsDumpRetainedRuns, ExportsSingletonStridesForReplay) {
    RetainedArgsDumpFixture fx("singleton");
    // test_swimlane_export_run_identity.py reads this export after the C++ fixture has been destroyed.
    const simpler::dfx::RecordingOutput output(fs::current_path() / "singleton-replay");
    constexpr uint64_t key = DFX_RECORDING_KEY_TAG | 201;
    const auto recording = output.directory();
    ASSERT_FALSE(recording.empty());
    ASSERT_TRUE(fx.begin(key, recording));
    DfxExecutionEndQueue queue{};
    auto reset_device = RAIIScopeGuard([] {
        simpler::dfx::device_execution::current = {};
    });
    ASSERT_EQ(
        simpler::dfx::device_execution::begin(
            reinterpret_cast<uint64_t>(&queue), key, dfx_feature_bit(DfxExecutionFeature::ArgsDump)
        ),
        0
    );
    fx.tensor.resize(2 * kTensorElements);
    for (size_t i = 0; i < fx.tensor.size(); ++i)
        fx.tensor[i] = static_cast<int32_t>(i);
    dump_args_init(1, DumpArgsLevel::FULL);
    for (uint32_t slot = 0; slot < 2; ++slot) {
        auto info = fx.tensor_info(0x700, slot, kTensorElements);
        info.ndims = 2;
        info.shapes[1] = 1;
        info.strides[0] = slot + 1;
        info.strides[1] = kTensorElements;
        ASSERT_EQ(dump_arg_record(kLane, info), 0);
    }
    dump_args_flush(kLane);
    finish_dfx_execution_aicpu(0);
    ASSERT_TRUE(fx.collector.settle_execution_end(key, queue.records[0]));
    fx.close(key);
    std::string error;
    ASSERT_TRUE(fx.flush(&error)) << error;
    const auto manifest = read_file(recording / "execution_1" / "args_dump" / "args_dump.json");
    EXPECT_EQ(manifest_string(manifest, "bin_file"), "args.bin");
    EXPECT_EQ(manifest_number(manifest, "execution_sequence"), 1);
    EXPECT_NE(manifest.find(R"("is_contiguous": true, "shape": [64, 1], "strides": [1, 64])"), std::string::npos);
    EXPECT_NE(manifest.find(R"("is_contiguous": false, "shape": [64, 1], "strides": [2, 64])"), std::string::npos);
}

TEST(ArgsDumpRetainedRuns, SuccessorAdmissionDoesNotChangeAPredecessorsSelection) {
    RetainedArgsDumpFixture fx("selection-overlap");
    fx.collector.hold_retained_writer_for_test(true);
    ASSERT_TRUE(fx.collector.run_begin(297, fx.root.prefix("run-a").string(), DumpArgsLevel::PARTIAL));
    ASSERT_TRUE(fx.collector.run_begin(298, fx.root.prefix("run-b").string(), DumpArgsLevel::HYBRID));
    for (auto epoch : {297u, 298u}) {
        const auto level = epoch == 297 ? DumpArgsLevel::PARTIAL : DumpArgsLevel::HYBRID;
        simpler::dfx::device_execution::current.recording_key = epoch;
        dump_args_init(/*num_dump_threads=*/1, level);
        EXPECT_EQ(is_dump_args_selective_mode(), level == DumpArgsLevel::PARTIAL);
        fx.record_tensor(0x700, 0);
        dump_args_flush(kLane);
        fx.close(epoch);
    }
    fx.collector.hold_retained_writer_for_test(false);
    std::string error;
    ASSERT_TRUE(fx.flush(&error)) << error;
    for (auto name : {"run-a", "run-b"}) {
        const std::string manifest = read_file(fx.root.manifest(name));
        ASSERT_FALSE(manifest.empty());
        EXPECT_EQ(manifest_number(manifest, "dump_args_level"), std::string(name) == "run-a" ? 1 : 2);
        EXPECT_EQ(manifest_number(manifest, "total_args"), 1);
    }
}

TEST(ArgsDumpRetainedRuns, AdmissionDoesNotPublishADeviceSelection) {
    RetainedArgsDumpFixture fx("level-host-only");
    std::vector<unsigned char> before(sizeof(*fx.header));
    std::memcpy(before.data(), fx.header, before.size());
    ASSERT_TRUE(fx.collector.run_begin(299, fx.root.prefix("run-a").string(), DumpArgsLevel::PARTIAL));
    EXPECT_EQ(std::memcmp(fx.header, before.data(), before.size()), 0);
    fx.produce(299, /*args=*/0);
    fx.close(299);
    std::string error;
    ASSERT_TRUE(fx.flush(&error)) << error;
}

/**
 * A third unpublished run is refused before the device is handed anything, and
 * the two it waited behind still publish.
 */
TEST(ArgsDumpRetainedRuns, AThirdUnpublishedRunIsRefusedBeforeLaunch) {
    RetainedArgsDumpFixture fx("third-refused");
    fx.collector.hold_retained_writer_for_test(true);

    ASSERT_TRUE(fx.begin(301, fx.root.prefix("run-a")));
    fx.produce(301, /*args=*/1);
    fx.close(301);
    ASSERT_TRUE(fx.begin(302, fx.root.prefix("run-b")));
    fx.produce(302, /*args=*/1);
    fx.close(302);

    // Both slots are occupied and the writer is held, so this is a refusal and
    // not a wait: the caller fails the launch instead of queueing behind disk.
    EXPECT_FALSE(fx.begin(303, fx.root.prefix("run-c")));
    EXPECT_FALSE(fs::exists(fx.root.manifest("run-c")));
    EXPECT_EQ(fx.stats().open_epochs, 2u);

    fx.collector.hold_retained_writer_for_test(false);
    std::string error;
    ASSERT_TRUE(fx.flush(&error)) << error;
    EXPECT_TRUE(fs::exists(fx.root.manifest("run-a")));
    EXPECT_TRUE(fs::exists(fx.root.manifest("run-b")));

    // A refused admission promised no file, so it records no verdict.
    const auto st = fx.stats();
    EXPECT_EQ(st.errors.published, 2u);
    EXPECT_EQ(st.errors.abandoned, 0u);
    EXPECT_FALSE(st.fatal);
}

// ---------------------------------------------------------------------------
// The leftover buffer
// ---------------------------------------------------------------------------

/**
 * A buffer the device never published is recovered — its records **and** the
 * payload bytes they name — while the run still holds its execution claim, so
 * the successor's reuse of the buffer and the arena cannot reach it.
 */
TEST(ArgsDumpRetainedRuns, AnUnpublishedLeftoverBufferIsRecoveredBeforeTheSuccessor) {
    RetainedArgsDumpFixture fx("leftover-recovered");

    ASSERT_TRUE(fx.begin(401, fx.root.prefix("run-a")));
    // No device-side flush: the buffer stays named by `current_buf_ptr` with
    // its records in it, which is what a run reaped before its own flush
    // leaves behind.
    fx.produce(401, /*args=*/2, /*flush_device=*/false);
    ASSERT_NE(fx.state()->current_buf_ptr, 0u);
    ASSERT_EQ(fx.state()->current_buf_seq, 0u) << "the first buffer of a run carries sequence 0";

    fx.close(401);
    std::string error;
    ASSERT_TRUE(fx.flush(&error)) << error;

    const std::string manifest = read_file(fx.root.manifest("run-a"));
    ASSERT_FALSE(manifest.empty());
    // Sequence 0 with nothing delivered is a *candidate*, not a skip: both args
    // are here exactly once, and so are their bytes.
    EXPECT_EQ(manifest_number(manifest, "total_args"), 2);
    EXPECT_EQ(count_occurrences(manifest, "\"task_id\""), 2u);
    EXPECT_EQ(manifest_string(manifest, "collection_verdict"), "published");
    EXPECT_EQ(fs::file_size(fx.root.run_dir("run-a") / manifest_string(manifest, "bin_file")), 2 * kTensorBytes);
    EXPECT_FALSE(fx.stats().fatal);
}

/**
 * A buffer whose publication the ledger has already seen is not read again,
 * even though the device still names it: that is the window between the
 * publish and the pointer clear, and reading it could reach a recycled
 * incarnation.
 */
TEST(ArgsDumpRetainedRuns, AnAlreadyDeliveredLeftoverIsNotReadTwice) {
    RetainedArgsDumpFixture fx("leftover-delivered");

    ASSERT_TRUE(fx.begin(501, fx.root.prefix("run-a")));
    fx.produce(501, /*args=*/2);
    // The receipt must have landed before the close, because the close's
    // decision is against the ledger the receipt builds.
    ASSERT_TRUE(fx.wait_for_collected(2)) << "the published buffer was never delivered";
    const uint64_t published_ptr = fx.header->queues[kLane][0].buffer_ptr;
    ASSERT_NE(published_ptr, 0u);

    // The device's clearing store lost: published, and still named. The
    // fixture plays the device here, which is the only way to stand in that
    // window deterministically.
    fx.state()->current_buf_ptr = published_ptr;
    wmb();

    fx.close(501);
    std::string error;
    ASSERT_TRUE(fx.flush(&error)) << error;

    const std::string manifest = read_file(fx.root.manifest("run-a"));
    ASSERT_FALSE(manifest.empty());
    // Exactly two args: the ordinary path delivered them, and the leftover
    // decision added nothing.
    EXPECT_EQ(manifest_number(manifest, "total_args"), 2);
    EXPECT_EQ(count_occurrences(manifest, "\"task_id\""), 2u);
    EXPECT_EQ(manifest_string(manifest, "collection_verdict"), "published");
    EXPECT_EQ(fs::file_size(fx.root.run_dir("run-a") / manifest_string(manifest, "bin_file")), 2 * kTensorBytes);
}

/**
 * A sequence ahead of the ledger means a publication is missing from it, so
 * completeness cannot be asserted: nothing is read and the run's flush fails.
 */
TEST(ArgsDumpRetainedRuns, AnIdentityAheadOfTheLedgerIsIncompleteAndUnread) {
    RetainedArgsDumpFixture fx("leftover-unknown");

    ASSERT_TRUE(fx.begin(601, fx.root.prefix("run-a")));
    fx.produce(601, /*args=*/1);
    ASSERT_TRUE(fx.wait_for_collected(1));

    // A leftover naming a sequence this run never handed over. Its contents
    // must not be read: the address may belong to another incarnation.
    DumpMetaBuffer *leftover = reinterpret_cast<DumpMetaBuffer *>(fx.header->queues[kLane][0].buffer_ptr);
    ASSERT_NE(leftover, nullptr);
    fx.state()->current_buf_ptr = reinterpret_cast<uint64_t>(leftover);
    fx.state()->current_buf_seq = 7;
    wmb();

    fx.close(601);
    std::string error;
    EXPECT_FALSE(fx.flush(&error)) << "an undecidable leftover must fail the flush";
    EXPECT_NE(error.find("counts_unknown=1"), std::string::npos) << error;

    // The manifest is published and says on its face that it is incomplete.
    const std::string manifest = read_file(fx.root.manifest("run-a"));
    ASSERT_FALSE(manifest.empty());
    EXPECT_EQ(manifest_string(manifest, "collection_verdict"), "counts_unknown");
    EXPECT_NE(manifest.find("\"counts_unknown\": true"), std::string::npos);
    EXPECT_EQ(manifest_number(manifest, "total_args"), 1) << "only what was delivered is in it";

    const auto st = fx.stats();
    EXPECT_EQ(st.errors.counts_unknown, 1u);
    EXPECT_EQ(st.errors.published, 0u);
}

/**
 * Without an observed device fence nothing device-side is read at all, and the
 * run's own records are published as an incomplete result.
 */
TEST(ArgsDumpRetainedRuns, AnUnobservedFenceReadsNothingAndFailsTheFlush) {
    RetainedArgsDumpFixture fx("no-fence");

    ASSERT_TRUE(fx.begin(701, fx.root.prefix("run-a")));
    fx.produce(701, /*args=*/1);
    ASSERT_TRUE(fx.wait_for_collected(1));
    // A second, unpublished buffer's worth of records, which a recovery would
    // have taken had one been attempted.
    fx.record_tensor(0x7FF, /*arg_index=*/9);
    ASSERT_NE(fx.state()->current_buf_ptr, 0u);
    const DumpMetaBuffer *leftover = reinterpret_cast<const DumpMetaBuffer *>(fx.state()->current_buf_ptr);
    const uint32_t leftover_count = leftover->count;
    ASSERT_GT(leftover_count, 0u);

    fx.close(701, /*device_execution_complete=*/false);
    std::string error;
    EXPECT_FALSE(fx.flush(&error)) << "an unproven device stop must fail the flush";

    // Nothing read: the leftover still holds its records, and the manifest has
    // only what the ordinary path delivered.
    EXPECT_EQ(leftover->count, leftover_count) << "the leftover buffer was read on an unproven stop";
    const std::string manifest = read_file(fx.root.manifest("run-a"));
    ASSERT_FALSE(manifest.empty());
    EXPECT_EQ(manifest_number(manifest, "total_args"), 1);
    EXPECT_EQ(manifest_string(manifest, "collection_verdict"), "counts_unknown");
    EXPECT_NE(manifest.find("\"counts_unknown\": true"), std::string::npos);
}

// ---------------------------------------------------------------------------
// Budget, output identity and the default path
// ---------------------------------------------------------------------------

/**
 * A payload the budget cannot admit keeps its metadata, marks the arg, settles
 * its lane and fails that run's flush — and allocates nothing while doing it.
 */
TEST(ArgsDumpRetainedRuns, ABudgetRefusedPayloadKeepsItsMetadataAndFailsTheFlush) {
    // Just past the accountant's minimum working set, so a payload larger than
    // it is refused while the metadata slot is not.
    RetainedArgsDumpFixture fx("budget-refused", simpler::dfx::runs::kMinWorkingSetBytes + (1u << 20));

    ASSERT_TRUE(fx.begin(801, fx.root.prefix("run-a")));
    simpler::dfx::device_execution::current.recording_key = 801;
    dump_args_init(/*num_dump_threads=*/1, DumpArgsLevel::FULL);
    // One tensor whose payload is twice the whole working set, so no ordering
    // of the other charges can make room for it.
    const uint64_t huge_elements = (2 * simpler::dfx::runs::kMinWorkingSetBytes) / sizeof(int32_t);
    std::vector<int32_t> huge(huge_elements, 7);
    ArgsDumpInfo info{};
    info.task_id = simpler::ut::test_task_id(0x800);
    info.role = ArgsDumpRole::INPUT;
    info.stage = ArgsDumpStage::BEFORE_DISPATCH;
    info.arg_index = 0;
    info.kind = static_cast<uint8_t>(ArgsDumpKind::TENSOR);
    info.dtype = static_cast<uint8_t>(DataType::INT32);
    info.capture_payload = 1;
    info.buffer_addr = reinterpret_cast<uint64_t>(huge.data());
    info.func_count = 1;
    info.func_ids[0] = 5;
    info.ndims = 1;
    info.shapes[0] = static_cast<uint32_t>(huge_elements);
    info.strides[0] = 1;
    ASSERT_EQ(dump_arg_record(kLane, info), 0);
    dump_args_flush(kLane);

    fx.close(801);
    std::string error;
    EXPECT_FALSE(fx.flush(&error)) << "a host-discarded payload must fail the flush";

    const std::string manifest = read_file(fx.root.manifest("run-a"));
    ASSERT_FALSE(manifest.empty());
    // The record is there, marked, and its bytes are not.
    EXPECT_EQ(manifest_number(manifest, "total_args"), 1);
    EXPECT_EQ(manifest_number(manifest, "host_discarded_args"), 1);
    EXPECT_NE(manifest.find("\"host_discarded\": true"), std::string::npos);
    EXPECT_EQ(manifest_string(manifest, "collection_verdict"), "published_short");
    EXPECT_NE(manifest.find("\"counts_unknown\": true"), std::string::npos);
    // No payload byte reached disk, so no file is named.
    EXPECT_NE(manifest.find("\"bin_file\": null"), std::string::npos);

    // The lane settled anyway: the discard is what keeps the device's arena
    // barrier from waiting on bytes the host deliberately did not take.
    fx.collector.publish_arena_acks();
    EXPECT_EQ(fx.state()->completed_payload_count, fx.state()->published_payload_count);
    EXPECT_GT(fx.stats().budget_refusals, 0u);
}

TEST(ArgsDumpRetainedRuns, RetriedAdmissionReusesTheReservedProgramDirectory) {
    RetainedArgsDumpFixture fx("program-retry");
    constexpr uint64_t key = DFX_RECORDING_KEY_TAG | 4;
    const simpler::dfx::RecordingOutput output(fx.root.prefix("retry"));
    const auto recording = output.directory();
    ASSERT_FALSE(recording.empty());
    ASSERT_TRUE(fx.begin(key, recording));
    ASSERT_TRUE(fx.collector.abandon_run(key));
    ASSERT_TRUE(fx.begin(key, recording));
    DfxExecutionEndQueue queue{};
    ASSERT_NO_FATAL_FAILURE(fx.replay(queue, key, 1));
    ASSERT_TRUE(fx.collector.settle_execution_end(key, queue.records[0]));
    fx.close(key);
    std::string error;
    ASSERT_TRUE(fx.flush(&error)) << error;
    EXPECT_EQ(fs::file_size(recording / "execution_1/args_dump/args.bin"), kTensorBytes);
}

TEST(ArgsDumpRetainedRuns, RepeatedProgramRecordingsKeepEarlierPayloadsUnderTheSamePrefix) {
    RetainedArgsDumpFixture fx("repeated-recordings");
    const auto prefix = fx.root.prefix("shared");
    constexpr uint64_t key = DFX_RECORDING_KEY_TAG | 1;
    std::string error;
    for (int i = 0; i < 17; ++i) {
        const simpler::dfx::RecordingOutput output(prefix);
        const auto recording = output.directory();
        ASSERT_EQ(recording, prefix / ("recording_" + std::to_string(i)));
        ASSERT_TRUE(fx.begin(key, recording));
        std::fill(fx.tensor.begin(), fx.tensor.end(), i);
        DfxExecutionEndQueue queue{};
        queue.head = 5;
        queue.tail = 5;
        ASSERT_NO_FATAL_FAILURE(fx.replay(queue, key, 1));
        const auto &end = queue.records[5 % DFX_EXECUTION_END_CAPACITY];
        ASSERT_EQ(end.execution_sequence, 6u);
        ASSERT_TRUE(fx.collector.settle_execution_end(key, end));
        fx.close(key);
        ASSERT_TRUE(fx.flush(&error)) << error;
    }
    for (int i = 0; i < 17; ++i) {
        const auto dir = prefix / ("recording_" + std::to_string(i)) / "execution_6/args_dump";
        const auto manifest = read_file(dir / "args_dump.json");
        EXPECT_EQ(manifest_number(manifest, "execution_sequence"), 6);
        EXPECT_EQ(manifest_string(manifest, "bin_file"), "args.bin");
        const std::vector<int32_t> expected(kTensorElements, i);
        EXPECT_EQ(
            read_file(dir / "args.bin"), std::string(reinterpret_cast<const char *>(expected.data()), kTensorBytes)
        );
    }
}

TEST(ArgsDumpRetainedRuns, DirectDestinationKeepsPreviouslyPublishedPayloads) {
    RetainedArgsDumpFixture fx("direct-publication");
    const auto dir = fx.root.run_dir("shared");
    std::string error;
    std::string first_name;
    for (int i = 1; i <= 2; ++i) {
        ASSERT_TRUE(fx.begin(901, fx.root.prefix("shared")));
        std::fill(fx.tensor.begin(), fx.tensor.end(), i);
        fx.produce(901, 1);
        fx.close(901);
        ASSERT_TRUE(fx.flush(&error)) << error;
        const auto name = manifest_string(read_file(dir / "args_dump.json"), "bin_file");
        ASSERT_FALSE(name.empty());
        ASSERT_NE(name, first_name);
        if (i == 1) first_name = name;
    }
    const std::vector<int32_t> expected(kTensorElements, 1);
    EXPECT_EQ(read_file(dir / first_name), std::string(reinterpret_cast<const char *>(expected.data()), kTensorBytes));
}

/**
 * A run proved to have produced no record publishes a manifest that says so,
 * with no payload file named, and that is a success.
 */
TEST(ArgsDumpRetainedRuns, ARunWithNoRecordsPublishesAnExplicitlyEmptyManifest) {
    RetainedArgsDumpFixture fx("empty-run");

    ASSERT_TRUE(fx.begin(1001, fx.root.prefix("run-a")));
    // The device side runs and flushes, with nothing recorded.
    fx.produce(1001, /*args=*/0);
    fx.close(1001);
    std::string error;
    ASSERT_TRUE(fx.flush(&error)) << error;

    const std::string manifest = read_file(fx.root.manifest("run-a"));
    ASSERT_FALSE(manifest.empty());
    EXPECT_EQ(manifest_number(manifest, "total_args"), 0);
    EXPECT_NE(manifest.find("\"bin_file\": null"), std::string::npos);
    EXPECT_EQ(manifest_string(manifest, "collection_verdict"), "published_empty");
    EXPECT_EQ(fx.stats().errors.published_empty, 1u);
}

/**
 * The failure record is sticky and reaches the caller through `finalize`'s
 * return, which is the only channel left once the caller's own flush has
 * already run.
 */
TEST(ArgsDumpRetainedRuns, FinalizeCarriesAFailureTheEarlierFlushAlreadyReported) {
    OutputRoot root("finalize-rc");
    ArgsDumpCollector collector;
    collector.configure_retained_runs(true, simpler::dfx::runs::kDefaultBudgetBytes);
    ASSERT_EQ(
        collector.initialize(
            /*num_dump_threads=*/1, /*device_id=*/0, DumpArgsLevel::FULL, retained_alloc, nullptr, retained_free
        ),
        0
    );
    void *shm = collector.get_dump_shm_device_ptr();
    ASSERT_NE(shm, nullptr);
    collector.start(retained_thread_factory);
    set_dump_args_enabled(true);
    set_platform_dump_base(reinterpret_cast<uint64_t>(shm));

    ASSERT_TRUE(collector.run_begin(1101, root.prefix("run-a").string(), DumpArgsLevel::FULL));
    simpler::dfx::device_execution::current.recording_key = 1101;
    dump_args_init(/*num_dump_threads=*/1, DumpArgsLevel::FULL);
    dump_args_flush(kLane);
    // No fence: the run is incomplete and the flush says so.
    collector.run_close(1101, /*device_execution_complete=*/false);
    std::string error;
    EXPECT_FALSE(collector.flush_retained_runs(simpler::dfx::runs::kCutAckBudgetMs * 8, &error));

    set_dump_args_enabled(false);
    set_platform_dump_base(0);
    simpler::dfx::device_execution::current.recording_key = 0;
    collector.finish_retained_runs();
    collector.stop();
    // The same failure, on the one channel a caller has after its flush: a
    // later error cannot be reported by an earlier call that already returned.
    EXPECT_NE(collector.finalize(nullptr, retained_free), 0);
    // Idempotent, and a collector with nothing left reports nothing.
    EXPECT_EQ(collector.finalize(nullptr, retained_free), 0);
}

/**
 * With retention off the collector keeps its single-run behaviour: one
 * `args.bin`, the manifest that names it, and both complete at the boundary.
 */
TEST(ArgsDumpRetainedRuns, RetentionOffKeepsTheSingleRunOutput) {
    OutputRoot root("retention-off");
    ArgsDumpCollector collector;
    collector.configure_retained_runs(false, simpler::dfx::runs::kDefaultBudgetBytes);
    ASSERT_EQ(
        collector.initialize(
            /*num_dump_threads=*/1, /*device_id=*/0, DumpArgsLevel::FULL, retained_alloc, nullptr, retained_free
        ),
        0
    );
    void *shm = collector.get_dump_shm_device_ptr();
    ASSERT_NE(shm, nullptr);
    DumpDataHeader *header = get_dump_header(shm);
    set_dump_args_enabled(true);
    set_platform_dump_base(reinterpret_cast<uint64_t>(shm));

    collector.begin_run(root.prefix("run-a").string(), DumpArgsLevel::FULL, 1201);
    std::vector<int32_t> tensor(kTensorElements, 3);
    simpler::dfx::device_execution::current.recording_key = 1201;
    dump_args_init(/*num_dump_threads=*/1, DumpArgsLevel::FULL);
    ArgsDumpInfo info{};
    info.task_id = simpler::ut::test_task_id(0x1200);
    info.role = ArgsDumpRole::INPUT;
    info.stage = ArgsDumpStage::BEFORE_DISPATCH;
    info.kind = static_cast<uint8_t>(ArgsDumpKind::TENSOR);
    info.dtype = static_cast<uint8_t>(DataType::INT32);
    info.capture_payload = 1;
    info.buffer_addr = reinterpret_cast<uint64_t>(tensor.data());
    info.func_count = 1;
    info.func_ids[0] = 5;
    info.ndims = 1;
    info.shapes[0] = static_cast<uint32_t>(kTensorElements);
    info.strides[0] = 1;
    ASSERT_EQ(dump_arg_record(kLane, info), 0);
    dump_args_flush(kLane);

    // The single-run path's own delivery, with no collector threads running.
    const DumpReadyQueueEntry &entry = header->queues[kLane][0];
    DumpReadyBufferInfo delivered{};
    delivered.thread_index = entry.thread_index;
    delivered.dev_buffer_ptr = reinterpret_cast<void *>(entry.buffer_ptr);
    delivered.host_buffer_ptr = reinterpret_cast<void *>(entry.buffer_ptr);
    delivered.buffer_seq = entry.buffer_seq;
    collector.on_buffer_collected(delivered, /*collector_shard=*/0);
    EXPECT_EQ(collector.export_dump_files(), 0);

    const fs::path run_dir = root.run_dir("run-a");
    const std::string manifest = read_file(run_dir / "args_dump.json");
    ASSERT_FALSE(manifest.empty());
    EXPECT_EQ(manifest_string(manifest, "bin_file"), "args.bin");
    EXPECT_EQ(manifest_number(manifest, "total_args"), 1);
    // None of the retained path's fields appear on this path.
    EXPECT_EQ(manifest.find("collection_verdict"), std::string::npos);
    EXPECT_EQ(manifest.find("host_discarded_args"), std::string::npos);
    EXPECT_EQ(fs::file_size(run_dir / "args.bin"), kTensorBytes);
    EXPECT_TRUE(fs::exists(run_dir / "args.bin"));

    set_dump_args_enabled(false);
    set_platform_dump_base(0);
    simpler::dfx::device_execution::current.recording_key = 0;
    collector.stop();
    EXPECT_EQ(collector.finalize(nullptr, retained_free), 0);
}

TEST(ArgsDumpRetainedRuns, FatalStopWritesCopiedPayloadsAndReportsTheHeldRunOnce) {
    RetainedArgsDumpFixture fx("fatal-held-payloads");
    constexpr int kPayloads = 100;
    fx.collector.hold_retained_writer_for_test(true);
    ASSERT_TRUE(fx.begin(9202, fx.root.prefix("run-a")));
    fx.produce(9202, kPayloads);
    ASSERT_TRUE(fx.wait_for_collected(kPayloads));
    const auto before = fx.stats();
    auto payload_bytes = [&] {
        std::string bytes;
        for (const auto &entry : fs::directory_iterator(fx.root.run_dir("run-a"))) {
            if (entry.path().extension() == ".bin") bytes += read_file(entry.path());
        }
        return bytes;
    };
    EXPECT_TRUE(payload_bytes().empty());
    fx.collector.stop_for_device_failure();
    const auto bytes = payload_bytes();
    ASSERT_EQ(bytes.size(), kPayloads * kTensorBytes);
    for (int i = 0; i < kPayloads; ++i) {
        EXPECT_EQ(std::memcmp(bytes.data() + i * kTensorBytes, fx.tensor.data(), kTensorBytes), 0);
    }
    EXPECT_FALSE(fs::exists(fx.root.manifest("run-a")));
    EXPECT_EQ(fx.stats().open_epochs, before.open_epochs);
    EXPECT_LT(fx.stats().charged_bytes, before.charged_bytes);
    EXPECT_EQ(fx.stats().errors.abandoned, 1u);
    fx.collector.stop_for_device_failure();
    EXPECT_EQ(payload_bytes(), bytes);
    EXPECT_EQ(fx.stats().errors.abandoned, 1u);
    EXPECT_NE(fx.collector.finalize(nullptr, retained_free), 0);
    EXPECT_EQ(fx.stats().errors.abandoned, 1u);
}

TEST(ArgsDumpRetainedRuns, FatalLossSurvivesConfirmedResetWithoutInvokingReleaseCallbacks) {
    OutputRoot root("fatal-reset");
    // The fixture owns host backing across the simulated device reset.
    std::vector<std::unique_ptr<void, decltype(&std::free)>> backing;
    size_t releases = 0;
    ArgsDumpCollector collector;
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
    ASSERT_EQ(collector.initialize(1, 0, DumpArgsLevel::FULL, alloc, nullptr, release), 0);
    collector.start(retained_thread_factory);
    ASSERT_TRUE(collector.run_begin(9302, root.prefix("run-a").string(), DumpArgsLevel::FULL));
    const auto allocations = backing.size();
    collector.stop_for_device_failure();
    collector.stop_for_device_failure();
    EXPECT_EQ(collector.retained_run_stats_for_test().errors.abandoned, 1u);
    EXPECT_EQ(releases, 0u);
    EXPECT_EQ(backing.size(), allocations);
    collector.abandon_after_device_reset();
    EXPECT_EQ(collector.finalize(nullptr, release), 0);
    EXPECT_EQ(releases, 0u);
    EXPECT_EQ(collector.retained_run_stats_for_test().errors.abandoned, 1u);
    std::string error;
    EXPECT_FALSE(collector.flush_retained_runs(100, &error));
    EXPECT_NE(error.find("abandoned=1"), std::string::npos) << error;
}

TEST(ArgsDumpRetainedRuns, DeviceEndKeepsEachReplayPayloadInItsOwnArtifact) {
    RetainedArgsDumpFixture fx("args-end-replays");
    constexpr uint64_t key = DFX_RECORDING_KEY_TAG | 1;
    const auto prefix = fx.root.prefix("capture");
    const simpler::dfx::RecordingOutput output(prefix);
    ASSERT_TRUE(fx.collector.begin_recorded_window(key, prefix.string(), DumpArgsLevel::FULL, output));
    EXPECT_FALSE(fs::exists(prefix));
    const auto shared = output.execution(1);
    ASSERT_FALSE(shared.empty());
    ASSERT_TRUE(std::ofstream(shared / "other-feature").good());
    DfxExecutionEndQueue queue{};
    for (int execution : {1, 2, 3}) {
        std::fill(fx.tensor.begin(), fx.tensor.end(), execution);
        ASSERT_NO_FATAL_FAILURE(fx.replay(queue, key, execution == 2 ? 0 : 1));
    }
    for (int execution : {1, 2, 3}) {
        ASSERT_EQ(fx.publish(queue.records[execution - 1]), PublishResult::Published);
        ASSERT_TRUE(fx.collector.recorded_window_open(key));
        const auto dir = prefix / "recording_0" / ("execution_" + std::to_string(execution)) / "args_dump";
        const auto manifest = read_file(dir / "args_dump.json");
        EXPECT_EQ(manifest_number(manifest, "execution_sequence"), execution);
        EXPECT_EQ(manifest_number(manifest, "total_args"), execution == 2 ? 0 : 1);
        if (execution == 2) {
            EXPECT_FALSE(fs::exists(dir / "args.bin"));
        } else {
            const std::vector<int32_t> expected(kTensorElements, execution);
            EXPECT_EQ(
                read_file(dir / "args.bin"), std::string(reinterpret_cast<const char *>(expected.data()), kTensorBytes)
            );
        }
    }

    EXPECT_EQ(fx.collector.publish_execution(queue.records[2]), PublishResult::Failed);
    ASSERT_EQ(fx.collector.close_execution_window(key), 0);
    std::string error;
    ASSERT_TRUE(fx.flush(&error)) << error;
    EXPECT_FALSE(fs::exists(fx.root.manifest("capture")));
    constexpr uint64_t unused = DFX_RECORDING_KEY_TAG | 2;
    ASSERT_TRUE(fx.collector.begin_recorded_window(unused, fx.root.prefix("unused").string(), DumpArgsLevel::FULL));
    ASSERT_EQ(fx.collector.close_execution_window(unused), 0);
    ASSERT_TRUE(fx.flush(&error)) << error;
    EXPECT_FALSE(fs::exists(fx.root.prefix("unused")));
}

TEST(ArgsDumpRetainedRuns, EachReplayReturnsItsBudgetWhileTheRecordingStaysOpen) {
    constexpr size_t budget_bytes = simpler::dfx::runs::kMinWorkingSetBytes + (1u << 20);
    RetainedArgsDumpFixture fx("args-end-budget", budget_bytes);
    constexpr uint64_t key = DFX_RECORDING_KEY_TAG | 1;
    ASSERT_TRUE(fx.collector.begin_recorded_window(key, fx.root.prefix("capture").string(), DumpArgsLevel::FULL));
    const auto baseline = fx.stats().charged_bytes;
    DfxExecutionEndQueue queue{};
    fx.collector.hold_retained_writer_for_test(true);
    for (size_t i = 0; i < 4 * DFX_EXECUTION_END_CAPACITY; ++i) {
        const uint32_t args = i == 0 ? 100 : 2;
        ASSERT_NO_FATAL_FAILURE(fx.replay(queue, key, args));
        const auto &end = queue.records[i % DFX_EXECUTION_END_CAPACITY];
        if (i == 0) {
            ASSERT_TRUE(fx.wait_for_collected(args));
            EXPECT_GT(fx.stats().charged_bytes, baseline);
            EXPECT_EQ(fx.collector.publish_execution(end), PublishResult::Pending);
            EXPECT_FALSE(fs::exists(fx.root.prefix("capture")));
            fx.collector.hold_retained_writer_for_test(false);
        }
        ASSERT_EQ(fx.publish(end), PublishResult::Published) << i;
        const auto dir =
            fx.root.prefix("capture") / "recording_0" / ("execution_" + std::to_string(i + 1)) / "args_dump";
        EXPECT_EQ(fs::file_size(dir / "args.bin"), args * kTensorBytes);
        EXPECT_EQ(manifest_number(read_file(dir / "args_dump.json"), "bin_offset"), 0);
        queue.head = queue.tail;
        EXPECT_EQ(fx.stats().charged_bytes, baseline) << i;
    }
    ASSERT_EQ(fx.collector.close_execution_window(key), 0);
    std::string error;
    EXPECT_TRUE(fx.flush(&error)) << error;
}

TEST(ArgsDumpRetainedRuns, EndWaitsForRetiredHandoffAndPublishesTheLossOnce) {
    RetainedArgsDumpFixture fx("args-end-retired");
    constexpr uint64_t key = DFX_RECORDING_KEY_TAG | 1;
    ASSERT_TRUE(fx.collector.begin_recorded_window(key, fx.root.prefix("capture").string(), DumpArgsLevel::FULL));
    const auto baseline = fx.stats().charged_bytes;
    DfxExecutionEndRecord end{};
    end.recording_key = key;
    end.execution_sequence = 1;
    end.enabled_features = dfx_feature_bit(DfxExecutionFeature::ArgsDump);
    dfx_feature_end(end, DfxExecutionFeature::ArgsDump).published_buffers = 1;
    EXPECT_EQ(fx.collector.publish_execution(end), PublishResult::Pending);
    EXPECT_FALSE(fs::exists(fx.root.prefix("capture")));

    DumpReadyBufferInfo info{};
    info.recording_key = key;
    info.execution_sequence = 1;
    info.record_count = 2;
    fx.collector.on_handoff_retired({true, info});
    EXPECT_EQ(fx.collector.publish_execution(end), PublishResult::Failed);
    EXPECT_EQ(fx.stats().charged_bytes, baseline);
    const auto path = fx.root.prefix("capture") / "recording_0/execution_1/args_dump/args_dump.json";
    const auto manifest = read_file(path);
    EXPECT_EQ(manifest_string(manifest, "collection_verdict"), "published_short");
    EXPECT_EQ(manifest_number(manifest, "metadata_discarded_records"), 2);
    fx.collector.on_handoff_retired({true, info});
    EXPECT_EQ(fx.stats().charged_bytes, baseline);
    EXPECT_EQ(read_file(path), manifest);
    ASSERT_EQ(fx.collector.close_execution_window(key), 0);
    std::string error;
    EXPECT_FALSE(fx.flush(&error));
}

TEST(ArgsDumpRetainedRuns, UnmatchedExecutionFailsCloseAndReleasesItsReceipts) {
    RetainedArgsDumpFixture fx("args-end-orphan");
    constexpr uint64_t key = DFX_RECORDING_KEY_TAG | 1;
    ASSERT_TRUE(fx.collector.begin_recorded_window(key, fx.root.prefix("capture").string(), DumpArgsLevel::FULL));
    const auto baseline = fx.stats().charged_bytes;
    DumpReadyBufferInfo info{};
    info.recording_key = key;
    info.execution_sequence = 1;
    fx.collector.on_handoff_retired({true, info});
    EXPECT_GT(fx.stats().charged_bytes, baseline);
    ASSERT_EQ(fx.collector.close_execution_window(key), 0);
    std::string error;
    EXPECT_FALSE(fx.flush(&error));
    EXPECT_FALSE(fx.collector.recorded_window_open(key));
    EXPECT_EQ(fx.stats().charged_bytes, baseline);
    EXPECT_FALSE(fs::exists(fx.root.prefix("capture")));
}

TEST(ArgsDumpRetainedRuns, ClosingWithAnUnsettledEndReportsMissingBuffers) {
    RetainedArgsDumpFixture fx("args-end-missing");
    constexpr uint64_t key = DFX_RECORDING_KEY_TAG | 1;
    ASSERT_TRUE(fx.collector.begin_recorded_window(key, fx.root.prefix("capture").string(), DumpArgsLevel::FULL));
    const auto baseline = fx.stats().charged_bytes;
    DfxExecutionEndRecord end{};
    end.recording_key = key;
    end.execution_sequence = 1;
    end.enabled_features = dfx_feature_bit(DfxExecutionFeature::ArgsDump);
    dfx_feature_end(end, DfxExecutionFeature::ArgsDump).published_buffers = 1;
    EXPECT_EQ(fx.collector.publish_execution(end), PublishResult::Pending);
    ASSERT_EQ(fx.collector.close_execution_window(key), 0);
    std::string error;
    EXPECT_FALSE(fx.flush(&error));
    EXPECT_EQ(fx.stats().charged_bytes, baseline);
    EXPECT_FALSE(fs::exists(fx.root.prefix("capture")));
}

TEST(ArgsDumpRetainedRuns, WriteFailureReleasesTheExecutionAndAllowsTheNextReplay) {
    RetainedArgsDumpFixture fx("args-end-write-failure");
    constexpr uint64_t key = DFX_RECORDING_KEY_TAG | 1;
    ASSERT_TRUE(fx.collector.begin_recorded_window(key, fx.root.prefix("capture").string(), DumpArgsLevel::FULL));
    const auto baseline = fx.stats().charged_bytes;
    DfxExecutionEndQueue queue{};
    const auto root = fx.root.prefix("capture");
    ASSERT_TRUE(std::ofstream(root).good());
    for (int execution : {1, 2}) {
        ASSERT_NO_FATAL_FAILURE(fx.replay(queue, key, 1));
        EXPECT_EQ(
            fx.publish(queue.records[execution - 1]), execution == 1 ? PublishResult::Failed : PublishResult::Published
        );
        EXPECT_EQ(fx.stats().charged_bytes, baseline);
        if (execution == 1) ASSERT_TRUE(fs::remove(root));
    }
    EXPECT_FALSE(fs::exists(root / "recording_0/execution_1/args_dump/args_dump.json"));
    EXPECT_TRUE(fs::exists(root / "recording_0/execution_2/args_dump/args_dump.json"));
    ASSERT_EQ(fx.collector.close_execution_window(key), 0);
    std::string error;
    EXPECT_FALSE(fx.flush(&error));
    EXPECT_NE(error.find("write_failed=1"), std::string::npos) << error;
}
