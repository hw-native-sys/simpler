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
 * The sealed run export owns a completed run's diagnostic data.
 *
 * The golden pins the task tuple widths and phase properties for a fixed
 * input. Two fields depend on the build and host:
 *
 *   - `metadata.runtime` is the runtime this binary was built for, so its
 *     *value* is normalized;
 *   - `host_clock_domain_id` is the host's boot identity, so its *value* is
 *     normalized — and the writer emits the field at all only on a host that
 *     can name its domain. macOS has no `/proc` and correctly omits it. That is
 *     a presence difference, not a value one, so it is **asserted** against the
 *     provider rather than normalized away, and the two dedicated presence
 *     cases below cover the emitted and omitted branches.
 */

#include <gtest/gtest.h>

#include <unistd.h>

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "chip_swimlane_run_export_fixture.h"

namespace {

namespace fixture = chip_swimlane_fixture;

constexpr const char *kGoldenArtifact = R"GOLDEN({
  "chip_swimlane_level": 3,
  "metadata": {
    "runtime": "<RUNTIME>",
    "clock_freq_hz": 50000000,
    "num_cores": 2,
    "core_types": ["aic", "aiv"],
    "orchestrator_source": "host",
    "orchestrator_clock_domain": "host_monotonic_ns",
    "device_clock_domain": "device_syscnt_cycles",
    "host_timestamp_resolution_ns": 1,
    "host_timestamp_quantization_ns": 0,
    "host_orchestration_origin_ns": 550,
    "timeline_relation": "host_orchestration_precedes_device",
    "host_capture": {"status": "complete", "expected_records": 1, "recorded_records": 1, "pool_records": 3, "dropped_records": 0, "error": null},
    "host_clock_domain_id": "<HOST_CLOCK_DOMAIN_ID>",
    "core_to_thread": [0, 1]
  },
  "aicore_tasks": [
    [0, 0, 1, 1000, 1500, 7],
    [0, 1, 2, 1001, 1501, 8],
    [1, 100, 1, 1010, 1510, 7],
    [1, 101, 2, 1011, 1511, 8]
  ],
  "scheduler_tasks": {
    "producer": "aicpu",
    "records": [
    [0, 1, 900, 1600],
    [0, 2, 901, 1601]
    ]
  },
  "scheduler_records": {
    "streams": [
      {"platform": "a2a3", "producer": "aicpu", "scheduler_id": 0, "worker_id": 0, "core_type": "aicpu", "physical_core_id": null, "capture": {"committed": 2, "dropped": 5, "truncated": true}, "records": [
        {"start_cycles": 2000, "end_cycles": 2100, "loop_iter": 0, "kind": "dispatch", "tasks_processed": 1, "task_id": null},
        {"start_cycles": 2001, "end_cycles": 2101, "loop_iter": 1, "kind": "<TASK_ID_PHASE>", "tasks_processed": 2, "task_id": 20816}
      ], "metrics": [
        {"record_index": 0, "pop_hit": 3, "pop_miss": 4, "shared_at_start": [1,2,3], "shared_at_end": [2,3,4]},
        {"record_index": 1, "shared_at_start": [1,2,3], "shared_at_end": [2,3,4]}
      ]}
    ]
  },
  "aicpu_orchestrator_phases": [
    [
      {"submit_idx": 0, "task_id": 24832, "start_cycles": 3000, "end_cycles": 3100},
      {"submit_idx": 1, "task_id": 24833, "start_cycles": 3001, "end_cycles": 3101}
    ]
  ],
  "host_orchestrator_phases": [[
      {"submit_idx": 1, "task_id": 4242, "start_host_ns": 600, "end_host_ns": 700}
    ]],
  "host_device_uploads": [
      {"phase": "args", "start_host_ns": 550, "end_host_ns": 590, "detail": 128}
    ],
  "aicpu_lifecycle_records": [[11, 12]]
}
)GOLDEN";

// ctest runs the per-runtime variants of this binary concurrently, so the pid
// keeps their artifact directories apart.
std::string scratch_dir(const char *name) {
    return std::string(testing::TempDir()) + "/chip_swimlane_run_export." + name + "." + std::to_string(getpid());
}

struct ScratchDir {
    explicit ScratchDir(const char *name) :
        path(scratch_dir(name)) {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
    ~ScratchDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
    std::string path;
};

int init_collector(ChipSwimlaneCollector &collector) {
    return collector.initialize(
        fixture::kNumAicore, fixture::kAicpuThreads, /*device_id=*/0, ChipSwimlaneLevel::SCHED_PHASES,
        fixture::fixture_alloc, nullptr, fixture::fixture_free
    );
}

std::string read_file(const std::string &path) {
    std::ifstream in(path);
    std::ostringstream buffer;
    buffer << in.rdbuf();
    return buffer.str();
}

std::string artifact_path(const std::string &prefix) { return prefix + "/chip_swimlane_records.json"; }

std::string written_artifact(const std::string &prefix) {
    return fixture::normalize(read_file(artifact_path(prefix)), SIMPLER_RUNTIME_NAME);
}

/**
 * The golden as this host should produce it.
 *
 * The capture was taken where the host could name its clock domain, so it
 * carries `host_clock_domain_id`. A host that cannot name its domain — macOS,
 * which has no `/proc` — correctly omits that one line, and the golden is
 * adapted for it. This is not a blanket normalization: the field's presence is
 * asserted against the provider in `HostClockDomainIdPresenceFollowsTheProvider`
 * and by `expect_matches_golden` below, so a writer that emits the field on the
 * wrong host, or drops it on the right one, still fails. Every other column is
 * compared exactly on both.
 */
std::string expected_golden() {
    std::string golden(kGoldenArtifact);
    return fixture::host_clock_domain_id_available() ? golden : fixture::without_host_clock_domain_id(golden);
}

void expect_matches_golden(const std::string &prefix) {
    const std::string written = written_artifact(prefix);
    const bool emitted = written.find(fixture::kHostClockDomainIdKey) != std::string::npos;
    EXPECT_EQ(emitted, fixture::host_clock_domain_id_available())
        << "the host clock domain id must be emitted exactly when this host can name its domain";
    EXPECT_EQ(written, expected_golden());
}

}  // namespace

TEST(ChipSwimlaneRunExportTest, SealedArtifactMatchesTheTaskAndPhaseSchema) {
    ScratchDir scratch("golden");

    ChipSwimlaneCollector collector;
    ASSERT_EQ(init_collector(collector), 0);
    fixture::PhaseBuffers buffers;
    fixture::populate(collector, buffers, scratch.path);

    ASSERT_EQ(collector.export_swimlane_json(), 0);
    expect_matches_golden(scratch.path);

    collector.finalize(nullptr, fixture::fixture_free);
}

TEST(ChipSwimlaneRunExportTest, SealedScopeSurvivesBeginRunAndFinalize) {
    ScratchDir sealed("survives_sealed");
    ScratchDir successor("survives_successor");

    ChipSwimlaneCollector collector;
    ASSERT_EQ(init_collector(collector), 0);
    fixture::PhaseBuffers buffers;
    fixture::populate(collector, buffers, sealed.path);

    ChipSwimlaneCollector::RunExport data = collector.seal_run_export();

    // Nothing of this run is left behind — neither the merged vectors nor the
    // per-shard copies the merge made.
    EXPECT_TRUE(collector.get_records().empty()) << "merged records stay with the sealed run";
    for (const auto &core : collector.collected_aicore_records_for_test()) {
        EXPECT_TRUE(core.empty()) << "per-shard AICore copies must be released at seal";
    }
    for (const auto &core : collector.collected_perf_records_for_test()) {
        EXPECT_TRUE(core.empty()) << "per-shard AICPU copies must be released at seal";
    }

    // A successor run resets every per-run field the writer used to read, and
    // finalize tears the region down underneath it.
    collector.begin_run(successor.path, ChipSwimlaneLevel::TASK_TIMING);
    collector.finalize(nullptr, fixture::fixture_free);

    EXPECT_EQ(data.output_prefix, sealed.path);
    EXPECT_EQ(data.level, ChipSwimlaneLevel::SCHED_PHASES);
    ASSERT_EQ(data.aicore_records.size(), static_cast<size_t>(fixture::kNumAicore));
    EXPECT_EQ(data.aicore_records[0].size(), 2u);
    ASSERT_FALSE(data.sched_phase_dropped_records.empty());
    EXPECT_EQ(data.sched_phase_dropped_records[0], fixture::kSchedDropped);
    EXPECT_EQ(data.num_orch_phase_threads, 1u);
    EXPECT_TRUE(data.host_phase_records_present);
    EXPECT_EQ(data.armed_recording_key, fixture::kEpoch);
    EXPECT_TRUE(data.terminal_reported);

    ASSERT_EQ(ChipSwimlaneCollector::write_swimlane_json(data), 0);
    SCOPED_TRACE("the sealed run serializes the same after its collector moved on and shut down");
    expect_matches_golden(sealed.path);
    EXPECT_FALSE(std::filesystem::exists(artifact_path(successor.path)));
}

// Every populated field group travels with the run, including the two the
// writer used to read from the shared-memory region mid-serialization.
TEST(ChipSwimlaneRunExportTest, SealCapturesEveryPopulatedFieldGroup) {
    ScratchDir scratch("captures");

    ChipSwimlaneCollector collector;
    ASSERT_EQ(init_collector(collector), 0);
    fixture::PhaseBuffers buffers;
    fixture::populate(collector, buffers, scratch.path);

    ChipSwimlaneCollector::RunExport data = collector.seal_run_export();

    EXPECT_EQ(data.num_aicore, fixture::kNumAicore);
    ASSERT_EQ(data.core_types.size(), 2u);
    EXPECT_EQ(data.core_types[0], CoreType::AIC);
    ASSERT_EQ(data.core_to_thread.size(), 2u);
    EXPECT_EQ(data.core_to_thread[1], 1);

    ASSERT_EQ(data.host_submit_records.size(), 1u);
    EXPECT_TRUE(data.host_phase_records_present);
    EXPECT_EQ(data.host_submit_records[0].payload, 4242u);
    ASSERT_EQ(data.host_upload_records.size(), 1u);
    EXPECT_EQ(data.host_phase_submitted_tasks, 1u);
    EXPECT_EQ(data.host_phase_total_records, 3u);

    EXPECT_EQ(
        data.json_extensions[static_cast<size_t>(ChipSwimlaneExtensionSection::AicpuLifecycleRecords)], "[[11, 12]]"
    );

    EXPECT_EQ(data.total_aicore_collected, 4u);
    EXPECT_EQ(data.total_perf_collected, 2u);
    EXPECT_TRUE(data.aicore_accounting.known);
    EXPECT_EQ(data.aicore_accounting.host_collected, 4u);
    EXPECT_TRUE(data.has_phase_data);
    EXPECT_TRUE(data.terminal_reported) << "the terminal read this run performed must travel with it";
    EXPECT_EQ(data.terminal_snapshot.recording_key, fixture::kEpoch);

    // The two reads that moved out of the writer.
    ASSERT_GT(data.sched_phase_dropped_records.size(), 0u);
    EXPECT_EQ(data.sched_phase_dropped_records[0], fixture::kSchedDropped);
    EXPECT_EQ(data.num_orch_phase_threads, 1u);

    collector.finalize(nullptr, fixture::fixture_free);
}

TEST(ChipSwimlaneRunExportTest, CalendarEventsTravelWithTheSealedRunAndAreNotInherited) {
    ScratchDir first("calendar_events");
    ScratchDir second("calendar_events_next");
    ChipSwimlaneCollector collector;
    ASSERT_EQ(init_collector(collector), 0);
    fixture::PhaseBuffers buffers;
    fixture::populate(collector, buffers, first.path);
    const auto section = ChipSwimlaneExtensionSection::CalendarTaskEvents;
    const std::string payload = R"({"schema":"calendar-task-events","producer":"aicore","records":[]})";
    EXPECT_FALSE(collector.set_json_extension(fixture::kEpoch, section, "[]", 2));
    ASSERT_TRUE(collector.set_json_extension(fixture::kEpoch, section, payload.c_str(), payload.size()));
    EXPECT_FALSE(collector.set_json_extension(fixture::kEpoch, section, "{}", 2));
    const auto sealed = collector.seal_run_export();
    collector.begin_run(second.path, ChipSwimlaneLevel::SCHED_PHASES);
    EXPECT_TRUE(collector.seal_run_export().json_extensions[static_cast<size_t>(section)].empty());
    collector.finalize(nullptr, fixture::fixture_free);
    ASSERT_EQ(ChipSwimlaneCollector::write_swimlane_json(sealed), 0);
    EXPECT_NE(read_file(artifact_path(first.path)).find("\"calendar_task_events\": " + payload), std::string::npos);
}

// A run that produced nothing still refuses, still writes no file, and still
// returns the same rc through the production entry point.
TEST(ChipSwimlaneRunExportTest, SealedRunWithNoDataWritesNoArtifact) {
    ScratchDir scratch("no_data");

    ChipSwimlaneCollector collector;
    ASSERT_EQ(init_collector(collector), 0);
    collector.begin_run(scratch.path, ChipSwimlaneLevel::SCHED_PHASES);

    ChipSwimlaneCollector::RunExport data = collector.seal_run_export();
    EXPECT_EQ(ChipSwimlaneCollector::write_swimlane_json(data), PTO_RUNTIME_ERR_INTERNAL);
    EXPECT_FALSE(std::filesystem::exists(artifact_path(scratch.path)));

    EXPECT_EQ(collector.export_swimlane_json(), PTO_RUNTIME_ERR_INTERNAL);
    EXPECT_FALSE(std::filesystem::exists(artifact_path(scratch.path)));

    collector.finalize(nullptr, fixture::fixture_free);
}

// The region is gone, so the production entry refuses before sealing anything.
TEST(ChipSwimlaneRunExportTest, ExportWithoutARegionStillFails) {
    ChipSwimlaneCollector collector;
    EXPECT_EQ(collector.export_swimlane_json(), PTO_RUNTIME_ERR_INTERNAL);
}

// Emitted branch on a host that can name its clock domain, omitted branch on
// one that cannot — the field follows the provider, not the platform name and
// not the test's convenience.
TEST(ChipSwimlaneRunExportTest, HostClockDomainIdPresenceFollowsTheProvider) {
    ScratchDir scratch("clock_domain_presence");

    ChipSwimlaneCollector collector;
    ASSERT_EQ(init_collector(collector), 0);
    fixture::PhaseBuffers buffers;
    fixture::populate(collector, buffers, scratch.path);
    ASSERT_EQ(collector.export_swimlane_json(), 0);

    // The raw artifact, so the identity's real value is visible.
    const std::string raw = read_file(artifact_path(scratch.path));
    const size_t at = raw.find(fixture::kHostClockDomainIdKey);

    if (fixture::host_clock_domain_id_available()) {
        ASSERT_NE(at, std::string::npos) << "a host that can name its clock domain must publish it";
        EXPECT_NE(raw.find("\"host_clock_domain_id\": \"linux-boot-id:", at), std::string::npos)
            << "the published identity must be the boot id the provider produced";
    } else {
        EXPECT_EQ(at, std::string::npos) << "a host that cannot name its clock domain must publish no identity";
    }

    collector.finalize(nullptr, fixture::fixture_free);
}

// The omitted branch, reachable on every host: with neither host phases nor a
// clock session there is no clock domain to name, whatever the provider could
// have supplied.
TEST(ChipSwimlaneRunExportTest, HostClockDomainIdOmittedWithoutHostPhaseOrClock) {
    ScratchDir scratch("clock_domain_gated_off");

    ChipSwimlaneCollector collector;
    ASSERT_EQ(init_collector(collector), 0);
    fixture::PhaseBuffers buffers;
    fixture::populate(collector, buffers, scratch.path);

    ChipSwimlaneCollector::RunExport data = collector.seal_run_export();
    data.host_phase_records_present = false;
    ASSERT_EQ(ChipSwimlaneCollector::write_swimlane_json(data), 0);
    const std::string raw = read_file(artifact_path(scratch.path));
    EXPECT_EQ(raw.find(fixture::kHostClockDomainIdKey), std::string::npos);
    // The rest of the artifact is still produced, so this is the field's own
    // gate rather than an empty export.
    EXPECT_NE(raw.find("\"aicore_tasks\""), std::string::npos);

    collector.finalize(nullptr, fixture::fixture_free);
}

TEST(ChipSwimlaneRunExportTest, OptionalFrequencyAllocationFailurePreservesTaskAndPhaseExport) {
    ScratchDir scratch("frequency_oom");
    ChipSwimlaneCollector collector;
    bool attempted = false;
    auto alloc = [&](size_t bytes) -> void * {
        if (bytes == sizeof(simpler::dfx::FrequencyRing)) {
            attempted = true;
            throw std::bad_alloc();
        }
        return fixture::fixture_alloc(bytes);
    };
    simpler::dfx::FrequencyRing *ring = nullptr;
    simpler::dfx::DeviceFrequencyConfig config{
        4,
        [](void *, const void *, size_t) {
            return 0;
        },
        &ring
    };
    ASSERT_EQ(
        collector.initialize(
            fixture::kNumAicore, fixture::kAicpuThreads, 0, ChipSwimlaneLevel::SCHED_PHASES, alloc, nullptr,
            fixture::fixture_free, nullptr, nullptr, config
        ),
        0
    );
    EXPECT_TRUE(attempted);
    fixture::PhaseBuffers buffers;
    fixture::populate(collector, buffers, scratch.path);
    ASSERT_EQ(collector.export_swimlane_json(), 0);
    expect_matches_golden(scratch.path);
    collector.finalize(nullptr, fixture::fixture_free);
}

TEST(ChipSwimlaneRunExportTest, FrequencyUsesThePublishedExecutionAtEveryEnabledLevel) {
    class Frequency final : public simpler::dfx::SocFrequency {
    public:
        simpler::dfx::FrequencyWindow window(uint64_t start, uint64_t end, uint64_t resource) noexcept override {
            EXPECT_EQ(resource, 123u);
            EXPECT_EQ(start, 100u);
            EXPECT_EQ(end, 200u);
            return {{{125, 800}, {175, 1850}}, {{130, 2000}}, {{135, 1600}}};
        }
    };

    ScratchDir scratch("frequency");
    ChipSwimlaneCollector collector;
    ASSERT_EQ(init_collector(collector), 0);
    fixture::PhaseBuffers buffers;
    fixture::populate(collector, buffers, scratch.path);
    auto data = collector.seal_run_export();
    data.frequency = std::make_shared<Frequency>();
    ASSERT_EQ(ChipSwimlaneCollector::write_swimlane_json(data), 0);
    EXPECT_EQ(read_file(artifact_path(scratch.path)).find("\"soc_frequency\""), std::string::npos);
    data.execution_end.emplace();
    data.execution_end->start_cycle = 100;
    data.execution_end->end_cycle = 200;
    dfx_feature_end(*data.execution_end, DfxExecutionFeature::ChipSwimlane).resource = 123;
    for (auto level :
         {ChipSwimlaneLevel::TASK_TIMING, ChipSwimlaneLevel::SCHEDULE_TIMING, ChipSwimlaneLevel::SCHED_PHASES,
          ChipSwimlaneLevel::ORCH_PHASES}) {
        data.level = level;
        ASSERT_EQ(ChipSwimlaneCollector::write_swimlane_json(data), 0);
        const auto json = read_file(artifact_path(scratch.path));
        EXPECT_NE(json.find("\"period_ns\": 1000000,"), std::string::npos);
        EXPECT_NE(json.find("\"slow_period_ns\": 10000000,"), std::string::npos);
        EXPECT_NE(json.find("\"aicore_mhz\": [[125, 800], [175, 1850]]"), std::string::npos);
        EXPECT_NE(json.find("\"aicpu_mhz\": [[130, 2000]]"), std::string::npos);
        EXPECT_NE(json.find("\"hbm_mhz\": [[135, 1600]]"), std::string::npos);
    }
    collector.finalize(nullptr, fixture::fixture_free);
}
