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

#include "profiling.h"
#include "calendar_image.h"
#include "common/host_api.h"
#include "host_build_graph/runtime.h"

#include <algorithm>
#include <cstring>
#include <dlfcn.h>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

namespace simpler::percounter {
namespace {

struct ProfileOwner {
    const HostApi *api;
    void *device;
    PercounterLayout layout;
    std::vector<int64_t> folded_task_indices;
    std::vector<int64_t> inline_completed_task_indices;
    std::string graph_instances;
    std::string graph_kernel_ids;
    std::string task_id_ranges;
    // Worker, followed by the boundary ordinal (zero for final lane exit).
    std::map<std::pair<uint32_t, uint32_t>, std::vector<std::pair<uint32_t, uint32_t>>> exit_targets;
    const void *relocated_counters{};
};
std::mutex owners_mutex;
std::unordered_map<Runtime *, ProfileOwner> owners;

template <typename T>
std::vector<T> read_records(const ProfileOwner &owner, uint64_t offset, uint64_t count) {
    if (offset > owner.layout.profiling_bytes || count > (owner.layout.profiling_bytes - offset) / sizeof(T))
        throw std::runtime_error("percounter profiling range exceeds storage");
    std::vector<T> records(count);
    if (count != 0 && owner.api->copy_from_device(
                          records.data(), static_cast<const uint8_t *>(owner.device) + offset, count * sizeof(T)
                      ) != 0)
        throw std::runtime_error("percounter profiling download failed");
    return records;
}

const char *task_event_name(PercounterTaskEventKind kind) {
    switch (kind) {
    case PercounterTaskEventKind::RowBegin:
        return "row_begin";
    case PercounterTaskEventKind::InputsReady:
        return "inputs_ready";
    case PercounterTaskEventKind::MixReleaseObserved:
        return "mix_release_observed";
    case PercounterTaskEventKind::Ready:
        return "ready";
    case PercounterTaskEventKind::CompletionIssue:
        return "completion_issue";
    case PercounterTaskEventKind::DeferRegistered:
        return "defer_registered";
    case PercounterTaskEventKind::DeferredCompletionIssue:
        return "deferred_completion_issue";
    case PercounterTaskEventKind::LocalRetired:
        return "local_retired";
    case PercounterTaskEventKind::DeferPollBegin:
        return "defer_poll_begin";
    case PercounterTaskEventKind::DeferSignalReady:
        return "defer_signal_ready";
    case PercounterTaskEventKind::KernelEnd:
        return "kernel_end";
    case PercounterTaskEventKind::HandoffLoadBinding:
        return "handoff_load_binding";
    case PercounterTaskEventKind::HandoffWaitBarrier:
        return "handoff_wait_barrier";
    case PercounterTaskEventKind::HandoffPrefetchBinding:
        return "handoff_prefetch_binding";
    case PercounterTaskEventKind::HandoffSignalBarrier:
        return "handoff_signal_barrier";
    case PercounterTaskEventKind::HandoffRelayBarrier:
        return "handoff_relay_barrier";
    case PercounterTaskEventKind::HandoffCubeProgress:
        return "handoff_cube_progress";
    case PercounterTaskEventKind::HandoffMixArrival:
        return "handoff_mix_arrival";
    case PercounterTaskEventKind::HandoffSpillRow:
        return "handoff_spill_row";
    case PercounterTaskEventKind::SkippedRowWait:
        break;  // Folded into its skipped row on export.
    case PercounterTaskEventKind::SyncAllIssued:
        return "sync_all_issued";
    case PercounterTaskEventKind::SyncAllReceived:
        return "sync_all_received";
    case PercounterTaskEventKind::CalendarExitWait:
        return "calendar_exit_wait";
    }
    throw std::runtime_error("invalid percounter task event kind");
}

void append_wait_observation(std::ostringstream &output, const PercounterWaitObservation &wait, uint64_t before) {
    const auto source = static_cast<PercounterWaitSource>(wait.detail & WAIT_SOURCE_MASK);
    const char *name;
    switch (source) {
    case PercounterWaitSource::NoDependency:
        name = "no_dependency";
        break;
    case PercounterWaitSource::InitialReady:
        name = "initial_ready";
        break;
    case PercounterWaitSource::PeriodicCounter:
        name = "periodic_counter";
        break;
    case PercounterWaitSource::DirectCounter:
        name = "direct_cnt_notify";
        break;
    case PercounterWaitSource::CubeProgress:
        name = "ssbuf_cube_progress";
        break;
    case PercounterWaitSource::VectorProgress:
        name = "ssbuf_vector_progress";
        break;
    case PercounterWaitSource::MixRelease:
        name = "ssbuf_mix_release";
        break;
    case PercounterWaitSource::GmWatermark:
        name = "gm_watermark";
        break;
    case PercounterWaitSource::WaitCalendarBarrier:
        output << ",\"wait_function\":\"percounter_wait_calendar_barrier\"";
        name = "hardware_barrier";
        break;
    case PercounterWaitSource::AdvanceCalendarBarrier:
        output << ",\"wait_function\":\"percounter_advance_calendar_barrier\"";
        name = "hardware_barrier";
        break;
    case PercounterWaitSource::HardwareBarrier:
        name = "hardware_barrier";
        break;
    case PercounterWaitSource::DeferredCompletion:
        name = "deferred_completion";
        break;
    default:
        throw std::runtime_error("invalid L2 wait source");
    }
    output << ",\"wait_source\":\"" << name << '\"';
    if (source == PercounterWaitSource::NoDependency) return;
    if (wait.begin == 0 || wait.ready < wait.begin || before < wait.ready)
        throw std::runtime_error("invalid L2 wait timestamps");
    output << ",\"wait_start_cycles\":" << wait.begin << ",\"inputs_ready_cycles\":" << wait.ready;
    const auto rounds = wait.detail >> WAIT_ROUNDS_SHIFT;
    if (rounds != 0) output << ",\"wait_check_rounds\":" << rounds;
}

bool export_timing(const ProfileOwner &owner, uint64_t recording_key) {
    const auto &layout = owner.layout;
    const auto headers =
        read_records<PercounterProfileBuffer>(owner, layout.profile_buffers_offset, SCHEDULER_WORKER_CAPACITY);
    const bool capture_scalar = layout.profiling_level >= 3;
    auto invocations =
        read_records<PercounterGraphProfile>(owner, layout.graph_profiles_offset, layout.graph_invocation_count);
    std::sort(invocations.begin(), invocations.end(), [](const auto &a, const auto &b) {
        return a.body_base < b.body_base;
    });
    std::ostringstream tasks, kernels, streams, task_events;
    task_events << "{\"records\":[";
    std::ostringstream range_events;
    bool first_event = true, first_range = true;
    uint64_t dropped_events = 0;
    std::unordered_map<uint64_t, std::pair<uint64_t, size_t>> deferred_entries;
    std::vector<std::pair<size_t, PercounterTaskEvent>> deferred_updates;
    kernels << "[";
    tasks << "{\"producer\":\"aicore\",\"finish_boundary\":\"" << (capture_scalar ? "output_fence" : "kernel_return")
          << "\",\"records\":[";
    streams << "{\"streams\":[";
    bool first_task = true, first_stream = true;
    const auto task_token = [&](uint64_t id) {
        if (id >= layout.task_count) throw std::runtime_error("invalid percounter task id");
        if (id < layout.table_task_count) return TaskId::make_global(static_cast<int32_t>(id));
        auto invocation =
            std::upper_bound(invocations.begin(), invocations.end(), id, [](uint64_t task, const auto &record) {
                return task < record.body_base;
            });
        if (invocation == invocations.begin()) throw std::runtime_error("percounter task has no Graph");
        --invocation;
        return TaskId::make_sub_task(invocation->shell_task_id, id - invocation->body_base);
    };
    const auto emit_task_event = [&](size_t worker, const PercounterTaskEvent &event,
                                     const PercounterTaskTiming *timing = nullptr,
                                     const PercounterL2TaskTiming *l2 = nullptr, size_t source_worker = SIZE_MAX,
                                     const PercounterWaitObservation *skipped_wait = nullptr) {
        const auto &header = headers[worker];
        const uint64_t id = percounter_order_task_id(event.entry);
        const auto block = percounter_order_block_idx(event.entry);
        const auto blocks = percounter_order_block_num(event.entry);
        if (event.cycles == 0 || id >= layout.task_count || block >= blocks)
            throw std::runtime_error("invalid percounter task event");
        const auto token = task_token(id);
        if (!first_event) task_events << ',';
        first_event = false;
        task_events << "\n{\"kind\":\"" << task_event_name(event.kind) << "\",\"cycles\":" << event.cycles
                    << ",\"task_id\":" << TaskId::to_uint64(token) << ",\"block_index\":" << block
                    << ",\"block_count\":" << blocks << ",\"worker_id\":" << worker
                    << ",\"cluster_index\":" << header.cluster_index << ",\"cluster_lane\":" << header.cluster_lane;
        if (timing != nullptr) {
            task_events << ",\"dispatch_cycles\":" << timing->dispatch << ",\"kernel_start_cycles\":" << timing->start
                        << ",\"finish_cycles\":" << timing->scheduler_finish(layout.profiling_level);
        }
        if (l2 != nullptr) {
            // A late hardware acquire completes in the executor after dispatch.
            const auto source = static_cast<PercounterWaitSource>(l2->wait.detail & WAIT_SOURCE_MASK);
            const bool barrier = source == PercounterWaitSource::HardwareBarrier ||
                                 source == PercounterWaitSource::WaitCalendarBarrier ||
                                 source == PercounterWaitSource::AdvanceCalendarBarrier;
            if (l2->l2_row_begin == 0 || l2->l2_row_begin > timing->dispatch)
                throw std::runtime_error("invalid L2 calendar row start");
            task_events << ",\"row_index\":" << timing->l2_row_index << ",\"row_begin_cycles\":" << l2->l2_row_begin;
            if ((l2->completion_event & 2U) != 0)
                task_events << ",\"kernel_completion_cycles\":" << (l2->completion_event >> 2);
            if (l2->wait.detail != 0)
                append_wait_observation(task_events, l2->wait, barrier ? timing->start : timing->dispatch);
        }
        if (skipped_wait != nullptr) append_wait_observation(task_events, *skipped_wait, event.cycles);
        if ((event.kind >= PercounterTaskEventKind::HandoffLoadBinding &&
             event.kind <= PercounterTaskEventKind::HandoffMixArrival) ||
            event.kind == PercounterTaskEventKind::HandoffCubeProgress) {
            if (event.detail < event.cycles) throw std::runtime_error("invalid calendar handoff function interval");
            task_events << ",\"end_cycles\":" << event.detail;
        }
        if (event.kind == PercounterTaskEventKind::HandoffMixArrival)
            task_events << ",\"peer_lane_mask\":" << event.wait_detail;
        if (event.kind == PercounterTaskEventKind::CompletionIssue) task_events << ",\"contribution\":" << event.detail;
        if (event.kind == PercounterTaskEventKind::DeferRegistered || source_worker != SIZE_MAX)
            task_events << ",\"deferred_group\":" << event.detail;
        if (source_worker != SIZE_MAX) task_events << ",\"source_worker_id\":" << source_worker;
        if (event.kind == PercounterTaskEventKind::DeferredCompletionIssue) task_events << ",\"contribution\":1";
        task_events << '}';
    };
    for (size_t worker = 0; worker < headers.size(); ++worker) {
        const auto &header = headers[worker];
        if (header.physical_core_id < 0) continue;
        const auto task_offset = layout.task_records_offset + worker * layout.task_record_stride;
        const auto scalar_offset =
            layout.scalar_records_offset + worker * SCHEDULER_SCALAR_RECORD_CAPACITY * sizeof(SchedulerScalarRecord);
        if (header.worker_id != worker || header.task_records_offset != task_offset ||
            header.task_committed > layout.task_record_capacity || header.task_dropped != 0)
            throw std::runtime_error("invalid or truncated percounter task timing");
        uint32_t registration = 0;
        const auto emit_task = [&](const PercounterTaskTiming &task, const PercounterL2TaskTiming *l2) {
            ++registration;
            const uint64_t finish = task.scheduler_finish(layout.profiling_level);
            if (task.dispatch == 0 || task.start < task.dispatch || finish < task.start)
                throw std::runtime_error("invalid percounter task interval");
            if (!first_task) {
                tasks << ',';
                kernels << ',';
            }
            first_task = false;
            kernels << '[' << worker << ',' << TaskId::to_uint64(task_token(percounter_order_task_id(task.entry)))
                    << ',' << registration << ',' << task.start << ',' << task.kernel_end << ",0" << ','
                    << percounter_order_block_idx(task.entry) << ',' << percounter_order_block_num(task.entry) << ']';
            tasks << '[' << worker << ',' << registration << ',' << task.dispatch << ',' << finish << ']';
            if (task.kernel_end < task.start || task.kernel_end > finish)
                throw std::runtime_error("invalid percounter kernel return timestamp");
            emit_task_event(
                worker, {task.kernel_end, task.entry, task.start, PercounterTaskEventKind::KernelEnd}, &task, l2
            );
            // A named HWTS wait is the sole input check. Its exact interval
            // is already present in the row, including a late MIX acquire.
            if (l2 != nullptr &&
                (l2->wait.detail == static_cast<uint32_t>(PercounterWaitSource::WaitCalendarBarrier) ||
                 l2->wait.detail == static_cast<uint32_t>(PercounterWaitSource::AdvanceCalendarBarrier))) {
                emit_task_event(
                    worker, {l2->wait.begin, task.entry, l2->wait.ready, PercounterTaskEventKind::HandoffWaitBarrier}
                );
            }
            if (l2 != nullptr && l2->completion_event != 0) {
                emit_task_event(
                    worker, {l2->completion_event >> 2, task.entry, l2->completion_event & 1U,
                             PercounterTaskEventKind::CompletionIssue, 0}
                );
            }
        };
        if (capture_scalar) {
            for (const auto &task : read_records<PercounterTaskTiming>(owner, task_offset, header.task_committed))
                emit_task(task, nullptr);
        } else if (header.window_l2) {
            if (uint64_t{header.task_committed} * sizeof(PercounterWindowTiming) > layout.task_record_stride)
                throw std::runtime_error("invalid window L2 timing count");
            for (const auto &t : read_records<PercounterWindowTiming>(owner, task_offset, header.task_committed)) {
                emit_task(t.row.timing, &t.row);
                if (t.bind_begin == 0) continue;
                const auto key = t.row.timing.entry;
                emit_task_event(worker, {t.bind_begin, key, t.bind_end, PercounterTaskEventKind::HandoffLoadBinding});
                if (t.wait_begin) {
                    if (t.signal_end)
                        emit_task_event(
                            worker, {t.row.completion_event >> 2, key, t.signal_end,
                                     PercounterTaskEventKind::HandoffSignalBarrier}
                        );
                    emit_task_event(
                        worker, {t.wait_begin, key, t.wait_end, PercounterTaskEventKind::HandoffWaitBarrier}
                    );
                }
            }
        } else {
            for (const auto &row : read_records<PercounterL2TaskTiming>(owner, task_offset, header.task_committed))
                emit_task(row.timing, &row);
        }
        const auto event_offset =
            layout.event_records_offset + worker * layout.event_record_capacity * sizeof(PercounterTaskEvent);
        if (header.event_records_offset != event_offset || header.event_capacity != layout.event_record_capacity ||
            header.event_committed > header.event_capacity)
            throw std::runtime_error("invalid percounter task event header");
        dropped_events += header.event_dropped;
        PercounterWaitObservation skipped_wait{};
        uint64_t skipped_entry = 0;
        const auto events = read_records<PercounterTaskEvent>(owner, event_offset, header.event_committed);
        for (auto position = events.cbegin(); position != events.cend(); ++position) {
            const auto &event = *position;
            if (event.kind == PercounterTaskEventKind::SkippedRowWait) {
                if (capture_scalar || skipped_wait.detail != 0) throw std::runtime_error("unexpected L2 skipped wait");
                skipped_wait = {event.cycles, event.detail, event.wait_detail};
                skipped_entry = event.entry;
                continue;
            }
            if (skipped_wait.detail != 0 &&
                (event.kind != PercounterTaskEventKind::CompletionIssue || event.entry != skipped_entry))
                throw std::runtime_error("L2 skipped wait has no matching issue");

            if (event.kind == PercounterTaskEventKind::SyncAllIssued ||
                event.kind == PercounterTaskEventKind::SyncAllReceived ||
                event.kind == PercounterTaskEventKind::CalendarExitWait) {
                if (!first_range) range_events << ',';
                first_range = false;
                range_events << "{\"kind\":\"" << task_event_name(event.kind) << "\",\"cycles\":" << event.cycles
                             << ",\"worker_id\":" << worker << ",\"cluster_index\":" << header.cluster_index
                             << ",\"cluster_lane\":" << header.cluster_lane;
                if (event.kind == PercounterTaskEventKind::CalendarExitWait) {
                    if (event.detail <= event.cycles || event.entry > UINT32_MAX)
                        throw std::runtime_error("invalid calendar exit wait interval");
                    range_events << ",\"boundary\":" << event.entry << ",\"end_cycles\":" << event.detail
                                 << ",\"wait_targets\":[";
                    bool first = true;
                    const auto key = std::pair{static_cast<uint32_t>(worker), static_cast<uint32_t>(event.entry)};
                    for (const auto &[id, target] : owner.exit_targets.at(key)) {
                        if (!first) range_events << ',';
                        first = false;
                        range_events << "{\"task_id\":" << TaskId::to_uint64(task_token(id)) << ",\"target\":" << target
                                     << '}';
                    }
                    range_events << ']';
                } else {
                    range_events << ",\"boundary\":" << event.entry;
                }
                range_events << '}';
                continue;
            }
            if (event.kind == PercounterTaskEventKind::DeferredCompletionIssue ||
                event.kind == PercounterTaskEventKind::DeferPollBegin ||
                event.kind == PercounterTaskEventKind::DeferSignalReady) {
                deferred_updates.emplace_back(worker, event);
                continue;
            }
            if (event.kind == PercounterTaskEventKind::DeferRegistered &&
                !deferred_entries.emplace(event.detail, std::pair{event.entry, worker}).second)
                throw std::runtime_error("duplicate percounter deferred group");
            if (!capture_scalar &&
                (event.kind == PercounterTaskEventKind::RowBegin ||
                 event.kind == PercounterTaskEventKind::InputsReady ||
                 event.kind == PercounterTaskEventKind::MixReleaseObserved ||
                 event.kind == PercounterTaskEventKind::Ready || event.kind == PercounterTaskEventKind::LocalRetired))
                continue;
            emit_task_event(
                worker, event, nullptr, nullptr, SIZE_MAX,
                !capture_scalar && skipped_wait.detail != 0 && event.kind == PercounterTaskEventKind::CompletionIssue ?
                    &skipped_wait :
                    nullptr
            );
            skipped_wait.detail = 0;
            if (event.kind == PercounterTaskEventKind::RowBegin && event.detail != 0) {
                if (event.detail < event.cycles) throw std::runtime_error("invalid percounter ready timestamp");
                // Rows without an explicit input event carry readiness in RowBegin.
                const auto next = std::find_if(position + 1, events.cend(), [&](const auto &candidate) {
                    return candidate.kind == PercounterTaskEventKind::RowBegin ||
                           (candidate.kind == PercounterTaskEventKind::InputsReady && candidate.entry == event.entry);
                });
                if (next == events.cend() || next->kind != PercounterTaskEventKind::InputsReady)
                    emit_task_event(worker, {event.detail, event.entry, 0, PercounterTaskEventKind::InputsReady});
                emit_task_event(worker, {event.detail, event.entry, 0, PercounterTaskEventKind::Ready});
            }
        }
        if (skipped_wait.detail != 0 && header.event_dropped == 0)
            throw std::runtime_error("incomplete L2 skipped wait");
        if (!capture_scalar) continue;
        if (header.scalar_records_offset != scalar_offset ||
            header.scalar_storage_words > PERCOUNTER_SCALAR_WORD_CAPACITY)
            throw std::runtime_error("invalid percounter scalar header");
        const auto slots = read_records<uint64_t>(owner, scalar_offset, header.scalar_storage_words);
        std::vector<SchedulerScalarRecord> records;
        records.reserve(header.scalar_storage_words);
        uint32_t cursor = 0;
        while (cursor < header.scalar_storage_words) {
            SchedulerScalarRecord record{};
            if (!percounter_decode_scalar_storage(
                    slots.data(), slots.size(), cursor, header.scalar_window_start, record
                ) ||
                (record.kind & 0xffffU) > static_cast<uint32_t>(ProfilePhase::WaitWaveDefer) ||
                record.start_time == 0 || record.end_time < record.start_time)
                throw std::runtime_error("invalid percounter scalar interval");
            records.push_back(record);
        }
        if (cursor != slots.size()) throw std::runtime_error("trailing percounter scalar slots");
        std::sort(records.begin(), records.end(), [](const auto &a, const auto &b) {
            if (a.start_time != b.start_time) return a.start_time < b.start_time;
            if (a.end_time != b.end_time) return a.end_time > b.end_time;
            return a.kind < b.kind;
        });
        if (!first_stream) streams << ',';
        first_stream = false;
        streams << "{\"platform\":\"a5\",\"producer\":\"aicore\",\"scheduler_id\":" << worker
                << ",\"worker_id\":" << worker << ",\"core_type\":\"" << (header.core_type == 0 ? "aic" : "aiv")
                << "\",\"physical_core_id\":" << header.physical_core_id
                << ",\"cluster_index\":" << header.cluster_index << ",\"cluster_lane\":" << header.cluster_lane
                << ",\"capture\":{\"committed\":" << records.size() << ",\"dropped\":" << header.scalar_dropped
                << ",\"truncated\":" << (header.scalar_dropped ? "true" : "false") << "},\"records\":[";
        for (size_t index = 0; index < records.size(); ++index) {
            const auto &record = records[index];
            if (index) streams << ',';
            streams << "\n{\"start_cycles\":" << record.start_time << ",\"end_cycles\":" << record.end_time
                    << ",\"loop_iter\":0,\"kind\":\""
                    << profile_phase_name(static_cast<ProfilePhase>(record.kind & 0xffffU))
                    << "\",\"tasks_processed\":0,\"task_id\":";
            const auto phase = static_cast<ProfilePhase>(record.kind & 0xffffU);
            if (record.task_ref == -1 || percounter_profile_is_soc_sram(phase)) streams << "null";
            else
                streams << TaskId::to_uint64(
                    task_token(percounter_order_task_id(static_cast<uint64_t>(record.task_ref)))
                );
            streams << '}';
        }
        streams << "],\"metrics\":[";
        for (size_t index = 0; index < records.size(); ++index) {
            const auto &record = records[index];
            if (index) streams << ',';
            const auto phase = static_cast<ProfilePhase>(record.kind & 0xffffU);
            const bool soc_sram = percounter_profile_is_soc_sram(phase);
            streams << "{\"record_index\":" << index << ",\"scalar_calls\":" << (soc_sram ? 1 : record.count)
                    << ",\"scalar_depth\":" << (record.kind >> 16);
            if (soc_sram) {
                streams << ",\"memory_space\":\"SoC SRAM\",\"address\":" << static_cast<uint64_t>(record.task_ref)
                        << (phase == ProfilePhase::SocSramRead ? ",\"observed_value\":" : ",\"operand\":")
                        << record.count;
            } else if (record.task_ref != -1) {
                const auto entry = static_cast<uint64_t>(record.task_ref);
                streams << ",\"block_index\":" << percounter_order_block_idx(entry)
                        << ",\"block_count\":" << percounter_order_block_num(entry);
            }
            if ((record.kind & 0xffffU) == static_cast<uint32_t>(ProfilePhase::Window))
                streams << ",\"batch_write_cycles\":" << header.scalar_write_cycles
                        << ",\"no_progress_loops\":" << header.scalar_poll_loops
                        << ",\"short_function_intervals_omitted\":" << header.scalar_short_intervals
                        << ",\"function_min_cycles\":" << header.scalar_function_min_cycles
                        << ",\"scalar_storage_word_bytes\":8,\"scalar_storage_bytes\":"
                        << slots.size() * sizeof(uint64_t) << ",\"scalar_logical_records\":" << records.size()
                        << ",\"iterations_detailed\":true";
            streams << '}';
        }
        streams << "]}";
    }
    tasks << "]}";
    kernels << "]";
    streams << "]}";
    uint64_t unmatched_updates = 0;
    for (auto &[worker, event] : deferred_updates) {
        const auto match = deferred_entries.find(event.detail);
        if (match == deferred_entries.end()) {
            ++unmatched_updates;
            continue;
        }
        event.entry = match->second.first;
        emit_task_event(worker, event, nullptr, nullptr, match->second.second);
    }
    if (unmatched_updates != 0 && dropped_events == 0)
        throw std::runtime_error("percounter deferred completion has no producer task");
    task_events << "],\"boundary_records\":[" << range_events.str() << "],\"dropped\":" << dropped_events
                << ",\"unmatched_deferred_updates\":" << unmatched_updates;
    const auto emit_task_ids = [&](const char *name, const std::vector<int64_t> &indices) {
        task_events << ",\"" << name << "\":[";
        for (size_t i = 0; i < indices.size(); ++i) {
            if (i != 0) task_events << ',';
            task_events << TaskId::to_uint64(TaskId::make_global(static_cast<int32_t>(indices[i])));
        }
        task_events << ']';
    };
    emit_task_ids("folded_task_ids", owner.folded_task_indices);
    emit_task_ids("inline_completed_task_ids", owner.inline_completed_task_indices);
    task_events << '}';
    const auto aicpu =
        read_records<PercounterAicpuTiming>(owner, layout.aicpu_profile_offset, PLATFORM_MAX_AICPU_THREADS);
    std::ostringstream lifecycle;
    lifecycle << '[';
    bool first_lifecycle = true;
    const auto begin_lifecycle = [&](size_t thread) {
        if (!first_lifecycle) lifecycle << ',';
        first_lifecycle = false;
        lifecycle << "{\"aicpu_thread_id\":" << thread;
    };
    for (size_t thread = 0; thread < aicpu.size(); ++thread) {
        const auto &timing = aicpu[thread];
        if (timing.ready_publish_start_cycles == 0 && timing.observe_start_cycles == 0 &&
            timing.shutdown_start_cycles == 0)
            continue;
        begin_lifecycle(thread);
        lifecycle << ",\"ready_publish_start_cycles\":" << timing.ready_publish_start_cycles
                  << ",\"ready_publish_end_cycles\":" << timing.ready_publish_end_cycles
                  << ",\"observe_start_cycles\":" << timing.observe_start_cycles
                  << ",\"sinks_observed_cycles\":" << timing.sinks_observed_cycles
                  << ",\"observe_end_cycles\":" << timing.observe_end_cycles
                  << ",\"shutdown_start_cycles\":" << timing.shutdown_start_cycles
                  << ",\"shutdown_end_cycles\":" << timing.shutdown_end_cycles;
        if (timing.graph_prepare_start_cycles != 0)
            lifecycle << ",\"graph_prepare_start_cycles\":" << timing.graph_prepare_start_cycles
                      << ",\"graph_prepare_end_cycles\":" << timing.graph_prepare_end_cycles
                      << ",\"graph_tasks_prepared\":" << timing.graph_tasks_prepared
                      << ",\"calendar_bytes_written\":" << timing.calendar_bytes_written;
        lifecycle << '}';
    }
    for (const auto &graph : invocations) {
        if (graph.materialize_start_cycles == 0 || graph.materialize_end_cycles == 0) continue;
        begin_lifecycle(graph.materializer_thread_id);
        lifecycle << ",\"graph_shell_id\":" << graph.shell_task_id
                  << ",\"materialize_start_cycles\":" << graph.materialize_start_cycles
                  << ",\"prefix_ticks\":" << graph.prefix_ticks
                  << ",\"completion_relocate_ticks\":" << graph.completion_relocate_ticks
                  << ",\"task_bind_ticks\":" << graph.task_bind_ticks
                  << ",\"materialize_end_cycles\":" << graph.materialize_end_cycles << '}';
    }
    lifecycle << ']';
    const auto publish = [&owner, recording_key](ChipSwimlaneExtensionSection section, const std::ostringstream &json) {
        const auto payload = json.str();
        return owner.api->publish_chip_swimlane_extension(section, payload.data(), payload.size(), recording_key);
    };
    return publish(ChipSwimlaneExtensionSection::AicoreTasks, kernels) &&
           publish(ChipSwimlaneExtensionSection::SchedulerTasks, tasks) &&
           publish(ChipSwimlaneExtensionSection::CalendarTaskEvents, task_events) &&
           publish(ChipSwimlaneExtensionSection::AicpuLifecycleRecords, lifecycle) &&
           (!capture_scalar || publish(ChipSwimlaneExtensionSection::SchedulerRecords, streams));
}
}  // namespace

void retain_profile_state(
    Runtime *runtime, const HostApi *api, void *device, const void *scheduler, const PercounterLayout &layout,
    const std::vector<int64_t> &folded_task_indices, const std::vector<int64_t> &inline_completed_task_indices,
    const std::map<int32_t, simpler::hbg::GraphCalendarHint> &hints, const CalendarImage &calendar,
    const std::vector<HostGraphTemplate> &templates
) {
    const auto &invocations = calendar.instances;
    if (layout.profiling_level == 0 || (layout.profiling_level == 1 && invocations.empty())) return;
    std::string graphs;
    std::string kernel_ids;
    if (layout.profiling_level <= 2 && !invocations.empty()) {
        // Each row holds [shell, definition, template_index] independently of the optional kernel tables.
        const auto prefix = ",\"callable/" + std::to_string(runtime->callable_content_hash()) + '/';
        graphs += '[';
        for (size_t i = 0; i < invocations.size(); ++i) {
            const auto &inv = invocations[i];
            if (i != 0) graphs += ',';
            graphs += '[';
            graphs += std::to_string(inv.shell_task_id);
            graphs += prefix;
            const auto hint = hints.find(static_cast<int32_t>(inv.shell_task_id));
            if (hint == hints.end()) {
                graphs += "template/" + std::to_string(inv.template_index);
            } else {
                const auto id = hint->second.graph_id;
                Dl_info info{};
                // Generated Graph functions are private to the loaded orchestration image.
                if (hint->second.id_source == simpler::hbg::GraphIdSource::Function &&
                    dladdr(reinterpret_cast<const void *>(id), &info) && info.dli_fbase)
                    graphs += "body/" + std::to_string(id - reinterpret_cast<uintptr_t>(info.dli_fbase));
                else graphs += "id/" + std::to_string(id);
            }
            graphs += "\",";
            graphs += std::to_string(inv.template_index);
            graphs += ']';
        }
        graphs += ']';

        // One slot table per template, including control rows to preserve local IDs.
        kernel_ids += '[';
        for (size_t index = 0; index < templates.size(); ++index) {
            if (index != 0) kernel_ids += ',';
            const auto &tasks = templates[index].tasks;
            kernel_ids += '[';
            for (size_t local = 0; local < tasks.size(); ++local) {
                if (local != 0) kernel_ids += ',';
                const auto &ids = tasks[local].kernel_ids;
                kernel_ids += '[';
                for (size_t slot = 0; slot < ids.size(); ++slot) {
                    if (slot != 0) kernel_ids += ',';
                    kernel_ids += std::to_string(ids[slot]);
                }
                kernel_ids += ']';
            }
            kernel_ids += ']';
        }
        kernel_ids += ']';
    }
    std::ostringstream mapping;
    if (!invocations.empty()) {
        mapping << '[';
        for (size_t i = 0; i < invocations.size(); ++i) {
            const auto &invocation = invocations[i];
            const uint64_t body = invocation.body_base;
            const uint64_t end = body + invocation.task_count;
            if (i != 0) mapping << ',';
            mapping << '[' << body << ',' << end << ','
                    << TaskId::to_uint64(TaskId::make_sub_task(invocation.shell_task_id, 0)) << ']';
        }
        mapping << ']';
    }
    ProfileOwner owner{
        api,
        device,
        layout,
        folded_task_indices,
        inline_completed_task_indices,
        std::move(graphs),
        std::move(kernel_ids),
        mapping.str(),
        {}
    };
    if (layout.profiling_level >= 2) {
        if (calendar.header.completion_ranges)
            owner.relocated_counters = static_cast<const uint8_t *>(scheduler) + layout.counters_offset;
        std::unordered_map<uint32_t, uint32_t> completion_tasks;
        for (const auto &patch : calendar.bindings().waits)
            if (patch.kind == CalendarImage::WaitKind::COMPLETION) completion_tasks.emplace(patch.offset, patch.index);
        const auto header = calendar.load<CalendarHeader>(0);
        // The final Graph exit targets are written on device. Keep only the task
        // identities here; publication reads the counters of this invocation.
        for (uint32_t rank = 0; rank < invocations.size(); ++rank) {
            const auto g =
                calendar.load<CalendarGraphBinding>(header.patch_offset + rank * sizeof(CalendarGraphBinding));
            for (uint32_t j = 0; j < g.exit_count; ++j) {
                const auto local = calendar.load<uint32_t>(g.exits + j * sizeof(uint32_t));
                completion_tasks.emplace(g.auxiliary + j * sizeof(CalendarWait), invocations[rank].body_base + local);
            }
        }
        for (uint32_t i = 0; i < header.span_count; ++i) {
            const auto span = calendar.load<CalendarSpanRecord>(header.span_offset + i * sizeof(CalendarSpanRecord));
            const uint32_t boundary = i < header.boundary_count ? i + 1 : 0;
            for (uint32_t j = 0; j < span.exit_wait_count; ++j) {
                const auto task = completion_tasks.at(span.exit_wait_offset + j * sizeof(CalendarWait));
                owner.exit_targets[{span.exit_worker, boundary}].emplace_back(
                    task, task < layout.table_task_count ? calendar.bindings().completion.tasks.at(task).target : 0
                );
            }
        }
    }
    std::scoped_lock lock(owners_mutex);
    owners.insert_or_assign(runtime, std::move(owner));
}

bool publish_calendar_profiling(Runtime *runtime, uint64_t recording_key) {
    ProfileOwner owner{};
    {
        std::scoped_lock lock(owners_mutex);
        const auto it = owners.find(runtime);
        if (it == owners.end()) return true;
        owner = it->second;
    }
    if (owner.relocated_counters && !owner.exit_targets.empty()) {
        std::vector<PercounterCounter> counters(owner.layout.task_count);
        if (owner.api->copy_from_device(
                counters.data(), owner.relocated_counters, counters.size() * sizeof(PercounterCounter)
            ) != 0)
            return false;
        for (auto &[key, targets] : owner.exit_targets)
            for (auto &[task, target] : targets)
                target = counters.at(task).completion_notify_target;
    }
    if (owner.layout.profiling_level >= 2 && !export_timing(owner, recording_key)) return false;
    using Section = ChipSwimlaneExtensionSection;
    const auto publish = [&](Section section, const std::string &payload) {
        return owner.api->publish_chip_swimlane_extension(section, payload.data(), payload.size(), recording_key);
    };
    // Member names require both the task identity and the Graph invocation.
    if (owner.layout.profiling_level == 1 && !owner.task_id_ranges.empty() &&
        !publish(Section::CalendarTaskIdRanges, owner.task_id_ranges))
        return true;
    if (!owner.graph_instances.empty() && publish(Section::GraphInstances, owner.graph_instances))
        publish(Section::GraphKernelIds, owner.graph_kernel_ids);
    return true;
}

void release_calendar_profiling(Runtime *runtime) {
    std::scoped_lock lock(owners_mutex);
    owners.erase(runtime);
}
}  // namespace simpler::percounter
