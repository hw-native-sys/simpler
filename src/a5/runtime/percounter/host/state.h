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
// Build and publish the per-run calendar and its completion storage.

#pragma once

#include "scheduler/argument_replicas.h"

#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <set>
#include <map>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>
#include <unistd.h>

#include "common/host_api.h"
#include "runtime_status/error_codes.h"
#include "common/host_phase_kind.h"
#include "common/unified_log.h"
#include "host_log.h"
#include "host_build_graph/host/retained_prepare_plan.h"
#include "host_build_graph/runtime.h"
#include "host_build_graph/shared_memory.h"
#include "intrinsic.h"
#include "host/platform_compile_info.h"
#include "callable_entry.h"
#include "image/image_pack.h"
#include "scheduler/argument_metadata.h"
#include "calendar_args_dump.h"
#include "calendar_cache.h"
#include "calendar_image.h"
#include "calendar_phase_placement.h"
#include "graph_template.h"
#include "region_plan.h"
#include "profiling.h"
#include "scheduler/scheduler_types.h"

namespace simpler::percounter {

inline void log_unsupported(int32_t total_tasks, const char *reason, int64_t task_id) {
    LOG_ERROR(
        "A5 HBG calendar: graph of %d tasks: task id=%" PRId64 " is %s, which percounter does not run", total_tasks,
        task_id, reason
    );
}

struct CalendarGraphImage {
    const std::byte *image;
    uint32_t bytes;
    CalendarKey exact{};
    CalendarKey signature{};
};

/** The bind's Graph templates and invocations, gathered from the task table. */
struct GraphInputs {
    std::vector<HostGraphTemplate> templates;
    std::vector<CalendarGraphImage> graphs;
    std::vector<GraphInvocationInput> invocations;
    GraphLayoutInput layout{};
    uint64_t body_blocks{0};
    const std::byte *section{nullptr};
    uint32_t section_bytes{0};
};

/**
 * Build one template per Graph the GRAPH tasks name, reading the bind's
 * Graph staging block, and one invocation per GRAPH task.
 *
 * Returns the status of the first template that failed, which is MALFORMED for
 * a Graph upstream would refuse and UNSUPPORTED for a body percounter does
 * not run. `failed_task_id` is then the GRAPH task that named it.
 */
inline TemplateResult gather_graph_inputs(
    Runtime *runtime, const HostApi *api, SharedMemoryHandle &host_sm_handle, int32_t total_tasks,
    uint64_t worker_count, std::vector<TaskInput> *inputs, GraphInputs *out, int64_t *failed_task_id
) {
    // Read on the first GRAPH task: a graph without one has no staging block.
    GraphImageView view{};
    std::map<uint32_t, uint32_t> template_by_image_offset;
    for (int64_t task_id = 0; task_id < total_tasks; ++task_id) {
        ChipTaskSlotState &slot = host_sm_handle.header->tasks.get_slot_state_by_task_id(task_id);
        if (slot.task_kind != TaskKind::GRAPH) continue;
        if (!view.valid()) {
            void *staging = nullptr;
            size_t staging_bytes = 0;
            api->get_graph_staging(&staging, &staging_bytes);
            if (staging == nullptr || staging_bytes > UINT32_MAX) {
                *failed_task_id = task_id;
                return TemplateResult{TemplateStatus::MALFORMED, "the Graph staging block is unavailable", -1};
            }
            view = GraphImageView{static_cast<const std::byte *>(staging), static_cast<uint32_t>(staging_bytes)};
        }
        const uint32_t graph_image_offset = slot.to_descriptor().graph_image_offset;
        auto found = template_by_image_offset.find(graph_image_offset);
        if (found == template_by_image_offset.end()) {
            GraphImageValue recorded_graph{};
            if (!graph_image_decode_framed(view, graph_image_offset, &recorded_graph)) {
                *failed_task_id = task_id;
                return TemplateResult{TemplateStatus::MALFORMED, "the Graph framing is invalid", -1};
            }
            HostGraphTemplate tmpl{};
            const TemplateResult built = read_graph_template(view, recorded_graph, worker_count, &tmpl);
            if (built.status != TemplateStatus::OK) {
                *failed_task_id = task_id;
                return built;
            }
            for (int32_t i = 0; i < recorded_graph.graph.task_count; ++i) {
                const auto &task = tmpl.tasks[static_cast<size_t>(i)];
                *failed_task_id = task_id;
                for (uint32_t lane = 0; lane < PLATFORM_CORES_PER_BLOCKDIM; ++lane) {
                    if ((task.active_mask & (1U << lane)) != 0 &&
                        runtime->get_function_bin_addr(task.kernel_ids[lane]) == 0)
                        return TemplateResult{TemplateStatus::MALFORMED, "a body kernel is unregistered", i};
                }
            }
            out->graphs.push_back({view.section + graph_image_offset, recorded_graph.graph.total_bytes});
            out->section = view.section;
            out->section_bytes = std::max(out->section_bytes, graph_image_offset + recorded_graph.graph.total_bytes);
            out->layout.templates_bytes += sizeof(PercounterGraphTemplate);
            out->templates.push_back(std::move(tmpl));
            found = template_by_image_offset.emplace(graph_image_offset, out->templates.size() - 1).first;
        }
        const HostGraphTemplate &tmpl = out->templates[found->second];
        TaskInput &input = (*inputs)[static_cast<size_t>(task_id)];
        input.graph_invocation = static_cast<int32_t>(out->invocations.size());
        out->invocations.push_back(GraphInvocationInput{task_id, found->second});
        out->layout.body_task_count += tmpl.tasks.size();
        out->body_blocks += tmpl.executable_blocks;
    }
    out->layout.invocation_count = out->invocations.size();
    return TemplateResult{};
}

struct GraphStructureDifference {
    int64_t task;
    const char *field;
    uint64_t expected;
    uint64_t actual;
};

inline std::optional<GraphStructureDifference>
graph_structure_difference(const HostGraphTemplate &expected, const HostGraphTemplate &actual) {
    if (expected.tasks.size() != actual.tasks.size())
        return GraphStructureDifference{-1, "task_count", expected.tasks.size(), actual.tasks.size()};
    for (size_t task = 0; task < expected.tasks.size(); ++task) {
        const auto &before = expected.tasks[task];
        const auto &after = actual.tasks[task];
        const int64_t id = static_cast<int64_t>(task);
        const auto expected_begin = expected.fanin_offsets[task];
        const auto actual_begin = actual.fanin_offsets[task];
        const auto expected_count = expected.fanin_offsets[task + 1] - expected_begin;
        const auto actual_count = actual.fanin_offsets[task + 1] - actual_begin;
        const GraphStructureDifference fields[] = {
            {id, "block_num", before.block_num, after.block_num},
            {id, "active_mask", before.active_mask, after.active_mask},
            {id, "subtask_total", before.subtask_total, after.subtask_total},
            {id, "sync_start", before.sync_start, after.sync_start},
            {id, "has_predicate", before.has_predicate, after.has_predicate},
            {id, "sink", before.sink, after.sink},
            {id, "may_defer", before.may_defer, after.may_defer},
            {id, "phase_anchor", before.phase_anchor, after.phase_anchor},
            {id, "fanin_count", static_cast<uint64_t>(expected_count), static_cast<uint64_t>(actual_count)},
        };
        for (const auto &field : fields)
            if (field.expected != field.actual) return field;
        for (size_t lane = 0; lane < before.kernel_ids.size(); ++lane) {
            if ((before.active_mask & (1U << lane)) && before.kernel_ids[lane] != after.kernel_ids[lane])
                return GraphStructureDifference{
                    id, "kernel_id", static_cast<uint64_t>(before.kernel_ids[lane]),
                    static_cast<uint64_t>(after.kernel_ids[lane])
                };
        }
        for (int32_t edge = 0; edge < expected_count; ++edge) {
            const auto expected_fanin = expected.fanin_indices[expected_begin + edge];
            const auto actual_fanin = actual.fanin_indices[actual_begin + edge];
            if (expected_fanin != actual_fanin)
                return GraphStructureDifference{
                    id, "fanin", static_cast<uint64_t>(expected_fanin), static_cast<uint64_t>(actual_fanin)
                };
        }
    }
    return std::nullopt;
}

struct GraphConfigStructures {
    std::mutex mutex;
    std::unordered_map<uint64_t, HostGraphTemplate> by_config;
};

inline bool validate_graph_config_structures(
    GraphConfigStructures &structures, const GraphInputs &graph,
    const std::map<int32_t, simpler::hbg::GraphCalendarHint> &calendar_hints
) {
    std::vector<bool> checked(graph.templates.size(), false);
    std::unordered_map<uint64_t, const HostGraphTemplate *> pending;
    const std::scoped_lock lock(structures.mutex);
    for (const auto &invocation : graph.invocations) {
        const auto index = invocation.template_index;
        if (checked[index]) continue;
        checked[index] = true;
        const auto hint = calendar_hints.find(static_cast<int32_t>(invocation.shell_task_id));
        if (hint == calendar_hints.end() || hint->second.config_id == 0) {
            LOG_ERROR(
                "A5 HBG calendar: Graph shell=%" PRId64 " has no Callable Config identity", invocation.shell_task_id
            );
            return false;
        }
        const auto &identity = hint->second;
        const auto &body = graph.templates[index];
        const auto saved = structures.by_config.find(identity.config_id);
        const HostGraphTemplate *expected = nullptr;
        if (saved == structures.by_config.end()) {
            const auto [entry, inserted] = pending.try_emplace(identity.config_id, &body);
            if (inserted) continue;
            expected = entry->second;
        } else {
            expected = &saved->second;
        }
        if (const auto difference = graph_structure_difference(*expected, body)) {
            LOG_ERROR(
                "A5 HBG calendar: Graph %" PRIu64 " changed structure for the same Config (id=%" PRIu64 "): "
                "task=%" PRId64 " field=%s expected=%" PRIu64 " actual=%" PRIu64,
                identity.graph_id, identity.config_id, difference->task, difference->field, difference->expected,
                difference->actual
            );
            return false;
        }
    }
    for (const auto &[id, body] : pending)
        structures.by_config.try_emplace(id, *body);
    return true;
}

inline int checked_urma_bindings_layout(
    uint64_t calendar_end, size_t domain_count, uint64_t *bindings_offset_out, uint64_t *calendar_end_out
) {
    if (bindings_offset_out == nullptr || calendar_end_out == nullptr) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    *bindings_offset_out = 0;
    *calendar_end_out = calendar_end;
    if (domain_count == 0) return 0;
    constexpr uint64_t mask = alignof(UrmaRunBinding) - 1;
    if (calendar_end > SIZE_MAX - mask || domain_count > UINT32_MAX) return PTO_RUNTIME_ERR_INTERNAL;
    const uint64_t bindings_offset = (calendar_end + mask) & ~mask;
    if (domain_count > (SIZE_MAX - bindings_offset) / sizeof(UrmaRunBinding)) return PTO_RUNTIME_ERR_INTERNAL;
    *bindings_offset_out = bindings_offset;
    *calendar_end_out = bindings_offset + static_cast<uint64_t>(domain_count) * sizeof(UrmaRunBinding);
    return 0;
}

struct HostPreparePlan : RetainedHostPrepareState {
    sm_layout::SegmentOffsets device_segments{};
    std::map<int32_t, simpler::hbg::GraphCalendarHint> calendar_hints;
    std::vector<int32_t> phase_anchors;
};

// The scheduler reads the packed task records while it binds counters.
struct CalendarTaskImage {
    void *data{nullptr};
    uint64_t bytes{0};
    int pack(const HostApi &api, const HostPreparePlan &plan, const sm_layout::HeapRebase &heap, void *device_sm) {
        bytes = plan.image_bytes;
        constexpr size_t alignment = std::max<uint64_t>(CHIP_ALIGN_SIZE, SCHEDULER_STATE_ALIGNMENT);
        static_assert(DeviceArena::kDefaultBaseAlign % alignment == 0);
        if (api.acquire_run_image_staging(bytes, alignment, &data, 0) != 0 || data == nullptr) {
            LOG_ERROR("A5 HBG: staging for a %" PRIu64 "-byte task image is unavailable", bytes);
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        const uint64_t packed = task_image::pack(
            static_cast<const char *>(plan.host_sm), plan.task_capacity, plan.bind_usage, plan.device_segments, heap,
            static_cast<char *>(data), reinterpret_cast<uint64_t>(device_sm)
        );
        always_assert(packed == plan.image_bytes);
        return 0;
    }
};

// phase.task_ids are the global submission IDs, including gaps left by
// dependency-only tasks. The phase stores predecessor indices locally.
inline bool bind_claim_calls(
    std::istream &contract, uint64_t callable, const CalendarPhase &phase,
    const std::vector<SchedulerTaskMetadata> &metadata, SharedMemoryHandle &memory, std::vector<bool> &movable
) {
    CalendarClaimSignature graph;
    graph.word(phase.task_ids.size());
    if (!std::is_sorted(phase.task_ids.begin(), phase.task_ids.end())) return false;
    std::vector<uint32_t> parents;
    for (size_t i = 0; i < phase.task_ids.size(); ++i) {
        const auto id = phase.task_ids[i];
        const auto &m = metadata[id];
        const auto &slot = memory.header->tasks.get_slot_state_by_task_id(id);
        const auto &payload = slot.to_payload();
        graph.word(id);
        for (unsigned role = 0; role < 3; ++role) {
            graph.word((m.active_mask.raw() & (1U << role)) ? 1U + m.kernel_ids[role] : 0);
        }
        graph.word(phase.tasks[i].block_num);
        graph.word(slot.task_attrs.allow_early_resolve());
        parents.clear();
        for (int32_t p : phase.fanins[i])
            parents.push_back(phase.task_ids[p]);
        std::sort(parents.begin(), parents.end());
        parents.erase(std::unique(parents.begin(), parents.end()), parents.end());
        graph.word(parents.size());
        for (auto p : parents)
            graph.word(p);
        graph.word(payload.tensor_count);
        for (int32_t j = 0; j < payload.tensor_count; ++j) {
            const auto &t = payload.tensor_data()[j];
            for (const char *name = get_dtype_name(t.dtype); *name; ++name)
                graph.word(*name);
            graph.word(0);
            graph.word(t.ndims);
            graph.word(t.start_offset);
            for (uint32_t axis = 0; axis < t.ndims; ++axis) {
                graph.word(t.shapes[axis]);
                graph.word(t.strides[axis]);
            }
            const auto width = get_element_size(t.dtype);
            if (!width || t.start_offset > (UINT64_MAX - t.buffer.addr) / width) return false;
            const uint64_t start = t.buffer.addr + t.start_offset * width;
            const uint64_t extent = t.extent_elem();
            if (extent > (UINT64_MAX - start) / width) return false;
            graph.views.push_back({start, start + extent * width});
        }
        graph.view_starts.push_back(graph.views.size());
    }
    const auto key = graph.finish(phase.fanins);
    if (read_calendar_claim_contract(contract, callable, key, phase.task_ids.size(), movable)) return true;
    LOG_ERROR(
        "A5 calendar: invalid claim contract for callable %016" PRIx64 " graph %016" PRIx64 " (%zu calls)", callable,
        key, phase.task_ids.size()
    );
    return false;
}

// The caller has validated task shape, kernel IDs and predicate metadata.
inline int publish_calendar_state(
    Runtime *runtime, const HostApi *api, SharedMemoryHandle &host_sm_handle, const HostPreparePlan &plan,
    const std::vector<SchedulerTaskMetadata> &task_metadata, const std::vector<int64_t> &inline_completed_task_ids,
    const sm_layout::HeapRebase &heap
) {
    const auto &calendar_hints = plan.calendar_hints;
    const int32_t total_tasks = plan.total_tasks;
    if (total_tasks < 0) return PTO_RUNTIME_ERR_INTERNAL;
    const size_t task_count = static_cast<size_t>(total_tasks);
    std::vector<bool> inline_completed(task_count, false);
    for (int64_t id : inline_completed_task_ids)
        inline_completed[static_cast<size_t>(id)] = true;

    std::vector<TaskInput> inputs(task_count);
    GraphInputs graph{};
    int64_t graph_failed_task = -1;
    const TemplateResult graph_status = gather_graph_inputs(
        runtime, api, host_sm_handle, total_tasks, runtime->get_worker_count(), &inputs, &graph, &graph_failed_task
    );
    if (graph_status.status == TemplateStatus::MALFORMED) {
        LOG_ERROR(
            "A5 HBG calendar: Graph task id=%" PRId64 ": %s (body task %d)", graph_failed_task, graph_status.reason,
            graph_status.body_index
        );
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    if (graph_status.status == TemplateStatus::UNSUPPORTED) {
        // Named with its body index, as the MALFORMED case above is: the
        // reason belongs to one task of the body, and the GRAPH task id alone
        // does not say which.
        LOG_ERROR(
            "A5 HBG calendar: graph of %d tasks: Graph task id=%" PRId64
            " has %s (body task %d), which percounter does "
            "not run",
            total_tasks, graph_failed_task, graph_status.reason, graph_status.body_index
        );
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    for (int32_t id : plan.phase_anchors) {
        if (id < 0 || id >= total_tasks) return PTO_RUNTIME_ERR_INTERNAL;
        inputs[id].phase_anchor = true;
    }
    std::vector<int32_t> edges;
    std::vector<size_t> edge_begin(task_count, 0);
    uint64_t mix_task_count = 0;
    // Each Graph body contributes its executable blocks.
    uint64_t block_total = graph.body_blocks;
    uint64_t defer_rows = 0;
    for (size_t t = 0; t < task_count; ++t) {
        const int64_t task_id = static_cast<int64_t>(t);
        ChipTaskSlotState &slot = host_sm_handle.header->tasks.get_slot_state_by_task_id(task_id);
        TaskInput &input = inputs[t];
        input.inline_completed = inline_completed[t];
        if (input.graph_invocation >= 0) {
            const HostGraphTemplate &tmpl =
                graph.templates[graph.invocations[static_cast<size_t>(input.graph_invocation)].template_index];
            mix_task_count += tmpl.mix_task_count;
            defer_rows += tmpl.defer_rows;
        } else if (!input.inline_completed) {
            input.sync_start = slot.task_attrs.requires_sync_start();
            input.has_predicate = slot.task_attrs.has_predicate();
            input.may_defer = slot.may_defer;
            input.barrier_resources_available = true;
            const uint8_t active_mask = task_metadata[t].active_mask.raw();
            const TaskPlacement placement = task_placement_from_active_mask(active_mask, &input.core_type_index);
            if (placement == TaskPlacement::UNSUPPORTED) {
                log_unsupported(total_tasks, "an unsupported role mask", task_id);
                return PTO_RUNTIME_ERR_INTERNAL;
            }
            input.active_mask = slot.active_mask.raw();
            if (input.active_mask != 0) input.timing_slot = slot.task_attrs.timing_slot();
            input.block_num = slot.logical_block_num;
            input.is_mix = placement == TaskPlacement::MIX;
            input.subtask_count = __builtin_popcount(active_mask);
            if (input.may_defer && input.active_mask != 0)
                defer_rows += uint64_t{static_cast<uint32_t>(input.block_num)} * input.subtask_count;
            mix_task_count += input.is_mix;
            block_total += static_cast<uint64_t>(input.block_num);
        } else {
            ++block_total;
        }
        const TaskPayload &payload = slot.to_payload();
        input.fanin_count = payload.fanin_count;
        edge_begin[t] = edges.size();
        for (int32_t e = 0; e < payload.fanin_count; ++e)
            edges.push_back(payload.fanin_data()[e]);
    }
    for (size_t t = 0; t < task_count; ++t)
        inputs[t].fanin_ids = inputs[t].fanin_count > 0 ? edges.data() + edge_begin[t] : nullptr;

    std::vector<std::vector<int32_t>> folded_rows;
    std::vector<int64_t> folded;
    if (!percounter_fold_dependency_tasks(inputs, folded_rows, folded)) {
        LOG_ERROR("A5 HBG calendar: invalid dependency-only task fanin");
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    if (!folded.empty()) LOG_TIMING("A5 HBG calendar: folded %zu dependency-only tasks", folded.size());

    const int32_t worker_count = runtime->get_worker_count();
    const auto cluster_count = static_cast<uint32_t>(worker_count / PLATFORM_CORES_PER_BLOCKDIM);
    const GraphPlanInput graph_plan{
        graph.templates.data(), graph.templates.size(), graph.invocations.data(), graph.invocations.size()
    };
    std::vector<CalendarPhase> phases;
    std::vector<RangeCalendarInput> range_inputs;
    std::vector<std::shared_ptr<CalendarTraining>> training;
    struct CalendarEvent {
        const char *status{nullptr};
        CalendarKeyKind kind{};
        uint64_t key_id{0};
    };
    std::vector<CalendarEvent> calendar_events;
    const bool log_cache_events = HostLogger::get_instance().is_enabled(simpler::log::LogLevel::INFO);
    RangeCalendarImage calendar;
    if (worker_count < static_cast<int32_t>(PLATFORM_CORES_PER_BLOCKDIM) ||
        worker_count % PLATFORM_CORES_PER_BLOCKDIM != 0 || !plan_calendar_phases(inputs, graph_plan, &phases)) {
        LOG_ERROR("A5 calendar: unsupported task graph or worker topology");
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    std::vector<bool> movable;
    if (const char *path = std::getenv("SIMPLER_CALENDAR_CLAIM_CONTRACT");
        path && phases.size() == 1 && graph.invocations.empty()) {
        std::ifstream contract(path);
        if (!bind_claim_calls(
                contract, runtime->callable_content_hash(), phases.front(), task_metadata, host_sm_handle, movable
            )) {
            return PTO_RUNTIME_ERR_INTERNAL;
        }
    }
    const bool simulated = std::strcmp(get_platform(), "a5sim") == 0;
    for (auto &phase : phases)
        phase.allow_cross_group_handoffs = !simulated;
    const auto callable_id = runtime->get_active_callable_id();
    if (!graph.invocations.empty()) {
        auto structures = std::static_pointer_cast<GraphConfigStructures>(api->acquire_callable_host_state(
            callable_id, CallableHostStateKind::GraphConfigStructures, []() -> std::shared_ptr<void> {
                return std::make_shared<GraphConfigStructures>();
            }
        ));
        if (structures != nullptr && !validate_graph_config_structures(*structures, graph, calendar_hints))
            return PTO_RUNTIME_ERR_INTERNAL;
    }
    {
        const auto pgo_mode = api->calendar_pgo_mode();
        std::shared_ptr<CalendarCache> cache;
        if (pgo_mode != CalendarPgoMode::Disabled) {
            cache = std::static_pointer_cast<CalendarCache>(
                api->acquire_callable_host_state(callable_id, CallableHostStateKind::CalendarCache, make_calendar_cache)
            );
        }
        const bool use_ordinary_cache = cache != nullptr && pgo_mode == CalendarPgoMode::Default;
        const bool use_graph_cache = cache != nullptr && pgo_mode != CalendarPgoMode::Disabled;
        const auto *phase_group = api->calendar_phase_group();
        const bool feedback_enabled = api->calendar_feedback_mode() != CalendarFeedbackMode::Disabled;
        std::optional<uint64_t> outer_signature_id;
        if (use_ordinary_cache &&
            (phase_group != nullptr || std::any_of(phases.begin(), phases.end(), [](const auto &phase) {
                 return phase.invocation < 0;
             }))) {
            auto signature = make_calendar_key(*runtime, inputs, task_metadata);
            {
                const std::scoped_lock lock(cache->mutex);
                outer_signature_id = feedback_enabled ? cache->intern_outer_signature(std::move(signature)) :
                                                        cache->find_outer_signature(signature);
            }
            if (outer_signature_id.has_value() && (phase_group != nullptr || !graph.invocations.empty())) {
                calendar_phase_detail::use_sampled_ordinary_placement(
                    *cache, *outer_signature_id, inputs, graph_plan, cluster_count, phases, phase_group
                );
            } else if (phase_group != nullptr) {
                (void)calendar_phase_detail::exchange_phase_status(*phase_group, 0, 0, 0, false, false, 0);
            }
        } else if (phase_group != nullptr) {
            (void)calendar_phase_detail::exchange_phase_status(*phase_group, 0, 0, 0, false, false, 0);
        }
        range_inputs.resize(phases.size());
        training.resize(phases.size());
        calendar_events.resize(phases.size());
        // The last equivalent Graph invocation supplies the timing sample.
        // Earlier invocations in the bind share its immutable seed plan.
        for (size_t p = phases.size(); p != 0; --p) {
            const auto n = p - 1;
            const auto &phase = phases[n];
            auto &entry = range_inputs[n];
            entry.phase = &phase;
            if (!movable.empty()) entry.movable_tasks = &movable;
            const bool cache_phase =
                phase.invocation < 0 ? (use_ordinary_cache && outer_signature_id.has_value()) : use_graph_cache;
            if (!cache_phase) {
                auto initial = std::make_shared<CalendarPlan>();
                if (!build_static_calendar(phase.tasks, cluster_count, {}, initial.get(), {.stable_mix_blocks = true}))
                    break;
                entry.plan = std::move(initial);
                entry.cacheable = false;
                continue;
            }
            CalendarKey key;
            if (phase.invocation < 0) {
                key = make_ordinary_phase_key(*outer_signature_id, phase);
            } else {
                const auto &invocation = graph.invocations[phase.invocation];
                auto &recorded_graph = graph.graphs[invocation.template_index];
                const auto hint = calendar_hints.find(static_cast<int32_t>(invocation.shell_task_id));
                const auto calendar_hash = hint != calendar_hints.end() ? hint->second.calendar_hash : std::nullopt;
                if (calendar_hash.has_value()) {
                    if (recorded_graph.signature.empty())
                        recorded_graph.signature =
                            make_graph_calendar_signature(graph.templates[invocation.template_index], cluster_count);
                    key =
                        make_bucket_graph_calendar_key(hint->second.graph_id, *calendar_hash, recorded_graph.signature);
                } else {
                    if (recorded_graph.exact.empty()) {
                        recorded_graph.exact.resize((recorded_graph.bytes + sizeof(uint64_t) - 1) / sizeof(uint64_t));
                        std::memcpy(recorded_graph.exact.data(), recorded_graph.image, recorded_graph.bytes);
                        recorded_graph.exact.front() = 0;  // The Graph image starts with its bind-local graph_key.
                    }
                    const auto &payload =
                        host_sm_handle.header->tasks.get_slot_state_by_task_id(invocation.shell_task_id).to_payload();
                    key = {
                        static_cast<uint64_t>(CalendarKeyKind::GRAPH_ARGS), static_cast<uint64_t>(worker_count),
                        recorded_graph.exact.size(), static_cast<uint64_t>(payload.scalar_count),
                        static_cast<uint64_t>(payload.tensor_count)
                    };
                    key.insert(key.end(), recorded_graph.exact.begin(), recorded_graph.exact.end());
                    append_calendar_argument_key(
                        key, payload.scalar_count, payload.tensor_count,
                        [&](int32_t i) {
                            return payload.scalar_data()[i];
                        },
                        [&](int32_t i) -> const auto & {
                            return payload.tensor_data()[i];
                        }
                    );
                }
            }
            auto &event = calendar_events[n];
            event.kind = static_cast<CalendarKeyKind>(key.front());
            if (log_cache_events) event.key_id = calendar_key_id(key);
            std::unique_lock<std::mutex> lock(cache->mutex);
            if (const auto *found = cache->plans.find_and_touch(key); found != nullptr) {
                entry.plan = found->plan;
                event.status = "HIT";
                continue;
            }
            if (const auto pending = cache->training.find(key); pending != cache->training.end()) {
                entry.plan = pending->second.lock();
                if (entry.plan) {
                    event.status = "REUSE";
                    // Borrowed in-flight training plans may read live templates for this bind
                    // but must not write back into phase_templates or admit into range_images.
                    entry.cacheable = false;
                    continue;
                }
            }
            auto initial = std::make_shared<CalendarPlan>();
            const bool whole_calendar = range_inputs.size() == 1 && graph_plan.invocation_count == 0;
            if (!build_static_calendar(phase.tasks, cluster_count, {}, initial.get(), {.stable_mix_blocks = true}))
                break;
            if (whole_calendar) {
                using namespace range_calendar_detail;
                auto prepared = std::make_shared<PreparedOrdinaryCalendar>();
                if (!prepare_ordinary_calendar(phase, *initial, cluster_count, *prepared)) break;
                initial->prepared = std::move(prepared);
            }
            event.status = "MISS";
            entry.plan = initial;
            if (api->calendar_feedback_mode() == CalendarFeedbackMode::Disabled) {
                entry.cacheable = false;
                continue;
            }
            const auto sample = std::make_shared<CalendarTraining>();
            sample->cache = cache;
            sample->baseline = initial;
            sample->cluster_count = cluster_count;
            sample->cache_prepared_prefix = whole_calendar;
            sample->retain_costs = phase.invocation < 0 && !graph.invocations.empty();
            if (phase_group != nullptr && phase_group->size > 1 &&
                std::any_of(phase.tasks.begin(), phase.tasks.end(), calendar_sample_cohort))
                sample->sample_group = phase_group->group_id;
            sample->key = std::move(key);
            sample->copy_phase(phase);
            cache->training.insert_or_assign(sample->key, initial);
            sample->owns_training = true;
            entry.sample = true;
            training[n] = sample;
        }
        if (!build_cached_range_calendar(
                range_inputs, graph_plan, static_cast<uint32_t>(task_count), cluster_count, &calendar,
                api->pmu_enabled() ? task_metadata.data() : nullptr, cache.get()
            )) {
            LOG_ERROR("A5 calendar: could not plan execution ranges or completion counters");
            return PTO_RUNTIME_ERR_INTERNAL;
        }
    }

    // The launch packet places the Graph section before the task image.
    if (graph.section_bytes != 0) {
        uint32_t source = 0;
        uint64_t base = 0;
        if (api->publish_graph_section(graph.section, graph.section_bytes, &source, &base) != 0) {
            LOG_ERROR("A5 HBG calendar: failed to publish %u Graph Definition bytes", graph.section_bytes);
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        runtime->publish_graph_section(static_cast<GraphSectionSource>(source), base, graph.section_bytes);
    }
    const bool has_dynamic_claims = !calendar.claims.empty();
    CalendarTaskImage image;
    if (const int rc = image.pack(*api, plan, heap, runtime->get_gm_sm_ptr()); rc != 0) return rc;
    const void *uploaded_sm = image.data;
    const auto &device_segments = plan.device_segments;
    CalendarArgsDumpPlan dump{};
    const auto dump_level = static_cast<DumpArgsLevel>(runtime->dev.dump_args_level);
    if (!plan_calendar_args_dump(
            runtime, host_sm_handle, uploaded_sm, device_segments, task_metadata, graph_plan,
            GraphImageView{graph.section, graph.section_bytes}, &dump
        )) {
        LOG_ERROR("A5 HBG calendar: could not plan argument capture");
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    const auto calendar_header = calendar.load<CalendarRangeHeader>(0);
    PercounterLayout layout{};
    if (!plan_layout(
            task_count, block_total, &layout, cluster_count, mix_task_count, graph.layout, defer_rows,
            runtime->dev.chip_swimlane_level, calendar.uses_cluster_input_share,
            calendar.has_task_timing ? static_cast<uint32_t>(worker_count) : 0, calendar_header.boundary_count
        )) {
        LOG_ERROR("A5 HBG calendar: state layout overflow");
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    constexpr uint64_t alignment = 128;
    if (calendar_header.execution_bytes > SIZE_MAX - alignment ||
        layout.total_size > SIZE_MAX - alignment - calendar_header.execution_bytes)
        return PTO_RUNTIME_ERR_INTERNAL;
    const uint64_t calendar_offset = (layout.total_size + alignment - 1) & ~(alignment - 1);
    const size_t calendar_upload = calendar.bytes.size();
    const uint64_t calendar_end = calendar_offset + calendar_header.execution_bytes;
    uint64_t bindings_offset = 0;
    uint64_t bindings_end = calendar_end;
    const auto &urma_domains = api->urma.domains;
    const int bindings_rc =
        checked_urma_bindings_layout(calendar_end, urma_domains.size(), &bindings_offset, &bindings_end);
    if (bindings_rc != 0) return bindings_rc;
    uint64_t allocation_size = bindings_end;
    uint64_t dump_offset = 0;
    if (dump.layout.total_size != 0) {
        if (bindings_end > SIZE_MAX - alignment) return PTO_RUNTIME_ERR_INTERNAL;
        dump_offset = (bindings_end + alignment - 1) & ~(alignment - 1);
        if (dump.layout.total_size > SIZE_MAX - dump_offset) return PTO_RUNTIME_ERR_INTERNAL;
        allocation_size = dump_offset + dump.layout.total_size;
    }
    // Host uploads ordinary argument copies. AICPU fills Graph copies before each Graph entry boundary.
    if (allocation_size > SIZE_MAX - (alignment - 1)) return PTO_RUNTIME_ERR_INTERNAL;
    const uint64_t copies_begin = (allocation_size + alignment - 1) & ~(alignment - 1);
    allocation_size = copies_begin;
    if (task_count != 0 && uploaded_sm == nullptr) return PTO_RUNTIME_ERR_INTERNAL;
    std::vector<uint64_t> copy_offsets(layout.task_count);
    const auto reserve_copies = [&](size_t id, uint32_t tensors) {
        const size_t bytes = (CALENDAR_DISPATCH_REPLICAS - 1) * calendar_argument_copy_bytes(tensors);
        if (tensors > MAX_TENSOR_ARGS || allocation_size > SIZE_MAX - bytes) return false;
        copy_offsets[id] = allocation_size;
        allocation_size += bytes;
        return true;
    };
    for (size_t id = 0; id < task_count; ++id) {
        const auto &input = inputs[id];
        if (input.graph_invocation >= 0 || input.inline_completed || input.active_mask == 0) continue;
        const auto &payload = task_image::payload(uploaded_sm, device_segments, id);
        if ((payload.tensor_count || payload.scalar_count) && !reserve_copies(id, payload.tensor_count))
            return PTO_RUNTIME_ERR_INTERNAL;
    }
    const uint64_t ordinary_copies_end = allocation_size;
    size_t body_id = task_count;
    for (const auto &invocation : graph.invocations) {
        for (const auto &task : graph.templates[invocation.template_index].tasks) {
            if (task.active_mask && task.prefetch.argument_bytes &&
                !reserve_copies(body_id, task.prefetch.tensor_bytes / sizeof(simpler::hbg::Tensor)))
                return PTO_RUNTIME_ERR_INTERNAL;
            ++body_id;
        }
    }
    void *device_state = nullptr;
    void *host_base = nullptr;
    if (api->acquire_scheduler_state_storage(allocation_size, alignof(PercounterControl), &device_state, &host_base) !=
            0 ||
        device_state == nullptr || host_base == nullptr) {
        LOG_ERROR("A5 HBG calendar: failed to obtain %" PRIu64 " scheduler state bytes", allocation_size);
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    std::shared_ptr<void> sample_owner;
    bool collect_sample = calendar_header.sample_index_offset != 0;
    if (collect_sample && api->calendar_feedback_mode() == CalendarFeedbackMode::Background) {
        // Reserve ordinary execution capacity first so a held sample cannot
        // prevent the next same-sized run from binding.
        void *sample_device = nullptr;
        void *sample_host = nullptr;
        const int rc = api->acquire_calendar_sample_storage(
            allocation_size, alignof(PercounterControl), &sample_device, &sample_host, sample_owner
        );
        if (rc == 0 && sample_device != nullptr && sample_host != nullptr && sample_owner) {
            device_state = sample_device;
            host_base = sample_host;
        } else {
            training.clear();
            collect_sample = false;
        }
    }
    const uint64_t device_base = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(device_state));
    void *device_profiling = nullptr;
    void *host_profiling = nullptr;
    if (layout.profiling_bytes != 0 && (api->acquire_scheduler_state_storage(
                                            layout.profiling_bytes, SCHEDULER_STATE_ALIGNMENT, &device_profiling,
                                            &host_profiling, SchedulerStorageKind::Profiling
                                        ) != 0 ||
                                        device_profiling == nullptr || host_profiling == nullptr)) {
        LOG_ERROR("A5 HBG calendar: failed to obtain %" PRIu64 " profiling bytes", layout.profiling_bytes);
        return PTO_RUNTIME_ERR_INTERNAL;
    }

    SchedulerDoneNotifications notifications{};
    // The last SET slot is a run-wide lifecycle word. Keep it out of the
    // calendar slot table: lanes sample the previous generation before discovery.
    const size_t requested = static_cast<size_t>(calendar_header.notify_slots_count) + 1;
    const int lease_rc =
        api->acquire_scheduler_notifications(SchedulerNotificationPurpose::CALENDAR_COUNTER, requested, &notifications);
    if (lease_rc == SIMPLER_RUNTIME_ERR_RESOURCE_WAIT) return lease_rc;
    if (lease_rc != 0 || notifications.addresses.size() != requested || notifications.owner == nullptr ||
        a5_soc_sram_add_address(notifications.addresses.back()) == 0) {
        LOG_ERROR(
            "A5 calendar: complete SoC SRAM lease required (requested=%zu, received=%zu, status=%d)", requested,
            notifications.addresses.size(), lease_rc
        );
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    const uint64_t lifecycle_notify = notifications.addresses.back();
    notifications.addresses.pop_back();

    ExternalAddresses external{};
    external.graph_storage = reinterpret_cast<uint64_t>(runtime->get_gm_sm_ptr()) + device_segments.storage;
    external.graph_storage_count = task_count;
    external.callable_table = runtime->callable_entry_table_addr();
    external.callable_count = static_cast<uint64_t>(runtime->callable_table_len());
    if (!build_tables(inputs, layout, host_base, external, graph_plan, host_profiling)) {
        LOG_ERROR("A5 calendar: failed to build scheduler metadata");
        return PTO_RUNTIME_ERR_INTERNAL;
    }

    for (size_t id = task_count; id < copy_offsets.size(); ++id) {
        if (copy_offsets[id] == 0) continue;
        const uint32_t offset = calendar_header.patch_offset + id * sizeof(CalendarDispatchPatch);
        auto patch = calendar.load<CalendarDispatchPatch>(offset);
        patch.argument_replica_base = device_base + copy_offsets[id];
        calendar.store(offset, patch);
    }
    const auto address_space = simulated ? SchedulerCallableAddressSpace::HOST : SchedulerCallableAddressSpace::DEVICE;
    const uint64_t host_image = reinterpret_cast<uint64_t>(uploaded_sm);
    const uint64_t device_image = reinterpret_cast<uint64_t>(runtime->get_gm_sm_ptr());
    const auto image_address = [&](const void *address, uint64_t bytes, uint64_t &device_address) {
        device_address = 0;
        if (bytes == 0) return true;
        const uint64_t source = reinterpret_cast<uint64_t>(address);
        if (source < host_image || source - host_image > runtime->dev.sm_image_bytes ||
            bytes > runtime->dev.sm_image_bytes - (source - host_image) ||
            source - host_image > UINT64_MAX - device_image)
            return false;
        device_address = device_image + (source - host_image);
        return true;
    };
    auto *counters = region_at<PercounterCounter>(host_base, layout.counters_offset);
    for (size_t id = 0; id < task_count; ++id) {
        const auto &input = inputs[id];
        if (input.graph_invocation >= 0 || input.inline_completed || input.active_mask == 0) continue;
        const auto &payload = task_image::payload(uploaded_sm, device_segments, id);
        if (payload.tensor_count < 0 || payload.scalar_count < 0) return PTO_RUNTIME_ERR_INTERNAL;
        const uint32_t tensors = static_cast<uint32_t>(payload.tensor_count);
        const uint32_t scalars = static_cast<uint32_t>(payload.scalar_count);
        uint64_t arguments_address = 0;
        const auto *arguments = reinterpret_cast<const DispatchPayload *>(
            reinterpret_cast<const uint8_t *>(uploaded_sm) + device_segments.scalar_pool
        );
        if (!image_address(&arguments[id], sizeof(DispatchPayload), arguments_address)) return PTO_RUNTIME_ERR_INTERNAL;
        if (input.has_predicate &&
            !image_address(&payload.predicate, sizeof(payload.predicate), counters[id].predicate_address))
            return PTO_RUNTIME_ERR_INTERNAL;
        uint64_t functions[PLATFORM_CORES_PER_BLOCKDIM]{};
        for (uint32_t lane = 0; lane < PLATFORM_CORES_PER_BLOCKDIM; ++lane)
            if (input.active_mask & (1U << lane))
                functions[lane] = scheduler_resolve_callable_entry(
                    runtime->get_function_bin_addr(task_metadata[id].kernel_ids[lane]), address_space
                );
        const auto prepared = percounter_prepare_argument_metadata(
            counters[id], functions, input.active_mask, arguments_address, arguments[id], tensors, scalars
        );
        if (prepared != SchedulerGraphResult::OK) {
            LOG_ERROR(
                "A5 HBG calendar: invalid argument metadata task=%zu status=%u", id, static_cast<unsigned>(prepared)
            );
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        if (copy_offsets[id] != 0) {
            const auto first = copy_offsets[id];
            counters[id].argument_replica_base = device_base + first;
            for (uint32_t i = 0; i < CALENDAR_DISPATCH_REPLICAS - 1; ++i) {
                const auto offset = first + i * calendar_argument_copy_bytes(tensors);
                calendar_copy_arguments(
                    static_cast<uint8_t *>(host_base) + offset, device_base + offset, payload.tensor_data(),
                    arguments[id].args, tensors, scalars
                );
            }
        }
    }
    if (ordinary_copies_end != copies_begin) {
        runtime->add_pending_metadata(
            static_cast<uint8_t *>(device_state) + copies_begin, static_cast<uint8_t *>(host_base) + copies_begin,
            ordinary_copies_end - copies_begin, HostPhaseKind::Count, {}
        );
    }

    {
        auto *control = region_at<PercounterControl>(host_base, layout.control_offset);
        control->calendar_sample_armed = collect_sample;
        control->calendar_sample_complete = 0;
        if (!urma_domains.empty()) {
            auto *bindings = region_at<UrmaRunBinding>(host_base, bindings_offset);
            for (size_t i = 0; i < urma_domains.size(); ++i)
                bindings[i] = urma_domains[i].binding;
            control->urma = {bindings_offset - layout.control_offset, static_cast<uint32_t>(urma_domains.size()), 0};
            control->urma_drain = {};
            api->urma.report_address = device_base + layout.control_offset + offsetof(PercounterControl, urma_drain);
            api->urma.report_epoch = control->async_run_epoch;
            runtime->add_pending_metadata(
                static_cast<std::byte *>(device_state) + bindings_offset, bindings, bindings_end - bindings_offset,
                HostPhaseKind::Count, {}
            );
        }
        control->calendar_offset = calendar_offset - layout.control_offset;
        control->image_bytes = allocation_size - layout.control_offset;
        control->profiling_address = reinterpret_cast<uint64_t>(device_profiling);
        if (host_profiling != nullptr) {
            runtime->add_pending_metadata(
                device_profiling, host_profiling, layout.profiling_upload_bytes, HostPhaseKind::Count, {}
            );
        }
        if (dump_offset != 0) {
            control->args_dump_offset = dump_offset - layout.control_offset;
            auto *host_dump = region_at<std::byte>(host_base, dump_offset);
            if (!initialize_calendar_args_dump_image(host_dump, dump, dump_level)) {
                LOG_ERROR("A5 HBG calendar: could not initialize argument capture");
                return PTO_RUNTIME_ERR_INTERNAL;
            }
            runtime->add_pending_metadata(
                static_cast<std::byte *>(device_state) + dump_offset, host_dump, dump.layout.total_size,
                HostPhaseKind::Count, {}
            );
        }
        if (!bind_range_calendar(calendar, layout, host_base, notifications.addresses)) {
            LOG_ERROR("A5 calendar: failed to bind leased SoC SRAM counters");
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        if (notifications.owner != nullptr) runtime->retain_pending_resource(std::move(notifications.owner));
        auto *host_calendar = region_at<std::byte>(host_base, calendar_offset);
        std::memcpy(host_calendar, calendar.bytes.data(), calendar_upload);
        runtime->add_pending_metadata(
            static_cast<std::byte *>(device_state) + calendar_offset, host_calendar, calendar_upload,
            HostPhaseKind::Count, {}
        );
        for (size_t p = 0; log_cache_events && p < range_inputs.size(); ++p) {
            const auto &event = calendar_events[p];
            if (event.status == nullptr) continue;
            const auto &plan = *range_inputs[p].plan;
            LOG_INFO(
                "A5 calendar: %s plan=%016" PRIx64 " rows=%zu pid=%d kind=%s key=%016" PRIx64, event.status,
                calendar_plan_id(plan), plan.logical_row_by_packed.size(), getpid(), calendar_key_kind_name(event.kind),
                event.key_id
            );
        }
        LOG_TIMING(
            "A5 calendar: completion_barriers=%u has_deferred_tasks=%u", calendar.barrier_count,
            calendar_header.has_deferred_tasks
        );
        std::array<size_t, CALENDAR_FUSED_FANIN_MAX_PRODUCERS + 1> fusion_counts{};
        for (const auto &group : calendar.fused_fanins)
            ++fusion_counts[group.producer_count];
        LOG_INFO(
            "A5 calendar: ranges=%u phases=%zu graph_invocations=%zu counters=%u boundaries=%u fanin_slots=%u "
            "fused_fanins=%zu fused_2=%zu fused_3=%zu fused_4=%zu",
            calendar_header.range_count, phases.size(), graph.invocations.size(), calendar_header.notify_slots_count,
            calendar_header.boundary_count, calendar.fanin_slot_count, calendar.fused_fanins.size(), fusion_counts[2],
            fusion_counts[3], fusion_counts[4]
        );
        if (!calendar.claims.empty() && std::getenv("SIMPLER_CALENDAR_CLAIM_AUDIT")) {
            LOG_TIMING(
                "A5 dynamic calendar: callable=%016" PRIx64 " tickets=%zu", runtime->callable_content_hash(),
                calendar.claims.size()
            );
            runtime->on_pending_execution_complete([claims = std::move(calendar.claims), clusters = cluster_count,
                                                    address = device_base + calendar_offset](const HostApi &run_api) {
                size_t first = SIZE_MAX, end = 0;
                for (const auto &claim : claims) {
                    first = std::min(first, size_t{claim.offset});
                    if (claim.cohort) {
                        first = std::min(first, size_t{claim.cohort});
                        end = std::max(end, claim.cohort + sizeof(CalendarCohort));
                    }
                    end = std::max(
                        end, claim.offset + (claim.mix    ? sizeof(CalendarMixTicket) :
                                             claim.cohort ? sizeof(CalendarCohortBlock) :
                                                            sizeof(CalendarBlockClaim))
                    );
                }
                const auto bytes = end - first;
                std::vector<std::byte> data(bytes);
                if (run_api.copy_from_device(data.data(), reinterpret_cast<const void *>(address + first), bytes)) {
                    LOG_ERROR("A5 dynamic calendar: could not read claim states");
                    return;
                }
                struct RoleStats {
                    std::set<uint32_t> pooled, changed, dynamic;
                    size_t blocks{}, moved{}, invalid{};
                };
                std::array<RoleStats, 6> stats;
                for (const auto &claim : claims) {
                    if (claim.mix) {
                        CalendarMixTicket ticket;
                        std::memcpy(&ticket, data.data() + (claim.offset - first), sizeof(ticket));
                        auto &mix = stats[claim.cohort ? 5 : 2];
                        if (claim.cohort) {
                            CalendarCohort group;
                            std::memcpy(&group, data.data() + (claim.cohort - first), sizeof(group));
                            if (uint32_t(group.enrollment) == CALENDAR_COHORT_DYNAMIC && group.completed == group.width)
                                mix.dynamic.insert(claim.task);
                            else if (uint32_t(group.enrollment) != CALENDAR_COHORT_HOME || group.completed ||
                                     ticket.owner != claim.worker + uint64_t{1})
                                ++mix.invalid;
                        }
                        ++mix.blocks;
                        mix.pooled.insert(claim.task);
                        uint32_t finished = 0;
                        for (uint32_t i = 0; i < 3; ++i)
                            if (ticket.finished[i]) finished |= 1U << i;
                        if (!ticket.owner || ticket.owner > clusters || finished != ticket.mask) ++mix.invalid;
                        else if (ticket.owner - 1 != claim.worker) {
                            ++mix.moved;
                            mix.changed.insert(claim.task);
                        }
                        continue;
                    }
                    uint64_t executor;
                    std::memcpy(&executor, data.data() + (claim.offset - first), sizeof(executor));
                    auto &role = stats[(claim.cohort ? 3 : 0) + (claim.worker >= clusters)];
                    if (claim.cohort) {
                        CalendarCohort group;
                        std::memcpy(&group, data.data() + (claim.cohort - first), sizeof(group));
                        if (uint32_t(group.enrollment) == CALENDAR_COHORT_DYNAMIC && group.completed == group.width)
                            role.dynamic.insert(claim.task);
                        else if (uint32_t(group.enrollment) != CALENDAR_COHORT_HOME || group.completed ||
                                 executor != claim.worker + uint64_t{2})
                            ++role.invalid;
                    }
                    ++role.blocks;
                    role.pooled.insert(claim.task);
                    if (executor < 2 || executor - 2 >= 3 * clusters ||
                        ((executor - 2 < clusters) != (claim.worker < clusters))) {
                        ++role.invalid;
                    } else if (executor - 2 != claim.worker) {
                        ++role.moved;
                        role.changed.insert(claim.task);
                    }
                }
                for (size_t i = 0; i < stats.size(); ++i) {
                    const auto &role = stats[i];
                    if (i >= 3) {
                        if (!role.pooled.empty())
                            LOG_TIMING(
                                "A5 cohort audit: role=%s tasks=%zu dynamic_tasks=%zu blocks=%zu moved_blocks=%zu "
                                "invalid=%zu",
                                i == 3 ? "AIC" :
                                i == 4 ? "AIV" :
                                         "MIX",
                                role.pooled.size(), role.dynamic.size(), role.blocks, role.moved, role.invalid
                            );
                        continue;
                    }
                    LOG_TIMING(
                        "A5 dynamic calendar audit: role=%s tasks=%zu moved_tasks=%zu blocks=%zu "
                        "moved_blocks=%zu invalid=%zu",
                        i == 2 ? "MIX" :
                        i == 0 ? "AIC" :
                                 "AIV",
                        role.pooled.size(), role.changed.size(), role.blocks, role.moved, role.invalid
                    );
                }
            });
        }
        if (collect_sample) {
            runtime->on_pending_execution_complete(
                [sample_owner = std::move(sample_owner), training = std::move(training),
                 offsets = std::move(calendar.sample_offsets), timings_base = device_base + calendar_offset,
                 completed = device_base + layout.control_offset +
                             offsetof(PercounterControl, calendar_sample_complete)](const HostApi &run_api) {
                    uint32_t ready = 0;
                    const int rc =
                        run_api.copy_from_device(&ready, reinterpret_cast<const void *>(completed), sizeof(ready));
                    if (rc != 0) {
                        LOG_WARN("A5 calendar: sample completion readback failed: %d", rc);
                        return;
                    }
                    if (ready != 1) return;
                    for (size_t p = 0; p < training.size(); ++p) {
                        if (training[p] == nullptr) continue;
                        try {
                            training[p]->finish(run_api, reinterpret_cast<const void *>(timings_base + offsets[p]));
                        } catch (const std::exception &error) {
                            LOG_WARN("A5 calendar: could not retain schedule: %s", error.what());
                        }
                    }
                }
            );
        }
    }
    retain_profile_state(
        runtime, api, device_profiling, layout, folded, inline_completed_task_ids, graph.invocations, calendar_hints,
        calendar, graph_plan, has_dynamic_claims ? nullptr : &inputs
    );
    runtime->publish_scheduler_bootstrap(
        SCHEDULER_RUNTIME_MODE_CALENDAR, device_base + layout.control_offset, lifecycle_notify,
        device_base + layout.control_offset + offsetof(PercounterControl, rejected_exit)
    );
    const bool has_idle_tail = calendar.range_worker_end[0] < cluster_count ||
                               calendar.range_worker_end[1] < static_cast<uint32_t>(worker_count);
    if (!has_dynamic_claims && has_idle_tail && graph.invocations.empty() && (layout.profiling_level == 0 || layout.profiling_level == 2) &&
        dump_offset == 0 && !api->pmu_enabled() && !calendar.has_task_timing &&
        std::none_of(range_inputs.begin(), range_inputs.end(), [](const auto &input) {
            return input.sample;
        })) {
        // An all-empty calendar encodes zero and uses the full worker path.
        runtime->dev.scheduler_bootstrap.calendar_worker_limits =
            calendar.range_worker_end[0] | (calendar.range_worker_end[1] << 16);
    }
    if (api != nullptr) api->record_scheduler_runtime_mode(SCHEDULER_RUNTIME_MODE_CALENDAR);
    runtime->add_pending_metadata(
        device_state, host_base, static_cast<size_t>(layout.upload_size), HostPhaseKind::Count, {}
    );
    runtime->set_pending_publication(
        runtime->get_gm_sm_ptr(), image.data, image.bytes, plan.bind_usage.fanin_elems, plan.bind_usage.tensor_elems,
        plan.bind_usage.scalar_elems
    );
    return 0;
}

}  // namespace simpler::percounter
