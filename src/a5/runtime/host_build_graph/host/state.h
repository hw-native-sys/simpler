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

#include <atomic>
#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstring>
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
#include "common/strace.h"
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
#include "calendar_direct_run.h"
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

using GraphReferences = std::unordered_map<uint64_t, CalendarDfxReference>;

struct GraphConfigStructures {
    std::mutex mutex;
    GraphReferences by_config;
};

inline bool validate_graph_config_structures(
    GraphConfigStructures &structures, CalendarCache *cache, uint32_t clusters, const GraphInputs &graph,
    const std::map<int32_t, simpler::hbg::GraphCalendarHint> &hints, GraphReferences &references
) {
    std::vector<bool> checked(graph.templates.size(), false);
    const std::scoped_lock lock(structures.mutex);
    for (const auto &inv : graph.invocations) {
        const auto hint = hints.find(static_cast<int32_t>(inv.shell_task_id));
        if (hint == hints.end() || hint->second.config_id == 0) {
            LOG_ERROR(
                "A5 HBG calendar DFX: scope=graph Graph shell=%" PRId64 " has no Callable Config identity",
                inv.shell_task_id
            );
            return false;
        }
        const auto &id = hint->second;
        const GraphBucketKey key{id.config_id, id.calendar_hash};
        auto &reference = references[key.config_id];
        // Every bucket must have been recorded under DFX, even when a sibling shares its Config.
        if (cache) {
            const std::scoped_lock cache_lock(cache->mutex);
            const auto *saved = cache->graph_reference(key);
            if (saved && !*saved) {
                LOG_ERROR(
                    "A5 HBG calendar DFX: scope=graph Graph %" PRIu64 " (config_id=%" PRIu64
                    ", calendar_hash=%016" PRIx64 ") found calendar state without DFX reference structure "
                    "(created with SIMPLER_HBG_CALENDAR_DFX_ENABLE=0)",
                    id.graph_id, key.config_id, key.calendar_hash
                );
                return false;
            }
            if (saved) reference = *saved;
        }
        if (checked[inv.template_index] && reference) continue;
        checked[inv.template_index] = true;
        if (!reference) {
            const auto saved = structures.by_config.find(key.config_id);
            if (saved != structures.by_config.end()) reference = saved->second;
        }
        if (const auto diff = check_graph_structure(reference, clusters, graph.templates[inv.template_index])) {
            LOG_ERROR(
                "A5 HBG calendar DFX: scope=graph Graph %" PRIu64 " (config_id=%" PRIu64 ", calendar_hash=%016" PRIx64
                ") structure mismatch: task=%" PRId64 " field=%s expected=%" PRIu64 " actual=%" PRIu64,
                id.graph_id, key.config_id, key.calendar_hash, diff->task, diff->field, diff->expected, diff->actual
            );
            return false;
        }
    }
    for (const auto &[id, reference] : references)
        structures.by_config.try_emplace(id, reference);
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
    std::vector<TaskClusterAffinity> cluster_affinities;
    std::vector<DirectRunChainRegistration> direct_run_chains;
    std::vector<DirectRunRoleShapeV1> direct_run_role_shapes;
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
    for (const auto &aff : plan.cluster_affinities) {
        if (aff.task_id < 0 || aff.task_id >= total_tasks) {
            LOG_ERROR("A5 HBG calendar: cluster affinity task_id=%d out of range [0, %d)", aff.task_id, total_tasks);
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        auto &in = inputs[aff.task_id];
        if (in.graph_invocation >= 0) {
            LOG_ERROR("A5 HBG calendar: cluster pin/lease is not supported on Graph task_id=%d", aff.task_id);
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        if (inline_completed[aff.task_id]) {
            LOG_ERROR(
                "A5 HBG calendar: cluster pin/lease is not supported on inline-completed task_id=%d", aff.task_id
            );
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        if (aff.fixed_cluster) {
            in.fixed_cluster = true;
            in.cluster_base = aff.cluster_base;
        }
        if (aff.lease_producer >= 0) {
            if (aff.lease_producer >= aff.task_id ||
                (aff.lease_space_mask & (SIMPLER_CLUSTER_LEASE_L1 | SIMPLER_CLUSTER_LEASE_UB)) == 0 ||
                (aff.lease_space_mask & ~SIMPLER_CLUSTER_LEASE_MASK_VALID) != 0) {
                LOG_ERROR(
                    "A5 HBG calendar: invalid cluster lease task=%d producer=%d mask=0x%x", aff.task_id,
                    aff.lease_producer, static_cast<unsigned>(aff.lease_space_mask)
                );
                return PTO_RUNTIME_ERR_INTERNAL;
            }
            in.lease_producer = aff.lease_producer;
            in.lease_space_mask = aff.lease_space_mask;
        }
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
    std::shared_ptr<OuterCalendarTraining> outer_training;
    std::shared_ptr<CalendarCache> cache;
    std::optional<uint64_t> outer_hash_opt;
    OuterCalendarEntry pending_skeleton;
    std::vector<std::shared_ptr<GraphCalendarTraining>> graph_training;
    struct CalendarEvent {
        const char *status{nullptr};
        uint64_t plan_id{0};
        size_t rows{0};
        uint64_t key_id{0};
        const char *variant{"cold"};
    };
    std::optional<CalendarEvent> outer_event;
    std::vector<CalendarEvent> calendar_events;
    const bool log_cache_events = HostLogger::get_instance().is_enabled(simpler::log::LogLevel::INFO);
    std::shared_ptr<const RangeCalendarImage> cached_calendar;
    RangeCalendarImage owned_calendar;
    if (worker_count < static_cast<int32_t>(PLATFORM_CORES_PER_BLOCKDIM) ||
        worker_count % PLATFORM_CORES_PER_BLOCKDIM != 0 || !plan_calendar_phases(inputs, graph_plan, &phases)) {
        LOG_ERROR("A5 calendar: unsupported task graph or worker topology");
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    const bool simulated = std::strcmp(get_platform(), "a5sim") == 0;
    for (auto &phase : phases)
        phase.allow_cross_group_handoffs = !simulated;
    const auto callable_id = runtime->get_active_callable_id();
    const bool dfx_enabled = is_calendar_dfx_enabled();
    {
        STRACE("chip.run.bind.calendar.plan");
        const auto pgo_mode = api->calendar_pgo_mode();
        // All modes share published plans and in-flight seeds. Worker and
        // Callable opt-outs return no cache. The mode only governs misses.
        cache = std::static_pointer_cast<CalendarCache>(
            api->acquire_callable_host_state(callable_id, CallableHostStateKind::CalendarCache, make_calendar_cache)
        );
        const bool train_outer = pgo_mode == CalendarPgoMode::Default;
        const bool train_graph = pgo_mode != CalendarPgoMode::Disabled;
        const bool feedback_enabled = api->calendar_feedback_mode() != CalendarFeedbackMode::Disabled;
        const bool can_publish_outer = !train_outer || feedback_enabled;
        if (cache) {
            outer_hash_opt = api->outer_calendar_hash();
            if (!outer_hash_opt.has_value()) {
                LOG_ERROR(
                    "A5 HBG calendar: CallConfig.outer_calendar_hash must be set when outer Calendar caching is enabled"
                );
                return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
            }
        }

        CalendarDfxReference pending_outer_dfx_reference;
        GraphReferences graph_references;
        const auto validate_outer = [&] {
            const uint64_t outer_hash = *outer_hash_opt;
            const std::scoped_lock lock(cache->mutex);
            const auto *reference = cache->outer_reference(outer_hash);
            if (!reference && (!can_publish_outer || phases.empty())) return true;
            if (reference && !*reference) {
                LOG_ERROR(
                    "A5 HBG calendar DFX: scope=outer outer_calendar_hash=%016" PRIx64
                    " found calendar state without DFX reference structure (created with "
                    "SIMPLER_HBG_CALENDAR_DFX_ENABLE=0)",
                    outer_hash
                );
                return false;
            }
            if (reference) pending_outer_dfx_reference = *reference;
            if (const auto diff = check_outer_structure(
                    pending_outer_dfx_reference, cluster_count, phases, graph_plan, inputs, inline_completed,
                    task_metadata, edges, edge_begin
                )) {
                LOG_ERROR(
                    "A5 HBG calendar DFX: scope=outer outer_calendar_hash=%016" PRIx64
                    " structure mismatch: task=%" PRId64 " field=%s expected=%" PRIu64 " actual=%" PRIu64,
                    outer_hash, diff->task, diff->field, diff->expected, diff->actual
                );
                return false;
            }
            return true;
        };
        const auto validate_graphs = [&] {
            auto structures = std::static_pointer_cast<GraphConfigStructures>(api->acquire_callable_host_state(
                callable_id, CallableHostStateKind::GraphConfigStructures, []() -> std::shared_ptr<void> {
                    return std::make_shared<GraphConfigStructures>();
                }
            ));
            if (!structures) structures = std::make_shared<GraphConfigStructures>();
            return validate_graph_config_structures(
                *structures, cache.get(), cluster_count, graph, calendar_hints, graph_references
            );
        };
        const bool valid =
            !dfx_enabled || ((!cache || validate_outer()) && (graph.invocations.empty() || validate_graphs()));
        if (!valid) return PTO_RUNTIME_ERR_INTERNAL;

        // Resolve top-level outer calendar plan (including Graph phase skeleton & cross-phase placement).
        bool outer_ready_from_cache = false;
        bool outer_pure_graph_cold = false;
        uint64_t outer_plan_uid = 0;
        // Capture the generation under the first plan lookup lock. A later eviction
        // must not let this bind put a stale plan back into either image cache.
        std::optional<uint64_t> selected_generation;
        // Static plans have no completion callback. Publish the immutable seed
        // under the lookup lock, including during standalone prepare.
        const auto publish_static_outer = [&](const std::shared_ptr<OuterCalendarPlan> &plan) {
            if (cache->outer_training.count(*outer_hash_opt) != 0 ||
                !cache->publish_outer(*outer_hash_opt, {plan, std::move(pending_outer_dfx_reference)}))
                return false;
            outer_plan_uid = plan->plan_uid;
            selected_generation = cache->plan_eviction_generation;
            return true;
        };
        std::vector<std::shared_ptr<const CalendarPlan>> outer_selected_plans;
        if (cache && !phases.empty()) {
            const uint64_t outer_hash = *outer_hash_opt;
            const bool has_ordinary = std::any_of(phases.begin(), phases.end(), [](const auto &phase) {
                return phase.invocation < 0;
            });
            if (!has_ordinary) {
                const auto current_graph_slots = extract_outer_graph_slots(phases, graph_plan);
                const std::scoped_lock lock(cache->mutex);
                if (const auto *found = cache->outer_calendars.find_and_touch(outer_hash);
                    found != nullptr && found->plan != nullptr) {
                    if (found->plan->placed_phase_count != phases.size() || !found->plan->ordinary_plans.empty() ||
                        found->plan->graph_slots != current_graph_slots) {
                        LOG_ERROR(
                            "A5 HBG calendar: outer_calendar_hash=%016" PRIx64
                            " Graph phase skeleton mismatch (expected %u phases, got %zu)",
                            outer_hash, found->plan->placed_phase_count, phases.size()
                        );
                        return PTO_RUNTIME_ERR_INTERNAL;
                    }
                    if (log_cache_events) {
                        outer_event = CalendarEvent{
                            "HIT", outer_calendar_plan_id(*found->plan), 0, outer_hash, found->plan->variant
                        };
                    }
                    outer_ready_from_cache = true;
                    outer_plan_uid = found->plan->plan_uid;
                    selected_generation = cache->plan_eviction_generation;
                } else {
                    auto skeleton = std::make_shared<OuterCalendarPlan>();
                    skeleton->initial_phase_count = static_cast<uint32_t>(phases.size());
                    skeleton->placed_phase_count = static_cast<uint32_t>(phases.size());
                    skeleton->graph_slots = current_graph_slots;
                    skeleton->variant = "graph_skeleton";
                    if (log_cache_events) {
                        outer_event =
                            CalendarEvent{"MISS", outer_calendar_plan_id(*skeleton), 0, outer_hash, skeleton->variant};
                    }
                    outer_pure_graph_cold = true;
                    if (!train_outer) {
                        publish_static_outer(skeleton);
                    } else if (feedback_enabled) {
                        pending_skeleton = {std::move(skeleton), std::move(pending_outer_dfx_reference)};
                    }
                }
            } else {
                std::shared_ptr<const OuterCalendarPlan> hit_plan;
                {
                    const std::scoped_lock lock(cache->mutex);
                    if (const auto *found = cache->outer_calendars.find_and_touch(outer_hash);
                        found != nullptr && found->plan != nullptr) {
                        hit_plan = found->plan;
                        selected_generation = cache->plan_eviction_generation;
                    } else if (const auto pending = cache->outer_training.find(outer_hash);
                               pending != cache->outer_training.end() &&
                               pending->second.initial_phase_count == phases.size()) {
                        // Publication can retire the training entry as soon as this lock is released.
                        const auto &seeds = pending->second.ordinary_seeds;
                        outer_selected_plans.reserve(seeds.size());
                        for (const auto &weak_seed : seeds) {
                            auto seed = weak_seed.lock();
                            if (!seed) {
                                outer_selected_plans.clear();
                                break;
                            }
                            outer_selected_plans.push_back(std::move(seed));
                        }
                    }
                }
                if (hit_plan != nullptr) {
                    if (hit_plan->initial_phase_count != phases.size() ||
                        (!hit_plan->positions.empty() && hit_plan->positions.size() != inputs.size())) {
                        LOG_ERROR(
                            "A5 HBG calendar: outer_calendar_hash=%016" PRIx64
                            " phase skeleton mismatch (expected %u initial phases, got %zu)",
                            outer_hash, hit_plan->initial_phase_count, phases.size()
                        );
                        return PTO_RUNTIME_ERR_INTERNAL;
                    }
                    calendar_phase_detail::apply_ordinary_placement(inputs, hit_plan->positions, phases);
                    if (phases.size() != hit_plan->placed_phase_count ||
                        hit_plan->graph_slots != extract_outer_graph_slots(phases, graph_plan)) {
                        LOG_ERROR(
                            "A5 HBG calendar: outer_calendar_hash=%016" PRIx64
                            " placed phase skeleton mismatch (expected %u placed phases, got %zu)",
                            outer_hash, hit_plan->placed_phase_count, phases.size()
                        );
                        return PTO_RUNTIME_ERR_INTERNAL;
                    }
                    outer_selected_plans = hit_plan->ordinary_plans;
                    outer_ready_from_cache = true;
                    outer_plan_uid = hit_plan->plan_uid;
                    if (log_cache_events) {
                        outer_event = CalendarEvent{
                            "HIT", outer_calendar_plan_id(*hit_plan), outer_calendar_ordinary_rows(*hit_plan),
                            outer_hash, hit_plan->variant
                        };
                    }
                }
            }
        }

        std::vector<size_t> ordinary_phase_positions;
        for (size_t p = 0; p < phases.size(); ++p) {
            if (phases[p].invocation < 0) ordinary_phase_positions.push_back(p);
        }

        range_inputs.resize(phases.size());
        graph_training.resize(phases.size());
        if (log_cache_events) calendar_events.resize(phases.size());
        for (size_t p = 0; p < phases.size(); ++p) {
            range_inputs[p].phase = &phases[p];
        }

        bool phase_build_ok = true;
        if (!ordinary_phase_positions.empty()) {
            if (!cache) {
                for (size_t idx : ordinary_phase_positions) {
                    auto initial = std::make_shared<CalendarPlan>();
                    if (!build_static_calendar(
                            phases[idx].tasks, cluster_count, {}, initial.get(), {.stable_mix_blocks = true}
                        )) {
                        phase_build_ok = false;
                        break;
                    }
                    range_inputs[idx].plan = std::move(initial);
                    range_inputs[idx].cacheable = false;
                }
            } else if (outer_ready_from_cache) {
                if (outer_selected_plans.size() != ordinary_phase_positions.size()) {
                    LOG_ERROR(
                        "A5 HBG calendar: outer_calendar_hash=%016" PRIx64
                        " ordinary phase count mismatch (expected %zu, got %zu)",
                        *outer_hash_opt, outer_selected_plans.size(), ordinary_phase_positions.size()
                    );
                    return PTO_RUNTIME_ERR_INTERNAL;
                }
                for (size_t s = 0; s < ordinary_phase_positions.size(); ++s) {
                    range_inputs[ordinary_phase_positions[s]].plan = outer_selected_plans[s];
                }
            } else {
                const uint64_t outer_hash = *outer_hash_opt;
                if (outer_selected_plans.size() == ordinary_phase_positions.size()) {
                    uint64_t seed_id = 0;
                    size_t seed_rows = 0;
                    for (size_t s = 0; s < ordinary_phase_positions.size(); ++s) {
                        auto &entry = range_inputs[ordinary_phase_positions[s]];
                        entry.plan = std::move(outer_selected_plans[s]);
                        entry.cacheable = false;
                        if (log_cache_events) {
                            const uint64_t pid = calendar_plan_id(*entry.plan);
                            seed_id = s == 0 ? pid : graph_hash_bytes(seed_id, &pid, sizeof(pid));
                            seed_rows += entry.plan->logical_row_by_packed.size();
                        }
                    }
                    if (log_cache_events) {
                        outer_event = CalendarEvent{"REUSE", seed_id, seed_rows, outer_hash};
                    }
                } else {
                    STRACE("chip.run.bind.calendar.outer_seed");
                    const bool whole_calendar = phases.size() == 1 && graph_plan.invocation_count == 0;
                    std::vector<std::shared_ptr<const CalendarPlan>> seeds;
                    seeds.reserve(ordinary_phase_positions.size());
                    uint64_t seed_id = 0;
                    size_t seed_rows = 0;
                    for (size_t s = 0; s < ordinary_phase_positions.size(); ++s) {
                        const size_t idx = ordinary_phase_positions[s];
                        const auto &phase = phases[idx];
                        auto initial = std::make_shared<CalendarPlan>();
                        if (!build_static_calendar(
                                phase.tasks, cluster_count, {}, initial.get(), {.stable_mix_blocks = true}
                            )) {
                            phase_build_ok = false;
                            break;
                        }
                        if (whole_calendar) {
                            using namespace range_calendar_detail;
                            auto prepared = std::make_shared<PreparedOrdinaryCalendar>();
                            if (!prepare_ordinary_calendar(phase, *initial, cluster_count, *prepared)) {
                                phase_build_ok = false;
                                break;
                            }
                            initial->prepared = std::move(prepared);
                        }
                        if (log_cache_events && train_outer) {
                            const uint64_t pid = calendar_plan_id(*initial);
                            seed_id = s == 0 ? pid : graph_hash_bytes(seed_id, &pid, sizeof(pid));
                            seed_rows += initial->logical_row_by_packed.size();
                        }
                        range_inputs[idx].plan = initial;
                        range_inputs[idx].cacheable = can_publish_outer;
                        range_inputs[idx].sample = train_outer && feedback_enabled;
                        seeds.push_back(std::move(initial));
                    }
                    if (phase_build_ok) {
                        if (log_cache_events && train_outer) {
                            outer_event = CalendarEvent{"MISS", seed_id, seed_rows, outer_hash};
                        }
                        if (!train_outer) {
                            auto plan = std::make_shared<OuterCalendarPlan>();
                            plan->initial_phase_count = plan->placed_phase_count = static_cast<uint32_t>(phases.size());
                            plan->graph_slots = extract_outer_graph_slots(phases, graph_plan);
                            plan->ordinary_plans = std::move(seeds);
                            if (log_cache_events) {
                                outer_event = CalendarEvent{
                                    "MISS", outer_calendar_plan_id(*plan), outer_calendar_ordinary_rows(*plan),
                                    outer_hash
                                };
                            }
                            const std::scoped_lock lock(cache->mutex);
                            if (!publish_static_outer(plan)) {
                                // A concurrent bind won this bucket. Never retain templates for our private seeds.
                                for (size_t idx : ordinary_phase_positions)
                                    range_inputs[idx].cacheable = false;
                            }
                        } else if (feedback_enabled) {
                            outer_training = std::make_shared<OuterCalendarTraining>();
                            outer_training->cache = cache;
                            outer_training->outer_hash = outer_hash;
                            outer_training->cluster_count = cluster_count;
                            outer_training->whole_calendar = whole_calendar;
                            outer_training->baselines = seeds;
                            outer_training->copy_outer_graph(inputs, graph_plan, phases);
                            outer_training->reference_structure = pending_outer_dfx_reference;
                            {
                                const std::scoped_lock lock(cache->mutex);
                                const uint64_t token = cache->next_training_token++;
                                outer_training->training_token = token;
                                OuterTrainingSeed inflight;
                                inflight.token = token;
                                inflight.initial_phase_count = static_cast<uint32_t>(phases.size());
                                inflight.ordinary_seeds.reserve(seeds.size());
                                for (const auto &seed : seeds) {
                                    inflight.ordinary_seeds.push_back(seed);
                                }
                                inflight.reference_structure = std::move(pending_outer_dfx_reference);
                                cache->outer_training.insert_or_assign(outer_hash, std::move(inflight));
                                outer_training->owns_training = true;
                            }
                        }
                    }
                }
            }
        }

        // The last equivalent Graph invocation supplies the timing sample.
        // Earlier invocations in the bind share its immutable seed plan.
        for (size_t p = phases.size(); phase_build_ok && p != 0; --p) {
            const auto n = p - 1;
            const auto &phase = phases[n];
            if (phase.invocation < 0) continue;
            auto &entry = range_inputs[n];
            if (!cache) {
                auto initial = std::make_shared<CalendarPlan>();
                if (!build_static_calendar(phase.tasks, cluster_count, {}, initial.get(), {.stable_mix_blocks = true}))
                    break;
                entry.plan = std::move(initial);
                entry.cacheable = false;
                continue;
            }
            const auto &invocation = graph.invocations[phase.invocation];
            const auto hint = calendar_hints.find(static_cast<int32_t>(invocation.shell_task_id));
            if (hint == calendar_hints.end() || hint->second.config_id == 0) {
                LOG_ERROR(
                    "A5 HBG calendar: Graph shell=%" PRId64 " is missing Callable Config or calendar_hash metadata",
                    invocation.shell_task_id
                );
                return PTO_RUNTIME_ERR_INTERNAL;
            }
            const GraphBucketKey key{hint->second.config_id, hint->second.calendar_hash};
            const auto record_event = [&](const char *status, const char *variant = "cold") {
                if (log_cache_events) calendar_events[n] = {status, 0, 0, graph_bucket_log_id(key), variant};
            };
            std::unique_lock<std::mutex> lock(cache->mutex);
            if (const auto *found = cache->graph_plans.find_and_touch(key); found != nullptr) {
                entry.plan = found->plan;
                if (!selected_generation) selected_generation = cache->plan_eviction_generation;
                if (outer_pure_graph_cold && !can_publish_outer) entry.cacheable = false;
                record_event("HIT", found->variant);
                continue;
            }
            if (const auto pending = cache->graph_training.find(key); pending != cache->graph_training.end()) {
                entry.plan = pending->second.plan.lock();
                if (entry.plan) {
                    record_event("REUSE");
                    entry.cacheable = false;
                    continue;
                }
            }
            STRACE("chip.run.bind.calendar.graph_seed");
            auto initial = std::make_shared<CalendarPlan>();
            if (!build_static_calendar(phase.tasks, cluster_count, {}, initial.get(), {.stable_mix_blocks = true}))
                break;
            record_event("MISS");
            entry.plan = initial;
            if (!train_graph) {
                // Earlier invocations of the same bucket in this bind can now hit.
                entry.cacheable =
                    cache->publish_graph(key, {initial, dfx_enabled ? graph_references.at(key.config_id) : nullptr});
                if (!selected_generation) selected_generation = cache->plan_eviction_generation;
                continue;
            }
            if (!feedback_enabled) {
                entry.cacheable = false;
                continue;
            }
            const auto sample = std::make_shared<GraphCalendarTraining>();
            sample->cache = cache;
            sample->key = key;
            sample->baseline = initial;
            sample->cluster_count = cluster_count;
            sample->copy_phase(phase);
            if (dfx_enabled) sample->reference_structure = graph_references.at(key.config_id);
            cache->graph_training.insert_or_assign(key, GraphTrainingSeed{initial, sample->reference_structure});
            sample->owns_training = true;
            entry.sample = true;
            graph_training[n] = sample;
        }
        STRACE("chip.run.bind.calendar.assemble");
        if (!build_cached_range_calendar_shared(
                range_inputs, graph_plan, static_cast<uint32_t>(task_count), cluster_count, &cached_calendar,
                &owned_calendar, api->pmu_enabled() ? task_metadata.data() : nullptr, cache.get(), outer_plan_uid,
                selected_generation ? &*selected_generation : nullptr
            )) {
            LOG_ERROR("A5 calendar: could not plan execution ranges or completion counters");
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        if (!plan.direct_run_chains.empty() && graph.invocations.empty() && range_inputs.size() == 1 &&
            range_inputs[0].plan != nullptr && !range_inputs[0].sample) {
            if (cached_calendar) {
                owned_calendar = *cached_calendar;
                cached_calendar.reset();
            }
            const auto &dp_phase = *range_inputs[0].phase;
            const auto &dp_plan = *range_inputs[0].plan;
            const auto pre_hdr = owned_calendar.load<CalendarRangeHeader>(0);
            std::vector<CalendarDirectRegistrationInput> dp_regs;
            dp_regs.reserve(plan.direct_run_chains.size());
            std::unordered_map<uint32_t, std::string> role_shapes_by_fid;
            for (const auto &sh : plan.direct_run_role_shapes) {
                role_shapes_by_fid[sh.entry_func_id] = sh.json;
            }
            for (const auto &reg : plan.direct_run_chains) {
                CalendarDirectRegistrationInput item{reg.entry_func_id, reg.role, reg.run_flags, reg.task_ids, {}};
                auto sit = role_shapes_by_fid.find(reg.entry_func_id);
                if (sit != role_shapes_by_fid.end()) item.role_shape_json = sit->second;
                dp_regs.push_back(std::move(item));
            }
            CalendarDirectDerivedSet derived;
            CalendarDirectBuildResult dp_built{};
            const bool can_attach_inline = pre_hdr.source_bytes == pre_hdr.execution_bytes;
            const bool derived_ok =
                can_attach_inline && derive_calendar_direct_chains_from_image(
                                         owned_calendar, dp_phase, dp_plan, cluster_count, dp_regs, derived
                                     );
            std::vector<uint64_t> placeholder_sram(derived.sram_notify_slots.size(), 0);
            if (derived_ok &&
                build_calendar_direct_side_table(
                    dp_phase, dp_plan, cluster_count, derived.entries, placeholder_sram, derived.candidates, 0xA5C1ULL,
                    dp_built
                ) &&
                dp_built.accepted_chains > 0 && !dp_built.side_table_bytes.empty()) {
                const size_t aligned_off = (owned_calendar.bytes.size() + 15U) & ~size_t{15U};
                owned_calendar.bytes.resize(aligned_off + dp_built.side_table_bytes.size(), std::byte{0});
                std::memcpy(
                    owned_calendar.bytes.data() + aligned_off, dp_built.side_table_bytes.data(),
                    dp_built.side_table_bytes.size()
                );
                auto hdr = owned_calendar.load<CalendarRangeHeader>(0);
                hdr.direct_side_table_offset = static_cast<uint32_t>(aligned_off);
                hdr.direct_side_table_bytes = static_cast<uint32_t>(dp_built.side_table_bytes.size());
                hdr.direct_side_table_version = CALENDAR_DIRECT_ABI_VERSION;
                hdr.direct_side_table_generation = 0;
                // For graph-free calendars, aicpu/graph_prepare.h requires source_bytes == execution_bytes.
                hdr.source_bytes = static_cast<uint32_t>(owned_calendar.bytes.size());
                hdr.execution_bytes = hdr.source_bytes;
                owned_calendar.store(0, hdr);
                owned_calendar.direct_entry_func_ids = std::move(derived.entry_func_ids);
                owned_calendar.direct_sram_notify_slots = std::move(derived.sram_notify_slots);
                owned_calendar.direct_phase_global_tasks.clear();
                owned_calendar.direct_phase_global_tasks.reserve(dp_built.arg_slot_local_tasks.size());
                for (uint32_t ltid : dp_built.arg_slot_local_tasks) {
                    owned_calendar.direct_phase_global_tasks.push_back(dp_phase.task_ids[ltid]);
                }
                owned_calendar.direct_phase_arg_replicas = std::move(dp_built.arg_slot_replicas);
                owned_calendar.direct_accepted_chains = dp_built.accepted_chains;
                owned_calendar.direct_fallback_chains = dp_built.fallback_chains + derived.rejected_registrations;
                owned_calendar.direct_covered_rows = dp_built.covered_rows;
                owned_calendar.direct_interior_edges = derived.interior_edges;
            } else {
                LOG_INFO(
                    "A5 calendar direct-run: pre-start fallback (registered=%zu rejected_regs=%u cands=%zu "
                    "accepted=%u fallback=%u)",
                    plan.direct_run_chains.size(), derived.rejected_registrations, derived.candidates.size(),
                    dp_built.accepted_chains, dp_built.fallback_chains
                );
            }
        }
    }

    const RangeCalendarImage &calendar = cached_calendar ? *cached_calendar : owned_calendar;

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
            outer_training.reset();
            graph_training.clear();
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

    auto *host_calendar = region_at<std::byte>(host_base, calendar_offset);
    std::memcpy(host_calendar, calendar.bytes.data(), calendar_upload);
    for (size_t id = task_count; id < copy_offsets.size(); ++id) {
        if (copy_offsets[id] == 0) continue;
        const uint32_t offset = calendar_header.patch_offset + id * sizeof(CalendarDispatchPatch);
        CalendarDispatchPatch patch{};
        std::memcpy(&patch, host_calendar + offset, sizeof(patch));
        patch.argument_replica_base = device_base + copy_offsets[id];
        std::memcpy(host_calendar + offset, &patch, sizeof(patch));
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
            if (input.active_mask & (1U << lane)) {
                counters[id].kernel_ids[lane] = task_metadata[id].kernel_ids[lane];
                functions[lane] = scheduler_resolve_callable_entry(
                    runtime->get_function_bin_addr(task_metadata[id].kernel_ids[lane]), address_space
                );
            }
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
            control->urma_report_address = api->urma.report_address();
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
        if (!bind_range_calendar_to_buffer(
                calendar, layout, host_base, host_calendar, calendar_upload, notifications.addresses
            )) {
            LOG_ERROR("A5 calendar: failed to bind leased SoC SRAM counters");
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        if (calendar_header.direct_side_table_offset != 0) {
            const uint32_t side_off = calendar_header.direct_side_table_offset;
            const uint32_t side_bytes = calendar_header.direct_side_table_bytes;
            bool entries_ok = side_bytes >= sizeof(CalendarDirectSideTableHeader) &&
                              uint64_t{side_off} + uint64_t{side_bytes} <= calendar_upload &&
                              !calendar.direct_entry_func_ids.empty();
            std::vector<uint8_t> side_buf;
            if (entries_ok) {
                side_buf.resize(side_bytes);
                std::memcpy(side_buf.data(), host_calendar + side_off, side_bytes);
            }
            std::vector<uint64_t> bound_entries(calendar.direct_entry_func_ids.size(), 0);
            for (size_t ei = 0; entries_ok && ei < calendar.direct_entry_func_ids.size(); ++ei) {
                const uint64_t raw_addr = runtime->get_function_bin_addr(calendar.direct_entry_func_ids[ei]);
                bound_entries[ei] = raw_addr != 0 ? scheduler_resolve_callable_entry(raw_addr, address_space) : 0;
                if (bound_entries[ei] == 0) entries_ok = false;
            }
            const auto *bound_counters = region_at<const PercounterCounter>(host_base, layout.counters_offset);
            std::vector<uint64_t> bound_args(calendar.direct_phase_global_tasks.size(), 0);
            for (size_t pi = 0; entries_ok && pi < calendar.direct_phase_global_tasks.size(); ++pi) {
                const uint32_t gtid = calendar.direct_phase_global_tasks[pi];
                if (gtid < task_count) {
                    const auto &counter = bound_counters[gtid];
                    const uint32_t replica =
                        pi < calendar.direct_phase_arg_replicas.size() ? calendar.direct_phase_arg_replicas[pi] : 0U;
                    if (replica > 0 && counter.argument_replica_base != 0) {
                        const auto prefetch = counter.prefetch;
                        bound_args[pi] =
                            counter.argument_replica_base + prefetch.tensor_bytes +
                            (replica - 1U) *
                                calendar_argument_copy_bytes(prefetch.tensor_bytes / sizeof(simpler::hbg::Tensor));
                    } else {
                        bound_args[pi] = counter.arguments_address;
                    }
                }
                if (bound_args[pi] == 0) entries_ok = false;
            }
            std::vector<uint64_t> bound_sram(calendar.direct_sram_notify_slots.size(), 0);
            for (size_t si = 0; entries_ok && si < calendar.direct_sram_notify_slots.size(); ++si) {
                const uint32_t notif_idx = calendar.direct_sram_notify_slots[si];
                if (notif_idx >= notifications.addresses.size() || notifications.addresses[notif_idx] == 0) {
                    entries_ok = false;
                    break;
                }
                bound_sram[si] = notifications.addresses[notif_idx];
            }
            static std::atomic<uint32_t> next_direct_generation{1};
            uint32_t active_gen = next_direct_generation.fetch_add(1, std::memory_order_relaxed);
            if (active_gen == 0) active_gen = next_direct_generation.fetch_add(1, std::memory_order_relaxed);
            if (entries_ok && bind_calendar_direct_side_table(
                                  side_buf, cluster_count, bound_entries, 0, bound_args, bound_sram, active_gen
                              )) {
                std::memcpy(host_calendar + side_off, side_buf.data(), side_bytes);
                CalendarRangeHeader hdr_bound{};
                std::memcpy(&hdr_bound, host_calendar, sizeof(hdr_bound));
                hdr_bound.direct_side_table_generation = active_gen;
                std::memcpy(host_calendar, &hdr_bound, sizeof(hdr_bound));
                static std::atomic_flag traced_first_binding = ATOMIC_FLAG_INIT;
                const char *trace_bind = std::getenv("SIMPLER_DIRECT_RUN_TRACE_BIND");
                if (trace_bind != nullptr && std::strcmp(trace_bind, "1") == 0 &&
                    !traced_first_binding.test_and_set(std::memory_order_relaxed)) {
                    const auto &trace_hdr = *reinterpret_cast<const CalendarDirectSideTableHeader *>(side_buf.data());
                    const auto *trace_runs =
                        reinterpret_cast<const CalendarDirectRun *>(side_buf.data() + trace_hdr.run_table_off);
                    const auto *trace_entries =
                        reinterpret_cast<const CalendarDirectEntry *>(side_buf.data() + trace_hdr.entry_table_off);
                    for (uint32_t j = 0; j < trace_hdr.run_count; ++j) {
                        const auto &trace_run = trace_runs[j];
                        const auto &trace_lease =
                            *reinterpret_cast<const CalendarDirectLease *>(side_buf.data() + trace_run.lease_off);
                        const auto *trace_phases =
                            reinterpret_cast<const CalendarDirectPhase *>(side_buf.data() + trace_run.phase_off);
                        for (uint32_t k = 0; k < trace_run.count; ++k) {
                            const auto &trace_phase = trace_phases[k];
                            LOG_INFO(
                                "A5 direct-run gen=%u span=%u entry=%u worker=%u phase=%u task=%u block=%u width=%u "
                                "pre=%u post=%u",
                                active_gen, j, trace_entries[trace_run.entry_id].kernel_id, trace_lease.worker, k,
                                trace_phase.task_id, trace_phase.block, trace_phase.width, trace_phase.pre_edge_count,
                                trace_phase.post_edge_count
                            );
                            if (trace_run.edge_off == 0) continue;
                            const auto *trace_edges =
                                reinterpret_cast<const CalendarDirectEdge *>(side_buf.data() + trace_run.edge_off);
                            const uint32_t edge_count =
                                uint32_t{trace_phase.pre_edge_count} + trace_phase.post_edge_count;
                            for (uint32_t e = 0; e < edge_count; ++e) {
                                const auto &edge = trace_edges[trace_phase.edge_begin + e];
                                LOG_INFO(
                                    "A5 direct-run span=%u phase=%u edge=%u direction=%u kind=%u event=%u target=%u "
                                    "operand=%#llx",
                                    j, k, e, edge.direction, edge.kind, edge.event_id, edge.target_value,
                                    static_cast<unsigned long long>(edge.addr_or_offset)
                                );
                            }
                        }
                    }
                }
                LOG_INFO(
                    "A5 calendar direct-run: bound accepted=%u fallback=%u covered_rows=%u interior_edges=%u "
                    "sram_slots=%zu side_bytes=%u gen=%u",
                    calendar.direct_accepted_chains, calendar.direct_fallback_chains, calendar.direct_covered_rows,
                    calendar.direct_interior_edges, bound_sram.size(), side_bytes, active_gen
                );
            } else {
                CalendarRangeHeader hdr_fb{};
                std::memcpy(&hdr_fb, host_calendar, sizeof(hdr_fb));
                hdr_fb.direct_side_table_offset = 0;
                hdr_fb.direct_side_table_bytes = 0;
                hdr_fb.direct_side_table_version = 0;
                hdr_fb.direct_side_table_generation = 0;
                std::memcpy(host_calendar, &hdr_fb, sizeof(hdr_fb));
                LOG_INFO("A5 calendar direct-run: bind failed -> pre-start fallback to original rows");
            }
        }
        if (notifications.owner != nullptr) runtime->retain_pending_resource(std::move(notifications.owner));
        runtime->add_pending_metadata(
            static_cast<std::byte *>(device_state) + calendar_offset, host_calendar, calendar_upload,
            HostPhaseKind::Count, {}
        );
        if (outer_event.has_value()) {
            LOG_INFO(
                "A5 calendar: %s plan=%016" PRIx64 " rows=%zu pid=%d kind=outer key=%016" PRIx64 " variant=%s",
                outer_event->status, outer_event->plan_id, outer_event->rows, getpid(), outer_event->key_id,
                outer_event->variant
            );
        }
        for (size_t p = 0; p < calendar_events.size(); ++p) {
            const auto &event = calendar_events[p];
            if (event.status == nullptr) continue;
            const auto &selected = *range_inputs[p].plan;
            LOG_INFO(
                "A5 calendar: %s plan=%016" PRIx64 " rows=%zu pid=%d kind=graph_bucket key=%016" PRIx64 " variant=%s",
                event.status, calendar_plan_id(selected), selected.logical_row_by_packed.size(), getpid(), event.key_id,
                event.variant
            );
        }
        if (pending_skeleton.plan) {
            bool inserted;
            {
                const std::scoped_lock lock(cache->mutex);
                inserted = cache->publish_outer(*outer_hash_opt, pending_skeleton);
            }
            if (inserted && log_cache_events) {
                LOG_INFO(
                    "A5 calendar: STORE plan=%016" PRIx64
                    " rows=0 changed=0 pid=%d base_cycles=0 selected_cycles=0 deferred_rows=0 "
                    "variant=graph_skeleton training_us=0 kind=outer key=%016" PRIx64,
                    outer_calendar_plan_id(*pending_skeleton.plan), getpid(), *outer_hash_opt
                );
            }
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
        if (collect_sample) {
            always_assert(!cached_calendar);
            runtime->on_pending_execution_complete(
                [sample_owner = std::move(sample_owner), outer_training = std::move(outer_training),
                 graph_training = std::move(graph_training), offsets = std::move(owned_calendar.sample_offsets),
                 timings_base = device_base + calendar_offset,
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
                    if (outer_training != nullptr) {
                        try {
                            std::vector<const void *> outer_timings;
                            outer_timings.reserve(outer_training->ordinary_phase_indices.size());
                            for (size_t idx : outer_training->ordinary_phase_indices) {
                                outer_timings.push_back(reinterpret_cast<const void *>(timings_base + offsets[idx]));
                            }
                            outer_training->finish(run_api, outer_timings);
                        } catch (const std::exception &error) {
                            LOG_WARN("A5 calendar: could not retain outer schedule: %s", error.what());
                        }
                    }
                    for (size_t p = 0; p < graph_training.size(); ++p) {
                        if (graph_training[p] == nullptr) continue;
                        try {
                            graph_training[p]->finish(
                                run_api, reinterpret_cast<const void *>(timings_base + offsets[p])
                            );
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
        calendar, graph_plan
    );
    runtime->publish_scheduler_bootstrap(
        SCHEDULER_CALENDAR_BOOTSTRAP_PROTOCOL, device_base + layout.control_offset, lifecycle_notify,
        device_base + layout.control_offset + offsetof(PercounterControl, rejected_exit)
    );
    const bool has_idle_tail = calendar.range_worker_end[0] < cluster_count ||
                               calendar.range_worker_end[1] < static_cast<uint32_t>(worker_count);
    if (has_idle_tail && graph.invocations.empty() && (layout.profiling_level == 0 || layout.profiling_level == 2) &&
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
