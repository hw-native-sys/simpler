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
#include "host_build_graph/host/indirect_tensor.h"
#include "host_build_graph/runtime.h"
#include "host_build_graph/shared_memory.h"
#include "intrinsic.h"
#include "host/platform_compile_info.h"
#include "callable_entry.h"
#include "image/image_pack.h"
#include "scheduler/argument_metadata.h"
#include "scheduler/launch_arguments.h"
#include "calendar_args_dump.h"
#include "calendar_cache.h"
#include "calendar_image.h"
#include "calendar_phase_placement.h"
#include "calendar_seed.h"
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
    std::vector<std::pair<uint32_t, uint32_t>> template_by_image_offset;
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
        uint32_t template_index = UINT32_MAX;
        for (const auto &[offset, idx] : template_by_image_offset) {
            if (offset == graph_image_offset) {
                template_index = idx;
                break;
            }
        }
        if (template_index == UINT32_MAX) {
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
            template_index = static_cast<uint32_t>(out->templates.size() - 1);
            template_by_image_offset.emplace_back(graph_image_offset, template_index);
        }
        const HostGraphTemplate &tmpl = out->templates[template_index];
        TaskInput &input = (*inputs)[static_cast<size_t>(task_id)];
        input.graph_invocation = static_cast<int32_t>(out->invocations.size());
        out->invocations.push_back(GraphInvocationInput{task_id, template_index});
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
    std::vector<simpler::hbg::IndirectTensorUse> indirect_inputs;
    simpler::hbg::CalendarCostProfile calendar_costs;
    sm_layout::SegmentOffsets device_segments{};
    bool launch_image{false};
    task_image::PacketLayout packet;
    bool packet_arguments() const { return launch_image && packet.relocatable(); }
    std::map<int32_t, simpler::hbg::GraphCalendarHint> calendar_hints;
    std::vector<int32_t> phase_anchors;
    simpler::hbg::CalendarContract calendar_contract;
};

// The scheduler reads the packed task records while it binds counters.
struct CalendarTaskImage {
    std::vector<HbgImageRelocation> relocations;
    void *data{nullptr};
    uint64_t bytes{0};
    int pack(
        const HostApi &api, const HostPreparePlan &plan, const sm_layout::HeapRebase &heap, void *device_sm,
        uint64_t calendar_bytes = 0
    ) {
        if (calendar_bytes > UINT32_MAX || plan.image_bytes > UINT32_MAX - calendar_bytes)
            return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
        bytes = plan.image_bytes + calendar_bytes;
        constexpr size_t alignment = std::max<uint64_t>(CHIP_ALIGN_SIZE, SCHEDULER_STATE_ALIGNMENT);
        static_assert(DeviceArena::kDefaultBaseAlign % alignment == 0);
        if (api.acquire_run_image_staging(bytes, alignment, &data, plan.launch_image ? 1 : 0) != 0 || data == nullptr) {
            LOG_ERROR("A5 HBG: staging for a %" PRIu64 "-byte task image is unavailable", bytes);
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        if (plan.packet_arguments()) relocations.reserve(plan.packet.tensor_slots);
        const uint64_t packed = task_image::pack(
            static_cast<const char *>(plan.host_sm), plan.task_capacity, plan.bind_usage, plan.device_segments, heap,
            static_cast<char *>(data), reinterpret_cast<uint64_t>(device_sm), plan.launch_image,
            plan.packet_arguments() ? &relocations : nullptr
        );
        always_assert(packed == plan.image_bytes);
        return 0;
    }
};

struct PublishCalendarEvent {
    const char *status{nullptr};
    uint64_t plan_id{0};
    size_t rows{0};
    uint64_t key_id{0};
    const char *variant{"cold"};
};

struct PublishCalendarScratch {
    std::vector<uint8_t> inline_completed;
    std::vector<TaskInput> inputs;
    std::vector<uint64_t> sinks;
    std::vector<int32_t> folded_fanin_storage;
    std::vector<int64_t> folded;
    std::vector<CalendarPhase> phases;
    std::vector<RangeCalendarInput> range_inputs;
    std::vector<size_t> ordinary_phase_positions;
    std::vector<uint64_t> checked_graph_plans;
    std::vector<PublishCalendarEvent> calendar_events;
    std::vector<uint64_t> copy_offsets;

    // Release any plan, template and phase references before returning to the pool.
    void release_ephemeral_state() noexcept {
        range_inputs.clear();
        calendar_events.clear();
        phases.clear();
    }
};

struct PublishCalendarScratchGuard {
    PublishCalendarScratch &scratch;
    ~PublishCalendarScratchGuard() noexcept { scratch.release_ephemeral_state(); }
    PublishCalendarScratchGuard(const PublishCalendarScratchGuard &) = delete;
    PublishCalendarScratchGuard &operator=(const PublishCalendarScratchGuard &) = delete;
};

inline bool validate_outer_binding(
    const OuterCalendarPlan &plan, const std::vector<TaskInput> &inputs, const GraphPlanInput &graph, uint32_t clusters,
    uint64_t hash, size_t active
) {
    if (plan.clusters != clusters || plan.graph_slots.size() != graph.invocation_count) return false;
    for (size_t i = 0; i < graph.invocation_count; ++i)
        if (plan.graph_slots[i].shell_task_id != graph.invocations[i].shell_task_id) return false;

    for (auto id : plan.folded) {
        if (static_cast<size_t>(id) >= inputs.size() || inputs[id].inline_completed ||
            inputs[id].graph_invocation >= 0 || inputs[id].active_mask != 0)
            return false;
        if (!active) return false;
        --active;
    }
    size_t scheduled = 0;
    for (size_t p = 0; p < plan.phases.size(); ++p) {
        const auto &phase = plan.phases[p];
        if (phase.invocation >= 0) continue;
        scheduled += phase.tasks.size();
        size_t current_rows = 0;
        bool same = true;
        for (size_t t = 0; t < phase.tasks.size(); ++t) {
            const auto id = phase.task_ids[t];
            if (id >= inputs.size()) {
                same = false;
                break;
            }
            const auto &task = inputs[id];
            current_rows += static_cast<size_t>(task.block_num) * task.subtask_count;
            same &= !task.inline_completed && task.graph_invocation < 0 &&
                    task.active_mask == phase.tasks[t].active_mask && task.block_num == phase.tasks[t].block_num;
        }
        const bool single = plan.phases.size() == 1;
        if (!same || (single && active != scheduled) || current_rows != phase.execution_rows) {
            // A rejected single phase can omit new tasks from its cached ID list.
            if (single) {
                current_rows = 0;
                for (const auto &task : inputs) {
                    if (!task.inline_completed && task.graph_invocation < 0)
                        current_rows += static_cast<size_t>(task.block_num) * task.subtask_count;
                }
                current_rows -= plan.folded.size();
            }
            LOG_ERROR(
                "A5 calendar: plan dimensions mismatch: phase=%zu planned_tasks=%zu current_tasks=%zu planned_rows=%zu "
                "current_rows=%zu hash=%016" PRIx64,
                p, phase.tasks.size(), single ? active : phase.tasks.size(), phase.execution_rows, current_rows, hash
            );
            return false;
        }
    }
    return plan.task_count == inputs.size() && active == scheduled;
}

inline bool
validate_graph_binding(size_t p, const CalendarPhase &phase, const HostGraphTemplate &body, uint32_t clusters) {
    if (!phase.prepared || phase.prepared->key.clusters != clusters) return false;
    size_t rows = 0;
    bool same = phase.tasks.size() == body.tasks.size();
    for (size_t t = 0; t < body.tasks.size(); ++t) {
        const auto &task = body.tasks[t];
        if (t >= phase.tasks.size() || !phase.tasks[t].inline_completed) rows += task.subtask_total;
        same &= t < phase.tasks.size() && task.active_mask == phase.tasks[t].active_mask &&
                task.block_num == static_cast<uint32_t>(phase.tasks[t].block_num);
    }
    if (same && rows == phase.execution_rows) return true;
    LOG_ERROR(
        "A5 calendar: plan dimensions mismatch: phase=%zu planned_tasks=%zu current_tasks=%zu planned_rows=%zu "
        "current_rows=%zu",
        p, phase.tasks.size(), body.tasks.size(), phase.execution_rows, rows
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
    const bool dfx_enabled = is_calendar_dfx_enabled();

    static BoundedScratchPool<PublishCalendarScratch> publish_scratch_pool;
    BoundedScratchLease<PublishCalendarScratch> scratch_lease(publish_scratch_pool);
    auto &scratch = *scratch_lease.item;
    PublishCalendarScratchGuard scratch_guard{scratch};

    auto &inline_completed = scratch.inline_completed;
    inline_completed.assign(task_count, 0);
    for (int64_t id : inline_completed_task_ids)
        inline_completed[static_cast<size_t>(id)] = 1;

    auto &inputs = scratch.inputs;
    inputs.assign(task_count, TaskInput{});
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
    size_t active_ordinary = 0;
    uint64_t mix_task_count = 0;
    // Each Graph body contributes its executable blocks.
    uint64_t block_total = graph.body_blocks;
    uint64_t defer_rows = 0;
    for (size_t t = 0; t < task_count; ++t) {
        const int64_t task_id = static_cast<int64_t>(t);
        ChipTaskSlotState &slot = host_sm_handle.header->tasks.get_slot_state_by_task_id(task_id);
        TaskInput &input = inputs[t];
        input.inline_completed = inline_completed[t] != 0;
        if (input.graph_invocation >= 0) {
            const HostGraphTemplate &tmpl =
                graph.templates[graph.invocations[static_cast<size_t>(input.graph_invocation)].template_index];
            mix_task_count += tmpl.mix_task_count;
            defer_rows += tmpl.defer_rows;
        } else if (!input.inline_completed) {
            ++active_ordinary;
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
        input.fanin_ids = payload.fanin_count > 0 ? payload.fanin_data() : nullptr;
    }

    auto &cold_sinks = scratch.sinks;
    cold_sinks.clear();
    auto &cold_folded = scratch.folded;
    std::shared_ptr<const OuterCalendarPlan> hit_plan;
    std::shared_ptr<OuterCalendarPlan> static_outer;
    const int32_t worker_count = runtime->get_worker_count();
    const auto cluster_count = static_cast<uint32_t>(worker_count / PLATFORM_CORES_PER_BLOCKDIM);
    const GraphPlanInput graph_plan{
        graph.templates.data(), graph.templates.size(), graph.invocations.data(), graph.invocations.size()
    };
    auto &range_inputs = scratch.range_inputs;
    std::shared_ptr<OuterCalendarTraining> outer_training;
    std::shared_ptr<CalendarCache> cache;
    std::optional<uint64_t> outer_hash_opt;
    OuterCalendarEntry pending_skeleton;
    std::optional<OuterSeedBuild> outer_builder;
    std::vector<std::shared_ptr<GraphCalendarTraining>> graph_training;
    using CalendarEvent = PublishCalendarEvent;
    std::optional<CalendarEvent> outer_event;
    auto &calendar_events = scratch.calendar_events;
    const bool log_cache_events = HostLogger::get_instance().is_enabled(simpler::log::LogLevel::INFO);
    std::shared_ptr<const RangeCalendarImage> cached_calendar;
    RangeCalendarImage owned_calendar;
    if (worker_count < static_cast<int32_t>(PLATFORM_CORES_PER_BLOCKDIM) ||
        worker_count % PLATFORM_CORES_PER_BLOCKDIM != 0) {
        LOG_ERROR("A5 calendar: unsupported task graph or worker topology");
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    const bool simulated = std::strcmp(get_platform(), "a5sim") == 0;
    const auto callable_id = runtime->get_active_callable_id();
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
            const auto *reference = cache->outer_reference(outer_hash);
            if (!reference && (!can_publish_outer || inputs.empty())) return true;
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
                    pending_outer_dfx_reference, cluster_count, graph_plan, inputs, task_metadata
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
        bool outer_pure_graph_cold = false;
        uint64_t outer_plan_uid = 0;
        // Capture the generation under the first plan lookup lock. A later eviction
        // must not let this bind put a stale plan back into either image cache.
        std::optional<uint64_t> selected_generation;
        const auto &plan_resources = plan.calendar_contract;
        std::vector<std::shared_ptr<const CalendarPlan>> outer_selected_plans;
        uint32_t pending_phase_count = 0;
        if (cache) {
            const auto hash = *outer_hash_opt;
            const auto select_outer = [&]() -> int {
                const std::scoped_lock lock(cache->mutex);
                if (const auto *found = cache->outer_calendars.find_and_touch(hash); found && found->plan) {
                    hit_plan = found->plan;
                    selected_generation = cache->plan_eviction_generation;
                } else if (const auto pending = cache->outer_training.find(hash);
                           pending != cache->outer_training.end()) {
                    if (pending->second.contract.resources != plan_resources.resources) {
                        LOG_ERROR(
                            "A5 calendar: resource dependencies changed during training for hash %016" PRIx64, hash
                        );
                        return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
                    }
                    pending_phase_count = pending->second.initial_phase_count;
                    for (const auto &weak : pending->second.ordinary_seeds) {
                        auto seed = weak.lock();
                        if (!seed) return PTO_RUNTIME_ERR_INTERNAL;
                        outer_selected_plans.push_back(std::move(seed));
                    }
                } else if (!outer_builder && can_publish_outer && !inputs.empty()) {
                    outer_builder.emplace(*cache, hash);
                    return 0;
                }
                if (dfx_enabled && !validate_outer()) return PTO_RUNTIME_ERR_INTERNAL;
                return 0;
            };
            if (const int rc = select_outer()) return rc;
            if (outer_builder) {
                // Another bind may have published a static plan or registered
                // training between the lookup and acquiring this hash's lock.
                outer_builder->lock();
                if (const int rc = select_outer()) return rc;
                if (hit_plan || pending_phase_count) outer_builder.reset();
            }
        }

        if (dfx_enabled && !graph.invocations.empty() && !validate_graphs()) return PTO_RUNTIME_ERR_INTERNAL;
        if (hit_plan) {
            const auto hash = *outer_hash_opt;
            if (hit_plan->contract.resources != plan_resources.resources) {
                LOG_ERROR("A5 calendar: resource dependencies changed for outer hash %016" PRIx64, hash);
                return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
            }
            if (!validate_outer_binding(*hit_plan, inputs, graph_plan, cluster_count, hash, active_ordinary)) {
                LOG_ERROR("A5 calendar: incompatible outer shape for hash %016" PRIx64, hash);
                return PTO_RUNTIME_ERR_INTERNAL;
            }
            for (int64_t id : hit_plan->folded)
                inputs[id].inline_completed = true;

            outer_plan_uid = hit_plan->plan_uid;
            if (log_cache_events) {
                outer_event = CalendarEvent{
                    "HIT", outer_calendar_plan_id(*hit_plan), outer_calendar_ordinary_rows(*hit_plan), hash,
                    hit_plan->variant
                };
            }
        } else {
            if (!percounter_fold_dependency_tasks_flat(inputs, scratch.folded_fanin_storage, cold_folded)) {
                LOG_ERROR("A5 HBG calendar: invalid dependency-only task fanin");
                return PTO_RUNTIME_ERR_INTERNAL;
            }
            if (!bind_calendar_contract(inputs, plan_resources)) {
                LOG_ERROR("A5 calendar: invalid resource endpoint after folding");
                return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
            }
            if (!plan_outer_calendar_phases(inputs, graph_plan, &scratch.phases)) {
                LOG_ERROR("A5 calendar: unsupported task graph");
                return PTO_RUNTIME_ERR_INTERNAL;
            }
            if (!graph_plan.invocation_count && !collect_calendar_sinks(inputs, cold_sinks))
                return PTO_RUNTIME_ERR_INTERNAL;
            for (auto &phase : scratch.phases)
                phase.allow_cross_group_handoffs = !simulated;
        }
        auto &ordinary_phase_positions = scratch.ordinary_phase_positions;
        ordinary_phase_positions.clear();
        const auto &planned = hit_plan ? hit_plan->phases : scratch.phases;
        for (size_t p = 0; p < planned.size(); ++p) {
            if (planned[p].invocation < 0) ordinary_phase_positions.push_back(p);
        }
        const bool reuse_outer = !ordinary_phase_positions.empty() && pending_phase_count == planned.size() &&
                                 outer_selected_plans.size() == ordinary_phase_positions.size();
        if (pending_phase_count && !reuse_outer) {
            LOG_ERROR("A5 calendar: incompatible in-flight phases for hash %016" PRIx64, *outer_hash_opt);
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        // Transfer the backing storage before taking any phase addresses.
        // This bind keeps its owner even if another publisher wins the bucket.
        if (cache && !hit_plan && !reuse_outer && !planned.empty() &&
            (!train_outer || ordinary_phase_positions.empty())) {
            static_outer = std::make_shared<OuterCalendarPlan>();
            static_outer->clusters = cluster_count;
            static_outer->task_count = task_count;
            static_outer->folded = cold_folded;
            static_outer->sinks = cold_sinks;
            static_outer->contract = plan_resources;
            static_outer->initial_phase_count = static_outer->placed_phase_count =
                static_cast<uint32_t>(planned.size());
            static_outer->graph_slots = extract_outer_graph_slots(planned, graph_plan);
            static_outer->phases = std::move(scratch.phases);
        }
        auto &cold_phases = static_outer ? static_outer->phases : scratch.phases;
        const auto &phases = hit_plan ? hit_plan->phases : cold_phases;
        const auto publish_static_outer = [&](const std::shared_ptr<OuterCalendarPlan> &plan) {
            if (cache->outer_training.count(*outer_hash_opt) != 0 ||
                !cache->publish_outer(*outer_hash_opt, {plan, std::move(pending_outer_dfx_reference)}))
                return false;
            outer_plan_uid = plan->plan_uid;
            selected_generation = cache->plan_eviction_generation;
            return true;
        };
        if (static_outer && ordinary_phase_positions.empty()) {
            const auto &skeleton = static_outer;
            skeleton->variant = "graph_skeleton";
            if (log_cache_events)
                outer_event =
                    CalendarEvent{"MISS", outer_calendar_plan_id(*skeleton), 0, *outer_hash_opt, skeleton->variant};
            outer_pure_graph_cold = true;
            if (!train_outer) {
                const std::scoped_lock lock(cache->mutex);
                publish_static_outer(skeleton);
            } else if (feedback_enabled) {
                pending_skeleton = {skeleton, std::move(pending_outer_dfx_reference)};
            }
        }
        range_inputs.resize(phases.size());
        if (log_cache_events) calendar_events.resize(phases.size());
        for (size_t p = 0; p < phases.size(); ++p) {
            range_inputs[p].phase = &phases[p];
        }

        bool phase_build_ok = true;
        if (!ordinary_phase_positions.empty()) {
            if (!cache) {
                for (size_t idx : ordinary_phase_positions) {
                    auto initial = std::make_shared<CalendarPlan>();
                    if (!build_initial_outer_calendar(
                            phases[idx], cluster_count, plan.calendar_costs, task_count, initial.get()
                        )) {
                        phase_build_ok = false;
                        break;
                    }
                    range_inputs[idx].plan = std::move(initial);
                    range_inputs[idx].cacheable = false;
                }
            } else if (hit_plan) {
                const auto &published = hit_plan->ordinary_plans;
                if (published.size() != ordinary_phase_positions.size()) {
                    LOG_ERROR(
                        "A5 HBG calendar: outer_calendar_hash=%016" PRIx64
                        " ordinary phase count mismatch (expected %zu, got %zu)",
                        *outer_hash_opt, published.size(), ordinary_phase_positions.size()
                    );
                    return PTO_RUNTIME_ERR_INTERNAL;
                }
                for (size_t s = 0; s < ordinary_phase_positions.size(); ++s) {
                    range_inputs[ordinary_phase_positions[s]].plan = published[s];
                }
            } else {
                const uint64_t outer_hash = *outer_hash_opt;
                if (reuse_outer) {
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
                        auto &phase = phases[idx];
                        auto initial = std::make_shared<CalendarPlan>();
                        if (!build_initial_outer_calendar(
                                phase, cluster_count, plan.calendar_costs, task_count, initial.get()
                            )) {
                            phase_build_ok = false;
                            break;
                        }
                        if (!whole_calendar) {
                            if (!prepare_cached_phase(cold_phases[idx], initial, cluster_count))
                                return PTO_RUNTIME_ERR_INTERNAL;
                        } else if (!initial->prepared) {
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
                            const auto &plan = static_outer;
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
                            outer_training->folded = cold_folded;
                            outer_training->sinks = cold_sinks;
                            if (!outer_training->copy_outer_graph(inputs, plan_resources, graph_plan, phases))
                                return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
                            outer_training->reference_structure = pending_outer_dfx_reference;
                            {
                                const std::scoped_lock lock(cache->mutex);
                                const uint64_t token = cache->next_training_token++;
                                outer_training->training_token = token;
                                OuterTrainingSeed inflight;
                                inflight.contract = plan_resources;
                                inflight.token = token;
                                inflight.initial_phase_count = static_cast<uint32_t>(phases.size());
                                inflight.ordinary_seeds.reserve(seeds.size());
                                for (const auto &seed : seeds) {
                                    inflight.ordinary_seeds.push_back(seed);
                                }
                                inflight.reference_structure = std::move(pending_outer_dfx_reference);
                                if (!cache->outer_training.try_emplace(outer_hash, std::move(inflight)).second)
                                    return PTO_RUNTIME_ERR_INTERNAL;
                                outer_training->owns_training = true;
                            }
                        }
                    }
                }
            }
        }

        // A pure-Graph skeleton is published only after the bind succeeds.
        if (!pending_skeleton.plan) outer_builder.reset();

        GraphBindingChecks checked(
            scratch.checked_graph_plans, graph.templates.size(), cache ? graph.invocations.size() : 0
        );
        // Without a cross-bind cache, share a static plan only within the same recorded template.
        std::vector<std::shared_ptr<const CalendarPlan>> bind_plans(cache ? 0 : graph.templates.size());
        // The last equivalent Graph invocation supplies the timing sample.
        // Earlier invocations in the bind share its immutable seed plan.
        for (size_t p = phases.size(); phase_build_ok && p != 0; --p) {
            const auto n = p - 1;
            auto &phase = phases[n];
            if (phase.invocation < 0) continue;
            auto &entry = range_inputs[n];
            const auto &invocation = graph.invocations[phase.invocation];
            const auto &current = graph.templates[invocation.template_index];
            const auto build_body = [&]() -> std::shared_ptr<CalendarPhase> {
                auto body = std::make_shared<CalendarPhase>();
                body->invocation = phase.invocation;
                body->allow_cross_group_handoffs = !simulated;
                body->phase_exit_sync = true;
                if (!calendar_phase_detail::populate_graph_phase(current, *body)) return {};
                return body;
            };
            if (!cache) {
                entry.graph_body = build_body();
                if (!entry.graph_body) return PTO_RUNTIME_ERR_INTERNAL;
                auto &plan_for_template = bind_plans[invocation.template_index];
                entry.cacheable = false;
                if (plan_for_template) {
                    entry.plan = plan_for_template;
                    continue;
                }
                auto initial = std::make_shared<CalendarPlan>();
                if (!build_static_calendar(
                        entry.graph_body->tasks, cluster_count, {}, initial.get(), {.stable_mix_blocks = true}
                    ))
                    return PTO_RUNTIME_ERR_INTERNAL;
                plan_for_template = initial;
                entry.plan = std::move(initial);
                continue;
            }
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
            const auto select_graph = [&]() {
                const std::scoped_lock lock(cache->mutex);
                if (const auto *found = cache->graph_plans.find_and_touch(key)) {
                    entry.plan = found->plan;
                    entry.graph_body = found->body;
                    if (!selected_generation) selected_generation = cache->plan_eviction_generation;
                    if (outer_pure_graph_cold && !can_publish_outer) entry.cacheable = false;
                    record_event("HIT", found->variant);
                    return true;
                }
                const auto pending = cache->graph_training.find(key);
                if (pending == cache->graph_training.end()) return false;
                entry.plan = pending->second.plan.lock();
                if (!entry.plan) return false;
                entry.graph_body = pending->second.body;
                record_event("REUSE");
                entry.cacheable = false;
                return true;
            };
            // Only cold builders serialize. Recheck after waiting for another
            // builder, without blocking unrelated cache hits during emission.
            std::unique_lock<std::mutex> builder(cache->graph_seed_mutex, std::defer_lock);
            bool selected = select_graph();
            if (!selected) {
                builder.lock();
                selected = select_graph();
                if (selected) builder.unlock();
            }
            if (selected) {
                if (!entry.plan || !entry.graph_body ||
                    (checked.first(invocation.template_index, entry.plan->plan_uid) &&
                     !validate_graph_binding(n, *entry.graph_body, current, cluster_count)))
                    return PTO_RUNTIME_ERR_INTERNAL;
                continue;
            }
            STRACE("chip.run.bind.calendar.graph_seed");
            auto initial = std::make_shared<CalendarPlan>();
            auto body = build_body();
            if (!body ||
                !build_static_calendar(body->tasks, cluster_count, {}, initial.get(), {.stable_mix_blocks = true}) ||
                !prepare_cached_phase(*body, initial, cluster_count))
                return PTO_RUNTIME_ERR_INTERNAL;
            entry.graph_body = body;
            checked.first(invocation.template_index, initial->plan_uid);
            record_event("MISS");
            entry.plan = initial;
            if (!train_graph) {
                const std::scoped_lock lock(cache->mutex);
                // Earlier invocations of the same bucket in this bind can now hit.
                entry.cacheable = cache->publish_graph(
                    key, {initial, dfx_enabled ? graph_references.at(key.config_id) : nullptr, "cold", body}
                );
                if (!selected_generation) selected_generation = cache->plan_eviction_generation;
                continue;
            }
            if (!feedback_enabled) {
                entry.cacheable = false;
                continue;
            }
            if (graph_training.size() < phases.size()) graph_training.resize(phases.size());
            auto sample = std::make_shared<GraphCalendarTraining>();
            sample->cache = cache;
            sample->key = key;
            sample->baseline = initial;
            sample->cluster_count = cluster_count;
            sample->copy_phase(*body);
            if (dfx_enabled) sample->reference_structure = graph_references.at(key.config_id);
            const std::scoped_lock lock(cache->mutex);
            cache->graph_training.insert_or_assign(key, GraphTrainingSeed{initial, sample->reference_structure, body});
            sample->owns_training = true;
            entry.sample = true;
            graph_training[n] = std::move(sample);
        }
        STRACE("chip.run.bind.calendar.assemble");
        const SchedulerTaskMetadata *pmu_outer = api->pmu_enabled() ? task_metadata.data() : nullptr;
        const RangeCalendarLookupStatus lookup_status =
            !phase_build_ok ? RangeCalendarLookupStatus::ERROR :
            dfx_enabled     ? RangeCalendarLookupStatus::MISS :
                              lookup_cached_range_calendar(
                              range_inputs, graph_plan, static_cast<uint32_t>(task_count), cluster_count,
                              &cached_calendar, pmu_outer, cache.get(), outer_plan_uid
                          );
        if (lookup_status == RangeCalendarLookupStatus::ERROR) {
            LOG_ERROR("A5 calendar: could not plan execution ranges or completion counters");
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        if (lookup_status == RangeCalendarLookupStatus::MISS) {
            if (!build_cached_range_calendar_shared(
                    range_inputs, graph_plan, static_cast<uint32_t>(task_count), cluster_count, &cached_calendar,
                    &owned_calendar, pmu_outer, cache.get(), outer_plan_uid,
                    selected_generation ? &*selected_generation : nullptr
                )) {
                LOG_ERROR("A5 calendar: could not plan execution ranges or completion counters");
                return PTO_RUNTIME_ERR_INTERNAL;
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
    const auto calendar_header = calendar.load<CalendarRangeHeader>(0);
    const auto dump_level = static_cast<DumpArgsLevel>(runtime->dev.dump_args_level);
    // Graph assembly, deferred completions, shared predicates and instrumentation
    // write scheduler tables. Only a fully bound read-only image can live in RTS.
    const bool packet_calendar = plan.launch_image && graph.invocations.empty() && defer_rows == 0 &&
                                 api->urma.domains.empty() && calendar_header.sample_index_offset == 0 &&
                                 !calendar.has_task_timing && !api->pmu_enabled() &&
                                 runtime->dev.chip_swimlane_level == 0 && dump_level == DumpArgsLevel::OFF &&
                                 std::none_of(inputs.begin(), inputs.end(), [](const auto &input) {
                                     return input.has_predicate;
                                 });
    CalendarTaskImage image;
    if (!packet_calendar) {
        if (const int rc = image.pack(*api, plan, heap, runtime->get_gm_sm_ptr()); rc != 0) return rc;
    }
    const auto &device_segments = plan.device_segments;
    CalendarArgsDumpPlan dump{};
    if (!plan_calendar_args_dump(
            runtime, host_sm_handle, image.data, device_segments, task_metadata, graph_plan,
            GraphImageView{graph.section, graph.section_bytes}, &dump
        )) {
        LOG_ERROR("A5 HBG calendar: could not plan argument capture");
        return PTO_RUNTIME_ERR_INTERNAL;
    }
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
    const uint64_t calendar_end = calendar_offset + (packet_calendar ? 0 : calendar_header.execution_bytes);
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
    if (task_count != 0 && !plan.launch_image && image.data == nullptr) return PTO_RUNTIME_ERR_INTERNAL;
    auto &copy_offsets = scratch.copy_offsets;
    copy_offsets.assign(layout.task_count, 0);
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
        if (plan.launch_image) continue;
        const auto &payload = task_image::payload(image.data, device_segments, id);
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
    if (!build_tables(
            inputs, layout, host_base, external, graph_plan, host_profiling, hit_plan ? hit_plan->sinks : cold_sinks
        )) {
        LOG_ERROR("A5 calendar: failed to build scheduler metadata");
        return PTO_RUNTIME_ERR_INTERNAL;
    }

    auto *control = region_at<PercounterControl>(host_base, layout.control_offset);
    std::byte *host_calendar = nullptr;
    CalendarLaunch *launch = nullptr;
    if (packet_calendar) {
        const uint64_t rows = CalendarLaunch::rows_offset(control->sink_count);
        const uint64_t tail = (rows + calendar_upload + alignment - 1) & ~(alignment - 1);
        if (const int rc = image.pack(*api, plan, heap, runtime->get_gm_sm_ptr(), tail); rc != 0) return rc;
        runtime->dev.sm_image_bytes = image.bytes;
        auto *base = static_cast<std::byte *>(image.data) + plan.image_bytes;
        launch = new (base) CalendarLaunch{};
        host_calendar = base + rows;
        std::memset(base + sizeof(*launch), 0, rows - sizeof(*launch));
        std::memset(host_calendar + calendar_upload, 0, tail - rows - calendar_upload);
    } else {
        host_calendar = region_at<std::byte>(host_base, calendar_offset);
    }
    const void *uploaded_sm = image.data;
    std::memcpy(host_calendar, calendar.bytes.data(), calendar_upload);
    for (size_t id = task_count; id < copy_offsets.size(); ++id) {
        if (copy_offsets[id] == 0) continue;
        const uint32_t offset = calendar_header.patch_offset + id * sizeof(CalendarDispatchPatch) +
                                offsetof(CalendarDispatchPatch, argument_replica_base);
        const uint64_t replica_base = device_base + copy_offsets[id];
        std::memcpy(host_calendar + offset, &replica_base, sizeof(replica_base));
    }
    const auto address_space = simulated ? SchedulerCallableAddressSpace::HOST : SchedulerCallableAddressSpace::DEVICE;
    const uint64_t storage_field = reinterpret_cast<uint64_t>(runtime->get_gm_sm_ptr()) +
                                   offsetof(SharedMemoryHeader, tasks) +
                                   offsetof(SharedMemoryTaskHeader, initial_storage);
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
    const auto *arguments_base = uploaded_sm == nullptr ?
                                     nullptr :
                                     reinterpret_cast<const DispatchPayload *>(
                                         reinterpret_cast<const uint8_t *>(uploaded_sm) + device_segments.scalar_pool
                                     );
    auto *host_bytes = static_cast<uint8_t *>(host_base);
    for (size_t id = 0; id < task_count; ++id) {
        const auto &input = inputs[id];
        if (input.graph_invocation >= 0 || input.inline_completed || input.active_mask == 0) continue;
        const auto &payload = task_image::payload(uploaded_sm, device_segments, id);
        if (payload.tensor_count < 0 || payload.scalar_count < 0) return PTO_RUNTIME_ERR_INTERNAL;
        const uint32_t tensors = static_cast<uint32_t>(payload.tensor_count);
        const uint32_t scalars = static_cast<uint32_t>(payload.scalar_count);
        uint64_t arguments_address = 0;
        const DispatchPayload *arguments = nullptr;
        if (plan.packet_arguments()) {
            // The descriptor pool precedes the vectors. Both remain in this launch's image.
            const uint64_t storage = host_image + device_segments.storage;
            arguments_address = reinterpret_cast<uint64_t>(payload.scalar_data() - tensors) - storage;
            if (input.has_predicate)
                counters[id].predicate_address = reinterpret_cast<uint64_t>(&payload.predicate) - storage;
        } else if (plan.launch_image) {
            arguments_address = external.graph_storage + id * sizeof(CalendarTaskBinding);
            if (input.has_predicate)
                counters[id].predicate_address = arguments_address + offsetof(CalendarBoundArgs, predicate);
        } else {
            arguments = arguments_base + id;
            if (!image_address(arguments, sizeof(DispatchPayload), arguments_address)) return PTO_RUNTIME_ERR_INTERNAL;
            if (input.has_predicate &&
                !image_address(&payload.predicate, sizeof(payload.predicate), counters[id].predicate_address))
                return PTO_RUNTIME_ERR_INTERNAL;
        }
        uint64_t functions[PLATFORM_CORES_PER_BLOCKDIM]{};
        for (uint32_t lane = 0; lane < PLATFORM_CORES_PER_BLOCKDIM; ++lane)
            if (input.active_mask & (1U << lane)) {
                counters[id].kernel_ids[lane] = task_metadata[id].kernel_ids[lane];
                functions[lane] = scheduler_resolve_callable_entry(
                    runtime->get_function_bin_addr(task_metadata[id].kernel_ids[lane]), address_space
                );
            }
        const auto prepared = percounter_prepare_argument_metadata(
            counters[id], functions, input.active_mask, arguments_address, arguments, tensors, scalars
        );
        if (prepared != SchedulerGraphResult::OK) {
            LOG_ERROR(
                "A5 HBG calendar: invalid argument metadata task=%zu status=%u", id, static_cast<unsigned>(prepared)
            );
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        if (plan.packet_arguments() && tensors != 0) {
            const uint64_t distance = host_image + device_segments.storage + arguments_address -
                                      reinterpret_cast<uint64_t>(payload.tensor_data());
            always_assert(distance > 0 && distance <= UINT32_MAX);
            counters[id].prefetch.tensor_distance = static_cast<uint32_t>(distance);
        }
        if (copy_offsets[id] != 0) {
            const uint64_t first = copy_offsets[id];
            counters[id].argument_replica_base = device_base + first;
            const size_t copy_bytes = calendar_argument_copy_bytes(tensors);
            const auto *descriptors = payload.tensor_data();
            const auto *arg_words = arguments->args;
            uint64_t offset = first;
            for (uint32_t i = 0; i < CALENDAR_DISPATCH_REPLICAS - 1; ++i) {
                calendar_copy_arguments(
                    host_bytes + offset, device_base + offset, descriptors, arg_words, tensors, scalars
                );
                offset += copy_bytes;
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
        control->argument_base_field = plan.packet_arguments() ? storage_field : 0;
        control->calendar_sample_armed = collect_sample;
        control->calendar_sample_complete = 0;
        if (!urma_domains.empty()) {
            auto *bindings = region_at<UrmaRunBinding>(host_base, bindings_offset);
            for (size_t i = 0; i < urma_domains.size(); ++i)
                bindings[i] = urma_domains[i].binding;
            control->urma = {
                bindings_offset - layout.control_offset, static_cast<uint32_t>(urma_domains.size()),
                calendar.exclusive_urma_task_count ? URMA_RUN_BINDING_EXCLUSIVE_ROWS : 0U
            };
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
        if (notifications.owner != nullptr) runtime->retain_pending_resource(std::move(notifications.owner));
        if (launch) {
            launch->workspace_bytes = allocation_size;
            launch->async_groups_offset = layout.async_groups_offset;
            launch->async_entries_offset = layout.async_entries_offset;
            launch->sdma_guards_offset = layout.sdma_guards_offset;
            launch->argument_base_field = control->argument_base_field;
            launch->mix_task_count = control->mix_task_count;
            std::copy_n(control->max_sync_blocks, 3, launch->max_sync_blocks);
            launch->calendar_bytes = calendar_upload;
            launch->sink_count = control->sink_count;
            const auto *ids = region_at<uint64_t>(host_base, layout.sinks_offset);
            auto *sinks = reinterpret_cast<CalendarSink *>(launch + 1);
            for (uint64_t i = 0; i < control->sink_count; ++i) {
                const auto &sink = counters[ids[i]];
                sinks[i] = {sink.completion_notify_address, sink.completion_notify_target};
            }
        } else {
            runtime->add_pending_metadata(
                static_cast<std::byte *>(device_state) + calendar_offset, host_calendar, calendar_upload,
                HostPhaseKind::Count, {}
            );
        }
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
            outer_builder.reset();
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
            "A5 calendar: completion_barriers=%u has_deferred_tasks=%u exclusive_urma_tasks=%u", calendar.barrier_count,
            calendar_header.has_deferred_tasks, calendar.exclusive_urma_task_count
        );
        std::array<size_t, CALENDAR_FUSED_FANIN_MAX_PRODUCERS + 1> fusion_counts{};
        for (const auto &group : calendar.fused_fanins)
            ++fusion_counts[group.producer_count];
        LOG_INFO(
            "A5 calendar: ranges=%u phases=%zu graph_invocations=%zu counters=%u boundaries=%u fanin_slots=%u "
            "fused_fanins=%zu fused_2=%zu fused_3=%zu fused_4=%zu",
            calendar_header.range_count, range_inputs.size(), graph.invocations.size(),
            calendar_header.notify_slots_count, calendar_header.boundary_count, calendar.fanin_slot_count,
            calendar.fused_fanins.size(), fusion_counts[2], fusion_counts[3], fusion_counts[4]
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
        runtime, api, device_profiling, layout, hit_plan ? hit_plan->folded : cold_folded, inline_completed_task_ids,
        graph.invocations, calendar_hints, calendar, graph_plan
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
    if (launch) {
        runtime->dev.scheduler_bootstrap.packet_calendar_offset = plan.image_bytes;
        runtime->dev.scheduler_bootstrap.packet_requires_mix_init = layout.requires_mix_init;
    } else {
        runtime->add_pending_metadata(
            device_state, host_base, static_cast<size_t>(layout.upload_size), HostPhaseKind::Count, {}
        );
    }
    runtime->set_pending_publication(
        runtime->get_gm_sm_ptr(), image.data, image.bytes, plan.bind_usage.fanin_elems, plan.bind_usage.tensor_elems,
        plan.bind_usage.scalar_elems
    );
    if (plan.launch_image) {
        runtime->set_execution_image_binding(
            sizeof(SharedMemoryHeader), {{storage_field, device_segments.storage}}, std::move(image.relocations)
        );
    }
    return 0;
}

}  // namespace simpler::percounter
