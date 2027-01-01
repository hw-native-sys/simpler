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
#include <functional>
#include <map>
#include <memory_resource>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>
#include <unistd.h>

#include "common/host_api.h"
#include "runtime_status/error_codes.h"
#include "utils/device_reset_error.h"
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
#include "host/runtime_image_storage.h"
#include "host_build_graph/host/callable_entry.h"
#include "image/image_pack.h"
#include "scheduler/argument_metadata.h"
#include "scheduler/launch_arguments.h"
#include "host_build_graph/host/calendar_args_dump.h"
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

// Pin a single version for the entire bind. The scheduler validates the
// real submission against it while the task slots are already in hand.
struct OuterCalendarLookup {
    const bool dfx = is_calendar_dfx_enabled();
    std::shared_ptr<CalendarCache> cache;
    uint64_t hash{};
    std::shared_ptr<const OuterCalendarPlan> plan;
    CalendarDfxReference reference;
    const char *status = "MISS";
    size_t ordinary_rows{};
    uint64_t argument_bytes{};
    bool shapes_valid{true};
    std::optional<OuterSeedBuild> builder;

    int acquire(const HostApi &api, int32_t callable_id, std::optional<uint64_t> key) {
        cache = std::static_pointer_cast<CalendarCache>(
            api.acquire_callable_host_state(callable_id, CallableHostStateKind::CalendarCache, make_calendar_cache)
        );
        if (cache && !key) {
            LOG_ERROR(
                "A5 HBG calendar: rt_set_outer_calendar_hash must be called when outer Calendar caching is enabled"
            );
            return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
        }
        hash = key.value_or(0);
        return 0;
    }

    void select() {
        if (!cache) return;
        const auto lookup = [&] {
            const std::scoped_lock lock(cache->mutex);
            if (const auto *hit = cache->outer_calendars.find_and_touch(hash)) {
                plan = hit->plan;
                reference = hit->reference_structure;
                status = "HIT";
                return;
            }
            if (const auto it = cache->outer_training.find(hash); it != cache->outer_training.end()) {
                plan = it->second.plan.lock();
                if (plan) {
                    reference = it->second.reference_structure;
                    status = "REUSE";
                    return;
                }
            }
            if (!builder) builder.emplace(*cache, hash);
        };
        lookup();
        if (!builder) return;
        // Wait outside the cache lock. A competing bind may have installed a
        // static plan or a training seed before we acquired this hash.
        builder->lock();
        lookup();
        if (plan) builder.reset();
    }

    void check_task(size_t id, const ChipTaskSlotState &slot, uint32_t rows) {
        ordinary_rows += rows;
        if (!plan || !shapes_valid) return;
        const auto &shapes = plan->tasks.shapes;
        if (id >= shapes.size()) {
            shapes_valid = false;
            return;
        }
        const auto &shape = shapes[id];
        shapes_valid = shape.rows == rows && shape.mask == slot.active_mask.raw() &&
                       shape.sync_start == slot.task_attrs.requires_sync_start() &&
                       shape.has_predicate == slot.task_attrs.has_predicate() && shape.may_defer == slot.may_defer &&
                       (!shape.mask || shape.timing_slot == slot.task_attrs.timing_slot());
    }
};

using GraphContracts = std::unordered_map<uint64_t, simpler::hbg::CalendarContract>;

// The object table belongs to the current registration. A cached schedule
// supplies task placement only, including on a hit after re-registration.
inline uint64_t resolve_kernel_entry(const Runtime &runtime, int32_t kernel_id, SchedulerCallableAddressSpace space) {
    return scheduler_resolve_callable_entry(runtime.get_function_bin_addr(kernel_id), space);
}

/** The bind's Graph templates and invocations, gathered from the task table. */
struct GraphInputs {
    std::vector<HostGraphTemplate> &templates;
    std::vector<GraphInvocationInput> &invocations;
    GraphLayoutInput layout{};
    uint64_t body_blocks{}, mix_tasks{}, defer_rows{};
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
    const HostApi *api, SharedMemoryHandle &host_sm_handle, const std::vector<int32_t> &shells, uint64_t worker_count,
    bool dfx_enabled, const GraphContracts &contracts, GraphInputs *out, int64_t *failed_task_id
) {
    // Read on the first GRAPH task: a graph without one has no staging block.
    GraphImageView view{};
    std::unordered_map<uint32_t, uint32_t> template_by_image_offset;
    out->invocations.reserve(shells.size());
    for (const auto task_id : shells) {
        const auto &slot = host_sm_handle.header->tasks.get_slot_state_by_task_id(task_id);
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
        const auto [pos, inserted] =
            template_by_image_offset.try_emplace(graph_image_offset, static_cast<uint32_t>(out->templates.size()));
        const uint32_t template_index = pos->second;
        if (inserted) {
            GraphImageValue recorded_graph{};
            if (!graph_image_decode_framed(view, graph_image_offset, &recorded_graph)) {
                *failed_task_id = task_id;
                return TemplateResult{TemplateStatus::MALFORMED, "the Graph framing is invalid", -1};
            }
            auto &tmpl = out->templates.emplace_back();
            const auto built = dfx_enabled ? read_graph_template(view, recorded_graph, worker_count, &tmpl) :
                                             read_graph_tasks(view, recorded_graph, worker_count, &tmpl);
            if (built.status != TemplateStatus::OK) {
                *failed_task_id = task_id;
                return built;
            }
            const auto contract = contracts.find(recorded_graph.graph.graph_key);
            if (contract != contracts.end()) tmpl.contract = contract->second;
            tmpl.template_offset = out->layout.templates_bytes;
            out->section = view.section;
            out->section_bytes = std::max(out->section_bytes, graph_image_offset + recorded_graph.graph.total_bytes);
            out->layout.templates_bytes += sizeof(PercounterGraphTemplate) + tmpl.entry_count * sizeof(uint64_t);
        }
        const HostGraphTemplate &tmpl = out->templates[template_index];
        out->invocations.push_back(GraphInvocationInput{task_id, template_index});
        out->body_blocks += tmpl.executable_blocks;
        out->mix_tasks += tmpl.mix_task_count;
        out->defer_rows += tmpl.defer_rows;
    }
    out->layout.invocation_count = out->invocations.size();
    return TemplateResult{};
}

using GraphReferences = std::unordered_map<uint64_t, CalendarDfxReference>;

struct GraphConfigStructures {
    std::mutex mutex;
    GraphReferences by_config;
};

// The selected version and its reference are pinned by the same cache lookup.
// A sibling bucket with the same Config cannot supply a missing reference.
inline bool validate_graph_bucket_reference(
    const simpler::hbg::GraphCalendarHint &id, const CalendarDfxReference &selected,
    const CalendarDfxReference &expected
) {
    if (!selected) {
        LOG_ERROR(
            "A5 HBG calendar DFX: scope=graph Graph %" PRIu64 " (config_id=%" PRIu64 ", calendar_hash=%016" PRIx64
            ") found calendar state without DFX reference structure "
            "(created with SIMPLER_HBG_CALENDAR_DFX_ENABLE=0)",
            id.graph_id, id.config_id, id.calendar_hash
        );
        return false;
    }
    if (expected && selected != expected && *selected != *expected) {
        LOG_ERROR(
            "A5 HBG calendar DFX: scope=graph Graph %" PRIu64 " (config_id=%" PRIu64 ", calendar_hash=%016" PRIx64
            ") structure mismatch between selected bucket and Config",
            id.graph_id, id.config_id, id.calendar_hash
        );
        return false;
    }
    return true;
}

inline int graph_resource_mismatch(int64_t shell, const GraphBucketKey &key) {
    LOG_ERROR(
        "A5 calendar: resource dependencies changed for Graph shell=%" PRId64 " config_id=%" PRIu64 " hash=%016" PRIx64,
        shell, key.config_id, key.calendar_hash
    );
    return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
}

inline int validate_graph_config_structures(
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
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        const auto &id = hint->second;
        const GraphBucketKey key{id.config_id, id.calendar_hash};
        auto &reference = references[key.config_id];
        if (checked[inv.template_index] && reference) continue;
        checked[inv.template_index] = true;
        if (!reference) {
            const auto saved = structures.by_config.find(key.config_id);
            if (saved != structures.by_config.end()) reference = saved->second;
        }
        // Recover a retained reference before accepting a new Config structure.
        if (!reference && cache) {
            const std::scoped_lock cache_lock(cache->mutex);
            if (const auto *saved = cache->graph_reference(key)) {
                if (!validate_graph_bucket_reference(id, *saved, reference)) return PTO_RUNTIME_ERR_INTERNAL;
                reference = *saved;
            }
        }
        if (const auto diff = check_graph_structure(reference, clusters, graph.templates[inv.template_index])) {
            LOG_ERROR(
                "A5 HBG calendar DFX: scope=graph Graph %" PRIu64 " (config_id=%" PRIu64 ", calendar_hash=%016" PRIx64
                ") structure mismatch: task=%" PRId64 " field=%s expected=%" PRIu64 " actual=%" PRIu64,
                id.graph_id, key.config_id, key.calendar_hash, diff->task, diff->field, diff->expected, diff->actual
            );
            if (diff->resource) return graph_resource_mismatch(inv.shell_task_id, key);
            return PTO_RUNTIME_ERR_INTERNAL;
        }
    }
    for (const auto &[id, reference] : references)
        structures.by_config.try_emplace(id, reference);
    return 0;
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
    std::optional<uint64_t> outer_calendar_hash;
    simpler::hbg::CalendarCostProfile calendar_costs;
    simpler::hbg::CalendarContract calendar_contract;
    GraphContracts graph_contracts;
    bool launch_image{false};
    task_image::PacketLayout packet;
    bool packet_arguments() const { return launch_image && packet.relocatable(); }
    std::map<int32_t, simpler::hbg::GraphCalendarHint> calendar_hints;
    std::vector<int32_t> phase_anchors;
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
            static_cast<const char *>(plan.host_sm), plan.task_capacity, plan.bind_usage, plan.packet, heap,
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
    enum class GraphPlanState : uint8_t { Published, Training, Unpublished };
    struct Choice {
        GraphCalendarEntry entry;
        uint32_t first_span{};
        GraphPlanState state{GraphPlanState::Published};
    };
    // One lease per bind. Drop plan references on every return (including
    // errors), but keep the buffers and hash nodes for the next lease.
    std::pmr::unsynchronized_pool_resource choice_storage;
    std::pmr::unordered_map<GraphBucketKey, Choice, GraphBucketKeyHash> choices{&choice_storage};
    std::vector<HostGraphTemplate> graph_templates;
    std::vector<GraphInvocationInput> graph_invocations;
    std::vector<CalendarSelection> selected;
    CalendarUpload upload;
    CalendarImage calendar;
    std::vector<bool> inline_completed;
    std::vector<TaskInput> inputs;
    std::vector<int32_t> edges;
    std::vector<size_t> edge_begin;
    std::vector<uint32_t> fanin_seen;
    uint32_t fanin_seen_base{};
    std::vector<int32_t> folded_fanin_storage;
    std::vector<int64_t> folded;
    std::vector<PublishCalendarEvent> calendar_events;

    void release_ephemeral_state() noexcept {
        choices.clear();
        graph_templates.clear();
        graph_invocations.clear();
        inputs.clear();
        selected.clear();
        CalendarUpload next_upload;
        next_upload.spans.swap(upload.spans);
        next_upload.lanes.swap(upload.lanes);
        next_upload.spans.clear();
        next_upload.lanes.clear();
        upload = std::move(next_upload);
        CalendarImage next_image;
        next_image.instances.swap(calendar.instances);
        calendar = std::move(next_image);
        calendar_events.clear();
        if (edges.capacity()) std::vector<int32_t>().swap(edges);
        if (edge_begin.capacity()) std::vector<size_t>().swap(edge_begin);
    }
};

struct PublishCalendarScratchGuard {
    PublishCalendarScratch &scratch;
    ~PublishCalendarScratchGuard() noexcept { scratch.release_ephemeral_state(); }
    PublishCalendarScratchGuard(const PublishCalendarScratchGuard &) = delete;
    PublishCalendarScratchGuard &operator=(const PublishCalendarScratchGuard &) = delete;
};

// Only the private Host snapshot and these immutable mappings survive execution.
struct CalendarTraining {
    std::shared_ptr<OuterCalendarTraining> outer;
    std::vector<std::shared_ptr<GraphCalendarTraining>> graphs;
    std::vector<uint32_t> offsets;
    uint32_t bytes{};

    void operator()(const void *sample) const {
        if (!sample || static_cast<const CalendarSampleHeader *>(sample)->complete != 1) return;
        const auto records = [&](size_t index, const CalendarPlan &plan) -> CalendarTimingView {
            const size_t count = plan.logical_row_by_packed.size();
            if (index >= offsets.size() || count > UINT32_MAX ||
                !calendar_sample_span(offsets[index], static_cast<uint32_t>(count), bytes))
                return {};
            const auto *start = static_cast<const uint8_t *>(sample) + offsets[index];
            return {reinterpret_cast<const CalendarTiming *>(start), count};
        };
        if (outer) {
            try {
                std::vector<CalendarTimingView> phases;
                phases.reserve(outer->baselines.size());
                for (size_t i = 0; i < outer->baselines.size(); ++i) {
                    phases.push_back(records(outer->ordinary_phase_indices.at(i), *outer->baselines[i]));
                }
                outer->finish(phases);
            } catch (const std::exception &error) {
                LOG_WARN("A5 calendar: could not retain outer schedule: %s", error.what());
            }
        }
        for (size_t p = 0; p < graphs.size(); ++p) {
            if (!graphs[p]) continue;
            try {
                graphs[p]->finish(records(p, *graphs[p]->baseline));
            } catch (const std::exception &error) {
                LOG_WARN("A5 calendar: could not retain schedule: %s", error.what());
            }
        }
    }
};

// The caller has validated task shape, kernel IDs and predicate metadata.
inline int publish_calendar_state(
    Runtime *runtime, const HostApi *api, SharedMemoryHandle &host_sm_handle, const HostPreparePlan &plan,
    const std::vector<SchedulerTaskMetadata> &task_metadata, const std::vector<int64_t> &inline_completed_task_ids,
    const std::vector<int32_t> &shells, OuterCalendarLookup &lookup, const sm_layout::HeapRebase &heap
) {
    const auto &calendar_hints = plan.calendar_hints;
    const int32_t total_tasks = plan.total_tasks;
    if (total_tasks < 0) return PTO_RUNTIME_ERR_INTERNAL;
    const size_t task_count = static_cast<size_t>(total_tasks);
    const bool dfx_enabled = lookup.dfx;

    static BoundedScratchPool<PublishCalendarScratch> publish_scratch_pool;
    BoundedScratchLease<PublishCalendarScratch> scratch_lease(publish_scratch_pool);
    auto &scratch = *scratch_lease.item;
    PublishCalendarScratchGuard scratch_guard{scratch};

    const bool empty = inline_completed_task_ids.size() == task_count;
    const size_t ordinary_tasks = task_count - inline_completed_task_ids.size() - shells.size();
    const auto &cache = lookup.cache;
    const uint64_t outer_hash = lookup.hash;
    const char *outer_status = lookup.status;
    auto &reference = lookup.reference;
    auto &outer = lookup.plan;
    if (outer && outer->contract.resources != plan.calendar_contract.resources) {
        LOG_ERROR("A5 calendar: resource dependencies changed for outer hash %016" PRIx64, outer_hash);
        return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    }
    auto &inputs = scratch.inputs;
    GraphInputs graph{scratch.graph_templates, scratch.graph_invocations};
    int64_t graph_failed_task = -1;
    const bool simulated = std::strcmp(get_platform(), "a5sim") == 0;
    const auto address_space = simulated ? SchedulerCallableAddressSpace::HOST : SchedulerCallableAddressSpace::DEVICE;
    const TemplateResult graph_status = gather_graph_inputs(
        api, host_sm_handle, shells, runtime->get_worker_count(), dfx_enabled, plan.graph_contracts, &graph,
        &graph_failed_task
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
    auto &folded = scratch.folded;
    const int32_t worker_count = runtime->get_worker_count();
    if (worker_count < static_cast<int32_t>(PLATFORM_CORES_PER_BLOCKDIM) ||
        worker_count % PLATFORM_CORES_PER_BLOCKDIM != 0)
        return PTO_RUNTIME_ERR_INTERNAL;
    const auto cluster_count = static_cast<uint32_t>(worker_count / PLATFORM_CORES_PER_BLOCKDIM);
    const GraphPlanInput graph_plan{
        graph.templates.data(), graph.templates.size(), graph.invocations.data(), graph.invocations.size()
    };
    const auto callable_id = runtime->get_active_callable_id();
    CalendarTraining training;
    auto &outer_training = training.outer;
    auto &graph_training = training.graphs;
    void *sample_device = nullptr;
    std::shared_ptr<void> sample_owner;
    using CalendarEvent = PublishCalendarEvent;
    std::optional<CalendarEvent> outer_event;
    bool stored_slots = false;
    auto &calendar_events = scratch.calendar_events;
    const bool log_cache_events = HostLogger::get_instance().is_enabled(simpler::log::LogLevel::INFO);
    auto &selected = scratch.selected;
    auto &calendar = scratch.calendar;
    auto &upload = scratch.upload;
    auto &choices = scratch.choices;
    {
        STRACE_DETAIL("chip.run.bind.calendar.plan");
        const auto pgo_mode = api->calendar_pgo_mode();
        const bool train_outer = pgo_mode == CalendarPgoMode::Default;
        const bool train_graph = pgo_mode != CalendarPgoMode::Disabled;
        const bool feedback_enabled = api->calendar_feedback_mode() != CalendarFeedbackMode::Disabled;
        bool mapping_valid = !outer || (outer->source.ordinary && outer->task_count == task_count &&
                                        outer->source.workers == static_cast<uint32_t>(worker_count) &&
                                        outer->graph_slots.size() == graph.invocations.size());
        auto &inline_completed = scratch.inline_completed;
        auto &edges = scratch.edges;
        auto &edge_begin = scratch.edge_begin;
        std::vector<uint32_t> changed_fanins;
        OuterTaskLayout ordinary;
        if (!outer || dfx_enabled) {
            CalendarPlanningObserver::record_outer_input_build();
            inputs.assign(task_count, TaskInput{});
            for (size_t rank = 0; rank < shells.size(); ++rank)
                inputs[shells[rank]].graph_invocation = rank;
            for (int32_t id : plan.phase_anchors) {
                if (id < 0 || id >= total_tasks) return PTO_RUNTIME_ERR_INTERNAL;
                inputs[id].phase_anchor = true;
            }
            for (const auto id : inline_completed_task_ids)
                inputs[id].inline_completed = true;
            if (!outer) {
                ordinary.blocks = inline_completed_task_ids.size();
                if (ordinary_tasks) ordinary.shapes.resize(task_count);
                ordinary.kernel_tasks.reserve(ordinary_tasks);
            }
            if (dfx_enabled) {
                inline_completed.assign(task_count, false);
                for (const auto id : inline_completed_task_ids)
                    inline_completed[id] = true;
                edges.clear();
                edge_begin.resize(task_count);
            }
            const uint32_t run_seen_base =
                advance_seen_epoch_base(scratch.fanin_seen, scratch.fanin_seen_base, task_count);
            for (size_t t = 0; t < task_count; ++t) {
                const auto &slot = host_sm_handle.header->tasks.get_slot_state_by_task_id(t);
                auto &input = inputs[t];
                if (input.graph_invocation < 0 && !input.inline_completed) {
                    input.sync_start = slot.task_attrs.requires_sync_start();
                    input.has_predicate = slot.task_attrs.has_predicate();
                    input.may_defer = slot.may_defer;
                    input.barrier_resources_available = true;
                    const uint8_t mask = task_metadata[t].active_mask.raw();
                    const auto placement = task_placement_from_active_mask(mask, &input.core_type_index);
                    if (placement == TaskPlacement::UNSUPPORTED) {
                        log_unsupported(total_tasks, "an unsupported role mask", t);
                        return PTO_RUNTIME_ERR_INTERNAL;
                    }
                    input.active_mask = slot.active_mask.raw();
                    if (input.active_mask) input.timing_slot = slot.task_attrs.timing_slot();
                    input.block_num = slot.logical_block_num;
                    input.is_mix = placement == TaskPlacement::MIX;
                    input.subtask_count = __builtin_popcount(mask);
                    if (!outer) ordinary.add(t, input);
                }
                const auto &payload = slot.to_payload();
                input.fanin_count = payload.fanin_count;
                input.fanin_ids = payload.fanin_count ? payload.fanin_data() : nullptr;
                const uint32_t epoch = run_seen_base + static_cast<uint32_t>(t) + 1;
                for (int32_t e = 0; e < input.fanin_count; ++e) {
                    const auto producer = static_cast<uint32_t>(input.fanin_ids[e]);
                    if (producer >= t || scratch.fanin_seen[producer] == epoch) {
                        LOG_ERROR("A5 HBG calendar: invalid fanin at task ref=%zu", t);
                        return PTO_RUNTIME_ERR_INTERNAL;
                    }
                    scratch.fanin_seen[producer] = epoch;
                }
                if (dfx_enabled) {
                    edge_begin[t] = edges.size();
                    if (input.fanin_count)
                        edges.insert(edges.end(), input.fanin_ids, input.fanin_ids + input.fanin_count);
                }
            }
            if (outer) {
                if (mapping_valid) mapping_valid = outer->fold.apply(inputs);
            } else if (!percounter_fold_dependency_tasks_flat(
                           inputs, scratch.folded_fanin_storage, folded, dfx_enabled ? &changed_fanins : nullptr
                       )) {
                LOG_ERROR("A5 HBG calendar: invalid dependency-only task fanin");
                return PTO_RUNTIME_ERR_INTERNAL;
            }
        }
        const auto &removed = outer ? outer->fold.removed : folded;
        if (!removed.empty()) LOG_TIMING("A5 HBG calendar: folded %zu dependency-only tasks", removed.size());

        GraphReferences graph_references;
        if (dfx_enabled && cache && (outer || !empty)) {
            if (outer && !reference) {
                LOG_ERROR(
                    "A5 HBG calendar DFX: scope=outer outer_calendar_hash=%016" PRIx64
                    " found calendar state without DFX reference structure (created with "
                    "SIMPLER_HBG_CALENDAR_DFX_ENABLE=0)",
                    outer_hash
                );
                return PTO_RUNTIME_ERR_INTERNAL;
            }
            if (outer || !train_outer || feedback_enabled) {
                if (const auto diff = check_outer_structure(
                        reference, cluster_count, graph_plan, inputs, inline_completed, task_metadata, edges, edge_begin
                    )) {
                    LOG_ERROR(
                        "A5 HBG calendar DFX: scope=outer outer_calendar_hash=%016" PRIx64
                        " structure mismatch: task=%" PRId64 " field=%s expected=%" PRIu64 " actual=%" PRIu64,
                        outer_hash, diff->task, diff->field, diff->expected, diff->actual
                    );
                    return PTO_RUNTIME_ERR_INTERNAL;
                }
            }
        }
        if (!mapping_valid) {
            if (outer->task_count != task_count) {
                calendar_dimensions_match(
                    outer->task_count, task_count, outer->source.row_tasks.size(), lookup.ordinary_rows
                );
            } else {
                LOG_ERROR("A5 HBG calendar: outer_calendar_hash=%016" PRIx64 " task mapping mismatch", outer_hash);
            }
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        if (dfx_enabled && !graph.invocations.empty()) {
            auto structures = std::static_pointer_cast<GraphConfigStructures>(api->acquire_callable_host_state(
                callable_id, CallableHostStateKind::GraphConfigStructures, []() -> std::shared_ptr<void> {
                    return std::make_shared<GraphConfigStructures>();
                }
            ));
            if (!structures) structures = std::make_shared<GraphConfigStructures>();
            const int status = validate_graph_config_structures(
                *structures, cache.get(), cluster_count, graph, calendar_hints, graph_references
            );
            if (status != 0) return status;
        }
        if (!outer) {
            STRACE_DETAIL("chip.run.bind.calendar.outer_seed");
            if (!bind_calendar_contract(inputs, plan.calendar_contract)) {
                LOG_ERROR("A5 calendar: invalid resource endpoint after folding");
                return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
            }
            std::vector<CalendarPhase> phases;
            if (!plan_calendar_phases(inputs, graph_plan, &phases)) {
                LOG_ERROR("A5 calendar: unsupported task graph or worker topology");
                return PTO_RUNTIME_ERR_INTERNAL;
            }
            std::vector<std::shared_ptr<const CalendarPlan>> seeds;
            for (auto &phase : phases) {
                if (phase.invocation >= 0) continue;
                phase.allow_cross_group_handoffs = !simulated;
                auto initial = std::make_shared<CalendarPlan>();
                if (!build_initial_outer_calendar(
                        phase, cluster_count, plan.calendar_costs, task_count, initial.get()
                    ) ||
                    (!initial->prepared &&
                     !range_calendar_detail::encode_calendar_protocol(phase, *initial, cluster_count)))
                    return PTO_RUNTIME_ERR_INTERNAL;
                seeds.push_back(std::move(initial));
            }
            auto cold = std::make_shared<OuterCalendarPlan>();
            if (!encode_outer_calendar(phases, seeds, graph_plan, task_count, cluster_count, *cold))
                return PTO_RUNTIME_ERR_INTERNAL;
            cold->contract = plan.calendar_contract;
            cold->fold.capture(inputs, folded, changed_fanins);
            if (shells.empty() && !collect_calendar_sinks(inputs, ordinary.sinks)) return PTO_RUNTIME_ERR_INTERNAL;
            cold->tasks = std::move(ordinary);
            if (seeds.empty()) cold->variant = "graph_skeleton";
            if (cache) cold->account(cache->storage);
            outer = cold;
            if (cache && !phases.empty() && (!train_outer || feedback_enabled)) {
                if (train_outer && !seeds.empty()) {
                    outer_training = std::make_shared<OuterCalendarTraining>();
                    outer_training->registration = cache;
                    outer_training->outer_hash = outer_hash;
                    outer_training->cluster_count = cluster_count;
                    outer_training->cold = cold;
                    outer_training->baselines = std::move(seeds);
                    if (!outer_training->copy_outer_graph(inputs, plan.calendar_contract, graph_plan, phases))
                        return PTO_RUNTIME_ERR_INTERNAL;
                    outer_training->reference_structure = reference;
                    outer_training->account(cache->storage);
                }
                const std::scoped_lock lock(cache->mutex);
                if (!cache->outer_reference(outer_hash)) {
                    if (outer_training) {
                        const auto token = cache->next_training_token++;
                        cache->outer_training.insert_or_assign(outer_hash, OuterTrainingSeed{token, cold, reference});
                        outer_training->training_token = token;
                        outer_training->owns_training = true;
                    } else {
                        const bool inserted = cache->publish_outer(outer_hash, {cold, reference});
                        stored_slots = inserted && train_outer;
                    }
                } else {
                    outer_training.reset();
                }
            }
            lookup.builder.reset();
        }
        if (!validate_outer_dimensions(*outer, ordinary_tasks, lookup.ordinary_rows) || !lookup.shapes_valid) {
            LOG_ERROR("A5 HBG calendar: incompatible outer mapping for key=%016" PRIx64, outer_hash);
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        if (cache && !empty && log_cache_events)
            outer_event = CalendarEvent{
                outer_status, outer->identity, outer->source.row_tasks.size(), outer_hash, outer->variant
            };
        selected = outer->sequence;
        if (outer_training) {
            for (const auto index : outer_training->ordinary_phase_indices)
                selected[index].sample = true;
        }
        if (log_cache_events) calendar_events.assign(selected.size(), CalendarEvent{});
        if (graph.invocations.size() > choices.bucket_count()) choices.reserve(graph.invocations.size());
        for (auto it = outer->graph_slots.rbegin(); it != outer->graph_slots.rend(); ++it) {
            const auto &slot = *it;
            if (slot.invocation >= graph.invocations.size() ||
                graph.invocations[slot.invocation].shell_task_id != slot.shell_task_id) {
                LOG_ERROR("A5 HBG calendar: incompatible Graph shell for key=%016" PRIx64, outer_hash);
                return PTO_RUNTIME_ERR_INTERNAL;
            }
            const auto n = outer->source.ordinary->span_by_rank[slot.invocation];
            auto &range = selected[n];
            const auto &inv = graph.invocations[slot.invocation];
            auto &body = graph.templates[inv.template_index];
            // A disabled cross-bind cache still shares one plan per recorded
            // template within this bind, independent of calendar hints.
            GraphBucketKey key{static_cast<uint64_t>(inv.template_index) + 1, 0};
            const simpler::hbg::GraphCalendarHint *identity = nullptr;
            if (cache) {
                const auto hint = calendar_hints.find(static_cast<int32_t>(inv.shell_task_id));
                if (hint == calendar_hints.end() || hint->second.config_id == 0) {
                    LOG_ERROR(
                        "A5 HBG calendar: Graph shell=%" PRId64 " is missing Callable Config or calendar_hash metadata",
                        inv.shell_task_id
                    );
                    return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
                }
                identity = &hint->second;
                key = {identity->config_id, identity->calendar_hash};
            }
            auto [pos, first] = choices.try_emplace(key);
            // Selection visits spans backwards. Link repeated uses here so
            // layout can share the source without a second lookup table.
            if (!first) selected[pos->second.first_span].previous_use = n;
            pos->second.first_span = n;
            auto &choice = pos->second.entry;
            using GraphPlanState = PublishCalendarScratch::GraphPlanState;
            auto &state = pos->second.state;
            std::unique_lock<std::mutex> builder;
            if (first && cache) {
                const auto select_graph = [&] {
                    const std::scoped_lock lock(cache->mutex);
                    if (const auto *hit = cache->graph_plans.find_and_touch(key)) {
                        choice.plan = hit->plan;
                        choice.variant = hit->variant;
                        if (dfx_enabled) choice.reference_structure = hit->reference_structure;
                    } else if (const auto it = cache->graph_training.find(key); it != cache->graph_training.end()) {
                        choice.plan = it->second.plan.lock();
                        if (choice.plan) {
                            if (dfx_enabled) choice.reference_structure = it->second.reference_structure;
                            state = GraphPlanState::Training;
                        }
                    }
                };
                select_graph();
                if (!choice.plan) {
                    // Only cold Graph construction serializes. Recheck after
                    // waiting without holding the cache lock.
                    builder = std::unique_lock<std::mutex>(cache->graph_seed_mutex);
                    select_graph();
                    if (choice.plan) builder.unlock();
                }
                if (dfx_enabled && choice.plan &&
                    !validate_graph_bucket_reference(
                        *identity, choice.reference_structure, graph_references.at(key.config_id)
                    ))
                    return PTO_RUNTIME_ERR_INTERNAL;
            }
            // Check resident plans, training seeds and repeated invocations
            // before accepting a different definition in the same bucket.
            if (choice.plan && choice.plan->contract.resources != body.contract.resources)
                return graph_resource_mismatch(inv.shell_task_id, key);
            const bool cold = !choice.plan;
            if (cold) {
                CalendarPlanningScope scope(&CalendarPlanningObserver::graph);
                STRACE_DETAIL("chip.run.bind.calendar.graph_seed");
                state = GraphPlanState::Unpublished;
                if (body.fanin_offsets.empty()) {
                    const auto &shell = host_sm_handle.header->tasks.get_slot_state_by_task_id(inv.shell_task_id);
                    const GraphImageView view{graph.section, graph.section_bytes};
                    GraphImageValue object{};
                    if (!graph_image_decode_framed(view, shell.to_descriptor().graph_image_offset, &object))
                        return PTO_RUNTIME_ERR_INTERNAL;
                    const auto loaded = read_graph_dependencies(view, object, body);
                    if (loaded.status != TemplateStatus::OK) {
                        LOG_ERROR(
                            "A5 HBG calendar: Graph task id=%" PRId64 ": %s (body task %d)", inv.shell_task_id,
                            loaded.reason, loaded.body_index
                        );
                        return PTO_RUNTIME_ERR_INTERNAL;
                    }
                }
                CalendarPhase phase;
                phase.invocation = range.invocation;
                phase.phase_exit_sync = true;
                phase.allow_cross_group_handoffs = !simulated;
                auto initial = std::make_shared<CalendarPlan>();
                if (!calendar_phase_detail::populate_graph_phase(body, phase) ||
                    !build_static_calendar(
                        phase.tasks, cluster_count, {}, initial.get(), {.stable_mix_blocks = true}
                    ) ||
                    !range_calendar_detail::encode_calendar_protocol(phase, *initial, cluster_count))
                    return PTO_RUNTIME_ERR_INTERNAL;
                choice.plan = encode_graph_calendar(phase, *initial, cluster_count, cache ? cache->storage : nullptr);
                if (!choice.plan) return PTO_RUNTIME_ERR_INTERNAL;
                if (cache && dfx_enabled) choice.reference_structure = graph_references.at(key.config_id);
                if (cache && (!train_graph || feedback_enabled)) {
                    std::shared_ptr<GraphCalendarTraining> sample;
                    if (train_graph) {
                        sample = std::make_shared<GraphCalendarTraining>();
                        sample->registration = cache;
                        sample->key = key;
                        sample->baseline = std::move(initial);
                        sample->cold = choice.plan;
                        sample->cluster_count = cluster_count;
                        sample->phase = std::move(phase);
                        sample->account(cache->storage);
                        sample->reference_structure = choice.reference_structure;
                        if (graph_training.empty()) graph_training.resize(selected.size());
                    }
                    const std::scoped_lock lock(cache->mutex);
                    if (!cache->graph_reference(key)) {
                        if (sample) {
                            const auto token = cache->next_training_token++;
                            cache->graph_training.insert_or_assign(
                                key, GraphTrainingSeed{choice.plan, choice.reference_structure, token}
                            );
                            sample->training_token = token;
                            sample->owns_training = true;
                            state = GraphPlanState::Training;
                            range.sample = true;
                            graph_training[n] = std::move(sample);
                        } else if (cache->publish_graph(key, choice)) {
                            state = GraphPlanState::Published;
                        }
                    }
                }
            }
            if (!validate_graph_mapping(*choice.plan, body, worker_count)) {
                LOG_ERROR("A5 HBG calendar: incompatible Graph mapping for shell=%" PRId64, inv.shell_task_id);
                return PTO_RUNTIME_ERR_INTERNAL;
            }
            range.source = &choice.plan->source;
            range.span = &choice.plan->body;
            if (cache && log_cache_events) {
                const char *status = cold || state == GraphPlanState::Unpublished ? "MISS" :
                                     state == GraphPlanState::Training            ? "REUSE" :
                                                                                    "HIT";
                calendar_events[n] = {
                    status, choice.plan->identity, range.span->row_count, graph_bucket_log_id(key), choice.variant
                };
            }
        }
        if (cache && HostLogger::get_instance().is_enabled(simpler::log::LogLevel::DEBUG)) {
            const auto &storage = *cache->storage;
            LOG_DEBUG(
                "A5 calendar: encoded_bytes=%zu training_bytes=%zu peak_bytes=%zu",
                storage.encoded.load(std::memory_order_relaxed), storage.training.load(std::memory_order_relaxed),
                storage.peak.load(std::memory_order_relaxed)
            );
        }
        STRACE_DETAIL("chip.run.bind.calendar.layout");
        if (outer_training || !graph_training.empty()) {
            uint64_t bytes = sizeof(CalendarSampleHeader);
            for (const auto &input : selected) {
                if (!input.sample) continue;
                bytes += uint64_t{input.span->row_count} * sizeof(CalendarTiming);
                if (bytes > UINT32_MAX) break;
            }
            const int rc = bytes <= sizeof(CalendarSampleHeader) || bytes > UINT32_MAX ?
                               PTO_RUNTIME_ERR_INVALID_ARGUMENT :
                               api->reserve_calendar_sample(bytes, &sample_device, sample_owner);
            if (simpler_error_requires_device_reset(rc)) return rc;
            if (rc != 0 || !sample_owner ||
                !calendar_sample_region(reinterpret_cast<uint64_t>(sample_device), static_cast<uint32_t>(bytes))) {
                LOG_WARN("A5 calendar: skipping sample, could not reserve %" PRIu64 " bytes (rc=%d)", bytes, rc);
                for (auto &input : selected)
                    input.sample = false;
                training = {};
                sample_device = nullptr;
                sample_owner.reset();
            } else {
                training.bytes = static_cast<uint32_t>(bytes);
            }
        }
        if (!layout_calendar(
                selected, graph_plan, task_count, cluster_count, *outer->source.ordinary, api->pmu_enabled(), upload,
                calendar
            )) {
            LOG_ERROR("A5 calendar: could not plan execution ranges or completion counters");
            return PTO_RUNTIME_ERR_INTERNAL;
        }
    }

    const auto &ordinary = outer->tasks;
    const uint64_t mix_task_count = graph.mix_tasks + ordinary.mix_tasks;
    const uint64_t block_total = graph.body_blocks + ordinary.blocks;
    const uint64_t defer_rows = graph.defer_rows + ordinary.defer_rows;
    graph.layout.body_task_count = calendar.task_count - task_count;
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
    const auto &calendar_header = calendar.header;
    if (calendar_header.sample_bytes != training.bytes) return PTO_RUNTIME_ERR_INTERNAL;
    const auto dump_level = static_cast<DumpArgsLevel>(runtime->dev.dump_args_level);
    const bool readonly_calendar =
        plan.launch_image && graph.invocations.empty() && defer_rows == 0 && api->urma.domains.empty() &&
        calendar_header.sample_bytes == 0 && !calendar.has_task_timing && !api->pmu_enabled() &&
        runtime->dev.chip_swimlane_level == 0 && dump_level == DumpArgsLevel::OFF && !ordinary.has_predicate;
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
    const size_t calendar_upload = calendar_header.source_bytes;
    const uint64_t calendar_end = calendar_offset + (readonly_calendar ? 0 : calendar_header.execution_bytes);
    const uint64_t state_offset = CalendarLaunch::state_offset(calendar_upload);
    const uint64_t counter_inputs_offset =
        calendar_counter_inputs_offset(layout.task_timing_offset, layout.counters_offset);
    const uint64_t state_bytes = counter_inputs_offset + layout.table_task_count * sizeof(CalendarCounterInput);
    // The launch size field covers the descriptor, Graph section, task image and its storage reference.
    RuntimeImagePacketLayout packet_layout{};
    const bool packet_graph = plan.launch_image && !graph.invocations.empty() &&
                              RuntimeImagePacketLayout::make(
                                  RUNTIME_LAUNCH_DESCRIPTOR_BYTES, graph.section_bytes,
                                  plan.image_bytes + state_offset + state_bytes, 1, packet_layout
                              );
    CalendarTaskImage image;
    if (!readonly_calendar) {
        const uint64_t tail = packet_graph ? state_offset + state_bytes : 0;
        if (const int rc = image.pack(*api, plan, heap, runtime->get_gm_sm_ptr(), tail); rc != 0) return rc;
    }
    const auto &device_segments = plan.packet;
    CalendarArgsDumpPlan dump{};
    if (!plan_calendar_args_dump(
            runtime, host_sm_handle, image.data, device_segments, task_metadata, graph_plan,
            GraphImageView{graph.section, graph.section_bytes}, address_space, &dump
        )) {
        LOG_ERROR("A5 HBG calendar: could not plan argument capture");
        return PTO_RUNTIME_ERR_INTERNAL;
    }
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
    if (lookup.argument_bytes > SIZE_MAX - allocation_size) return PTO_RUNTIME_ERR_INTERNAL;
    allocation_size += lookup.argument_bytes;
    const uint64_t ordinary_copies_end = allocation_size;
    if (upload.graph_argument_bytes) {
        if (allocation_size > SIZE_MAX - (alignment - 1)) return PTO_RUNTIME_ERR_INTERNAL;
        allocation_size = (allocation_size + alignment - 1) & ~(alignment - 1);
    }
    const auto graph_copies_begin = allocation_size;
    if (upload.graph_argument_bytes > SIZE_MAX - allocation_size) return PTO_RUNTIME_ERR_INTERNAL;
    allocation_size += upload.graph_argument_bytes;
    void *device_state = nullptr;
    void *host_base = nullptr;
    const int storage_rc =
        api->acquire_scheduler_state_storage(allocation_size, alignof(PercounterControl), &device_state, &host_base);
    if (simpler_error_requires_device_reset(storage_rc)) return storage_rc;
    if (storage_rc != 0 || device_state == nullptr || host_base == nullptr) {
        LOG_ERROR("A5 HBG calendar: failed to obtain %" PRIu64 " scheduler state bytes", allocation_size);
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    const uint64_t device_base = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(device_state));
    void *device_profiling = nullptr;
    void *host_profiling = nullptr;
    if (layout.profiling_bytes != 0) {
        const int profiling_rc = api->acquire_scheduler_state_storage(
            layout.profiling_bytes, SCHEDULER_STATE_ALIGNMENT, &device_profiling, &host_profiling,
            SchedulerStorageKind::Profiling
        );
        if (simpler_error_requires_device_reset(profiling_rc)) return profiling_rc;
        if (profiling_rc != 0 || device_profiling == nullptr || host_profiling == nullptr) {
            LOG_ERROR("A5 HBG calendar: failed to obtain %" PRIu64 " profiling bytes", layout.profiling_bytes);
            return PTO_RUNTIME_ERR_INTERNAL;
        }
    }

    SchedulerDoneNotifications notifications{};
    // The first SET slot is a run-wide lifecycle word. Keep it out of the
    // calendar slot table: lanes sample the previous generation before discovery.
    const size_t requested = static_cast<size_t>(calendar_header.notify_slots_count) + 1;
    const int lease_rc =
        api->acquire_scheduler_notifications(SchedulerNotificationPurpose::CALENDAR_COUNTER, requested, &notifications);
    if (lease_rc == SIMPLER_RUNTIME_ERR_RESOURCE_WAIT || simpler_error_requires_device_reset(lease_rc)) return lease_rc;
    const auto &notify_addresses = notifications.addresses();
    if (lease_rc != 0 || notify_addresses.size() < requested || notifications.owner == nullptr ||
        a5_soc_sram_add_address(notify_addresses.front()) == 0) {
        LOG_ERROR(
            "A5 calendar: complete SoC SRAM lease required (requested=%zu, received=%zu, status=%d)", requested,
            notify_addresses.size(), lease_rc
        );
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    const uint64_t lifecycle_notify = notify_addresses.front();

    ExternalAddresses external{};
    external.graph_storage = reinterpret_cast<uint64_t>(runtime->get_gm_sm_ptr()) + device_segments.storage;
    external.graph_storage_count = task_count;
    const auto resolve_entry = [runtime, address_space](int32_t kernel_id) {
        return resolve_kernel_entry(*runtime, kernel_id, address_space);
    };
    if (!build_tables(
            ordinary.sinks, layout, host_base, external, graph_plan, resolve_entry, calendar.instances, host_profiling
        )) {
        LOG_ERROR("A5 calendar: failed to build scheduler metadata");
        return PTO_RUNTIME_ERR_INTERNAL;
    }

    auto *control = region_at<PercounterControl>(host_base, layout.control_offset);
    std::byte *host_calendar = nullptr;
    CalendarLaunch *launch = nullptr;
    if (readonly_calendar || packet_graph) {
        const uint64_t rows = CalendarLaunch::rows_offset(packet_graph ? 0 : control->sink_count);
        const uint64_t tail = packet_graph ? state_offset : (rows + calendar_upload + alignment - 1) & ~(alignment - 1);
        if (readonly_calendar) {
            if (const int rc = image.pack(*api, plan, heap, runtime->get_gm_sm_ptr(), tail); rc != 0) return rc;
        }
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
    {
        STRACE_DETAIL("chip.run.bind.calendar.assemble");
        calendar.upload = host_calendar;
        if (allocation_size > UINT64_MAX - device_base) return PTO_RUNTIME_ERR_INTERNAL;
        upload.graph_argument_base = device_base + graph_copies_begin;
        if (!write_calendar(
                selected, graph_plan, upload, calendar, api->pmu_enabled() ? task_metadata.data() : nullptr
            ))
            return PTO_RUNTIME_ERR_INTERNAL;
    }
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
    const uint64_t fallback_base = external.graph_storage + plan.packet.graph_count * sizeof(ChipTaskStorage);
    KernelArgumentPool fallback{plan.packet.fallback_argument_words};
    auto *host_bytes = static_cast<uint8_t *>(host_base);
    uint64_t copy_cursor = copies_begin;
    for (const auto id : ordinary.kernel_tasks) {
        const auto &input = ordinary.shapes[id];
        const auto &payload = task_image::payload(uploaded_sm, device_segments, id);
        if (payload.tensor_count < 0 || payload.scalar_count < 0) return PTO_RUNTIME_ERR_INTERNAL;
        const uint32_t tensors = static_cast<uint32_t>(payload.tensor_count);
        const uint32_t scalars = static_cast<uint32_t>(payload.scalar_count);
        uint64_t arguments_address = 0;
        const uint64_t *arguments = nullptr;
        if (plan.packet_arguments()) {
            // The descriptor pool precedes the vectors. Both remain in this launch's image.
            const uint64_t storage = host_image + device_segments.storage;
            arguments_address = reinterpret_cast<uint64_t>(payload.scalar_data() - tensors) - storage;
            if (input.has_predicate)
                counters[id].predicate_address = reinterpret_cast<uint64_t>(&payload.predicate) - storage;
        } else if (plan.launch_image) {
            const auto &task = task_image::task_at(uploaded_sm, device_segments, id);
            const uint32_t tail = fallback_tail_words(task);
            const uint64_t start = fallback.used;
            if (!fallback.reserve(tensors, scalars, tail)) return PTO_RUNTIME_ERR_INTERNAL;
            arguments_address = fallback_base + start * sizeof(uint64_t);
            if (tail) counters[id].predicate_address = fallback_base + (fallback.used - tail) * sizeof(uint64_t);
        } else {
            arguments = payload.scalar_data() - tensors;
            if (!image_address(
                    arguments, kernel_argument_words(tensors, scalars) * sizeof(uint64_t), arguments_address
                ))
                return PTO_RUNTIME_ERR_INTERNAL;
            if (input.has_predicate &&
                !image_address(&payload.predicate, sizeof(payload.predicate), counters[id].predicate_address))
                return PTO_RUNTIME_ERR_INTERNAL;
        }
        uint64_t functions[PLATFORM_CORES_PER_BLOCKDIM]{};
        for (uint32_t lane = 0; lane < PLATFORM_CORES_PER_BLOCKDIM; ++lane)
            if (input.mask & (1U << lane)) {
                counters[id].kernel_ids[lane] = task_metadata[id].kernel_ids[lane];
                functions[lane] = resolve_entry(task_metadata[id].kernel_ids[lane]);
                if (!functions[lane]) {
                    LOG_ERROR(
                        "A5 HBG AICore scheduler: task ref=%u kernel id %u has no registered callable", id,
                        static_cast<uint32_t>(task_metadata[id].kernel_ids[lane])
                    );
                    return PTO_RUNTIME_ERR_INTERNAL;
                }
            }
        const auto prepared = percounter_prepare_argument_metadata(
            counters[id], functions, input.mask, arguments_address, arguments, tensors, scalars
        );
        if (prepared != SchedulerGraphResult::OK) {
            LOG_ERROR(
                "A5 HBG calendar: invalid argument metadata task=%zu status=%u", id, static_cast<unsigned>(prepared)
            );
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        input.bind_defer_slots(*control, counters[id]);
        if (plan.packet_arguments() && tensors != 0) {
            const uint64_t distance = host_image + device_segments.storage + arguments_address -
                                      reinterpret_cast<uint64_t>(payload.tensor_data());
            always_assert(distance > 0 && distance <= UINT32_MAX);
            counters[id].prefetch.tensor_distance = static_cast<uint32_t>(distance);
        }
        if (!plan.launch_image && !calendar_copy_arguments(
                                      host_bytes, device_base, ordinary_copies_end, copy_cursor, payload,
                                      counters[id].first_argument_copy_address
                                  ))
            return PTO_RUNTIME_ERR_INTERNAL;
    }
    if (copy_cursor != ordinary_copies_end || !fallback.full()) return PTO_RUNTIME_ERR_INTERNAL;
    if (ordinary_copies_end != copies_begin) {
        runtime->add_pending_metadata(
            static_cast<uint8_t *>(device_state) + copies_begin, static_cast<uint8_t *>(host_base) + copies_begin,
            ordinary_copies_end - copies_begin, HostPhaseKind::Count, {}
        );
    }

    {
        control->argument_base_field = plan.packet_arguments() ? storage_field : 0;
        control->fallback_argument_words = fallback.used;
        control->calendar_sample_base = reinterpret_cast<uint64_t>(sample_device);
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
        if (!bind_calendar_to_buffer(
                calendar, layout, host_base, host_calendar, calendar_upload, notify_addresses, 1
            )) {
            LOG_ERROR("A5 calendar: failed to bind leased SoC SRAM counters");
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        if (notifications.owner != nullptr) runtime->retain_pending_resource(std::move(notifications.owner));
        if (launch) {
            launch->workspace_bytes = allocation_size;
            launch->async_groups_offset = layout.async_groups_offset;
            launch->async_entries_offset = layout.async_entries_offset;
            launch->argument_base_field = control->argument_base_field;
            launch->fallback_argument_words = fallback.used;
            launch->mix_task_count = control->mix_task_count;
            std::copy_n(control->max_sync_blocks, 3, launch->max_sync_blocks);
            launch->calendar_bytes = calendar_upload;
            if (packet_graph) {
                launch->state_bytes = state_bytes;
                launch->has_pmu = api->pmu_enabled();
                launch->auxiliary_offset = upload.outer->auxiliary_offset;
                launch->auxiliary_bytes = upload.outer->auxiliary.size();
                auto *state = reinterpret_cast<std::byte *>(launch) + state_offset;
                std::memcpy(state, host_base, counter_inputs_offset);
                auto *counter_inputs = region_at<CalendarCounterInput>(state, counter_inputs_offset);
                for (size_t i = 0; i < layout.table_task_count; ++i) {
                    const auto &counter = counters[i];
                    counter_inputs[i] = {
                        counter.completion_notify_address, counter.completion_notify_target, counter.calendar_defer_bit,
                        counter.calendar_slot_base
                    };
                }
            } else {
                launch->sink_count = control->sink_count;
                const auto *ids = region_at<uint64_t>(host_base, layout.sinks_offset);
                auto *sinks = reinterpret_cast<CalendarSink *>(launch + 1);
                for (uint64_t i = 0; i < control->sink_count; ++i) {
                    const auto &sink = counters[ids[i]];
                    sinks[i] = {sink.completion_notify_address, sink.completion_notify_target};
                }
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
        if (stored_slots && outer_event) {
            LOG_INFO(
                "A5 calendar: STORE plan=%016" PRIx64
                " rows=0 changed=0 pid=%d base_cycles=0 selected_cycles=0 deferred_rows=0 "
                "variant=graph_skeleton training_us=0 kind=outer key=%016" PRIx64,
                outer_event->plan_id, getpid(), outer_event->key_id
            );
        }
        for (size_t p = 0; p < calendar_events.size(); ++p) {
            const auto &event = calendar_events[p];
            if (event.status == nullptr) continue;
            LOG_INFO(
                "A5 calendar: %s plan=%016" PRIx64 " rows=%zu pid=%d kind=graph_bucket key=%016" PRIx64 " variant=%s",
                event.status, event.plan_id, event.rows, getpid(), event.key_id, event.variant
            );
        }
        LOG_TIMING(
            "A5 calendar: completion_barriers=%u has_deferred_tasks=%u exclusive_urma_tasks=%u",
            calendar_header.barrier_count, calendar_header.has_deferred_tasks, calendar.exclusive_urma_task_count
        );
        if (log_cache_events) {
            const auto &fusion_counts = calendar.fusion_counts;
            const size_t fused = size_t{fusion_counts[2]} + fusion_counts[3] + fusion_counts[4];
            LOG_INFO(
                "A5 calendar: ranges=%u phases=%zu graph_invocations=%zu counters=%u boundaries=%u fanin_slots=%u "
                "fused_fanins=%zu fused_2=%u fused_3=%u fused_4=%u source_bytes=%u execution_bytes=%u",
                calendar.active_slices, selected.size(), graph.invocations.size(), calendar_header.notify_slots_count,
                calendar_header.boundary_count, calendar.fanin_slots, fused, fusion_counts[2], fusion_counts[3],
                fusion_counts[4], calendar_header.source_bytes, calendar_header.execution_bytes
            );
        }
        if (sample_owner) {
            runtime->retain_pending_resource(sample_owner);
            training.offsets = std::move(calendar.sample_offsets);
            std::function<void(const void *)> train = std::move(training);
            runtime->on_pending_execution_complete([owner = std::move(sample_owner),
                                                    train = std::move(train)](const HostApi &run_api) mutable {
                run_api.submit_calendar_sample(std::move(owner), std::move(train));
            });
        }
    }
    retain_profile_state(
        runtime, api, device_profiling, device_state, layout, outer->fold.removed, inline_completed_task_ids,
        calendar_hints, calendar, graph.templates
    );
    runtime->publish_scheduler_bootstrap(
        SCHEDULER_CALENDAR_BOOTSTRAP_PROTOCOL, device_base + layout.control_offset, lifecycle_notify,
        device_base + layout.control_offset + offsetof(PercounterControl, rejected_exit)
    );
    const bool has_idle_tail = calendar.active_worker_end[0] < cluster_count ||
                               calendar.active_worker_end[1] < static_cast<uint32_t>(worker_count);
    if (has_idle_tail && graph.invocations.empty() && (layout.profiling_level == 0 || layout.profiling_level == 2) &&
        dump_offset == 0 && !api->pmu_enabled() && !calendar.has_task_timing &&
        std::none_of(selected.begin(), selected.end(), [](const auto &input) {
            return input.sample;
        })) {
        // An all-empty calendar encodes zero and uses the full worker path.
        runtime->dev.scheduler_bootstrap.calendar_worker_limits =
            calendar.active_worker_end[0] | (calendar.active_worker_end[1] << 16);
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
