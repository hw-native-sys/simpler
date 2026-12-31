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

#pragma once

#include <algorithm>
#include <cinttypes>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "calendar_costs.h"
#include "calendar_phases.h"
#include "calendar_plan.h"
#include "calendar_protocol_score.h"
#include "common/unified_log.h"
#include "host_build_graph/host/graph_submit.h"
#include "host_build_graph/host/orch_ops.h"

namespace simpler::percounter {

// Only placement inputs participate. Tensor addresses, data and scalar values
// remain those of the current submission.
inline uint64_t outer_calendar_signature(const OrchContext &ctx, int32_t count) {
    const auto &orch = *ctx.orchestrator;
    uint64_t hash = 1469598103934665603ULL;
    const auto add = [&](uint64_t value) {
        hash = graph_hash_bytes(hash, &value, sizeof(value));
    };
    add(ctx.callable_content_hash);
    add(orch.total_cluster_count);
    add(count);
    for (int32_t i = 0; i < count; ++i) {
        const auto &storage = orch.sm_header->tasks.storage_at(i);
        const auto &slot = storage.slot;
        if (slot.task_kind == TaskKind::GRAPH) return 0;
        add(static_cast<uint64_t>(slot.task_kind));
        add(slot.active_mask.raw());
        add(slot.logical_block_num);
        add(slot.task_attrs.requires_sync_start());
        add(slot.task_attrs.has_predicate());
        add(slot.task_attrs.allow_early_resolve());
        add(slot.may_defer);
        add(static_cast<uint64_t>(slot.initial_task_state));
        for (auto kernel : storage.task.kernel_id)
            add(kernel);
        const auto &payload = storage.payload;
        add(payload.fanin_count);
        for (int32_t j = 0; j < payload.fanin_count; ++j)
            add(payload.fanin_data()[j]);
        add(payload.scalar_count);
        add(payload.tensor_count);
        for (int32_t j = 0; j < payload.tensor_count; ++j) {
            add(simpler::hbg::tensor_geometry_signature(payload.tensor_data()[j]));
        }
    }
    add(orch.indirect_inputs.size());
    for (const auto &use : orch.indirect_inputs) {
        add(use.task);
        add(use.geometry_signature);
    }
    add(orch.phase_anchors.size());
    for (auto id : orch.phase_anchors)
        add(id);
    // Submission already orders recipients and sorts each distinct predecessor list.
    const auto &resources = orch.calendar.resources;
    if (!resources.empty()) {
        add(resources.size());
        for (const auto &resource : resources) {
            add(resource.task);
            add(resource.predecessors.size());
            for (auto id : resource.predecessors)
                add(id);
        }
    }
    return hash;
}

inline void bind_calendar_cost_ops(OrchOps &ops) {
    using simpler::hbg::CalendarCostProfile;
    ops.calendar_cost_profile = [](OrchContext *ctx) -> CalendarCostProfile {
        auto &orch = *ctx->orchestrator;
        if (active_graph_recording(&orch) || orch.is_fatal()) return {};
        const auto count = orch.task_allocator.active_count();
        if (count == 0) return {};
        const auto signature = outer_calendar_signature(*ctx, count);
        if (!signature) return {};
        return {signature, std::vector<uint32_t>(count, 1)};
    };
    ops.set_calendar_costs = [](OrchContext *ctx, const CalendarCostProfile &profile) {
        auto &orch = *ctx->orchestrator;
        if (active_graph_recording(&orch) || orch.is_fatal() || !ctx->calendar_costs) return false;
        auto &accepted = *ctx->calendar_costs;
        const auto count = orch.task_allocator.active_count();
        if (!profile.graph_signature || count == 0 || profile.task_cycles.size() != static_cast<size_t>(count) ||
            std::find(profile.task_cycles.begin(), profile.task_cycles.end(), 0U) != profile.task_cycles.end() ||
            profile.graph_signature != outer_calendar_signature(*ctx, count)) {
            accepted = {};
            return false;
        }
        accepted = profile;
        return true;
    };
}

// Offline seeds can execute before any online scoring. Check the encoded
// resource protocol now and keep the exact prefix that passed replay.
inline bool validate_offline_resources(
    const CalendarPhase &phase, uint32_t clusters, const std::vector<CalendarRowCost> &costs, CalendarPlan &plan
) {
    if (phase.contract.resources.empty()) return true;
    auto prepared = std::make_shared<range_calendar_detail::CalendarProtocol>();
    uint64_t cycles = 0;
    if (!range_calendar_detail::prepare_calendar_protocol(phase, plan, clusters, *prepared) ||
        !evaluate_calendar_protocol(phase, clusters, plan, costs, {}, &cycles, true, prepared.get()))
        return false;
    plan.prepared = std::move(prepared);
    return true;
}

inline bool build_initial_outer_calendar(
    const CalendarPhase &phase, uint32_t clusters, const simpler::hbg::CalendarCostProfile &profile, size_t total_tasks,
    CalendarPlan *out, bool protocol_only = false
) {
    // An outer callback can submit additional tasks after installing a profile.
    // Filtered phases preserve original IDs for inline and folded control tasks.
    if (profile.graph_signature && profile.task_cycles.size() == total_tasks && !phase.phase_exit_sync &&
        phase.execution_rows <= UINT32_MAX) {
        std::vector<CalendarRowCost> costs;
        costs.reserve(phase.execution_rows);
        for (size_t i = 0; i < phase.tasks.size(); ++i) {
            const auto &task = phase.tasks[i];
            if (task.inline_completed) continue;
            const size_t rows = static_cast<size_t>(task.block_num) * task.subtask_count;
            costs.insert(costs.end(), rows, CalendarRowCost{profile.task_cycles[phase.task_ids[i]], 0});
        }
        CalendarPlacementOptions options;
        options.stable_mix_blocks = profile.stable_mix_blocks;
        options.fill_wait_gaps = profile.fill_wait_gaps;
        // The online backfill window admits near-ready priority tasks, creating
        // the wait intervals that smaller, ready tasks can occupy.
        if (profile.fill_wait_gaps) options.priority_window_cycles = 20000;
        if (build_static_calendar(phase.tasks, clusters, costs, out, options) &&
            validate_offline_resources(phase, clusters, costs, *out)) {
            CalendarPlanningObserver::record(&CalendarPlanningStats::offline_seed);
            LOG_INFO(
                "A5 calendar: OFFLINE signature=%016" PRIx64 " rows=%zu stable_mix_blocks=%d fill_wait_gaps=%d",
                profile.graph_signature, costs.size(), options.stable_mix_blocks, options.fill_wait_gaps
            );
            return true;
        }
    }
    return build_static_calendar(
        phase.tasks, clusters, {}, out,
        {.stable_mix_blocks = true, .defer_row_assignments = protocol_only && phase.contract.resources.empty()}
    );
}

}  // namespace simpler::percounter
