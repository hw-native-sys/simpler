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
#include <chrono>
#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <string>
#if __has_include(<acl/acl_rt.h>)
#include <acl/acl_rt.h>
#define HBG_HAS_ACL_CALENDAR_REPLAY 1
#endif
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>
#include <unistd.h>

#include "calendar_event_score.h"
#include "common/host_api.h"
#include "common/unified_log.h"
#include "host_build_graph/host/graph_cache.h"
#include "host_build_graph/runtime.h"
#include "host_log.h"
#include "scheduler/calendar_wire.h"

namespace simpler::percounter {

using CalendarKey = std::vector<uint64_t>;

enum class CalendarKeyKind : uint64_t { OUTER, GRAPH_ARGS, GRAPH_BUCKET };

inline const char *calendar_key_kind_name(CalendarKeyKind kind) {
    switch (kind) {
    case CalendarKeyKind::OUTER:
        return "outer";
    case CalendarKeyKind::GRAPH_ARGS:
        return "graph_args";
    case CalendarKeyKind::GRAPH_BUCKET:
        return "graph_bucket";
    }
    return "unknown";
}

inline CalendarKey make_graph_calendar_signature(const HostGraphTemplate &body, uint32_t cluster_count) {
    CalendarKey key{cluster_count, body.tasks.size()};
    for (size_t i = 0; i < body.tasks.size(); ++i) {
        const auto &task = body.tasks[i];
        const int32_t begin = body.fanin_offsets[i];
        const int32_t end = body.fanin_offsets[i + 1];
        key.insert(
            key.end(), {task.active_mask, task.block_num, task.subtask_total, task.sync_start, task.has_predicate,
                        task.sink, task.may_defer, static_cast<uint64_t>(end - begin)}
        );
        for (size_t lane = 0; lane < task.kernel_ids.size(); ++lane)
            if (task.active_mask & (1U << lane)) key.push_back(static_cast<uint64_t>(task.kernel_ids[lane]));
        key.insert(key.end(), body.fanin_indices.begin() + begin, body.fanin_indices.begin() + end);
    }
    return key;
}

inline CalendarKey
make_bucket_graph_calendar_key(uint64_t graph_id, uint64_t calendar_hash, const CalendarKey &signature) {
    CalendarKey key{static_cast<uint64_t>(CalendarKeyKind::GRAPH_BUCKET), graph_id, calendar_hash};
    key.insert(key.end(), signature.begin(), signature.end());
    return key;
}

inline void append_graph_observation_key(CalendarKey &key, const std::vector<TaskInput> &tasks) {
    for (const auto &task : tasks)
        key.push_back(task.observe_cache);
}

inline uint64_t calendar_fingerprint(const void *data, size_t bytes) {
    return graph_hash_bytes(1469598103934665603ULL, data, bytes);
}

inline uint64_t calendar_key_id(const CalendarKey &key) {
    return calendar_fingerprint(key.data(), key.size() * sizeof(key[0]));
}

struct CalendarKeyHash {
    size_t operator()(const CalendarKey &key) const { return static_cast<size_t>(calendar_key_id(key)); }
};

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

inline std::string experiment_plan_path(const char *directory, uint64_t key) {
#if defined(HBG_HAS_ACL_CALENDAR_REPLAY)
    int32_t device = -1;
    if (aclrtGetDevice(&device) != ACL_SUCCESS || device < 0) return {};
    return std::string(directory) + "/calendar-" + std::to_string(device) + "-" + std::to_string(key) + ".bin";
#else
    (void)directory;
    (void)key;
    return {};
#endif
}

inline bool save_experiment_plan(const char *directory, const CalendarKey &key, const CalendarPlan &plan) {
    const uint64_t fingerprint = calendar_key_id(key);
    const auto path = experiment_plan_path(directory, fingerprint);
    if (path.empty()) return false;
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    const uint64_t sizes[]{fingerprint, plan.indices.size(), plan.rows.size(), plan.joins.size()};
    const auto write_table = [&](const auto &table) {
        file.write(reinterpret_cast<const char *>(table.data()), table.size() * sizeof(table[0]));
    };
    file.write(reinterpret_cast<const char *>(sizes), sizeof(sizes));
    write_table(plan.indices);
    write_table(plan.rows);
    write_table(plan.joins);
    write_table(plan.logical_row_by_packed);
    file.close();
    return static_cast<bool>(file);
}

inline std::shared_ptr<CalendarPlan> load_experiment_plan(
    const char *directory, const CalendarKey &key, const std::vector<TaskInput> &tasks, uint32_t clusters
) {
    const uint64_t fingerprint = calendar_key_id(key);
    std::ifstream file(experiment_plan_path(directory, fingerprint), std::ios::binary);
    uint64_t sizes[4]{};
    calendar_detail::Shape shape;
    if (!file.read(reinterpret_cast<char *>(sizes), sizeof(sizes)) || sizes[0] != fingerprint ||
        !calendar_detail::describe(tasks, clusters, {}, &shape) ||
        sizes[1] != clusters * calendar_detail::lane_count + 1U || sizes[2] != shape.row_count || sizes[3] > sizes[2])
        return {};
    auto plan = std::make_shared<CalendarPlan>();
    const auto read_table = [&](auto &table, size_t size) {
        table.resize(size);
        return static_cast<bool>(file.read(reinterpret_cast<char *>(table.data()), table.size() * sizeof(table[0])));
    };
    if (!read_table(plan->indices, sizes[1]) || !read_table(plan->rows, sizes[2]) ||
        !read_table(plan->joins, sizes[3]) || !read_table(plan->logical_row_by_packed, sizes[2]) ||
        !calendar_detail::validate_calendar_layout(tasks, clusters, shape, *plan) ||
        !range_calendar_detail::plan_calendar_waits(tasks, plan->rows, plan->indices, plan->joins.size(), plan->waits))
        return {};
    return plan;
}

struct CalendarCache {
    std::mutex mutex;
    std::unordered_map<uint64_t, HostGraphTemplate> graph_structures;
    std::unordered_map<CalendarKey, uint64_t, CalendarKeyHash> outer_signatures;
    std::map<CalendarKey, std::weak_ptr<const CalendarPlan>> training;
    std::unordered_map<CalendarKey, std::shared_ptr<const CalendarPlan>, CalendarKeyHash> plans;
};

inline std::shared_ptr<void> make_calendar_cache() { return std::make_shared<CalendarCache>(); }

template <class Scalar, class Tensor>
inline void
append_calendar_argument_key(CalendarKey &key, int32_t scalars, int32_t tensors, Scalar scalar, Tensor tensor_arg) {
    for (int32_t index = 0; index < scalars; ++index)
        key.push_back(scalar(index));
    std::unordered_map<uint64_t, uint32_t> buffer_representatives;
    for (int32_t index = 0; index < tensors; ++index) {
        const auto &tensor = tensor_arg(index);
        const auto representative =
            buffer_representatives.try_emplace(tensor.buffer.addr, static_cast<uint32_t>(index)).first->second;
        key.insert(
            key.end(),
            {representative, tensor.buffer.size, tensor.start_offset - tensor_arg(representative).start_offset,
             static_cast<uint64_t>(tensor.dtype), tensor.is_contiguous, tensor.ndims}
        );
        for (uint32_t dim = 0; dim < tensor.ndims; ++dim) {
            key.push_back(tensor.shapes[dim]);
            key.push_back(tensor.strides[dim]);
        }
    }
}

inline CalendarKey make_calendar_key(
    const Runtime &runtime, const std::vector<TaskInput> &tasks, const std::vector<SchedulerTaskMetadata> &metadata
) {
    const auto &args = runtime.get_orch_args();
    CalendarKey key{
        static_cast<uint64_t>(runtime.get_worker_count()), static_cast<uint64_t>(args.scalar_count()),
        static_cast<uint64_t>(args.tensor_count()), static_cast<uint64_t>(tasks.size())
    };
    append_calendar_argument_key(
        key, args.scalar_count(), args.tensor_count(),
        [&](int32_t i) {
            return args.scalar(i);
        },
        [&](int32_t i) -> const auto & {
            return args.tensor(i);
        }
    );
    for (size_t id = 0; id < tasks.size(); ++id) {
        const auto &task = tasks[id];
        key.insert(
            key.end(), {task.active_mask, static_cast<uint64_t>(task.block_num),
                        static_cast<uint64_t>(task.subtask_count), task.sync_start, task.inline_completed,
                        static_cast<uint64_t>(task.fanin_count), static_cast<uint64_t>(task.graph_invocation),
                        task.has_predicate, task.observe_cache, task.barrier_resources_available, task.may_defer}
        );
        for (uint32_t lane = 0; lane < PLATFORM_CORES_PER_BLOCKDIM; ++lane) {
            if ((task.active_mask & (1U << lane)) != 0) key.push_back(metadata[id].kernel_ids[lane]);
        }
        for (int32_t edge = 0; edge < task.fanin_count; ++edge)
            key.push_back(task.fanin_ids[edge]);
    }
    return key;
}

inline uint64_t calendar_plan_id(const CalendarPlan &plan) {
    const uint64_t indices = calendar_fingerprint(plan.indices.data(), plan.indices.size() * sizeof(uint32_t));
    const uint64_t rows = graph_hash_bytes(indices, plan.rows.data(), plan.rows.size() * sizeof(CalendarRow));
    return graph_hash_bytes(rows, plan.joins.data(), plan.joins.size() * sizeof(CalendarLocalJoin));
}

inline std::optional<CalendarRowCost> calendar_sample_cost(const CalendarTiming &sample, uint64_t cohort_entry) {
    if (sample.start == 0 || sample.end < sample.start ||
        (sample.defer_register == 0) != (sample.defer_completion == 0))
        return std::nullopt;
    const uint64_t release = std::max(sample.end, sample.defer_register);
    if (sample.defer_register != 0 && (sample.defer_register < sample.start || sample.defer_completion < release))
        return std::nullopt;
    const uint64_t start = std::max(sample.start, cohort_entry);
    return CalendarRowCost{
        release > start ? release - start : 1,
        sample.defer_completion - std::min(sample.defer_completion, std::max(release, start))
    };
}

struct CalendarTraining {
    std::shared_ptr<CalendarCache> cache;
    CalendarKey key;
    std::shared_ptr<const CalendarPlan> baseline;
    uint32_t cluster_count{0};
    std::vector<TaskInput> tasks;
    std::vector<int32_t> fanin;
    bool owns_training{false};
    bool allow_fused_fanins{false};

    ~CalendarTraining() {
        if (!owns_training) return;
        const std::lock_guard<std::mutex> lock(cache->mutex);
        cache->training.erase(key);
    }

    void copy_tasks(const std::vector<TaskInput> &source) {
        tasks = source;
        size_t edge_count = 0;
        for (const auto &task : tasks)
            edge_count += static_cast<size_t>(task.fanin_count);
        fanin.reserve(edge_count);
        for (auto &task : tasks) {
            if (task.fanin_count == 0) {
                task.fanin_ids = nullptr;
                continue;
            }
            const size_t begin = fanin.size();
            fanin.insert(fanin.end(), task.fanin_ids, task.fanin_ids + task.fanin_count);
            task.fanin_ids = fanin.data() + begin;
        }
    }

    void finish(const HostApi &api, const void *device_timings) {
        const auto &order = baseline->logical_row_by_packed;
        std::vector<CalendarTiming> records(order.size());
        if (api.copy_from_device(records.data(), device_timings, records.size() * sizeof(records[0])) != 0) {
            LOG_WARN("A5 calendar: sample readback failed");
            return;
        }
        std::vector<uint64_t> cohort_entries;
        if (std::any_of(tasks.begin(), tasks.end(), [](const auto &task) {
                return task.sync_start;
            })) {
            calendar_detail::Shape shape;
            if (!calendar_detail::describe(tasks, cluster_count, {}, &shape) ||
                !calendar_detail::validate_calendar_layout(tasks, cluster_count, shape, *baseline) ||
                baseline->rows.size() != records.size()) {
                LOG_WARN("A5 calendar: could not identify sampled cohort rows");
                return;
            }
            cohort_entries.resize(tasks.size());
            // Replay a cohort from its latest entry. Early blocks can do work
            // and wait for their peers before that point.
            for (size_t i = 0; i < records.size(); ++i) {
                const auto task = percounter_order_task_id(baseline->rows[i].entry);
                if (tasks[task].sync_start) cohort_entries[task] = std::max(cohort_entries[task], records[i].start);
            }
        }
        std::vector<CalendarRowCost> costs(order.size(), CalendarRowCost{0, 0});
        size_t deferred_rows = 0;
        for (size_t i = 0; i < order.size(); ++i) {
            const uint64_t cohort_entry =
                cohort_entries.empty() ? 0 : cohort_entries[percounter_order_task_id(baseline->rows[i].entry)];
            const auto cost = calendar_sample_cost(records[i], cohort_entry);
            if (!cost || order[i] >= costs.size() || costs[order[i]].occupancy_cycles != 0) {
                LOG_WARN("A5 calendar: incomplete or invalid sample at row=%zu", i);
                return;
            }
            costs[order[i]] = *cost;
            deferred_rows += records[i].defer_register != 0;
        }
        constexpr CalendarEventCosts event_costs{
            .row_prepare_cycles = 55,
            .direct_observe_cycles = 1010,
            .fanin_credit_cycles = 1750,
            .fanin_observe_cycles = 1550,
            .entry_cycles = 249,
            .done_publish_cycles = 46,
            .retire_after_occupancy_cycles = 59,
        };
        uint64_t baseline_cycles = 0;
        const auto training_start = std::chrono::steady_clock::now();
        if (!evaluate_calendar_events(
                tasks, cluster_count, *baseline, costs, event_costs, &baseline_cycles, allow_fused_fanins
            )) {
            LOG_WARN("A5 calendar: could not evaluate the sampled placement");
            return;
        }

        struct Variant {
            const char *name;
            CalendarBlockOrder order;
            uint64_t priority_window_cycles;
            bool charge_waits;
            bool backfill;
        };
        constexpr Variant variants[] = {
            {"submission", CalendarBlockOrder::SUBMISSION, 0, false, false},
            {"wait_aware", CalendarBlockOrder::LONGEST_OUTPUT_FIRST, 0, true, false},
            {"backfill", CalendarBlockOrder::LONGEST_OUTPUT_FIRST, 20000, true, true},
        };
        std::vector<CalendarRowCost> planning_costs;
        constexpr CalendarPriorityCosts placement_costs{
            .row_cycles =
                event_costs.row_prepare_cycles + event_costs.entry_cycles + event_costs.retire_after_occupancy_cycles,
            .observation_cycles = event_costs.fanin_observe_cycles * 3 / 2,
            .credit_cycles = event_costs.direct_observe_cycles * 3 / 2,
        };
        if (!calendar_placement_costs(tasks, cluster_count, costs, placement_costs, &planning_costs)) return;
        auto selected = baseline;
        uint64_t selected_cycles = baseline_cycles;
        const char *selected_variant = "cold";
        const bool report_ideal = HostLogger::get_instance().is_enabled(simpler::log::LogLevel::DEBUG);
        std::vector<std::pair<const char *, std::shared_ptr<const CalendarPlan>>> ideal_candidates;
        if (report_ideal) ideal_candidates.emplace_back(selected_variant, baseline);
        for (const auto &variant : variants) {
            auto candidate = std::make_shared<CalendarPlan>();
            uint64_t predicted = 0;
            const auto &weights = variant.charge_waits ? planning_costs : costs;
            const auto rank = variant.charge_waits ? CalendarPriority::WORK_AND_WAIT : CalendarPriority::LONGEST_ROW;
            if (!build_static_calendar(
                    tasks, cluster_count, weights, candidate.get(), variant.order, variant.priority_window_cycles, rank,
                    variant.backfill
                ) ||
                !evaluate_calendar_events(
                    tasks, cluster_count, *candidate, costs, event_costs, &predicted, allow_fused_fanins
                )) {
                continue;
            }
            LOG_INFO("A5 calendar: TRIAL variant=%s cycles=%" PRIu64 " pid=%d", variant.name, predicted, getpid());
            if (report_ideal) ideal_candidates.emplace_back(variant.name, candidate);
            if (predicted >= selected_cycles) continue;
            selected = std::move(candidate);
            selected_cycles = predicted;
            selected_variant = variant.name;
        }
        const auto training_us = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - training_start)
                .count()
        );
        const auto id = calendar_plan_id(*selected);
        if (const char *directory = std::getenv("SIMPLER_TEST_SAVE_CALENDAR")) {
            if (!save_experiment_plan(directory, key, *selected)) {
                LOG_ERROR("A5 calendar experiment could not save plan=%016" PRIx64, id);
                return;
            }
        }
        const auto rows = static_cast<uint32_t>(selected->logical_row_by_packed.size());
        const auto same_table = [](const auto &a, const auto &b) {
            return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(a[0])) == 0);
        };
        const auto changed = static_cast<unsigned>(
            selected != baseline &&
            (selected->indices != baseline->indices || !same_table(selected->rows, baseline->rows) ||
             !same_table(selected->joins, baseline->joins))
        );
        if (report_ideal) {
            report_ideal_candidates(ideal_candidates, costs, training_start);
        }
        const std::lock_guard<std::mutex> lock(cache->mutex);
        if (cache->plans.try_emplace(key, std::move(selected)).second) {
            LOG_INFO(
                "A5 calendar: STORE plan=%016" PRIx64 " rows=%u changed=%u pid=%d base_cycles=%" PRIu64
                " selected_cycles=%" PRIu64 " deferred_rows=%zu variant=%s training_us=%" PRIu64
                " kind=%s key=%016" PRIx64,
                id, rows, changed, getpid(), baseline_cycles, selected_cycles, deferred_rows, selected_variant,
                training_us, calendar_key_kind_name(static_cast<CalendarKeyKind>(key.front())), calendar_key_id(key)
            );
        }
    }

    void report_ideal_candidates(
        const std::vector<std::pair<const char *, std::shared_ptr<const CalendarPlan>>> &candidates,
        const std::vector<CalendarRowCost> &costs, std::chrono::steady_clock::time_point training_start
    ) const {
        const auto key_id = calendar_key_id(key);
        const auto iteration = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(training_start.time_since_epoch()).count()
        );
        constexpr auto one_us = PLATFORM_PROF_SYS_CNT_FREQ / 1'000'000;
        uint64_t best_zero = UINT64_MAX;
        uint64_t best_one_us = UINT64_MAX;
        const char *zero_variant = nullptr;
        const char *one_us_variant = nullptr;
        for (const auto &[variant, plan] : candidates) {
            uint64_t zero = 0;
            uint64_t gap = 0;
            if (!evaluate_static_calendar(tasks, cluster_count, *plan, costs, &zero) ||
                !evaluate_static_calendar(tasks, cluster_count, *plan, costs, &gap, one_us)) {
                LOG_WARN(
                    "A5 calendar: ideal replay failed for variant=%s pid=%d key=%016" PRIx64, variant, getpid(), key_id
                );
                return;
            }
            LOG_DEBUG(
                "A5 calendar: IDEAL_TRIAL pid=%d key=%016" PRIx64 " iteration=%" PRIu64 " variant=%s plan=%016" PRIx64
                " zero_cycles=%" PRIu64 " one_us_cycles=%" PRIu64,
                getpid(), key_id, iteration, variant, calendar_plan_id(*plan), zero, gap
            );
            if (zero < best_zero) {
                best_zero = zero;
                zero_variant = variant;
            }
            if (gap < best_one_us) {
                best_one_us = gap;
                one_us_variant = variant;
            }
        }
        LOG_DEBUG(
            "A5 calendar: IDEAL_BEST pid=%d key=%016" PRIx64 " iteration=%" PRIu64 " candidates=%zu "
            "zero_variant=%s zero_cycles=%" PRIu64 " one_us_variant=%s one_us_cycles=%" PRIu64,
            getpid(), key_id, iteration, candidates.size(), zero_variant, best_zero, one_us_variant, best_one_us
        );
    }
};

}  // namespace simpler::percounter
