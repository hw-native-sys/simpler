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
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>
#include <unistd.h>

#include "calendar_image.h"
#include "calendar_lane_refinement.h"
#include "calendar_phases.h"
#include "calendar_protocol_score.h"
#include "calendar_storage.h"
#include "calendar_template.h"
#include "common/host_api.h"
#include "common/unified_log.h"
#include "host_build_graph/host/graph_cache.h"
#include "host_build_graph/runtime.h"
#include "host_log.h"
#include "scheduler/calendar_wire.h"
#include "scheduler/scheduler_types.h"
#include "scheduler/wire_types.h"

namespace simpler::percounter {

inline bool is_calendar_dfx_enabled() {
    const char *env = std::getenv("SIMPLER_HBG_CALENDAR_DFX_ENABLE");
    return env != nullptr && env[0] != '\0' && std::strcmp(env, "0") != 0;
}

inline std::atomic<uint64_t> &calendar_dfx_reference_build_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

inline std::atomic<uint64_t> &calendar_dfx_reference_compare_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

struct CalendarDfxDifference {
    int64_t task{-1};
    const char *field{""};
    uint64_t expected{0};
    uint64_t actual{0};
    bool resource{false};
};

// Each variable-length sequence is preceded by its count. The same traversal records
// exact field values on a cold bind and compares them in place on subsequent binds.
using CalendarDfxReference = std::shared_ptr<const std::vector<uint64_t>>;

template <typename Describe>
inline std::optional<CalendarDfxDifference>
check_calendar_structure(CalendarDfxReference &reference, Describe describe) {
    if (!reference) {
        calendar_dfx_reference_build_counter().fetch_add(1, std::memory_order_relaxed);
        auto values = std::make_shared<std::vector<uint64_t>>();
        describe([&](int64_t, const char *, uint64_t value, bool = false) {
            values->push_back(value);
        });
        reference = std::move(values);
        return std::nullopt;
    }

    calendar_dfx_reference_compare_counter().fetch_add(1, std::memory_order_relaxed);
    std::optional<CalendarDfxDifference> difference;
    size_t index = 0;
    describe([&](int64_t task, const char *name, uint64_t value, bool resource = false) {
        if (!difference && index < reference->size() && (*reference)[index] != value)
            difference = CalendarDfxDifference{task, name, (*reference)[index], value, resource};
        ++index;
    });
    if (!difference && index != reference->size())
        difference = CalendarDfxDifference{-1, "field_count", reference->size(), index};
    return difference;
}

inline std::optional<CalendarDfxDifference>
check_graph_structure(CalendarDfxReference &reference, uint32_t clusters, const HostGraphTemplate &body) {
    return check_calendar_structure(reference, [&](auto field) {
        field(-1, "clusters", clusters);
        field(-1, "task_count", body.tasks.size());
        for (size_t i = 0; i < body.tasks.size(); ++i) {
            const auto &task = body.tasks[i];
            field(i, "block_num", task.block_num);
            field(i, "active_mask", task.active_mask);
            field(i, "subtask_total", task.subtask_total);
            field(i, "sync_start", task.sync_start);
            field(i, "has_predicate", task.has_predicate);
            field(i, "sink", task.sink);
            field(i, "may_defer", task.may_defer);
            field(i, "phase_anchor", task.phase_anchor);
            field(i, "timing_slot", static_cast<uint32_t>(task.timing_slot));
            field(i, "prefetch_word", calendar_argument_prefetch_word(task.prefetch));
            for (size_t lane = 0; lane < task.kernel_ids.size(); ++lane)
                if (task.active_mask & (1U << lane))
                    field(i, "kernel_id", static_cast<uint32_t>(task.kernel_ids[lane]));
            const auto end = body.fanin_offsets[i + 1];
            field(i, "fanin_count", end - body.fanin_offsets[i]);
            for (auto e = body.fanin_offsets[i]; e < end; ++e)
                field(i, "fanin", body.fanin_indices[e]);
        }
        const auto &resources = body.contract.resources;
        field(-1, "resource_row_count", resources.size(), true);
        for (const auto &row : resources) {
            field(row.task, "resource_receiver", row.task, true);
            field(row.task, "resource_predecessor_count", row.predecessors.size(), true);
            for (const auto predecessor : row.predecessors)
                field(row.task, "resource_predecessor", predecessor, true);
        }
    });
}

inline uint64_t calendar_fingerprint(const void *data, size_t bytes) {
    return graph_hash_bytes(1469598103934665603ULL, data, bytes);
}

// Collision-free sub-Graph calendar identity: config_id is interned per Callable
// via Graph Hash (graph_id + Config::hash()) and disambiguated by Config type
// and Config::operator==; calendar_hash is the caller-supplied GraphSubmitOptions bucket.
struct GraphBucketKey {
    uint64_t config_id{0};
    uint64_t calendar_hash{0};

    bool operator==(const GraphBucketKey &other) const {
        return config_id == other.config_id && calendar_hash == other.calendar_hash;
    }
    bool operator!=(const GraphBucketKey &other) const { return !(*this == other); }
    bool operator<(const GraphBucketKey &other) const {
        return config_id < other.config_id || (config_id == other.config_id && calendar_hash < other.calendar_hash);
    }
};

inline uint64_t graph_bucket_log_id(const GraphBucketKey &key) {
    const uint64_t words[2]{key.config_id, key.calendar_hash};
    return calendar_fingerprint(words, sizeof(words));
}

struct GraphBucketKeyHash {
    size_t operator()(const GraphBucketKey &key) const { return graph_bucket_log_id(key); }
};

struct GraphCalendarPlan {
    CalendarAllocation allocation;
    uint64_t identity{};
    CalendarSource source;
    CalendarSpan body;
    simpler::hbg::CalendarContract contract;
    uint32_t folded_count{};
};

struct GraphTrainingSeed {
    std::weak_ptr<const GraphCalendarPlan> plan;
    CalendarDfxReference reference_structure;
    uint64_t token{};
};

struct GraphCalendarEntry {
    std::shared_ptr<const GraphCalendarPlan> plan;
    CalendarDfxReference reference_structure;
    const char *variant{"cold"};
};

// Fixed-capacity LRU map storing each key once inside its list node so
// pointer/reference lookups remain valid across splices while the caller holds
// the owning mutex.
template <class Key, class Value, class Hash = std::hash<Key>>
class BoundedLruMap {
public:
    explicit BoundedLruMap(size_t max_entries = 128) :
        max_entries_(std::max<size_t>(1, max_entries)) {}
    BoundedLruMap(const BoundedLruMap &) = delete;
    BoundedLruMap &operator=(const BoundedLruMap &) = delete;

    size_t size() const { return entries_.size(); }
    bool empty() const { return entries_.empty(); }

    void set_max_entries(size_t limit) {
        max_entries_ = std::max<size_t>(1, limit);
        evict_excess();
    }

    size_t count(const Key &key) const { return index_.count(&key); }

    const Value *find(const Key &key) const {
        const auto it = index_.find(&key);
        return it == index_.end() ? nullptr : &it->second->second;
    }

    Value *find_and_touch(const Key &key) {
        const auto it = index_.find(&key);
        if (it == index_.end()) return nullptr;
        entries_.splice(entries_.begin(), entries_, it->second);
        return &it->second->second;
    }

    const Value &at(const Key &key) const {
        const auto *value = find(key);
        if (value == nullptr) throw std::out_of_range("BoundedLruMap::at");
        return *value;
    }

    template <class... Args>
    std::pair<Value *, bool> try_emplace(Key key, Args &&...args) {
        if (auto *existing = find_and_touch(key); existing != nullptr) return {existing, false};
        entries_.emplace_front(
            std::piecewise_construct, std::forward_as_tuple(std::move(key)),
            std::forward_as_tuple(std::forward<Args>(args)...)
        );
        try {
            index_.emplace(&entries_.front().first, entries_.begin());
        } catch (...) {
            entries_.pop_front();
            throw;
        }
        evict_excess();
        return {&entries_.front().second, true};
    }

private:
    using EntryList = std::list<std::pair<Key, Value>>;
    using EntryIterator = typename EntryList::iterator;

    struct KeyPtrHash {
        size_t operator()(const Key *key) const { return Hash{}(*key); }
    };
    struct KeyPtrEqual {
        bool operator()(const Key *a, const Key *b) const { return *a == *b; }
    };

    void evict_excess() {
        while (entries_.size() > max_entries_) {
            index_.erase(&entries_.back().first);
            entries_.pop_back();
        }
    }

    size_t max_entries_;
    EntryList entries_;
    std::unordered_map<const Key *, EntryIterator, KeyPtrHash, KeyPtrEqual> index_;
};

inline uint64_t calendar_plan_id(const CalendarPlan &plan) {
    const uint64_t indices = calendar_fingerprint(plan.indices.data(), plan.indices.size() * sizeof(uint32_t));
    const uint64_t rows = graph_hash_bytes(indices, plan.rows.data(), plan.rows.size() * sizeof(CalendarRow));
    return graph_hash_bytes(rows, plan.joins.data(), plan.joins.size() * sizeof(CalendarLocalJoin));
}

struct OuterGraphSlot {
    uint32_t invocation;
    int64_t shell_task_id;
    CalendarSpan before;
};

struct CalendarFold {
    struct Row {
        uint32_t task;
        std::vector<int32_t> fanins;
    };
    std::vector<int64_t> removed;
    std::vector<Row> rows;

    void capture(
        const std::vector<TaskInput> &inputs, const std::vector<int64_t> &folded, const std::vector<uint32_t> &changed
    ) {
        removed = folded;
        for (uint32_t i : changed) {
            const auto &task = inputs[i];
            if (task.inline_completed) continue;
            rows.push_back({i, {}});
            if (task.fanin_count) rows.back().fanins.assign(task.fanin_ids, task.fanin_ids + task.fanin_count);
        }
    }

    bool apply(std::vector<TaskInput> &inputs) const {
        for (const auto id : removed) {
            auto &task = inputs[id];
            if (task.active_mask || task.graph_invocation >= 0 || task.inline_completed || task.has_predicate ||
                task.block_num != 1 || task.subtask_count != 1 || task.sync_start || task.is_mix)
                return false;
            task.inline_completed = true;
            task.fanin_count = 0;
            task.fanin_ids = nullptr;
        }
        for (const auto &row : rows) {
            auto &task = inputs[row.task];
            task.fanin_count = row.fanins.size();
            task.fanin_ids = row.fanins.empty() ? nullptr : row.fanins.data();
        }
        return true;
    }
};

// The outer contract is independent of the selected Graph bodies. Shapes
// retain original task IDs, including the controls folded during planning.
struct OuterTaskLayout {
    struct Shape {
        uint32_t rows{};
        int32_t timing_slot{};
        uint8_t mask{UINT8_MAX};
        bool sync_start{}, has_predicate{}, may_defer{};

        // For a single vector role, each block bit has exactly one possible publisher.
        void bind_defer_slots(PercounterControl &control, PercounterCounter &counter) const {
            if (!may_defer || (mask != 2 && mask != 4) || rows > CALENDAR_DEFER_SLOT_BITS) return;
            control.async_slot_rows += rows;
            counter.calendar_slot_base = control.async_completion_capacity - control.async_slot_rows + 1;
        }
    };

    std::vector<Shape> shapes;
    std::vector<uint32_t> kernel_tasks;
    std::vector<uint64_t> sinks;
    uint64_t blocks{}, mix_tasks{}, defer_rows{};
    bool has_predicate{};

    void add(uint32_t id, const TaskInput &task) {
        const auto rows = static_cast<uint32_t>(task.block_num) * task.subtask_count;
        shapes[id] = {rows,
                      task.timing_slot,
                      static_cast<uint8_t>(task.active_mask),
                      task.sync_start,
                      task.has_predicate,
                      task.may_defer};
        blocks += task.block_num;
        mix_tasks += task.is_mix;
        has_predicate |= task.has_predicate;
        if (!task.active_mask) return;
        kernel_tasks.push_back(id);
        if (task.may_defer) defer_rows += rows;
    }
};

struct OuterCalendarPlan {
    // The sequence borrows the source and ordinary spans of this immutable plan.
    OuterCalendarPlan() = default;
    OuterCalendarPlan(const OuterCalendarPlan &) = delete;
    OuterCalendarPlan &operator=(const OuterCalendarPlan &) = delete;
    CalendarAllocation allocation;
    void account(const std::shared_ptr<CalendarStorage> &storage) {
        size_t bytes = sizeof(*this) + calendar_storage_bytes(source) + calendar_storage_bytes(contract) +
                       calendar_arrays(
                           graph_slots, sequence, fold.removed, fold.rows, tasks.shapes, tasks.kernel_tasks, tasks.sinks
                       );
        for (const auto &row : fold.rows)
            bytes += calendar_storage_bytes(row.fanins);
        allocation.track(storage, bytes);
    }
    uint64_t identity{};
    uint32_t task_count{};
    simpler::hbg::CalendarContract contract;
    CalendarFold fold;
    OuterTaskLayout tasks;
    CalendarSource source;
    std::vector<OuterGraphSlot> graph_slots;
    CalendarSpan tail;
    std::vector<CalendarSelection> sequence;
    const char *variant{"cold"};
};

inline bool encode_outer_calendar(
    const std::vector<CalendarPhase> &phases, const std::vector<std::shared_ptr<const CalendarPlan>> &plans,
    const GraphPlanInput &graph, uint32_t task_count, uint32_t clusters, OuterCalendarPlan &out
) {
    out.task_count = task_count;
    out.source.workers = clusters * PLATFORM_CORES_PER_BLOCKDIM;
    out.graph_slots.reserve(graph.invocation_count);
    uint64_t hash = calendar_fingerprint(&task_count, sizeof(task_count));
    size_t ordinary = 0;
    CalendarSpan pending{};
    for (const auto &phase : phases) {
        if (phase.invocation >= 0) {
            const uint32_t inv = phase.invocation;
            if (inv >= graph.invocation_count) return false;
            const auto shell = graph.invocations[inv].shell_task_id;
            out.graph_slots.push_back({inv, shell, pending});
            hash = graph_hash_bytes(hash, &shell, sizeof(shell));
            pending = {};
        } else {
            if (ordinary == plans.size() || pending.task_count) return false;
            const auto &plan = *plans[ordinary++];
            if (!encode_calendar_rows(phase, plan, clusters, graph.invocation_count == 0, out.source, pending))
                return false;
            const uint64_t id = calendar_plan_id(plan);
            hash = graph_hash_bytes(hash, &id, sizeof(id));
            hash = graph_hash_bytes(hash, phase.task_ids.data(), phase.task_ids.size() * sizeof(uint32_t));
        }
    }
    if (ordinary != plans.size() || out.graph_slots.size() != graph.invocation_count) return false;
    out.tail = pending;
    out.identity = hash;
    auto &sequence = out.sequence;
    sequence.reserve(phases.size());
    for (const auto &slot : out.graph_slots) {
        if (slot.before.task_count) sequence.push_back({&out.source, &slot.before});
        sequence.push_back({nullptr, nullptr, static_cast<int32_t>(slot.invocation)});
    }
    if (out.tail.task_count) sequence.push_back({&out.source, &out.tail});
    return encode_outer_records(out.source, sequence, task_count, graph.invocation_count);
}

inline std::shared_ptr<const GraphCalendarPlan> encode_graph_calendar(
    const CalendarPhase &phase, const CalendarPlan &plan, uint32_t clusters,
    const std::shared_ptr<CalendarStorage> &storage = {}
) {
    auto result = std::make_shared<GraphCalendarPlan>();
    result->contract = phase.contract;
    result->identity = calendar_plan_id(plan);
    for (const auto &task : phase.tasks)
        result->folded_count += task.inline_completed;
    if (!encode_calendar_rows(phase, plan, clusters, false, result->source, result->body)) return {};
    // The local wire records own these fields now. Retain the chain links
    // for capacity splitting, without keeping a second task/wait image.
    auto &source = result->source;
    decltype(source.tasks){}.swap(source.tasks);
    decltype(source.waits){}.swap(source.waits);
    decltype(source.fusions){}.swap(source.fusions);
    decltype(source.members){}.swap(source.members);
    decltype(source.exits){}.swap(source.exits);
    result->allocation.track(
        storage, sizeof(*result) + calendar_storage_bytes(source) + calendar_storage_bytes(result->contract)
    );
    return result;
}

inline bool calendar_dimensions_match(size_t tasks, size_t current_tasks, size_t rows, size_t current_rows) {
    if (tasks == current_tasks && rows == current_rows) return true;
    LOG_ERROR(
        "A5 calendar: plan dimensions mismatch: planned_tasks=%zu current_tasks=%zu planned_rows=%zu current_rows=%zu",
        tasks, current_tasks, rows, current_rows
    );
    return false;
}

inline bool validate_outer_dimensions(const OuterCalendarPlan &plan, size_t tasks, size_t rows) {
    const auto removed = plan.fold.removed.size();
    return removed <= tasks && removed <= rows &&
           calendar_dimensions_match(
               plan.source.ordinary->bindings.extras.size(), tasks - removed, plan.source.row_tasks.size(),
               rows - removed
           );
}

inline bool validate_graph_mapping(const GraphCalendarPlan &plan, const HostGraphTemplate &body, uint32_t workers) {
    return plan.source.workers == workers && plan.body.graph_tasks <= plan.body.record_bytes &&
           plan.body.task_count <= (plan.body.record_bytes - plan.body.graph_tasks) / sizeof(CalendarGraphTask) &&
           calendar_dimensions_match(
               plan.body.task_count, body.tasks.size(), plan.body.row_count + plan.folded_count, body.execution_rows
           );
}

inline std::optional<CalendarDfxDifference> check_outer_structure(
    CalendarDfxReference &reference, uint32_t clusters, const GraphPlanInput &graph,
    const std::vector<TaskInput> &inputs, const std::vector<bool> &inline_completed,
    const std::vector<SchedulerTaskMetadata> &metadata, const std::vector<int32_t> &edges,
    const std::vector<size_t> &edge_begin
) {
    return check_calendar_structure(reference, [&](auto field) {
        field(-1, "clusters", clusters);
        field(-1, "task_count", inputs.size());
        field(-1, "graph_slot_count", graph.invocation_count);
        for (size_t i = 0; i < graph.invocation_count; ++i)
            field(i, "graph_shell_task_id", graph.invocations[i].shell_task_id);
        for (size_t i = 0; i < inputs.size(); ++i) {
            const auto &task = inputs[i];
            field(i, "graph_invocation", static_cast<uint32_t>(task.graph_invocation));
            field(i, "inline_completed", inline_completed[i]);
            field(i, "folded_inline_completed", task.inline_completed);
            field(i, "phase_anchor", task.phase_anchor);
            if (task.graph_invocation < 0 && !inline_completed[i]) {
                field(i, "active_mask", task.active_mask);
                field(i, "core_type_index", task.core_type_index);
                field(i, "is_mix", task.is_mix);
                field(i, "block_num", task.block_num);
                field(i, "subtask_count", task.subtask_count);
                field(i, "sync_start", task.sync_start);
                field(i, "has_predicate", task.has_predicate);
                field(i, "may_defer", task.may_defer);
                field(i, "timing_slot", static_cast<uint32_t>(task.timing_slot));
                for (size_t lane = 0; lane < PLATFORM_CORES_PER_BLOCKDIM; ++lane)
                    if (task.active_mask & (1U << lane)) field(i, "kernel_id", metadata[i].kernel_ids[lane]);
            }
            const size_t end = i + 1 < inputs.size() ? edge_begin[i + 1] : edges.size();
            field(i, "fanin_count", end - edge_begin[i]);
            for (size_t e = edge_begin[i]; e < end; ++e)
                field(i, "fanin", edges[e]);
            field(i, "folded_fanin_count", task.fanin_count);
            for (int32_t e = 0; e < task.fanin_count; ++e)
                field(i, "folded_fanin", task.fanin_ids[e]);
        }
    });
}

struct OuterCalendarEntry {
    std::shared_ptr<const OuterCalendarPlan> plan;
    CalendarDfxReference reference_structure;
};

struct OuterTrainingSeed {
    uint64_t token{};
    std::weak_ptr<const OuterCalendarPlan> plan;
    CalendarDfxReference reference_structure;
};

struct CalendarCache {
    const std::shared_ptr<CalendarStorage> storage{std::make_shared<CalendarStorage>()};
    static constexpr size_t DEFAULT_MAX_OUTER = 128;
    static constexpr size_t DEFAULT_MAX_GRAPH_BUCKET = 512;
    // Acquire before mutex when both are needed. Hits only take mutex.
    std::mutex graph_seed_mutex;
    std::mutex mutex;
    uint64_t next_training_token{1};

    // The outer hash belongs to one Callable registration.
    BoundedLruMap<uint64_t, OuterCalendarEntry> outer_calendars{DEFAULT_MAX_OUTER};
    std::unordered_map<uint64_t, OuterTrainingSeed> outer_training;

    // Only concurrent cold builders for the same outer hash share a lock.
    // Count waiters under mutex so the lock survives until its last user leaves.
    struct OuterBuilder {
        std::mutex mutex;
        size_t users{0};
    };
    std::unordered_map<uint64_t, OuterBuilder> outer_builders;

    // Config identity includes the Graph ID and collision-checked Config value.
    BoundedLruMap<GraphBucketKey, GraphCalendarEntry, GraphBucketKeyHash> graph_plans{DEFAULT_MAX_GRAPH_BUCKET};
    std::map<GraphBucketKey, GraphTrainingSeed> graph_training;

    // Caller holds mutex. A null pointer means a cold bucket. An empty
    // reference in an existing bucket means it was recorded without DFX.
    const CalendarDfxReference *outer_reference(uint64_t hash) const {
        if (const auto *entry = outer_calendars.find(hash); entry && entry->plan) return &entry->reference_structure;
        const auto pending = outer_training.find(hash);
        if (pending != outer_training.end() && !pending->second.plan.expired())
            return &pending->second.reference_structure;
        return nullptr;
    }

    const CalendarDfxReference *graph_reference(const GraphBucketKey &key) const {
        if (const auto *entry = graph_plans.find(key)) return &entry->reference_structure;
        const auto pending = graph_training.find(key);
        if (pending != graph_training.end() && !pending->second.plan.expired())
            return &pending->second.reference_structure;
        return nullptr;
    }

    bool publish_graph(const GraphBucketKey &key, const GraphCalendarEntry &entry) {
        return graph_plans.try_emplace(key, entry).second;
    }

    bool publish_outer(uint64_t outer_hash, const OuterCalendarEntry &entry) {
        return outer_calendars.try_emplace(outer_hash, entry).second;
    }
};

class OuterSeedBuild {
    CalendarCache &cache_;
    const uint64_t hash_;
    CalendarCache::OuterBuilder &builder_;
    std::unique_lock<std::mutex> lock_;

public:
    // Register under cache.mutex, then wait only after dropping it.
    OuterSeedBuild(CalendarCache &cache, uint64_t hash) :
        cache_(cache),
        hash_(hash),
        builder_(cache.outer_builders[hash]),
        lock_(builder_.mutex, std::defer_lock) {
        ++builder_.users;
    }

    void lock() { lock_.lock(); }

    ~OuterSeedBuild() {
        if (lock_.owns_lock()) lock_.unlock();
        const std::scoped_lock lock(cache_.mutex);
        if (--builder_.users == 0) cache_.outer_builders.erase(hash_);
    }
};

inline std::shared_ptr<void> make_calendar_cache() { return std::make_shared<CalendarCache>(); }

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

inline constexpr CalendarEventCosts calendar_event_costs{
    .row_prepare_cycles = 55,
    .direct_observe_cycles = 1010,
    .fanin_credit_cycles = 1750,
    .fanin_observe_cycles = 1550,
    .entry_cycles = 249,
    .done_publish_cycles = 46,
    .retire_after_occupancy_cycles = 59,
    .barrier_entry_cycles = 200,
    .barrier_exit_cycles = 200,
};
inline constexpr CalendarPriorityCosts calendar_priority_costs{
    .row_cycles = calendar_event_costs.row_prepare_cycles + calendar_event_costs.entry_cycles +
                  calendar_event_costs.retire_after_occupancy_cycles,
    .observation_cycles = calendar_event_costs.fanin_observe_cycles * 3 / 2,
    .credit_cycles = calendar_event_costs.direct_observe_cycles * 3 / 2,
};
inline constexpr CalendarPlacementOptions
ranked_calendar_options(uint64_t window = 0, bool backfill = false, uint32_t vector_batches = 1) {
    return {
        .block_order = CalendarBlockOrder::LONGEST_OUTPUT_FIRST,
        .priority_window_cycles = window,
        .ranking = CalendarPriority::WORK_AND_WAIT,
        .fill_wait_gaps = backfill,
        .independent_vector_batches = vector_batches,
        .side_branch_window = PLATFORM_PROF_SYS_CNT_FREQ / 5000,
        .stable_mix_blocks = true,
    };
}

inline constexpr uint64_t CALENDAR_COHORT_LAUNCH_GAP_CYCLES = PLATFORM_PROF_SYS_CNT_FREQ / 1'000'000;

inline bool calendar_allows_training_variant(std::string_view name, bool has_start_cohorts) {
    // Synchronized MIX automatic training evaluates whole-wave submission only.
    return !has_start_cohorts || name == "submission";
}

struct CalendarTrainingVariant {
    const char *name;
    CalendarPlacementOptions placement;
    bool score_phase_moves{false};

    bool applies_to(const std::vector<TaskInput> &tasks, uint32_t clusters, bool has_start_cohorts) const {
        if (!calendar_allows_training_variant(name, has_start_cohorts)) return false;
        if (!placement.independent_mix_blocks) return true;
        return std::any_of(tasks.begin(), tasks.end(), [&](const auto &task) {
            return calendar_can_split_mix(task, calendar_barrier_kind(task, clusters));
        });
    }
};

inline constexpr CalendarTrainingVariant calendar_training_variants[] = {
    {"submission", {}, true},
    {"wait_aware", ranked_calendar_options(), true},
    {"backfill", ranked_calendar_options(20000, true)},
    {"vector_2", ranked_calendar_options(20000, true, 2)},
    {"vector_4", ranked_calendar_options(20000, true, 4), true},
    {"vector_8", ranked_calendar_options(20000, true, 8)},
    {"vector_16", ranked_calendar_options(20000, true, 16)},
    {"vector_4_early", ranked_calendar_options(0, false, 4)},
    {"vector_8_early", ranked_calendar_options(0, false, 8)},
    {"mix_blocks", {.independent_mix_blocks = true}, true},
};

inline CalendarPlacementOptions
calendar_training_placement_options(CalendarPlacementOptions options, bool reserve_mix_cohort_start) {
    options.side_branch_window = PLATFORM_PROF_SYS_CNT_FREQ / 5000;
    options.stable_mix_blocks = true;
    options.reserve_mix_cohort_start = reserve_mix_cohort_start;
    return options;
}

inline void copy_calendar_phase_deep(const CalendarPhase &source, CalendarPhase &dest) {
    dest.invocation = source.invocation;
    dest.phase_exit_sync = source.phase_exit_sync;
    dest.allow_cross_group_handoffs = source.allow_cross_group_handoffs;
    dest.task_ids = source.task_ids;
    dest.tasks = source.tasks;
    dest.fanins = source.fanins;
    dest.contract = source.contract;
    bind_calendar_contract(dest.tasks, dest.contract);
    calendar_phase_detail::bind_fanins(dest);
}

inline bool read_sampled_phase_costs(
    const HostApi &api, const void *device_timings, const CalendarPhase &phase, const CalendarPlan &baseline,
    uint32_t cluster_count, std::vector<CalendarTiming> *records_out, std::vector<CalendarRowCost> *costs_out,
    size_t *deferred_rows_out
) {
    const auto &tasks = phase.tasks;
    const auto &order = baseline.logical_row_by_packed;
    std::vector<CalendarTiming> records(order.size());
    if (api.copy_from_device(records.data(), device_timings, records.size() * sizeof(records[0])) != 0) {
        LOG_WARN("A5 calendar: sample readback failed");
        return false;
    }
    std::vector<uint64_t> cohort_entries;
    if (std::any_of(tasks.begin(), tasks.end(), [](const auto &task) {
            return task.sync_start;
        })) {
        calendar_detail::Shape shape;
        if (!calendar_detail::describe(tasks, cluster_count, {}, &shape) ||
            !calendar_detail::validate_calendar_layout(tasks, cluster_count, shape, baseline) ||
            baseline.rows.size() != records.size()) {
            LOG_WARN("A5 calendar: could not identify sampled cohort rows");
            return false;
        }
        cohort_entries.resize(tasks.size());
        for (size_t i = 0; i < records.size(); ++i) {
            const auto task = percounter_order_task_id(baseline.rows[i].entry);
            if (tasks[task].sync_start) cohort_entries[task] = std::max(cohort_entries[task], records[i].start);
        }
    }
    std::vector<CalendarRowCost> costs(order.size(), CalendarRowCost{0, 0});
    size_t deferred_rows = 0;
    for (size_t i = 0; i < order.size(); ++i) {
        const uint64_t cohort_entry =
            cohort_entries.empty() ? 0 : cohort_entries[percounter_order_task_id(baseline.rows[i].entry)];
        const auto cost = calendar_sample_cost(records[i], cohort_entry);
        if (!cost || order[i] >= costs.size() || costs[order[i]].occupancy_cycles != 0) {
            LOG_WARN("A5 calendar: incomplete or invalid sample at row=%zu", i);
            return false;
        }
        costs[order[i]] = *cost;
        deferred_rows += records[i].defer_register != 0;
    }
    *records_out = std::move(records);
    *costs_out = std::move(costs);
    *deferred_rows_out = deferred_rows;
    return true;
}

struct PhaseOptimizationResult {
    std::shared_ptr<const CalendarPlan> selected;
    uint64_t baseline_cycles{0};
    uint64_t selected_cycles{0};
    const char *selected_variant{"cold"};
    unsigned changed{0};
};

inline void report_ideal_phase_candidates(
    const CalendarPhase &phase, uint32_t cluster_count, uint64_t key_id,
    const std::vector<std::pair<const char *, std::shared_ptr<const CalendarPlan>>> &candidates,
    const std::vector<CalendarRowCost> &costs, std::chrono::steady_clock::time_point training_start
) {
    const auto iteration = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(training_start.time_since_epoch()).count()
    );
    constexpr auto one_us = PLATFORM_PROF_SYS_CNT_FREQ / 1'000'000;
    uint64_t best_zero = UINT64_MAX;
    uint64_t best_one_us = UINT64_MAX;
    const char *zero_variant = nullptr;
    const char *one_us_variant = nullptr;
    for (const auto &[variant, plan] : candidates) {
        const auto replay = evaluate_static_calendar(phase.tasks, cluster_count, *plan, costs, one_us);
        if (!replay) {
            LOG_WARN(
                "A5 calendar: ideal replay failed for variant=%s pid=%d key=%016" PRIx64, variant, getpid(), key_id
            );
            return;
        }
        const auto [zero, gap] = *replay;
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

inline bool optimize_sampled_phase(
    const CalendarPhase &phase, uint32_t cluster_count, const std::shared_ptr<const CalendarPlan> &baseline,
    const std::vector<CalendarRowCost> &costs, const std::vector<CalendarTiming> *measured_records, uint64_t log_key_id,
    std::chrono::steady_clock::time_point training_start, PhaseOptimizationResult *out
) {
    using namespace range_calendar_detail;
    const auto &tasks = phase.tasks;
    uint64_t baseline_cycles = 0;
    const auto score = [&](const CalendarPlan &plan, uint64_t *cycles, const CalendarProtocol *prepared) {
        return evaluate_calendar_protocol(
            phase, cluster_count, plan, costs, calendar_event_costs, cycles, true, prepared
        );
    };
    if (!score(*baseline, &baseline_cycles, nullptr)) {
        LOG_WARN("A5 calendar: could not evaluate the sampled placement");
        return false;
    }
    const bool has_start_cohorts = calendar_has_start_cohorts(tasks);
    std::vector<CalendarCohortWindow> seed_cohorts;
    if (has_start_cohorts &&
        !evaluate_static_calendar(
            tasks, cluster_count, *baseline, costs, CALENDAR_COHORT_LAUNCH_GAP_CYCLES, &seed_cohorts
        )) {
        LOG_WARN("A5 calendar: could not evaluate the seed cohort windows");
        return false;
    }
    std::vector<CalendarRowCost> planning_costs;
    std::shared_ptr<CalendarPlan> selected_candidate;
    std::shared_ptr<CalendarProtocol> selected_preparation;
    uint64_t selected_cycles = baseline_cycles;
    const char *selected_variant = "cold";
    const bool report_ideal = HostLogger::get_instance().is_enabled(simpler::log::LogLevel::DEBUG);
    std::vector<std::pair<const char *, std::shared_ptr<const CalendarPlan>>> ideal_candidates;
    if (report_ideal) ideal_candidates.emplace_back(selected_variant, baseline);
    const auto consider = [&](const char *name, const std::shared_ptr<CalendarPlan> &candidate) {
        CalendarProtocol prepared;
        if (!prepare_calendar_protocol(phase, *candidate, cluster_count, prepared)) return false;
        uint64_t predicted = 0;
        if (!score(*candidate, &predicted, &prepared)) return false;
        LOG_INFO("A5 calendar: TRIAL variant=%s cycles=%" PRIu64 " pid=%d", name, predicted, getpid());
        if (report_ideal) ideal_candidates.emplace_back(name, candidate);
        if (predicted >= selected_cycles) return false;
        if (has_start_cohorts) {
            std::vector<CalendarCohortWindow> candidate_cohorts;
            if (!evaluate_static_calendar(
                    tasks, cluster_count, *candidate, costs, CALENDAR_COHORT_LAUNCH_GAP_CYCLES, &candidate_cohorts
                ))
                return false;
            if (const auto rejected = check_calendar_cohort_start(tasks, seed_cohorts, candidate_cohorts)) {
                const auto task = rejected->task;
                const auto a = task < seed_cohorts.size() ? seed_cohorts[task] : CalendarCohortWindow{};
                const auto b = task < candidate_cohorts.size() ? candidate_cohorts[task] : CalendarCohortWindow{};
                LOG_INFO(
                    "A5 calendar: COHORT_START_REJECT variant=%s reason=%s task=%zu start=%" PRIu64 "->%" PRIu64
                    " ready_to_start=%" PRIu64 "->%" PRIu64 " done=%" PRIu64 "->%" PRIu64 " pid=%d",
                    name, rejected->reason, task, a.start, b.start, a.ready_to_start, b.ready_to_start, a.completion,
                    b.completion, getpid()
                );
                return false;
            }
        }
        selected_candidate = candidate;
        selected_preparation = std::make_shared<CalendarProtocol>(std::move(prepared));
        selected_cycles = predicted;
        selected_variant = name;
        return true;
    };
    CalendarResourceIndex resource_index;
    for (const auto &variant : calendar_training_variants) {
        if (!variant.applies_to(tasks, cluster_count, has_start_cohorts)) continue;
        auto candidate = std::make_shared<CalendarPlan>();
        auto options = calendar_training_placement_options(variant.placement, has_start_cohorts);
        options.resource_index = &resource_index;
        const bool ranked = options.ranking == CalendarPriority::WORK_AND_WAIT;
        if (ranked && planning_costs.empty() &&
            !calendar_placement_costs(tasks, cluster_count, costs, calendar_priority_costs, &planning_costs))
            return false;
        if (!build_static_calendar(tasks, cluster_count, ranked ? planning_costs : costs, candidate.get(), options))
            continue;
        consider(variant.name, candidate);
    }
    if (measured_records != nullptr && calendar_allows_training_variant("measured_vector_lanes", has_start_cohorts)) {
        const auto before_refinement = selected_cycles;
        SampledLaneRefinement refinement;
        if (refine_sampled_vector_lanes(
                phase, cluster_count, selected_candidate ? *selected_candidate : *baseline, costs, *baseline,
                *measured_records, calendar_event_costs, refinement
            ) &&
            consider("measured_vector_lanes", std::make_shared<CalendarPlan>(std::move(refinement.plan)))) {
            LOG_TIMING(
                "A5 calendar: measured lane refinement moved=%u base_cycles=%" PRIu64 " selected_cycles=%" PRIu64,
                refinement.moved, before_refinement, selected_cycles
            );
        }
    }
    if (selected_preparation) selected_candidate->prepared = std::move(selected_preparation);
    std::shared_ptr<const CalendarPlan> selected = selected_candidate ? std::move(selected_candidate) : baseline;
    const auto same_table = [](const auto &a, const auto &b) {
        return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(a[0])) == 0);
    };
    const auto changed = static_cast<unsigned>(
        selected != baseline &&
        (selected->indices != baseline->indices || !same_table(selected->rows, baseline->rows) ||
         !same_table(selected->joins, baseline->joins))
    );
    if (report_ideal) {
        report_ideal_phase_candidates(phase, cluster_count, log_key_id, ideal_candidates, costs, training_start);
    }
    *out = PhaseOptimizationResult{
        std::move(selected), baseline_cycles, selected_cycles, selected_variant, changed,
    };
    return true;
}

// Background training state for one sub-Graph (config_id, calendar_hash) bucket.
struct GraphCalendarTraining {
    CalendarAllocation allocation;
    std::weak_ptr<CalendarCache> registration;
    GraphBucketKey key{};
    std::shared_ptr<const CalendarPlan> baseline;
    uint32_t cluster_count{0};
    CalendarPhase phase;
    bool owns_training{false};
    uint64_t training_token{};
    std::shared_ptr<const GraphCalendarPlan> cold;
    CalendarDfxReference reference_structure;

    void account(const std::shared_ptr<CalendarStorage> &storage) {
        const size_t bytes = sizeof(*this) + calendar_storage_bytes(*baseline) +
                             calendar_arrays(phase.tasks, phase.fanins, phase.task_ids) +
                             calendar_storage_bytes(phase.contract);
        allocation.track(storage, bytes, true);
    }

    ~GraphCalendarTraining() {
        if (!owns_training) return;
        const auto cache = registration.lock();
        if (!cache) return;
        const std::scoped_lock lock(cache->mutex);
        if (const auto it = cache->graph_training.find(key); it != cache->graph_training.end()) {
            if (it->second.token == training_token) cache->graph_training.erase(it);
        }
    }

    void finish(const HostApi &api, const void *device_timings) {
        CalendarPlanningScope scope(&CalendarPlanningObserver::feedback);
        std::vector<CalendarTiming> records;
        std::vector<CalendarRowCost> costs;
        size_t deferred_rows = 0;
        if (!read_sampled_phase_costs(
                api, device_timings, phase, *baseline, cluster_count, &records, &costs, &deferred_rows
            )) {
            return;
        }
        const uint64_t log_key = graph_bucket_log_id(key);
        const auto training_start = std::chrono::steady_clock::now();
        PhaseOptimizationResult optimized;
        if (!optimize_sampled_phase(
                phase, cluster_count, baseline, costs, &records, log_key, training_start, &optimized
            )) {
            return;
        }
        const auto cache = registration.lock();
        if (!cache) return;
        auto selected = optimized.selected == baseline && cold ?
                            cold :
                            encode_graph_calendar(phase, *optimized.selected, cluster_count, cache->storage);
        if (!selected) return;
        const auto training_us = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - training_start)
                .count()
        );
        const std::scoped_lock lock(cache->mutex);
        const auto pending = cache->graph_training.find(key);
        if (pending == cache->graph_training.end() || pending->second.token != training_token) return;
        const bool inserted = cache->publish_graph(key, {selected, reference_structure, optimized.selected_variant});
        cache->graph_training.erase(pending);
        if (inserted) {
            LOG_INFO(
                "A5 calendar: STORE plan=%016" PRIx64 " rows=%u changed=%u pid=%d base_cycles=%" PRIu64
                " selected_cycles=%" PRIu64 " deferred_rows=%zu variant=%s training_us=%" PRIu64
                " kind=graph_bucket key=%016" PRIx64,
                selected->identity, selected->body.row_count, optimized.changed, getpid(), optimized.baseline_cycles,
                optimized.selected_cycles, deferred_rows, optimized.selected_variant, training_us, log_key
            );
        }
    }
};

// Background training state for one outer_calendar_hash bucket across all ordinary phases.
struct OuterCalendarTraining {
    CalendarAllocation allocation;
    std::weak_ptr<CalendarCache> registration;
    uint64_t outer_hash{0};
    uint64_t training_token{0};
    uint32_t cluster_count{0};
    bool owns_training{false};
    std::shared_ptr<const OuterCalendarPlan> cold;
    CalendarDfxReference reference_structure;
    std::vector<std::shared_ptr<const CalendarPlan>> baselines;
    std::vector<uint32_t> ordinary_phase_indices;
    size_t task_count{0};
    std::vector<CalendarPhase> initial_phases;
    std::vector<TaskInput> outer_tasks;
    std::vector<std::vector<int32_t>> outer_fanins;
    simpler::hbg::CalendarContract outer_contract;
    std::vector<GraphInvocationInput> invocations;

    ~OuterCalendarTraining() {
        if (!owns_training) return;
        const auto cache = registration.lock();
        if (!cache) return;
        const std::scoped_lock lock(cache->mutex);
        if (const auto it = cache->outer_training.find(outer_hash);
            it != cache->outer_training.end() && it->second.token == training_token) {
            cache->outer_training.erase(it);
        }
    }

    void account(const std::shared_ptr<CalendarStorage> &storage) {
        size_t bytes =
            sizeof(*this) +
            calendar_arrays(baselines, ordinary_phase_indices, initial_phases, outer_tasks, outer_fanins, invocations) +
            calendar_storage_bytes(outer_contract);
        for (const auto &phase : initial_phases)
            bytes +=
                calendar_arrays(phase.tasks, phase.task_ids, phase.fanins) + calendar_storage_bytes(phase.contract);
        for (const auto &baseline : baselines)
            bytes += calendar_storage_bytes(*baseline);
        allocation.track(storage, bytes, true);
    }

    [[nodiscard]] bool copy_outer_graph(
        const std::vector<TaskInput> &inputs, const simpler::hbg::CalendarContract &contract,
        const GraphPlanInput &graph, const std::vector<CalendarPhase> &phases
    ) {
        if (graph.invocation_count != 0 && graph.invocations != nullptr) {
            invocations.assign(graph.invocations, graph.invocations + graph.invocation_count);
        }
        task_count = inputs.size();
        initial_phases.resize(phases.size());
        ordinary_phase_indices.clear();
        for (uint32_t p = 0; p < phases.size(); ++p) {
            if (phases[p].invocation >= 0) {
                initial_phases[p].invocation = phases[p].invocation;
                initial_phases[p].phase_exit_sync = phases[p].phase_exit_sync;
                initial_phases[p].allow_cross_group_handoffs = phases[p].allow_cross_group_handoffs;
            } else {
                ordinary_phase_indices.push_back(p);
                copy_calendar_phase_deep(phases[p], initial_phases[p]);
            }
        }
        outer_contract = contract;
        // Only cross-phase placement needs the outer task IDs and dependencies after prepare.
        if (ordinary_phase_indices.size() < 2) return true;
        outer_tasks = inputs;
        outer_fanins.resize(inputs.size());
        for (size_t t = 0; t < inputs.size(); ++t) {
            const auto &task = inputs[t];
            if (task.fanin_count > 0) outer_fanins[t].assign(task.fanin_ids, task.fanin_ids + task.fanin_count);
            outer_tasks[t].fanin_ids = task.fanin_count > 0 ? outer_fanins[t].data() : nullptr;
        }
        return bind_calendar_contract(outer_tasks, outer_contract);
    }

    void finish(const HostApi &api, const std::vector<const void *> &device_timings);
};

}  // namespace simpler::percounter
