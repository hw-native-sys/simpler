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
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>
#include <unistd.h>

#include "calendar_lane_refinement.h"
#include "calendar_phases.h"
#include "calendar_memory.h"
#include "calendar_protocol_score.h"
#include "calendar_template.h"
#include "common/host_api.h"
#include "common/unified_log.h"
#include "host_build_graph/host/graph_cache.h"
#include "host_build_graph/runtime.h"
#include "host_log.h"
#include "scheduler/calendar_wire.h"
#include "scheduler/scheduler_types.h"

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

using CalendarKey = std::vector<uint64_t>;

// Match the communication proof against the actual task structure even when
// the caller reuses a bucket with different addresses or scalar arguments.
template <class Emit>
inline void visit_calendar_key(
    const Runtime &runtime, const std::vector<TaskInput> &tasks, const std::vector<SchedulerTaskMetadata> &metadata,
    Emit emit
) {
    emit(static_cast<uint64_t>(runtime.get_worker_count()));
    emit(tasks.size());
    for (size_t id = 0; id < tasks.size(); ++id) {
        const auto &task = tasks[id];
        emit(task.active_mask);
        emit(static_cast<uint64_t>(task.block_num));
        emit(static_cast<uint64_t>(task.subtask_count));
        emit(task.sync_start);
        emit(task.inline_completed);
        emit(static_cast<uint64_t>(task.fanin_count));
        emit(static_cast<uint64_t>(task.graph_invocation));
        emit(task.has_predicate);
        emit(task.barrier_resources_available);
        emit(task.may_defer);
        emit(task.phase_anchor);
        emit(static_cast<uint64_t>(task.timing_slot));
        for (uint32_t lane = 0; lane < PLATFORM_CORES_PER_BLOCKDIM; ++lane) {
            if ((task.active_mask & (1U << lane)) != 0) emit(metadata[id].kernel_ids[lane]);
        }
        for (int32_t edge = 0; edge < task.fanin_count; ++edge)
            emit(task.fanin_ids[edge]);
        emit(static_cast<uint64_t>(task.resource_count));
        for (int32_t e = 0; e < task.resource_count; ++e)
            emit(task.resource_ids[e]);
        emit(task.port_count);
        for (uint32_t i = 0; i < task.port_count; ++i) {
            const auto &p = task.ports[i];
            emit(p.round);
            emit(static_cast<uint32_t>(p.role));
            emit(p.first_block);
            emit(p.block_count);
            emit(p.contribution);
            emit(p.window);
            emit(p.participants);
            emit(p.peers);
            emit(p.predecessor);
        }
    }
}

inline CalendarKey make_calendar_key(
    const Runtime &runtime, const std::vector<TaskInput> &tasks, const std::vector<SchedulerTaskMetadata> &metadata
) {
    CalendarKey key;
    key.reserve(2 + tasks.size() * 16);
    visit_calendar_key(runtime, tasks, metadata, [&](uint64_t v) {
        key.push_back(v);
    });
    return key;
}

struct CalendarDfxDifference {
    int64_t task{-1};
    const char *field{""};
    uint64_t expected{0};
    uint64_t actual{0};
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
        describe([&](int64_t, const char *, uint64_t value) {
            values->push_back(value);
        });
        reference = std::move(values);
        return std::nullopt;
    }

    calendar_dfx_reference_compare_counter().fetch_add(1, std::memory_order_relaxed);
    std::optional<CalendarDfxDifference> difference;
    size_t index = 0;
    describe([&](int64_t task, const char *name, uint64_t value) {
        if (!difference && index < reference->size() && (*reference)[index] != value)
            difference = CalendarDfxDifference{task, name, (*reference)[index], value};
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
    });
}

inline uint64_t calendar_fingerprint(const void *data, size_t bytes) {
    return graph_hash_bytes(1469598103934665603ULL, data, bytes);
}

struct CalendarStructure {
    explicit CalendarStructure(CalendarKey key) :
        words(std::move(key)),
        fingerprint(calendar_fingerprint(words.data(), words.size() * sizeof(uint64_t))) {}
    CalendarKey words;
    uint64_t fingerprint;
    CalendarBudget::Lease charge;
};
using CalendarStructurePtr = std::shared_ptr<const CalendarStructure>;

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

struct GraphTrainingSeed {
    std::weak_ptr<const CalendarPlan> plan;
    CalendarDfxReference reference_structure;
};

struct GraphCalendarEntry {
    std::shared_ptr<const CalendarPlan> plan;
    CalendarDfxReference reference_structure;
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
    size_t max_entries() const { return max_entries_; }

    void set_max_entries(size_t limit) {
        max_entries_ = std::max<size_t>(1, limit);
        evict_excess([](const Key &, const Value &) {});
    }

    size_t count(const Key &key) const { return index_.count(&key); }

    template <class Predicate>
    const Value *find_if(Predicate predicate) const {
        for (const auto &[key, value] : entries_)
            if (predicate(key, value)) return &value;
        return nullptr;
    }

    const Value *find(const Key &key) const {
        const auto it = index_.find(&key);
        return it == index_.end() ? nullptr : &it->second->second;
    }

    Value *find(const Key &key) {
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

    Value &at(const Key &key) {
        auto *value = find(key);
        if (value == nullptr) throw std::out_of_range("BoundedLruMap::at");
        return *value;
    }

    template <class OnEvict, class... Args>
    std::pair<Value *, bool> try_emplace_with_evict(Key key, OnEvict &&on_evict, Args &&...args) {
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
        evict_excess(std::forward<OnEvict>(on_evict));
        return {&entries_.front().second, true};
    }

    template <class... Args>
    std::pair<Value *, bool> try_emplace(Key key, Args &&...args) {
        return try_emplace_with_evict(std::move(key), [](const Key &, const Value &) {}, std::forward<Args>(args)...);
    }

    std::pair<Value *, bool> emplace(Key key, Value value) { return try_emplace(std::move(key), std::move(value)); }

    Value &insert_or_assign(Key key, Value value) {
        if (auto *existing = find_and_touch(key); existing != nullptr) {
            *existing = std::move(value);
            return *existing;
        }
        return *try_emplace(std::move(key), std::move(value)).first;
    }

    Value &get_or_emplace(Key key) { return *try_emplace(std::move(key)).first; }

    bool erase(const Key &key) {
        const auto it = index_.find(&key);
        if (it == index_.end()) return false;
        const auto entry = it->second;
        index_.erase(it);
        entries_.erase(entry);
        return true;
    }

    bool evict_oldest() {
        if (entries_.empty()) return false;
        return erase(entries_.back().first);
    }

    void clear() {
        index_.clear();
        entries_.clear();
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

    template <class OnEvict>
    void evict_excess(OnEvict &&on_evict) {
        while (entries_.size() > max_entries_) {
            const auto &victim = entries_.back();
            on_evict(victim.first, victim.second);
            index_.erase(&victim.first);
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
    uint32_t phase_index{0};
    int64_t shell_task_id{0};

    bool operator==(const OuterGraphSlot &other) const {
        return phase_index == other.phase_index && shell_task_id == other.shell_task_id;
    }
    bool operator!=(const OuterGraphSlot &other) const { return !(*this == other); }
};

inline std::vector<OuterGraphSlot>
extract_outer_graph_slots(const std::vector<CalendarPhase> &phases, const GraphPlanInput &graph) {
    std::vector<OuterGraphSlot> slots;
    for (uint32_t p = 0; p < phases.size(); ++p) {
        const auto inv = phases[p].invocation;
        if (inv < 0) continue;
        const int64_t shell_id = (static_cast<size_t>(inv) < graph.invocation_count && graph.invocations != nullptr) ?
                                     graph.invocations[inv].shell_task_id :
                                     -1;
        slots.push_back(OuterGraphSlot{p, shell_id});
    }
    return slots;
}

// Top-level outer calendar plan owned by one CallConfig.outer_calendar_hash bucket.
// Captures the complete outer phase skeleton (including fixed Graph invocation slots
// and cross-phase ordinary task membership) plus immutable CalendarPlans for every
// surviving ordinary phase.
struct OuterCalendarPlan {
    uint64_t plan_uid{next_calendar_plan_uid()};
    uint32_t initial_phase_count{0};
    uint32_t placed_phase_count{0};
    std::vector<OuterGraphSlot> graph_slots;
    std::vector<uint32_t> positions;
    std::vector<std::shared_ptr<const CalendarPlan>> ordinary_plans;
};

inline uint64_t outer_calendar_plan_id(const OuterCalendarPlan &plan) {
    uint64_t hash = calendar_fingerprint(&plan.placed_phase_count, sizeof(plan.placed_phase_count));
    if (!plan.graph_slots.empty()) {
        hash = graph_hash_bytes(hash, plan.graph_slots.data(), plan.graph_slots.size() * sizeof(OuterGraphSlot));
    }
    if (!plan.positions.empty()) {
        hash = graph_hash_bytes(hash, plan.positions.data(), plan.positions.size() * sizeof(uint32_t));
    }
    for (const auto &ordinary : plan.ordinary_plans) {
        const uint64_t pid = ordinary ? calendar_plan_id(*ordinary) : 0;
        hash = graph_hash_bytes(hash, &pid, sizeof(pid));
    }
    return hash;
}

inline uint32_t outer_calendar_ordinary_rows(const OuterCalendarPlan &plan) {
    uint32_t total = 0;
    for (const auto &ordinary : plan.ordinary_plans) {
        if (ordinary) total += static_cast<uint32_t>(ordinary->logical_row_by_packed.size());
    }
    return total;
}

inline std::optional<CalendarDfxDifference> check_outer_structure(
    CalendarDfxReference &reference, uint32_t clusters, const std::vector<CalendarPhase> &phases,
    const GraphPlanInput &graph, const std::vector<TaskInput> &inputs, const std::vector<bool> &inline_completed,
    const std::vector<SchedulerTaskMetadata> &metadata, const std::vector<int32_t> &edges,
    const std::vector<size_t> &edge_begin
) {
    return check_calendar_structure(reference, [&](auto field) {
        field(-1, "clusters", clusters);
        field(-1, "task_count", inputs.size());
        field(-1, "phase_count", phases.size());
        field(-1, "graph_slot_count", graph.invocation_count);
        for (size_t p = 0; p < phases.size(); ++p) {
            const auto inv = phases[p].invocation;
            if (inv < 0) continue;
            const auto shell = graph.invocations[inv].shell_task_id;
            field(shell, "graph_phase_index", p);
            field(inv, "graph_shell_task_id", shell);
        }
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
    uint64_t token{0};
    uint32_t initial_phase_count{0};
    std::vector<std::weak_ptr<const CalendarPlan>> ordinary_seeds;
    CalendarDfxReference reference_structure;
};

struct RangeCalendarImage;

struct CachedRangeCalendar {
    struct PhaseTemplateKey {
        uint64_t plan_uid{0};
        uint32_t clusters{0};
        bool allow_cross_group_handoffs{true};
        bool phase_exit_sync{false};
        bool is_graph{false};

        bool operator==(const PhaseTemplateKey &other) const {
            return plan_uid == other.plan_uid && clusters == other.clusters &&
                   allow_cross_group_handoffs == other.allow_cross_group_handoffs &&
                   phase_exit_sync == other.phase_exit_sync && is_graph == other.is_graph;
        }
        bool operator!=(const PhaseTemplateKey &other) const { return !(*this == other); }
        bool operator<(const PhaseTemplateKey &other) const {
            return std::tie(plan_uid, clusters, allow_cross_group_handoffs, phase_exit_sync, is_graph) <
                   std::tie(
                       other.plan_uid, other.clusters, other.allow_cross_group_handoffs, other.phase_exit_sync,
                       other.is_graph
                   );
        }
    };
    struct RangeImageKey {
        uint32_t clusters{0};
        bool allow_cross_group_handoffs{true};
        bool pmu_enabled{false};
        uint64_t outer_plan_uid{0};
        std::vector<uint64_t> phase_plan_uids;

        bool operator==(const RangeImageKey &other) const {
            return clusters == other.clusters && allow_cross_group_handoffs == other.allow_cross_group_handoffs &&
                   pmu_enabled == other.pmu_enabled && outer_plan_uid == other.outer_plan_uid &&
                   phase_plan_uids == other.phase_plan_uids;
        }
        bool operator!=(const RangeImageKey &other) const { return !(*this == other); }
    };
    struct PhaseTemplate {
        CalendarBudget::Lease charge;
        PhaseTemplateKey key;
        std::weak_ptr<const CalendarPlan> owner_plan;
        range_calendar_detail::PreparedRangeTemplate prepared;
    };
    using Templates = std::map<PhaseTemplateKey, std::shared_ptr<const PhaseTemplate>>;

    RangeImageKey key;
    std::vector<std::shared_ptr<const CalendarPlan>> plans;
    Templates templates;
    std::shared_ptr<const RangeCalendarImage> image;
};

using CachedPhaseTemplate = CachedRangeCalendar::PhaseTemplate;

struct CalendarGroupVersion;
struct CalendarGroupPlan;

// A controlled bucket keeps phase boundaries fixed. Its immutable reference
// applies to both the seed and every plan selected from its samples.
struct CalendarGroupBucket {
    CalendarBudget::Lease charge;
    CalendarStructurePtr structure;
    CalendarDfxReference reference_structure;
    std::vector<std::shared_ptr<CalendarGroupPlan>> phases;
    uint32_t clusters{0};
    uint32_t samples{0};
};

struct CalendarOuterKey {
    uint64_t hash, structure_id;
    bool operator==(const CalendarOuterKey &other) const {
        return hash == other.hash && structure_id == other.structure_id;
    }
};
struct CalendarOuterKeyHash {
    size_t operator()(const CalendarOuterKey &key) const { return key.hash ^ key.structure_id; }
};

struct CalendarCache {
    std::shared_ptr<CalendarBudget> budget{CalendarBudget::worker()};
    std::weak_ptr<const CalendarStructure> recent_structure;
    std::vector<uint8_t> probe_buffer;
    static constexpr size_t DEFAULT_MAX_GROUP_VERSIONS = 128;
    BoundedLruMap<uint64_t, std::shared_ptr<CalendarGroupVersion>> group_versions{DEFAULT_MAX_GROUP_VERSIONS};
    static constexpr size_t max_range_images = 8;
    static constexpr size_t max_phase_templates = 256;
    static constexpr size_t DEFAULT_MAX_OUTER = 128;
    static constexpr size_t DEFAULT_MAX_GRAPH_BUCKET = 512;
    using GroupBucket = std::shared_ptr<const CalendarGroupBucket>;
    BoundedLruMap<CalendarOuterKey, GroupBucket, CalendarOuterKeyHash> controlled_outer{DEFAULT_MAX_OUTER};
    BoundedLruMap<GraphBucketKey, GroupBucket, GraphBucketKeyHash> controlled_graphs{DEFAULT_MAX_GRAPH_BUCKET};
    using PhaseTemplatePool = std::vector<std::shared_ptr<const CachedPhaseTemplate>>;

    std::mutex mutex;
    std::vector<std::shared_ptr<const CachedRangeCalendar>> range_images;
    PhaseTemplatePool phase_templates;
    uint64_t next_training_token{1};

    // Oversize requests are one-shot. Under pressure drop reconstructible
    // artifacts first, then least-recently-used proof and scope ownership.
    CalendarBudget::Lease admit(size_t bytes) {
        if (bytes > budget->limit) return {};
        auto lease = CalendarBudget::acquire(budget, bytes);
        if (lease) return lease;
        const std::scoped_lock lock(mutex);
        do {
            if (!range_images.empty()) range_images.pop_back();
            else if (!phase_templates.empty()) phase_templates.pop_back();
            else if (!group_versions.evict_oldest() && !controlled_graphs.evict_oldest() &&
                     !controlled_outer.evict_oldest())
                return {};
            ++plan_eviction_generation;
            lease = CalendarBudget::acquire(budget, bytes);
        } while (!lease);
        return lease;
    }

    // Level 1: Top-level orchestration scope keyed solely by CallConfig.outer_calendar_hash.
    BoundedLruMap<uint64_t, OuterCalendarEntry> outer_calendars{DEFAULT_MAX_OUTER};
    std::unordered_map<uint64_t, OuterTrainingSeed> outer_training;

    // Level 2: Sub-Graph scope keyed by (config_id, calendar_hash).
    BoundedLruMap<GraphBucketKey, GraphCalendarEntry, GraphBucketKeyHash> graph_plans{DEFAULT_MAX_GRAPH_BUCKET};
    std::map<GraphBucketKey, GraphTrainingSeed> graph_training;

    // Caller holds mutex. A null pointer means a cold bucket. An empty
    // reference in an existing bucket means it was recorded without DFX.
    const CalendarDfxReference *outer_reference(uint64_t hash) const {
        const auto *controlled = controlled_outer.find_if([hash](const auto &key, const auto &) {
            return key.hash == hash;
        });
        if (controlled && !(*controlled)->reference_structure) return &(*controlled)->reference_structure;
        if (const auto *entry = outer_calendars.find(hash); entry && entry->plan) return &entry->reference_structure;
        const auto pending = outer_training.find(hash);
        if (pending != outer_training.end() &&
            std::all_of(
                pending->second.ordinary_seeds.begin(), pending->second.ordinary_seeds.end(), [](const auto &seed) {
                    return !seed.expired();
                }
            ))
            return &pending->second.reference_structure;
        return controlled ? &(*controlled)->reference_structure : nullptr;
    }

    const CalendarDfxReference *graph_reference(const GraphBucketKey &key) const {
        const auto *controlled = controlled_graphs.find(key);
        if (controlled && !(*controlled)->reference_structure) return &(*controlled)->reference_structure;
        if (const auto *entry = graph_plans.find(key)) return &entry->reference_structure;
        const auto pending = graph_training.find(key);
        if (pending != graph_training.end() && !pending->second.plan.expired())
            return &pending->second.reference_structure;
        return controlled ? &(*controlled)->reference_structure : nullptr;
    }

    // Incremented under mutex whenever any cached plan is evicted, replaced, or rolled back.
    // Allows lock-free range-image assembly to detect concurrent plan eviction before writeback.
    uint64_t plan_eviction_generation{0};

    // Caller holds mutex.
    void erase_cached_for_plan(uint64_t plan_uid) {
        if (plan_uid == 0) return;
        ++plan_eviction_generation;
        phase_templates.erase(
            std::remove_if(
                phase_templates.begin(), phase_templates.end(),
                [&](const std::shared_ptr<const CachedPhaseTemplate> &entry) {
                    if (entry == nullptr) return true;
                    const auto owner = entry->owner_plan.lock();
                    return !owner || entry->key.plan_uid == plan_uid || owner->plan_uid == plan_uid;
                }
            ),
            phase_templates.end()
        );
        range_images.erase(
            std::remove_if(
                range_images.begin(), range_images.end(),
                [&](const std::shared_ptr<const CachedRangeCalendar> &entry) {
                    if (entry == nullptr || entry->key.outer_plan_uid == plan_uid) return true;
                    return std::any_of(
                        entry->plans.begin(), entry->plans.end(),
                        [&](const std::shared_ptr<const CalendarPlan> &pinned) {
                            return pinned != nullptr && pinned->plan_uid == plan_uid;
                        }
                    );
                }
            ),
            range_images.end()
        );
    }

    // Caller holds mutex.
    void erase_cached_for_plan(const CalendarPlan *plan) {
        if (plan != nullptr) erase_cached_for_plan(plan->plan_uid);
    }

    // Caller holds mutex.
    bool publish_graph(const GraphBucketKey &key, GraphCalendarEntry &&entry) {
        return graph_plans
            .try_emplace_with_evict(
                key,
                [this](const GraphBucketKey &, const GraphCalendarEntry &evicted) {
                    erase_cached_for_plan(evicted.plan.get());
                },
                std::move(entry)
            )
            .second;
    }

    // Caller holds mutex.
    bool publish_outer(uint64_t outer_hash, const OuterCalendarEntry &entry) {
        return outer_calendars
            .try_emplace_with_evict(
                outer_hash,
                [this](uint64_t, const OuterCalendarEntry &evicted) {
                    erase_cached_for_outer_entry(evicted);
                },
                entry
            )
            .second;
    }

    // Caller holds mutex.
    void erase_cached_for_outer_entry(const OuterCalendarEntry &entry) {
        if (entry.plan != nullptr) {
            erase_cached_for_plan(entry.plan->plan_uid);
            for (const auto &plan : entry.plan->ordinary_plans) {
                if (plan != nullptr) erase_cached_for_plan(plan->plan_uid);
            }
        }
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
            return task.sync_start && !task.port_count;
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
            // Communication blocks may publish useful work before the last block enters.
            if (tasks[task].sync_start && !tasks[task].port_count)
                cohort_entries[task] = std::max(cohort_entries[task], records[i].start);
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

struct CalendarVariant {
    const char *name;
    CalendarPlacementOptions placement;
};
inline constexpr CalendarVariant calendar_variants[] = {
    {"submission", {}},
    {"wait_aware", ranked_calendar_options()},
    {"backfill", ranked_calendar_options(20000, true)},
    {"vector_2", ranked_calendar_options(20000, true, 2)},
    {"vector_4", ranked_calendar_options(20000, true, 4)},
    {"vector_8", ranked_calendar_options(20000, true, 8)},
    {"vector_16", ranked_calendar_options(20000, true, 16)},
    {"vector_4_early", ranked_calendar_options(0, false, 4)},
    {"vector_8_early", ranked_calendar_options(0, false, 8)},
};

inline bool optimize_sampled_phase(
    const CalendarPhase &phase, uint32_t cluster_count, const std::shared_ptr<const CalendarPlan> &baseline,
    const std::vector<CalendarRowCost> &costs, const std::vector<CalendarTiming> *measured_records,
    bool cache_prepared_prefix, uint64_t log_key_id, std::chrono::steady_clock::time_point training_start,
    PhaseOptimizationResult *out, const std::vector<std::vector<CalendarRowCost>> *group_samples = nullptr
) {
    using namespace range_calendar_detail;
    const auto &tasks = phase.tasks;
    uint64_t baseline_cycles = 0;
    const auto score = [&](const CalendarPlan &plan, uint64_t *cycles, const PreparedOrdinaryCalendar *prepared) {
        return evaluate_calendar_protocol(
            phase, cluster_count, plan, costs, calendar_event_costs, cycles, true, prepared
        );
    };
    if (!score(*baseline, &baseline_cycles, nullptr)) {
        LOG_WARN("A5 calendar: could not evaluate the sampled placement");
        return false;
    }
    // A combined estimate can hide a regression on an individual observation.
    std::vector<uint64_t> sample_baselines;
    if (group_samples) {
        for (const auto &sample : *group_samples) {
            uint64_t cycles = 0;
            if (!evaluate_calendar_protocol(
                    phase, cluster_count, *baseline, sample, calendar_event_costs, &cycles, true
                ))
                return false;
            sample_baselines.push_back(cycles);
        }
    }
    const auto passes_samples = [&](const CalendarPlan &plan, const PreparedOrdinaryCalendar &prepared) {
        for (size_t i = 0; i < sample_baselines.size(); ++i) {
            uint64_t cycles = 0;
            if (!evaluate_calendar_protocol(
                    phase, cluster_count, plan, (*group_samples)[i], calendar_event_costs, &cycles, true, &prepared
                ) ||
                cycles > sample_baselines[i])
                return false;
        }
        return true;
    };
    std::vector<CalendarRowCost> planning_costs;
    if (!calendar_placement_costs(tasks, cluster_count, costs, calendar_priority_costs, &planning_costs)) return false;
    std::shared_ptr<CalendarPlan> selected_candidate;
    std::shared_ptr<PreparedOrdinaryCalendar> selected_preparation;
    uint64_t selected_cycles = baseline_cycles;
    const char *selected_variant = "cold";
    const bool report_ideal = HostLogger::get_instance().is_enabled(simpler::log::LogLevel::DEBUG);
    std::vector<std::pair<const char *, std::shared_ptr<const CalendarPlan>>> ideal_candidates;
    if (report_ideal) ideal_candidates.emplace_back(selected_variant, baseline);
    const auto consider = [&](const char *name, const std::shared_ptr<CalendarPlan> &candidate) {
        PreparedOrdinaryCalendar prepared;
        if (!prepare_ordinary_calendar(phase, *candidate, cluster_count, prepared)) return;
        uint64_t predicted = 0;
        if (!score(*candidate, &predicted, &prepared)) return;
        LOG_INFO("A5 calendar: TRIAL variant=%s cycles=%" PRIu64 " pid=%d", name, predicted, getpid());
        if (report_ideal) ideal_candidates.emplace_back(name, candidate);
        if (predicted >= selected_cycles || !passes_samples(*candidate, prepared)) return;
        selected_candidate = candidate;
        if (cache_prepared_prefix)
            selected_preparation = std::make_shared<PreparedOrdinaryCalendar>(std::move(prepared));
        selected_cycles = predicted;
        selected_variant = name;
    };
    CalendarResourceIndex resource_index;
    if (!calendar_resource_index(tasks, &resource_index)) return false;
    for (const auto &variant : calendar_variants) {
        auto candidate = std::make_shared<CalendarPlan>();
        auto options = variant.placement;
        options.resource_index = &resource_index;
        options.side_branch_window = PLATFORM_PROF_SYS_CNT_FREQ / 5000;
        options.stable_mix_blocks = true;
        const auto &weights = options.ranking == CalendarPriority::WORK_AND_WAIT ? planning_costs : costs;
        if (!build_static_calendar(tasks, cluster_count, weights, candidate.get(), options)) continue;
        consider(variant.name, candidate);
    }
    if (measured_records != nullptr) {
        SampledLaneRefinement refinement;
        if (refine_sampled_vector_lanes(
                phase, cluster_count, selected_candidate ? *selected_candidate : *baseline, costs, *baseline,
                *measured_records, calendar_event_costs, refinement
            )) {
            auto candidate = std::make_shared<CalendarPlan>(std::move(refinement.plan));
            PreparedOrdinaryCalendar prepared;
            if (group_samples) {
                // Score lane refinements against the same baseline as every group candidate.
                consider("measured_vector_lanes", candidate);
            } else if (!cache_prepared_prefix ||
                       prepare_ordinary_calendar(phase, *candidate, cluster_count, prepared)) {
                selected_candidate = std::move(candidate);
                if (cache_prepared_prefix)
                    selected_preparation = std::make_shared<PreparedOrdinaryCalendar>(std::move(prepared));
                selected_cycles = refinement.selected_cycles;
                selected_variant = "measured_vector_lanes";
                if (report_ideal) ideal_candidates.emplace_back(selected_variant, selected_candidate);
                LOG_TIMING(
                    "A5 calendar: measured lane refinement moved=%u base_cycles=%" PRIu64 " selected_cycles=%" PRIu64,
                    refinement.moved, refinement.baseline_cycles, refinement.selected_cycles
                );
            }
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
    std::function<void(std::vector<CalendarRowCost>, std::vector<CalendarTiming>)> record_group_observation;
    std::shared_ptr<CalendarCache> cache;
    GraphBucketKey key{};
    std::shared_ptr<const CalendarPlan> baseline;
    uint32_t cluster_count{0};
    CalendarPhase phase;
    bool owns_training{false};
    bool published_baseline{false};
    CalendarDfxReference reference_structure;

    ~GraphCalendarTraining() {
        if (!owns_training || cache == nullptr) return;
        const std::scoped_lock lock(cache->mutex);
        if (const auto it = cache->graph_training.find(key); it != cache->graph_training.end()) {
            const auto locked = it->second.plan.lock();
            if (!locked || locked == baseline) {
                cache->graph_training.erase(it);
            }
        }
        if (!published_baseline && baseline != nullptr) cache->erase_cached_for_plan(baseline.get());
    }

    void copy_phase(const CalendarPhase &source) { copy_calendar_phase_deep(source, phase); }

    void finish(
        const HostApi &api, const void *device_timings, void (*after_score_hook)(void *) = nullptr,
        void *after_score_ctx = nullptr
    ) {
        std::vector<CalendarTiming> records;
        std::vector<CalendarRowCost> costs;
        size_t deferred_rows = 0;
        if (!read_sampled_phase_costs(
                api, device_timings, phase, *baseline, cluster_count, &records, &costs, &deferred_rows
            )) {
            return;
        }
        if (record_group_observation) {
            record_group_observation(std::move(costs), std::move(records));
            return;
        }
        const uint64_t log_key = graph_bucket_log_id(key);
        const auto training_start = std::chrono::steady_clock::now();
        PhaseOptimizationResult optimized;
        if (!optimize_sampled_phase(
                phase, cluster_count, baseline, costs, &records, false, log_key, training_start, &optimized
            )) {
            return;
        }
        const auto training_us = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - training_start)
                .count()
        );
        if (after_score_hook != nullptr) after_score_hook(after_score_ctx);
        const auto id = calendar_plan_id(*optimized.selected);
        const auto rows = static_cast<uint32_t>(optimized.selected->logical_row_by_packed.size());
        const bool keep_baseline = optimized.selected == baseline;
        const std::scoped_lock lock(cache->mutex);
        GraphCalendarEntry entry{std::move(optimized.selected), std::move(reference_structure)};
        const bool inserted = cache->publish_graph(key, std::move(entry));
        if (inserted && keep_baseline) {
            published_baseline = true;
        } else if (baseline != nullptr) {
            cache->erase_cached_for_plan(baseline.get());
        }
        if (inserted) {
            LOG_INFO(
                "A5 calendar: STORE plan=%016" PRIx64 " rows=%u changed=%u pid=%d base_cycles=%" PRIu64
                " selected_cycles=%" PRIu64 " deferred_rows=%zu variant=%s training_us=%" PRIu64
                " kind=graph_bucket key=%016" PRIx64,
                id, rows, optimized.changed, getpid(), optimized.baseline_cycles, optimized.selected_cycles,
                deferred_rows, optimized.selected_variant, training_us, log_key
            );
        }
    }
};

// Background training state for one CallConfig.outer_calendar_hash bucket across all ordinary phases.
struct OuterCalendarTraining {
    std::shared_ptr<CalendarCache> cache;
    uint64_t outer_hash{0};
    uint64_t training_token{0};
    uint32_t cluster_count{0};
    bool owns_training{false};
    bool whole_calendar{false};
    CalendarDfxReference reference_structure;
    std::vector<bool> published_baselines;
    std::vector<std::shared_ptr<const CalendarPlan>> baselines;
    std::vector<uint32_t> ordinary_phase_indices;
    std::vector<CalendarPhase> initial_phases;
    std::vector<TaskInput> outer_tasks;
    std::vector<std::vector<int32_t>> outer_fanins;
    simpler::hbg::CalendarContract outer_contract;
    std::vector<GraphInvocationInput> invocations;

    ~OuterCalendarTraining() {
        if (!owns_training || cache == nullptr) return;
        const std::scoped_lock lock(cache->mutex);
        if (const auto it = cache->outer_training.find(outer_hash);
            it != cache->outer_training.end() && it->second.token == training_token) {
            cache->outer_training.erase(it);
        }
        for (size_t i = 0; i < baselines.size(); ++i) {
            const bool published = i < published_baselines.size() && published_baselines[i];
            if (!published && baselines[i] != nullptr) cache->erase_cached_for_plan(baselines[i].get());
        }
    }

    [[nodiscard]] bool copy_outer_graph(
        const std::vector<TaskInput> &inputs, const simpler::hbg::CalendarContract &contract,
        const GraphPlanInput &graph, const std::vector<CalendarPhase> &phases
    ) {
        if (graph.invocation_count != 0 && graph.invocations != nullptr) {
            invocations.assign(graph.invocations, graph.invocations + graph.invocation_count);
        }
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
        // Only cross-phase placement needs the outer task IDs and dependencies after prepare.
        if (ordinary_phase_indices.size() < 2) return true;
        outer_tasks = inputs;
        outer_contract = contract;
        outer_fanins.resize(inputs.size());
        for (size_t t = 0; t < inputs.size(); ++t) {
            const auto &task = inputs[t];
            if (task.fanin_count > 0) outer_fanins[t].assign(task.fanin_ids, task.fanin_ids + task.fanin_count);
            outer_tasks[t].fanin_ids = task.fanin_count > 0 ? outer_fanins[t].data() : nullptr;
        }
        return bind_calendar_contract(outer_tasks, outer_contract);
    }

    void finish(
        const HostApi &api, const std::vector<const void *> &device_timings, void (*after_score_hook)(void *) = nullptr,
        void *after_score_ctx = nullptr
    );
};

}  // namespace simpler::percounter
