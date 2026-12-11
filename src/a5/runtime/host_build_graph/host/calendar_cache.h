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
#include <list>
#include <map>
#include <memory>
#include <stdexcept>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>
#include <unistd.h>

#include "calendar_phases.h"
#include "calendar_lane_refinement.h"
#include "calendar_protocol_score.h"
#include "calendar_template.h"
#include "common/host_api.h"
#include "common/unified_log.h"
#include "host_build_graph/host/graph_cache.h"
#include "host_build_graph/runtime.h"
#include "host_log.h"
#include "scheduler/calendar_wire.h"

namespace simpler::percounter {

using CalendarKey = std::vector<uint64_t>;

enum class CalendarKeyKind : uint64_t { OUTER, GRAPH_ARGS, GRAPH_BUCKET };

inline CalendarKey make_ordinary_phase_key(uint64_t outer_signature, const CalendarPhase &phase) {
    CalendarKey key{static_cast<uint64_t>(CalendarKeyKind::OUTER), outer_signature, phase.task_ids.size()};
    key.insert(key.end(), phase.task_ids.begin(), phase.task_ids.end());
    for (const auto &fanins : phase.fanins) {
        key.push_back(fanins.size());
        key.insert(key.end(), fanins.begin(), fanins.end());
    }
    return key;
}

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

inline uint64_t calendar_fingerprint(const void *data, size_t bytes) {
    return graph_hash_bytes(1469598103934665603ULL, data, bytes);
}

inline uint64_t calendar_key_id(const CalendarKey &key) {
    return calendar_fingerprint(key.data(), key.size() * sizeof(key[0]));
}

struct CalendarKeyHash {
    size_t operator()(const CalendarKey &key) const { return static_cast<size_t>(calendar_key_id(key)); }
};

struct SampledCalendar {
    std::shared_ptr<const CalendarPlan> plan;
    std::vector<CalendarRowCost> costs;
};

inline constexpr size_t CALENDAR_COHORT_SAMPLE_COUNT = 3;

inline bool calendar_sample_cohort(const TaskInput &task) {
    return task.sync_start && !task.inline_completed && !task.has_predicate && !task.may_defer;
}

struct CalendarCohortSamples {
    uint64_t group_id{0};
    uint64_t seed_id{0};
    uint64_t last_seen_epoch{0};
    std::vector<std::vector<CalendarRowCost>> observations;

    void add(uint64_t group, uint64_t seed, std::vector<CalendarRowCost> sample, uint64_t epoch = 0) {
        if (group_id != group || seed_id != seed ||
            (!observations.empty() && observations.front().size() != sample.size())) {
            observations.clear();
            group_id = group;
            seed_id = seed;
        }
        last_seen_epoch = epoch;
        observations.push_back(std::move(sample));
    }
};

// A synchronized task can include waiting for its peers in its measured
// occupancy. Keep a complete real observation of the least delayed cohort,
// rather than independently minimizing its individual blocks across runs.
// Ordinary and asynchronous tasks retain the first observation.
inline std::vector<CalendarRowCost> calendar_cohort_costs(
    const std::vector<TaskInput> &tasks, const calendar_detail::Shape &shape,
    const std::vector<std::vector<CalendarRowCost>> &observations
) {
    auto costs = observations.front();
    for (size_t i = 0; i < tasks.size(); ++i) {
        if (!calendar_sample_cohort(tasks[i])) continue;
        const auto &task = shape.tasks[i];
        const size_t begin = task.first_row;
        const size_t count = task.role_count * static_cast<uint32_t>(tasks[i].block_num);
        const auto latency = [&](const std::vector<CalendarRowCost> &sample) {
            std::pair<uint64_t, uint64_t> result{};
            for (size_t row = begin; row < begin + count; ++row) {
                const auto value = sample[row].output_latency();
                result.first = std::max(result.first, value);
                result.second += value;
            }
            return result;
        };
        auto best = latency(costs);
        for (size_t n = 1; n < observations.size(); ++n) {
            const auto value = latency(observations[n]);
            if (value >= best) continue;
            best = value;
            std::copy_n(observations[n].begin() + begin, count, costs.begin() + begin);
        }
    }
    return costs;
}

struct PairUint64Hash {
    size_t operator()(const std::pair<uint64_t, uint64_t> &value) const {
        const uint64_t pair[2]{value.first, value.second};
        return static_cast<size_t>(calendar_fingerprint(pair, sizeof(pair)));
    }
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

    const Value *oldest() const { return entries_.empty() ? nullptr : &entries_.back().second; }

    bool pop_oldest() {
        if (entries_.empty()) return false;
        index_.erase(&entries_.back().first);
        entries_.pop_back();
        return true;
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

// Partition cached plans by CalendarKeyKind so churning ordinary-phase keys
// cannot evict warm Graph bucket plans.
class CalendarPlanCache {
public:
    static constexpr size_t DEFAULT_MAX_OUTER = 128;
    static constexpr size_t DEFAULT_MAX_GRAPH_ARGS = 256;
    static constexpr size_t DEFAULT_MAX_GRAPH_BUCKET = 512;

    CalendarPlanCache() :
        buckets_{
            BoundedLruMap<CalendarKey, SampledCalendar, CalendarKeyHash>{DEFAULT_MAX_OUTER},
            BoundedLruMap<CalendarKey, SampledCalendar, CalendarKeyHash>{DEFAULT_MAX_GRAPH_ARGS},
            BoundedLruMap<CalendarKey, SampledCalendar, CalendarKeyHash>{DEFAULT_MAX_GRAPH_BUCKET},
        } {}

    CalendarPlanCache(const CalendarPlanCache &) = delete;
    CalendarPlanCache &operator=(const CalendarPlanCache &) = delete;

    size_t size() const { return buckets_[0].size() + buckets_[1].size() + buckets_[2].size(); }
    size_t size(CalendarKeyKind kind) const { return bucket(kind).size(); }
    size_t max_entries(CalendarKeyKind kind) const { return bucket(kind).max_entries(); }
    void set_max_entries(CalendarKeyKind kind, size_t limit) { bucket(kind).set_max_entries(limit); }

    size_t count(const CalendarKey &key) const { return bucket(key).count(key); }
    const SampledCalendar *find(const CalendarKey &key) const { return bucket(key).find(key); }
    SampledCalendar *find_and_touch(const CalendarKey &key) { return bucket(key).find_and_touch(key); }
    const SampledCalendar &at(const CalendarKey &key) const { return bucket(key).at(key); }

    std::pair<SampledCalendar *, bool> try_emplace(CalendarKey key, SampledCalendar value) {
        return bucket(key).try_emplace(std::move(key), std::move(value));
    }

    std::pair<SampledCalendar *, bool> emplace(CalendarKey key, SampledCalendar value) {
        return try_emplace(std::move(key), std::move(value));
    }

    bool erase(const CalendarKey &key) { return bucket(key).erase(key); }

private:
    static size_t bucket_index(CalendarKeyKind kind) {
        switch (kind) {
        case CalendarKeyKind::OUTER:
            return 0;
        case CalendarKeyKind::GRAPH_ARGS:
            return 1;
        case CalendarKeyKind::GRAPH_BUCKET:
            return 2;
        }
        return 0;
    }

    static size_t bucket_index(const CalendarKey &key) {
        return key.empty() ? 0 : bucket_index(static_cast<CalendarKeyKind>(key.front()));
    }

    BoundedLruMap<CalendarKey, SampledCalendar, CalendarKeyHash> &bucket(CalendarKeyKind kind) {
        return buckets_[bucket_index(kind)];
    }
    const BoundedLruMap<CalendarKey, SampledCalendar, CalendarKeyHash> &bucket(CalendarKeyKind kind) const {
        return buckets_[bucket_index(kind)];
    }
    BoundedLruMap<CalendarKey, SampledCalendar, CalendarKeyHash> &bucket(const CalendarKey &key) {
        return buckets_[bucket_index(key)];
    }
    const BoundedLruMap<CalendarKey, SampledCalendar, CalendarKeyHash> &bucket(const CalendarKey &key) const {
        return buckets_[bucket_index(key)];
    }

    std::array<BoundedLruMap<CalendarKey, SampledCalendar, CalendarKeyHash>, 3> buckets_;
};

struct CalendarCache {
    static constexpr size_t DEFAULT_MAX_OUTER_SIGNATURES = 128;
    static constexpr size_t DEFAULT_MAX_COHORT_SAMPLES = 64;
    static constexpr size_t DEFAULT_COHORT_STALE_WINDOW = CalendarPlanCache::DEFAULT_MAX_GRAPH_BUCKET;
    static constexpr size_t DEFAULT_MAX_ORDINARY_PLACEMENTS = 128;
    static constexpr size_t DEFAULT_MAX_COLLECTIVE_PLACEMENTS = 128;

    enum class CohortSampleStatus : uint8_t { Ready, Pending, Deferred };

    std::mutex mutex;
    // Monotonic ID prevents evicted outer signatures from colliding with plans
    // or collective placements still keyed by earlier signature IDs.
    uint64_t next_outer_signature_id{0};
    uint64_t cohort_sample_epoch{0};
    size_t cohort_stale_window{DEFAULT_COHORT_STALE_WINDOW};
    BoundedLruMap<CalendarKey, uint64_t, CalendarKeyHash> outer_signatures{DEFAULT_MAX_OUTER_SIGNATURES};
    std::map<CalendarKey, std::weak_ptr<const CalendarPlan>> training;
    BoundedLruMap<CalendarKey, CalendarCohortSamples, CalendarKeyHash> cohort_samples{DEFAULT_MAX_COHORT_SAMPLES};
    CalendarPlanCache plans;
    BoundedLruMap<uint64_t, std::vector<uint32_t>> ordinary_phase_placements{DEFAULT_MAX_ORDINARY_PLACEMENTS};
    BoundedLruMap<std::pair<uint64_t, uint64_t>, std::vector<uint32_t>, PairUint64Hash> collective_phase_placements{
        DEFAULT_MAX_COLLECTIVE_PLACEMENTS
    };

    uint64_t intern_outer_signature(CalendarKey signature) {
        if (const auto *existing = outer_signatures.find_and_touch(signature); existing != nullptr) return *existing;
        const uint64_t id = next_outer_signature_id++;
        outer_signatures.try_emplace_with_evict(
            std::move(signature),
            [&](const CalendarKey &, uint64_t evicted_id) {
                ordinary_phase_placements.erase(evicted_id);
            },
            id
        );
        return id;
    }

    // Bounded admission for multi-rank cohort training: once admitted, an active
    // key retains its slot until it collects CALENDAR_COHORT_SAMPLE_COUNT
    // observations and publishes (freeing its slot). When full, new keys are
    // deferred rather than evicting active entries, unless the oldest entry has
    // gone unobserved for at least cohort_stale_window cohort finishes.
    CohortSampleStatus record_cohort_sample(
        const CalendarKey &key, uint64_t group, uint64_t seed, std::vector<CalendarRowCost> sample,
        std::vector<std::vector<CalendarRowCost>> *complete_samples, size_t *observed_count
    ) {
        const uint64_t epoch = ++cohort_sample_epoch;
        auto *pending = cohort_samples.find_and_touch(key);
        if (pending == nullptr) {
            if (cohort_samples.size() >= cohort_samples.max_entries()) {
                const auto *tail = cohort_samples.oldest();
                if (tail == nullptr || epoch < tail->last_seen_epoch ||
                    epoch - tail->last_seen_epoch < cohort_stale_window) {
                    if (observed_count != nullptr) *observed_count = 0;
                    return CohortSampleStatus::Deferred;
                }
                cohort_samples.pop_oldest();
            }
            pending = cohort_samples.try_emplace(key).first;
        }
        pending->add(group, seed, std::move(sample), epoch);
        if (observed_count != nullptr) *observed_count = pending->observations.size();
        if (pending->observations.size() < CALENDAR_COHORT_SAMPLE_COUNT) return CohortSampleStatus::Pending;
        if (complete_samples != nullptr) *complete_samples = std::move(pending->observations);
        cohort_samples.erase(key);
        return CohortSampleStatus::Ready;
    }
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
            key.end(),
            {task.active_mask, static_cast<uint64_t>(task.block_num), static_cast<uint64_t>(task.subtask_count),
             task.sync_start, task.inline_completed, static_cast<uint64_t>(task.fanin_count),
             static_cast<uint64_t>(task.graph_invocation), task.has_predicate, task.barrier_resources_available,
             task.may_defer, task.phase_anchor, static_cast<uint64_t>(task.timing_slot)}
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

struct CalendarTraining {
    std::shared_ptr<CalendarCache> cache;
    CalendarKey key;
    std::shared_ptr<const CalendarPlan> baseline;
    uint32_t cluster_count{0};
    std::vector<TaskInput> tasks;
    std::vector<int32_t> fanin;
    bool owns_training{false};
    bool cache_prepared_prefix{false};
    bool retain_costs{false};
    bool allow_cross_group_handoffs{true};
    std::optional<uint64_t> sample_group;

    ~CalendarTraining() {
        if (!owns_training) return;
        const std::scoped_lock lock(cache->mutex);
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

    CalendarPhase event_phase() const {
        CalendarPhase phase;
        phase.allow_cross_group_handoffs = allow_cross_group_handoffs;
        phase.tasks = tasks;
        phase.fanins.resize(tasks.size());
        phase.task_ids.reserve(tasks.size());
        for (uint32_t id = 0; id < tasks.size(); ++id) {
            const auto &task = tasks[id];
            phase.task_ids.push_back(id);
            if (task.fanin_count == 0) continue;
            phase.fanins[id].assign(task.fanin_ids, task.fanin_ids + task.fanin_count);
        }
        calendar_phase_detail::bind_fanins(phase);
        return phase;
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
        std::vector<std::vector<CalendarRowCost>> complete_samples;
        if (sample_group) {
            calendar_detail::Shape shape;
            if (!calendar_detail::describe(tasks, cluster_count, costs, &shape)) {
                LOG_WARN("A5 calendar: invalid cohort sample costs");
                return;
            }
            {
                const std::scoped_lock lock(cache->mutex);
                size_t observed_count = 0;
                const auto status = cache->record_cohort_sample(
                    key, *sample_group, calendar_plan_id(*baseline), std::move(costs), &complete_samples,
                    &observed_count
                );
                if (status == CalendarCache::CohortSampleStatus::Deferred) {
                    LOG_INFO(
                        "A5 calendar: COHORT_SAMPLE_DEFERRED size=%zu limit=%zu pid=%d key=%016" PRIx64,
                        cache->cohort_samples.size(), cache->cohort_samples.max_entries(), getpid(),
                        calendar_key_id(key)
                    );
                    return;
                }
                LOG_INFO(
                    "A5 calendar: COHORT_SAMPLE count=%zu target=%zu pid=%d key=%016" PRIx64, observed_count,
                    CALENDAR_COHORT_SAMPLE_COUNT, getpid(), calendar_key_id(key)
                );
                if (status != CalendarCache::CohortSampleStatus::Ready) return;
            }
            costs = calendar_cohort_costs(tasks, shape, complete_samples);
        } else {
            const std::scoped_lock lock(cache->mutex);
            cache->cohort_samples.erase(key);
        }
        uint64_t baseline_cycles = 0;
        const auto training_start = std::chrono::steady_clock::now();
        const auto phase = event_phase();
        using namespace range_calendar_detail;
        const auto score = [&](const CalendarPlan &plan, uint64_t *cycles, const PreparedOrdinaryCalendar *prepared) {
            return evaluate_calendar_protocol(
                phase, cluster_count, plan, costs, calendar_event_costs, cycles, true, prepared
            );
        };
        if (!score(*baseline, &baseline_cycles, nullptr)) {
            LOG_WARN("A5 calendar: could not evaluate the sampled placement");
            return;
        }
        std::vector<uint64_t> sample_baselines;
        for (const auto &sample : complete_samples) {
            uint64_t cycles = 0;
            if (!evaluate_calendar_protocol(
                    phase, cluster_count, *baseline, sample, calendar_event_costs, &cycles, true
                ))
                return;
            sample_baselines.push_back(cycles);
        }
        auto selected_sample_scores = sample_baselines;
        // The combined low-wait costs are not one measured execution. Require
        // every candidate to also improve or tie the seed on each complete
        // observation before using the combined whole-calendar prediction.
        const auto passes_samples = [&](const CalendarPlan &plan, const PreparedOrdinaryCalendar *prepared) {
            std::vector<uint64_t> scores;
            for (size_t i = 0; i < complete_samples.size(); ++i) {
                uint64_t cycles = 0;
                if (!evaluate_calendar_protocol(
                        phase, cluster_count, plan, complete_samples[i], calendar_event_costs, &cycles, true, prepared
                    ) ||
                    cycles > sample_baselines[i])
                    return false;
                scores.push_back(cycles);
            }
            selected_sample_scores = std::move(scores);
            return true;
        };

        struct Variant {
            const char *name;
            CalendarPlacementOptions placement;
        };
        constexpr Variant variants[] = {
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
        std::vector<CalendarRowCost> planning_costs;
        if (!calendar_placement_costs(tasks, cluster_count, costs, calendar_priority_costs, &planning_costs)) return;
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
            if (predicted >= selected_cycles || !passes_samples(*candidate, &prepared)) return;
            selected_candidate = candidate;
            if (cache_prepared_prefix)
                selected_preparation = std::make_shared<PreparedOrdinaryCalendar>(std::move(prepared));
            selected_cycles = predicted;
            selected_variant = name;
        };
        for (const auto &variant : variants) {
            auto candidate = std::make_shared<CalendarPlan>();
            auto options = variant.placement;
            options.side_branch_window = PLATFORM_PROF_SYS_CNT_FREQ / 5000;
            options.stable_mix_blocks = true;
            const auto &weights = options.ranking == CalendarPriority::WORK_AND_WAIT ? planning_costs : costs;
            if (!build_static_calendar(tasks, cluster_count, weights, candidate.get(), options)) continue;
            consider(variant.name, candidate);
        }
        SampledLaneRefinement refinement;
        if (refine_sampled_vector_lanes(
                phase, cluster_count, selected_candidate ? *selected_candidate : *baseline, costs, *baseline, records,
                calendar_event_costs, refinement
            )) {
            auto candidate = std::make_shared<CalendarPlan>(std::move(refinement.plan));
            range_calendar_detail::PreparedOrdinaryCalendar prepared;
            if ((!cache_prepared_prefix ||
                 range_calendar_detail::prepare_ordinary_calendar(phase, *candidate, cluster_count, prepared)) &&
                passes_samples(*candidate, cache_prepared_prefix ? &prepared : nullptr)) {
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
        if (selected_preparation) selected_candidate->prepared = std::move(selected_preparation);
        auto selected = selected_candidate ? std::move(selected_candidate) : baseline;
        const auto training_us = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - training_start)
                .count()
        );
        const auto id = calendar_plan_id(*selected);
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
        const std::scoped_lock lock(cache->mutex);
        SampledCalendar entry{std::move(selected), retain_costs ? std::move(costs) : std::vector<CalendarRowCost>{}};
        if (cache->plans.try_emplace(key, std::move(entry)).second) {
            for (size_t i = 0; i < selected_sample_scores.size(); ++i)
                LOG_INFO(
                    "A5 calendar: COHORT_SCORE sample=%zu base_cycles=%" PRIu64 " selected_cycles=%" PRIu64
                    " pid=%d key=%016" PRIx64,
                    i + 1, sample_baselines[i], selected_sample_scores[i], getpid(), calendar_key_id(key)
                );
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
            const auto replay = evaluate_static_calendar(tasks, cluster_count, *plan, costs, one_us);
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
};

}  // namespace simpler::percounter
