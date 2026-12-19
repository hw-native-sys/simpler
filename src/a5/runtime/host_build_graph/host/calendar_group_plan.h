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

#include <array>
#include <iterator>

#include "calendar_cache.h"
#include "calendar_group_contract.h"
#include "calendar_image.h"

namespace simpler::percounter {

inline bool calendar_sample_cohort(const TaskInput &task) {
    return task.sync_start && !task.inline_completed && !task.has_predicate && !task.may_defer;
}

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

struct CalendarSearch {
    const CalendarPhase &phase;
    uint32_t cluster_count;
    const std::shared_ptr<const CalendarPlan> &baseline;
    bool cache_prepared_prefix;
    uint64_t baseline_cycles{0};
    uint64_t selected_cycles{0};
    const char *selected_variant{"cold"};

    std::shared_ptr<const CalendarPlan> select(
        const std::vector<CalendarRowCost> &costs, const std::vector<std::vector<CalendarRowCost>> &samples,
        const std::vector<CalendarTiming> &records
    ) {
        PhaseOptimizationResult result;
        if (!optimize_sampled_phase(
                phase, cluster_count, baseline, costs, records.empty() ? nullptr : &records, cache_prepared_prefix,
                calendar_plan_id(*baseline), std::chrono::steady_clock::now(), &result, &samples
            ))
            return nullptr;
        baseline_cycles = result.baseline_cycles;
        selected_cycles = result.selected_cycles;
        selected_variant = result.selected_variant;
        return result.selected;
    }
};

struct CalendarGroupObservation {
    CalendarBudget::Lease charge;
    std::vector<CalendarRowCost> costs;
    std::vector<CalendarTiming> records;
    bool conflict{false};

    void record(std::vector<CalendarRowCost> rows, std::vector<CalendarTiming> timing) {
        if (conflict) return;
        if (costs.empty()) {
            conflict = rows.empty();
            costs = std::move(rows);
            records = std::move(timing);
            return;
        }
        // CalendarTiming has cache-line padding. Compare only the device fields.
        conflict =
            !std::equal(
                costs.begin(), costs.end(), rows.begin(), rows.end(),
                [](const auto &a, const auto &b) {
                    return a.occupancy_cycles == b.occupancy_cycles && a.defer_tail_cycles == b.defer_tail_cycles;
                }
            ) ||
            !std::equal(records.begin(), records.end(), timing.begin(), timing.end(), [](const auto &a, const auto &b) {
                return a.start == b.start && a.end == b.end && a.defer_register == b.defer_register &&
                       a.defer_completion == b.defer_completion;
            });
    }
};

struct CalendarGroupPlan {
    std::mutex mutex;
    std::shared_ptr<const CalendarPlan> plan;
    uint32_t samples{0};
    std::map<uint64_t, CalendarGroupObservation> attempts;
};

// Proofs certify a composition of scopes. A proof never owns a training batch.
struct CalendarGroupVersion {
    CalendarStructurePtr outer;
    std::vector<GraphBucketKey> graphs;
    uint64_t outer_hash{0};
    uint64_t domain, generation, storage;
    uint32_t rank, size, samples, clusters;
    CalendarPgoMode mode;
    uint64_t identity, version;
    CalendarBudget::Lease charge{};
    std::vector<size_t> last_invocation{};
};

namespace calendar_group {

inline CalendarStructurePtr snapshot(CalendarCache &cache, CalendarKey key) {
    auto structure = std::make_shared<CalendarStructure>(std::move(key));
    structure->charge = cache.admit(sizeof(CalendarStructure) + calendar_memory::storage(structure->words));
    return structure;
}

inline CalendarStructurePtr snapshot(
    CalendarCache &cache, const Runtime &runtime, const std::vector<TaskInput> &tasks,
    const std::vector<SchedulerTaskMetadata> &metadata
) {
    CalendarStructurePtr prior;
    {
        const std::scoped_lock lock(cache.mutex);
        prior = cache.recent_structure.lock();
    }
    if (prior) {
        size_t index = 0;
        bool equal = true;
        visit_calendar_key(runtime, tasks, metadata, [&](uint64_t word) {
            equal = equal && index < prior->words.size() && prior->words[index] == word;
            ++index;
        });
        if (equal && index == prior->words.size()) return prior;
    }
    return snapshot(cache, make_calendar_key(runtime, tasks, metadata));
}

struct PlanInputs {
    bool cache_enabled{true};
    uint64_t outer_hash{0};
    std::vector<GraphBucketKey> graphs;
    CalendarDfxReference outer_reference;
    std::unordered_map<uint64_t, CalendarDfxReference> graph_references;

    bool bind_graphs(
        const std::vector<GraphInvocationInput> &invocations,
        const std::map<int32_t, simpler::hbg::GraphCalendarHint> &hints
    ) {
        graphs.reserve(invocations.size());
        for (const auto &invocation : invocations) {
            const auto hint = hints.find(static_cast<int32_t>(invocation.shell_task_id));
            if (hint == hints.end() || !hint->second.config_id) return false;
            graphs.push_back({hint->second.config_id, hint->second.calendar_hash});
        }
        return true;
    }
};

inline std::shared_ptr<const CalendarPlan> train_local(
    const CalendarPhaseGroup &g, const CalendarPhase &phase, size_t index, uint32_t clusters,
    const std::shared_ptr<const CalendarPlan> &baseline, std::map<uint64_t, CalendarGroupObservation> batch
) {
    if (batch.empty() || batch.size() != g.samples) return baseline;
    std::vector<std::vector<CalendarRowCost>> samples;
    for (auto &[attempt, observation] : batch) {
        if (attempt >= g.attempt || observation.conflict || observation.costs.empty() ||
            observation.costs.size() != baseline->rows.size())
            return baseline;
        samples.push_back(std::move(observation.costs));
    }
    const auto &records = batch.begin()->second.records;
    CalendarSearch search{phase, clusters, baseline, phase.invocation < 0 && !phase.phase_exit_sync};
    std::shared_ptr<const CalendarPlan> chosen;
    if (samples.size() == 1) {
        chosen = search.select(samples.front(), {}, records);
    } else {
        calendar_detail::Shape shape;
        if (!calendar_detail::describe(phase.tasks, clusters, {}, &shape) || shape.row_count != baseline->rows.size())
            return baseline;
        auto combined = calendar_cohort_costs(phase.tasks, shape, samples);
        chosen = search.select(combined, samples, records);
    }
    if (!chosen) return baseline;
    LOG_INFO(
        "A5 Calendar local attempt=%" PRIu64 " rank=%u phase=%zu baseline=%016" PRIx64 " chosen=%016" PRIx64
        " base_cycles=%" PRIu64 " selected_cycles=%" PRIu64 " variant=%s",
        g.attempt, g.rank, index, calendar_plan_id(*baseline), calendar_plan_id(*chosen), search.baseline_cycles,
        search.selected_cycles, search.selected_variant
    );
    return chosen;
}

inline bool prepare_cold(const CalendarPhase &phase, uint32_t clusters, std::shared_ptr<const CalendarPlan> &output) {
    auto plan = std::make_shared<CalendarPlan>();
    if (!build_static_calendar(phase.tasks, clusters, {}, plan.get(), {.stable_mix_blocks = true})) return false;
    if (phase.invocation < 0 && !phase.phase_exit_sync) {
        auto prepared = std::make_shared<range_calendar_detail::PreparedOrdinaryCalendar>();
        if (!range_calendar_detail::prepare_ordinary_calendar(phase, *plan, clusters, *prepared)) return false;
        plan->prepared = std::move(prepared);
    }
    output = std::move(plan);
    return true;
}

inline bool train_phase(CalendarPgoMode mode, const CalendarPhase &phase) {
    return mode == CalendarPgoMode::Default || (mode == CalendarPgoMode::GraphOnly && phase.invocation >= 0);
}

// A parked native prepare owns the same immutable orchestration until its
// counter lease becomes available. Never retain borrowed phases or descriptors.
struct Binding {
    uint64_t attempt{0};
    uint32_t rank{0};
    CalendarPreparedPlan result{};
    std::vector<RangeCalendarInput> inputs;
    std::vector<std::shared_ptr<GraphCalendarTraining>> training;

    void park(
        const CalendarPhaseGroup &g, std::vector<RangeCalendarInput> ranges,
        std::vector<std::shared_ptr<GraphCalendarTraining>> samples
    ) {
        attempt = g.attempt;
        rank = g.rank;
        result = *g.prepared;
        inputs = std::move(ranges);
        for (auto &input : inputs)
            input.phase = nullptr;
        training = std::move(samples);
    }

    bool resume(
        const CalendarPhaseGroup &g, const std::vector<CalendarPhase> &phases, std::vector<RangeCalendarInput> &ranges,
        std::vector<std::shared_ptr<GraphCalendarTraining>> &samples
    ) {
        if (!g.prepared || attempt != g.attempt || rank != g.rank || phases.size() != inputs.size()) return false;
        *g.prepared = result;
        ranges = std::move(inputs);
        samples = std::move(training);
        for (size_t i = 0; i < phases.size(); ++i)
            ranges[i].phase = &phases[i];
        attempt = 0;
        return true;
    }
};

struct ScopeLookup {
    CalendarOuterKey key;
    CalendarCache::GroupBucket outer;
    std::vector<CalendarCache::GroupBucket> graphs;
    std::array<std::shared_ptr<CalendarGroupVersion>, CALENDAR_MAX_PUBLICATIONS> proofs{};
    const char *miss{"unpublished"};
    std::vector<uint8_t> peers;
    size_t lock_lookups{0};
    size_t exact_comparisons{0};

    bool same_structure(const CalendarStructurePtr &a, const CalendarStructurePtr &b) {
        if (a == b) return true;
        if (a->fingerprint != b->fingerprint) return false;
        ++exact_comparisons;
        return a->words == b->words;
    }

    bool lookup(
        const CalendarPhaseGroup &g, CalendarCache &cache, const PlanInputs &inputs, uint32_t clusters,
        const CalendarStructurePtr &tasks
    ) {
        key = {inputs.outer_hash, tasks->fingerprint};
        graphs.resize(inputs.graphs.size());
        const auto eligible = [&](const auto *bucket) {
            return bucket && (*bucket)->clusters == clusters && (*bucket)->samples == g.samples;
        };
        {
            const std::scoped_lock lock(cache.mutex);
            peers.swap(cache.probe_buffer);
            if (inputs.cache_enabled) {
                ++lock_lookups;
                const auto *bucket = cache.controlled_outer.find_and_touch(key);
                if (eligible(bucket)) outer = *bucket;

                for (size_t i = 0; i < graphs.size(); ++i) {
                    ++lock_lookups;
                    const auto *bucket = cache.controlled_graphs.find_and_touch(inputs.graphs[i]);
                    if (eligible(bucket)) graphs[i] = *bucket;
                }
            }
            if (g.plan_version) {
                if (!g.publications || !g.allgather || g.publications[0].version != g.plan_version) return false;
                for (size_t i = 0; i < proofs.size() && g.publications[i].identity; ++i) {
                    const auto &p = g.publications[i];
                    if (!p.version || p.version == UINT64_MAX || (p.train && !g.samples)) return false;
                    ++lock_lookups;
                    const auto *proof = cache.group_versions.find(p.identity);
                    if (proof && (*proof)->version == p.version) proofs[i] = *proof;
                }
            }
        }
        // The fingerprint is an index only. Exact comparisons run outside the cache lock.
        if (outer && !same_structure(outer->structure, tasks)) outer.reset();
        return true;
    }

    bool probe(
        const CalendarPhaseGroup &g, const PlanInputs &inputs, const CalendarStructurePtr &tasks, CalendarPgoMode mode,
        uint32_t clusters, uint32_t samples, std::shared_ptr<CalendarGroupVersion> &current, bool &advance
    ) {
        if (!g.plan_version) return true;
        static_assert(CALENDAR_MAX_PUBLICATIONS <= 8);
        uint8_t present = 0;
        if (inputs.cache_enabled && !outer) miss = "outer";
        else if (inputs.cache_enabled && std::find(graphs.begin(), graphs.end(), nullptr) != graphs.end())
            miss = "graph";
        else {
            miss = "version";
            for (size_t i = 0; i < proofs.size(); ++i) {
                if (!proofs[i]) continue;
                const auto &p = *proofs[i];
                miss = "structure";
                if (p.domain != g.group_id || p.generation != g.generation || p.storage != g.storage_identity ||
                    p.rank != g.rank || p.size != g.size || p.samples != samples || p.mode != mode ||
                    p.clusters != clusters || p.outer_hash != inputs.outer_hash || p.graphs != inputs.graphs ||
                    ((!outer || p.outer != outer->structure) && !same_structure(p.outer, tasks)))
                    continue;
                present |= 1u << i;
            }
        }
        // Each prepare borrows its own buffer. Never hold the cache mutex
        // across the exchange or retain storage in a reloadable SO's TLS.
        peers.resize(g.size);
        if (g.allgather(g.context, &present, sizeof(present), peers.data(), peers.size()) || peers[g.rank] != present)
            return false;
        uint8_t common = present;
        for (uint8_t mask : peers)
            common &= mask;
        if (common) {
            const auto i = __builtin_ctz(static_cast<unsigned>(common));
            current = proofs[i];
            advance = g.publications[i].train;
        } else if (present) miss = "peer";
        return true;
    }
};

inline bool prepare_scope(
    const CalendarPhaseGroup &g, uint32_t clusters, size_t index, const std::shared_ptr<CalendarGroupPlan> &state,
    const std::shared_ptr<CalendarBudget> &pool, RangeCalendarInput &input,
    std::shared_ptr<GraphCalendarTraining> &training
) {
    std::unique_lock lock(state->mutex);
    input.plan = state->plan;
    if (!state->samples) return true;
    if (state->attempts.size() == state->samples) {
        decltype(state->attempts) batch;
        batch.swap(state->attempts);
        state->samples = 0;
        lock.unlock();
        auto chosen = train_local(g, *input.phase, index, clusters, input.plan, std::move(batch));
        lock.lock();
        if (chosen != input.plan) {
            auto lease =
                CalendarBudget::acquire(pool, sizeof(*state) + sizeof(state) + calendar_memory::storage(*chosen));
            if (lease) input.plan = state->plan = CalendarBudget::pin(std::move(chosen), std::move(lease));
            else {
                input.status = "BUDGET";
                return true;
            }
        }
        input.status = "TRAIN";
        return true;
    }
    const auto attempt = g.attempt;
    if (!state->attempts.try_emplace(attempt).second) return false;
    if (state->attempts.size() == state->samples) g.prepared->flags |= CALENDAR_PLAN_TRAIN_NEXT;
    lock.unlock();
    auto sample = std::make_shared<GraphCalendarTraining>();
    sample->baseline = input.plan;
    sample->cluster_count = clusters;
    sample->copy_phase(*input.phase);
    auto charge = CalendarBudget::acquire(pool, sizeof(*sample) + calendar_memory::storage(sample->phase));
    if (!charge) {
        input.status = "BUDGET";
        return true;
    }
    sample->record_group_observation = [weak = std::weak_ptr<CalendarGroupPlan>(state), attempt,
                                        charge](auto costs, auto records) {
        const auto state = weak.lock();
        if (!state) return;
        const std::scoped_lock lock(state->mutex);
        const auto found = state->attempts.find(attempt);
        if (found == state->attempts.end()) return;
        auto &observation = found->second;
        if (!observation.charge) {
            observation.charge = CalendarBudget::acquire(
                charge->pool, calendar_memory::storage(costs) + calendar_memory::storage(records)
            );
            if (!observation.charge) {
                observation.conflict = true;
                return;
            }
        }
        observation.record(std::move(costs), std::move(records));
    };
    training = std::move(sample);
    input.sample = true;
    return true;
}

inline bool prepare(
    const CalendarPhaseGroup &g, CalendarCache &cache, const CalendarStructurePtr &tasks, CalendarPgoMode mode,
    bool feedback, uint32_t clusters, const std::vector<CalendarPhase> &phases, std::vector<RangeCalendarInput> &inputs,
    std::vector<std::shared_ptr<GraphCalendarTraining>> &training, const PlanInputs &buckets = {}
) {
    if (!valid_group(g, g.samples) || phases.empty()) return false;
    const bool eligible = feedback && std::any_of(phases.begin(), phases.end(), [mode](const auto &phase) {
                              return train_phase(mode, phase);
                          });
    const uint32_t samples = eligible ? g.samples : 0;
    ScopeLookup lookup;
    std::shared_ptr<CalendarGroupVersion> current;
    bool advance = false;
    if (!lookup.lookup(g, cache, buckets, clusters, tasks) ||
        !lookup.probe(g, buckets, tasks, mode, clusters, samples, current, advance))
        return false;
    if (!current && !validate_contract(g, g.samples, phases)) return false;
    const auto structure = current ? current->outer : lookup.outer ? lookup.outer->structure : tasks;
    auto selected = current;
    if (!current) {
        selected = std::make_shared<CalendarGroupVersion>(CalendarGroupVersion{
            structure, buckets.graphs, buckets.outer_hash, g.group_id, g.generation, g.storage_identity, g.rank, g.size,
            samples, clusters, mode, g.attempt, 1
        });
    } else if (advance) {
        selected = std::make_shared<CalendarGroupVersion>(*current);
        ++selected->version;
    }
    if (!current) {
        std::map<GraphBucketKey, size_t> last;
        selected->last_invocation.resize(phases.size());
        for (size_t i = phases.size(); i-- > 0;) {
            const int32_t inv = phases[i].invocation;
            if (inv < 0) continue;
            if (static_cast<size_t>(inv) >= buckets.graphs.size()) return false;
            selected->last_invocation[i] = last.emplace(buckets.graphs[inv], i).first->second;
        }
        if (structure->charge)
            selected->charge = cache.admit(
                sizeof(*selected) + calendar_memory::storage(selected->graphs) +
                calendar_memory::storage(selected->last_invocation)
            );
    }
    if (selected->last_invocation.size() != phases.size()) return false;
    bool admitted = bool(selected->charge);
    *g.prepared = {selected->identity, selected->version, samples, 0};
    inputs.assign(phases.size(), {});
    training.assign(phases.size(), nullptr);
    auto make_bucket = [&](CalendarDfxReference reference) {
        auto bucket = std::make_shared<CalendarGroupBucket>();
        bucket->clusters = clusters;
        bucket->samples = g.samples;
        const auto bytes = sizeof(*bucket) + (reference ? calendar_memory::storage(*reference) : 0);
        if (admitted) bucket->charge = cache.admit(bytes);
        if (!bucket->charge) admitted = false;
        bucket->reference_structure = std::move(reference);
        return bucket;
    };
    auto new_outer = buckets.cache_enabled && !lookup.outer ? make_bucket(buckets.outer_reference) : nullptr;
    if (new_outer) new_outer->structure = structure;
    size_t ordinary = 0;
    for (size_t n = phases.size(); n > 0; --n) {
        const size_t i = n - 1;
        const auto &phase = phases[i];
        auto &input = inputs[i];
        input.phase = &phase;
        input.controlled = true;
        input.cacheable = buckets.cache_enabled;
        if (!input.cacheable) {
            input.status = "BYPASS";
            if (!prepare_cold(phase, clusters, input.plan)) return false;
            continue;
        }
        std::shared_ptr<CalendarGroupBucket> fresh;
        std::shared_ptr<CalendarGroupPlan> state;
        if (phase.invocation < 0) {
            if (new_outer) fresh = new_outer;
            else {
                if (ordinary >= lookup.outer->phases.size()) return false;
                state = lookup.outer->phases[ordinary];
            }
            ++ordinary;
        } else {
            const size_t inv = phase.invocation;
            if (inv >= buckets.graphs.size()) return false;
            const auto &key = buckets.graphs[inv];
            const size_t last = selected->last_invocation[i];
            if (last != i) {
                input.plan = inputs[last].plan;
                input.cacheable = inputs[last].cacheable;
                input.status = "REUSE";
                continue;
            }
            if (lookup.graphs[inv]) state = lookup.graphs[inv]->phases.front();
            else {
                const auto ref = buckets.graph_references.find(key.config_id);
                fresh = make_bucket(ref == buckets.graph_references.end() ? nullptr : ref->second);
                lookup.graphs[inv] = fresh;
            }
        }
        // Only a miss chooses whether to arm training. A non-training
        // hit can borrow a pending seed without consuming its observations.
        const bool train = feedback && train_phase(mode, phase);
        if (fresh) {
            state = std::make_shared<CalendarGroupPlan>();
            if (!prepare_cold(phase, clusters, state->plan)) return false;
            const size_t bytes = sizeof(*state) + sizeof(state) +
                                 (train ? samples : 0) * sizeof(CalendarGroupObservation) +
                                 calendar_memory::storage(*state->plan);
            auto lease = admitted ? cache.admit(bytes) : nullptr;
            if (!lease) {
                admitted = false;
                input.cacheable = false;
                input.status = "BUDGET";
                input.plan = std::move(state->plan);
                continue;
            }
            state->plan = CalendarBudget::pin(std::move(state->plan), std::move(lease));
            state->samples = train ? samples : 0;
            fresh->phases.push_back(state);
            input.status = "BUILD";
        }
        if (!train) {
            const std::scoped_lock lock(state->mutex);
            input.plan = state->plan;
        } else if (!prepare_scope(g, clusters, i, state, cache.budget, input, training[i])) return false;
    }
    if (admitted) {
        const std::scoped_lock lock(cache.mutex);
        if (lookup.peers.capacity() > cache.probe_buffer.capacity()) cache.probe_buffer.swap(lookup.peers);
        cache.recent_structure = structure;
        const auto *found = cache.group_versions.find_and_touch(selected->identity);
        if (found && *found != current) return false;
        if (new_outer) cache.controlled_outer.insert_or_assign(lookup.key, std::move(new_outer));
        if (!current && buckets.cache_enabled) {
            for (size_t i = 0; i < phases.size(); ++i) {
                const auto inv = phases[i].invocation;
                if (inv >= 0 && selected->last_invocation[i] == i)
                    cache.controlled_graphs.insert_or_assign(buckets.graphs[inv], lookup.graphs[inv]);
            }
        }
        if (!current || (advance && found)) cache.group_versions.insert_or_assign(selected->identity, selected);
    } else {
        for (auto &input : inputs)
            input.cacheable = false;
    }
    if (HostLogger::get_instance().is_enabled(simpler::log::LogLevel::INFO)) {
        // The proof only receives config and bucket IDs. The only deep Graph
        // copies in controlled planning belong to sampled feedback callbacks.
        size_t graph_copy_bytes = 0;
        for (const auto &sample : training) {
            if (sample && sample->phase.invocation >= 0) graph_copy_bytes += calendar_memory::storage(sample->phase);
        }
        LOG_INFO(
            "A5 Calendar probe attempt=%" PRIu64 " rank=%u reason=%s graph_keys=%zu graph_copy_bytes=%zu "
            "lock_lookups=%zu unlocked_compares=%zu host_bytes=%zu host_peak=%zu",
            g.attempt, g.rank,
            !admitted ? "budget" :
            current   ? "hit" :
                        lookup.miss,
            buckets.graphs.size(), graph_copy_bytes, lookup.lock_lookups, lookup.exact_comparisons,
            cache.budget->used.load(std::memory_order_relaxed), cache.budget->peak.load(std::memory_order_relaxed)
        );
    }
    return true;
}

}  // namespace calendar_group
}  // namespace simpler::percounter
