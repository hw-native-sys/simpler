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

#include "aicpu_topology_probe.h"

#include <dlfcn.h>

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_map>

#include "common/platform_config.h"
#include "common/aicpu_die_map.h"
#include "common/unified_log.h"

namespace simpler::a5 {

using detail::CpuTopologyData;
using detail::CpuTopologyEntry;
using detail::kCpuOccupancyBits;

uint32_t pack_aicpu_cpu_die_map(const AicpuTopology &topology) {
    // Partially-good layouts do not establish correspondence with the AICore
    // physical-die numbering. Occupancy-only data has no physical CPU identity.
    if (topology.scenario_type != AicpuScenarioType::kFg || topology.generic_selection_only ||
        topology.source == AicpuTopologySource::kOccupyFallback) {
        return kUnknownAicpuDieMap;
    }
    uint32_t packed = kUnknownAicpuDieMap;
    uint32_t seen = 0;
    for (const AicpuLogicalCpu &cpu : topology.os_schedulable_cpus) {
        if (cpu.cpu_id < 0 || cpu.cpu_id >= kAicpuDieMapCpuCount || cpu.phy_cpu_id < 0 || cpu.phy_cpu_id >= 8 ||
            cpu.die_id != cpu.phy_cpu_id / 4 || (seen & (1u << cpu.cpu_id)) != 0) {
            return kUnknownAicpuDieMap;
        }
        seen |= 1u << cpu.cpu_id;
        packed = aicpu_die_map_set(packed, cpu.cpu_id, cpu.die_id);
    }
    return packed;
}

namespace {

constexpr char kVerifiedFallbackSoc[] = "Ascend950PR_9579";
constexpr uint64_t kVerifiedFallbackOccupy = 0x3e;

bool fill_cpu_topo_from_json(
    const char *soc_name, uint64_t occupy, CpuTopologyData &out, bool &out_generic_selection_only,
    std::vector<int32_t> &out_pinned_allowed_cpus, bool hbg_aicpu_profile
);

}  // namespace

bool derive_topology_from_occupy(const char *soc_name, uint64_t occupy, std::vector<AicpuLogicalCpu> &out_user_cpus) {
    out_user_cpus.clear();
#if defined(__aarch64__)
    (void)soc_name;
    (void)occupy;
    return false;
#elif defined(__x86_64__)
    if (soc_name == nullptr || std::strcmp(soc_name, kVerifiedFallbackSoc) != 0 || occupy != kVerifiedFallbackOccupy) {
        return false;
    }
#else
    (void)soc_name;
    (void)occupy;
    return false;
#endif
    for (int32_t cpu_id = 0; cpu_id < static_cast<int32_t>(kCpuOccupancyBits); ++cpu_id) {
        if (((occupy >> cpu_id) & 1ULL) == 0) continue;
        AicpuLogicalCpu cpu{};
        cpu.cpu_id = cpu_id;
        cpu.phy_cpu_id = cpu_id;
        cpu.hyperthread_id = 0;
        cpu.cluster_id = cpu.phy_cpu_id / 2;
        cpu.die_id = cpu.phy_cpu_id / 4;
        out_user_cpus.push_back(cpu);
    }
    return !out_user_cpus.empty();
}

bool enumerate_cpus_from_occupy(uint64_t occupy, std::vector<AicpuLogicalCpu> &out_user_cpus) {
    out_user_cpus.clear();
    for (int32_t cpu_id = 0; cpu_id < static_cast<int32_t>(kCpuOccupancyBits); ++cpu_id) {
        if (((occupy >> cpu_id) & 1ULL) == 0) continue;
        AicpuLogicalCpu cpu{};
        cpu.cpu_id = cpu_id;
        cpu.phy_cpu_id = -1;
        cpu.hyperthread_id = -1;
        cpu.cluster_id = -1;
        cpu.die_id = -1;
        out_user_cpus.push_back(cpu);
    }
    return !out_user_cpus.empty();
}

namespace {
bool validate_cpu_topology(const std::vector<AicpuLogicalCpu> &cpus);
bool validate_cpu_ids(const std::vector<AicpuLogicalCpu> &cpus);
std::vector<int32_t> clusters_of(const std::vector<AicpuLogicalCpu> &cpus);
bool has_schedulable_smt_pair(const std::vector<AicpuLogicalCpu> &cpus);
void cpu_topo_to_logical(const CpuTopologyData &topo, std::vector<AicpuLogicalCpu> &out);
}  // namespace

bool detail::build_aicpu_topology(
    const AicpuDeviceOccupancy &device_occupancy, const char *soc_name, bool driver_topology_available,
    const CpuTopologyData &topo, AicpuTopology &out_topology, bool hbg_aicpu_profile
) {
    out_topology = {};
    out_topology.device_occupancy = device_occupancy;
    if (!device_occupancy.occupy_valid || device_occupancy.occupy == 0) return false;

    if (soc_name != nullptr) out_topology.soc_name = soc_name;

    std::vector<AicpuLogicalCpu> all_cpus;
    const char *source = "driver";
    bool occupy_only_fallback = false;
    if (!driver_topology_available) {
        if (load_cpu_topo_from_json(
                soc_name, device_occupancy.occupy, all_cpus, &out_topology.generic_selection_only,
                &out_topology.pinned_allowed_cpus, hbg_aicpu_profile
            )) {
            source = "json_fallback";
            out_topology.source = AicpuTopologySource::kJsonFallback;
            out_topology.logical_cpu_count = static_cast<uint32_t>(all_cpus.size());
        } else if (enumerate_cpus_from_occupy(device_occupancy.occupy, all_cpus)) {
            source = "occupy_fallback";
            out_topology.source = AicpuTopologySource::kOccupyFallback;
            occupy_only_fallback = true;
            out_topology.logical_cpu_count = static_cast<uint32_t>(all_cpus.size());
        } else {
            return false;
        }
    } else {
        if (topo.total_nums == 0 || topo.total_nums > kCpuOccupancyBits) return false;
        for (uint32_t i = 0; i < topo.total_nums; ++i) {
            if (topo.cpus[i].cpu_id >= kCpuOccupancyBits) return false;
        }
        out_topology.logical_cpu_count = topo.total_nums;
        cpu_topo_to_logical(topo, all_cpus);
    }
    LOG_INFO(
        "aicpu_topology_probe: CPU_TOPO source=%s soc=%s logical=%u", source,
        out_topology.soc_name.empty() ? "(unknown)" : out_topology.soc_name.c_str(), out_topology.logical_cpu_count
    );

    std::sort(all_cpus.begin(), all_cpus.end(), [](const auto &a, const auto &b) {
        return a.cpu_id < b.cpu_id;
    });
    for (const auto &cpu : all_cpus) {
        if (cpu.cpu_id < 64 && ((device_occupancy.occupy >> cpu.cpu_id) & 1ULL) != 0) {
            out_topology.os_schedulable_cpus.push_back(cpu);
        }
    }
    const bool valid_cpus = occupy_only_fallback ? validate_cpu_ids(all_cpus) : validate_cpu_topology(all_cpus);
    const bool valid_schedulable = occupy_only_fallback ? validate_cpu_ids(out_topology.os_schedulable_cpus) :
                                                          validate_cpu_topology(out_topology.os_schedulable_cpus);
    if (!valid_cpus || !valid_schedulable || out_topology.os_schedulable_cpus.empty()) {
        out_topology = {};
        return false;
    }
    std::vector<int32_t> preferred;
    if (hbg_aicpu_profile && out_topology.soc_name == "Ascend950PR_957b" && device_occupancy.occupy == 0xf8) {
        preferred = {4, 5, 6, 7};
    } else if (hbg_aicpu_profile && out_topology.soc_name == "Ascend950DT_9592" && device_occupancy.occupy == 0xfe) {
        preferred = {2, 3, 6, 7};
    }
    if (!preferred.empty()) {
        const bool all_available = std::all_of(preferred.begin(), preferred.end(), [&](int32_t id) {
            return std::any_of(
                out_topology.os_schedulable_cpus.begin(), out_topology.os_schedulable_cpus.end(),
                [id](const auto &cpu) {
                    return cpu.cpu_id == id;
                }
            );
        });
        if (all_available) out_topology.pinned_allowed_cpus = preferred;
    }
    if (!occupy_only_fallback) {
        out_topology.surviving_cluster_ids = clusters_of(all_cpus);
        out_topology.scheduler_smt_enabled = has_schedulable_smt_pair(out_topology.os_schedulable_cpus);
        out_topology.scenario_type =
            classify_aicpu_scenario(out_topology.logical_cpu_count, all_cpus, out_topology.os_schedulable_cpus);
    }

    {
        std::ostringstream dies_os, clusters_os, smt_os, sched_os;
        std::set<int32_t> dies;
        for (const auto &cpu : all_cpus)
            dies.insert(cpu.die_id);
        for (int32_t d : dies) {
            if (dies_os.tellp() > 0) dies_os << ',';
            dies_os << d;
        }
        for (size_t i = 0; i < out_topology.surviving_cluster_ids.size(); ++i) {
            if (i) clusters_os << ',';
            clusters_os << out_topology.surviving_cluster_ids[i];
        }
        std::unordered_map<int32_t, std::vector<int32_t>> phy_to_cpus;
        for (const auto &cpu : all_cpus)
            phy_to_cpus[cpu.phy_cpu_id].push_back(cpu.cpu_id);
        for (auto &entry : phy_to_cpus) {
            auto &ids = entry.second;
            if (ids.size() < 2) continue;
            std::sort(ids.begin(), ids.end());
            if (smt_os.tellp() > 0) smt_os << ',';
            smt_os << "phy" << entry.first << ':';
            for (size_t i = 0; i < ids.size(); ++i) {
                if (i) smt_os << '+';
                smt_os << ids[i];
            }
        }
        for (size_t i = 0; i < out_topology.os_schedulable_cpus.size(); ++i) {
            if (i) sched_os << ',';
            sched_os << out_topology.os_schedulable_cpus[i].cpu_id;
        }
        LOG_DEBUG(
            "aicpu_topology: scenario=%s dies=[%s] clusters=[%s] smt_pairs=[%s] "
            "schedulable=[%s] scheduler_smt_enabled=%d logical=%u",
            aicpu_scenario_name(out_topology.scenario_type), dies_os.str().c_str(), clusters_os.str().c_str(),
            smt_os.str().c_str(), sched_os.str().c_str(), out_topology.scheduler_smt_enabled ? 1 : 0,
            out_topology.logical_cpu_count
        );
    }
    return true;
}

namespace {

// Step 1 — return indices into `user_cpus` for n_sched threads placed
// inside the tightest unit available.
//
// The unit is identified by a predicate over `user_cpus` (same cluster,
// same die). For each candidate unit, we count its logical cpus; if any
// has >= n_sched we pick the highest-id unit (tiebreaker: closer to die
// 1 / cluster 3).
//
// "Fill phys round-robin": within the chosen unit, sort entries by
// (phy_cpu_id ASC, hyperthread_id ASC), then pick the first n_sched in
// the order [ph_a ht_0, ph_b ht_0, ..., ph_a ht_1, ph_b ht_1, ...].
// This consumes all ht=0 logical cpus first before doubling onto SMT
// siblings.
template <class GetGroup>
bool try_fit_in_one(
    const std::vector<AicpuLogicalCpu> &user_cpus, int32_t n_sched, GetGroup get_group,
    std::vector<int32_t> &out_sched_indices
) {
    // Build group buckets, indexed by group id; group ids are dense small
    // ints (cluster_id ∈ [0, ~3], die_id ∈ [0, 1]).
    int32_t max_group = -1;
    for (const auto &c : user_cpus)
        max_group = std::max(max_group, get_group(c));
    if (max_group < 0) return false;

    std::vector<std::vector<int32_t>> buckets(max_group + 1);
    for (int32_t i = 0; i < static_cast<int32_t>(user_cpus.size()); ++i) {
        buckets[get_group(user_cpus[i])].push_back(i);
    }

    // Pick the highest-id group with enough logical cpus.
    int32_t chosen = -1;
    for (int32_t g = max_group; g >= 0; --g) {
        if (static_cast<int32_t>(buckets[g].size()) >= n_sched) {
            chosen = g;
            break;
        }
    }
    if (chosen < 0) return false;

    // Within the chosen unit, lay out by (phy_cpu_id ASC, hyperthread_id ASC,
    // cpu_id ASC). This pairs SMT siblings adjacently in the output:
    //   sched 0 = phy_a ht 0
    //   sched 1 = phy_a ht 1   (SMT sibling of sched 0)
    //   sched 2 = phy_b ht 0
    //   sched 3 = phy_b ht 1   (SMT sibling of sched 2)
    // Matches the confirmed user-facing layout (see commit message / the
    // discussion in src/a5/docs/hardware.md "CANN AICPU thread dispatch").
    std::vector<int32_t> ordered = buckets[chosen];
    std::sort(ordered.begin(), ordered.end(), [&](int32_t a, int32_t b) {
        const auto &ca = user_cpus[a];
        const auto &cb = user_cpus[b];
        if (ca.phy_cpu_id != cb.phy_cpu_id) return ca.phy_cpu_id < cb.phy_cpu_id;
        if (ca.hyperthread_id != cb.hyperthread_id) return ca.hyperthread_id < cb.hyperthread_id;
        return ca.cpu_id < cb.cpu_id;
    });

    out_sched_indices.assign(ordered.begin(), ordered.begin() + n_sched);
    return true;
}

// Step 1.3 — spread across dies. We just take the first n_sched cpus from
// `user_cpus` sorted by cpu_id; this guarantees a deterministic result.
void fit_spread(const std::vector<AicpuLogicalCpu> &user_cpus, int32_t n_sched, std::vector<int32_t> &out_indices) {
    out_indices.clear();
    for (int32_t i = 0;
         i < static_cast<int32_t>(user_cpus.size()) && static_cast<int32_t>(out_indices.size()) < n_sched; ++i) {
        out_indices.push_back(i);
    }
}

// Pick the lowest cpu_id from `user_cpus` that satisfies `pred` AND is
// not already in `used`. Returns -1 if no candidate.
template <class Pred>
int32_t
pick_lowest_for_orch(const std::vector<AicpuLogicalCpu> &user_cpus, const std::vector<int32_t> &used, Pred pred) {
    int32_t best = -1;
    for (int32_t i = 0; i < static_cast<int32_t>(user_cpus.size()); ++i) {
        if (std::find(used.begin(), used.end(), i) != used.end()) continue;
        if (!pred(user_cpus[i])) continue;
        if (best < 0 || user_cpus[i].cpu_id < user_cpus[best].cpu_id) best = i;
    }
    return best;
}

}  // namespace

bool compute_allowed_cpus(
    const std::vector<AicpuLogicalCpu> &user_cpus, int32_t n_sched, int32_t n_orch,
    std::vector<int32_t> &out_allowed_cpus
) {
    out_allowed_cpus.clear();
    if (n_sched < 0 || n_orch < 0) return false;
    if (static_cast<int32_t>(user_cpus.size()) < n_sched + n_orch) return false;

    // Step 1 — place sched.
    std::vector<int32_t> sched_indices;
    auto by_cluster = [](const AicpuLogicalCpu &c) {
        return c.cluster_id;
    };
    auto by_die = [](const AicpuLogicalCpu &c) {
        return c.die_id;
    };
    if (n_sched > 0) {
        if (!try_fit_in_one(user_cpus, n_sched, by_cluster, sched_indices)) {
            if (!try_fit_in_one(user_cpus, n_sched, by_die, sched_indices)) {
                fit_spread(user_cpus, n_sched, sched_indices);
            }
        }
        if (static_cast<int32_t>(sched_indices.size()) != n_sched) return false;
    }

    // Step 2 — place orch with priority same-cluster > same-die > spread.
    // We currently expect n_orch == 1 but keep the loop general.
    std::vector<int32_t> orch_indices;
    for (int32_t k = 0; k < n_orch; ++k) {
        std::vector<int32_t> taken = sched_indices;
        taken.insert(taken.end(), orch_indices.begin(), orch_indices.end());

        // Determine the cluster_ids / die_ids occupied by sched so far.
        auto sched_has_cluster = [&](int32_t cid) {
            for (int32_t i : sched_indices)
                if (user_cpus[i].cluster_id == cid) return true;
            return false;
        };
        auto sched_has_die = [&](int32_t did) {
            for (int32_t i : sched_indices)
                if (user_cpus[i].die_id == did) return true;
            return false;
        };

        // 2.1 — same cluster as any sched.
        int32_t pick = pick_lowest_for_orch(user_cpus, taken, [&](const AicpuLogicalCpu &c) {
            return sched_has_cluster(c.cluster_id);
        });
        // 2.2 — fall back to same die.
        if (pick < 0) {
            pick = pick_lowest_for_orch(user_cpus, taken, [&](const AicpuLogicalCpu &c) {
                return sched_has_die(c.die_id);
            });
        }
        // 2.3 — spread (any free cpu).
        if (pick < 0) {
            pick = pick_lowest_for_orch(user_cpus, taken, [](const AicpuLogicalCpu &) {
                return true;
            });
        }
        if (pick < 0) return false;
        orch_indices.push_back(pick);
    }

    // Emit in the canonical [sched..., orch...] order.
    for (int32_t i : sched_indices)
        out_allowed_cpus.push_back(user_cpus[i].cpu_id);
    for (int32_t i : orch_indices)
        out_allowed_cpus.push_back(user_cpus[i].cpu_id);
    return true;
}

namespace {

auto topology_key(const AicpuLogicalCpu &cpu) {
    return std::make_tuple(cpu.die_id, cpu.cluster_id, cpu.phy_cpu_id, cpu.hyperthread_id, cpu.cpu_id);
}

bool validate_cpu_topology(const std::vector<AicpuLogicalCpu> &cpus) {
    std::set<int32_t> cpu_ids;
    std::set<std::pair<int32_t, int32_t>> physical_threads;
    for (const auto &cpu : cpus) {
        if (cpu.cpu_id < 0 || cpu.phy_cpu_id < 0 || cpu.cluster_id < 0 || cpu.die_id < 0) return false;
        if (cpu.hyperthread_id < 0 || cpu.hyperthread_id > 1) return false;
        if (!cpu_ids.insert(cpu.cpu_id).second) return false;
        if (!physical_threads.emplace(cpu.phy_cpu_id, cpu.hyperthread_id).second) return false;
    }
    return true;
}

bool validate_cpu_ids(const std::vector<AicpuLogicalCpu> &cpus) {
    std::set<int32_t> cpu_ids;
    for (const auto &cpu : cpus) {
        if (cpu.cpu_id < 0 || !cpu_ids.insert(cpu.cpu_id).second) return false;
    }
    return true;
}

size_t count_set_bits(uint64_t value) {
    size_t count = 0;
    while (value != 0) {
        value &= value - 1;
        ++count;
    }
    return count;
}

bool cpu_ids_are_covered_by_occupy(const std::vector<AicpuLogicalCpu> &cpus, uint64_t occupy) {
    return std::all_of(cpus.begin(), cpus.end(), [occupy](const AicpuLogicalCpu &cpu) {
        return cpu.cpu_id >= 0 && cpu.cpu_id < 64 && ((occupy >> cpu.cpu_id) & 1ULL) != 0;
    });
}

std::vector<int32_t> clusters_of(const std::vector<AicpuLogicalCpu> &cpus) {
    std::set<int32_t> clusters;
    for (const auto &cpu : cpus)
        clusters.insert(cpu.cluster_id);
    return {clusters.begin(), clusters.end()};
}

bool has_schedulable_smt_pair(const std::vector<AicpuLogicalCpu> &cpus) {
    std::set<std::pair<int32_t, int32_t>> threads;
    for (const auto &cpu : cpus)
        threads.emplace(cpu.phy_cpu_id, cpu.hyperthread_id);
    for (const auto &cpu : cpus) {
        if (threads.count({cpu.phy_cpu_id, 0}) != 0 && threads.count({cpu.phy_cpu_id, 1}) != 0) return true;
    }
    return false;
}

std::vector<AicpuLogicalCpu> sorted_cpus(const std::vector<AicpuLogicalCpu> &cpus) {
    std::vector<AicpuLogicalCpu> ordered = cpus;
    std::sort(ordered.begin(), ordered.end(), [](const auto &a, const auto &b) {
        return topology_key(a) < topology_key(b);
    });
    return ordered;
}

int proximity_rank(const AicpuLogicalCpu &cpu, const AicpuLogicalCpu &orch) {
    if (cpu.cluster_id == orch.cluster_id) return 0;
    if (cpu.die_id == orch.die_id) return 1;
    return 2;
}

// Prefer the die with the most schedulable threads; tie → higher die_id.
int32_t preferred_die_id(const std::vector<AicpuLogicalCpu> &pool) {
    std::unordered_map<int32_t, int32_t> counts;
    for (const auto &cpu : pool)
        ++counts[cpu.die_id];
    int32_t best_die = -1;
    int32_t best_count = -1;
    for (const auto &entry : counts) {
        if (entry.second > best_count || (entry.second == best_count && entry.first > best_die)) {
            best_count = entry.second;
            best_die = entry.first;
        }
    }
    return best_die;
}

bool pick_orchestrator_primary(const std::vector<AicpuLogicalCpu> &pool, AicpuLogicalCpu &out_orch) {
    const int32_t die = preferred_die_id(pool);
    if (die < 0) return false;
    std::vector<AicpuLogicalCpu> primaries;
    for (const auto &cpu : pool) {
        if (cpu.die_id == die && cpu.hyperthread_id == 0) primaries.push_back(cpu);
    }
    if (primaries.empty()) return false;
    out_orch = sorted_cpus(primaries).back();
    return true;
}

}  // namespace

AicpuScenarioType classify_aicpu_scenario(
    uint32_t logical_cpu_count, const std::vector<AicpuLogicalCpu> &all_logical_cpus,
    const std::vector<AicpuLogicalCpu> &os_schedulable_cpus
) {
    // FG/PG1/PG2 come from cluster/die layout only. Scheduler SMT
    // availability is an orthogonal topology property, not a scenario.
    if (!validate_cpu_topology(all_logical_cpus) || !validate_cpu_topology(os_schedulable_cpus) ||
        logical_cpu_count != all_logical_cpus.size()) {
        return AicpuScenarioType::kUnknown;
    }
    for (const auto &candidate : os_schedulable_cpus) {
        auto it = std::find_if(all_logical_cpus.begin(), all_logical_cpus.end(), [&](const auto &cpu) {
            return cpu.cpu_id == candidate.cpu_id && cpu.phy_cpu_id == candidate.phy_cpu_id &&
                   cpu.hyperthread_id == candidate.hyperthread_id;
        });
        if (it == all_logical_cpus.end()) return AicpuScenarioType::kUnknown;
    }
    const auto clusters = clusters_of(all_logical_cpus);
    std::set<int32_t> dies;
    std::unordered_map<int32_t, int32_t> clusters_per_die;
    for (const auto &cpu : all_logical_cpus)
        dies.insert(cpu.die_id);
    for (int32_t cluster : clusters)
        ++clusters_per_die[cluster / 2];

    if (clusters.size() == 4 && dies == std::set<int32_t>({0, 1}) && clusters_per_die[0] == 2 &&
        clusters_per_die[1] == 2) {
        return AicpuScenarioType::kFg;
    }
    if (clusters.size() == 3 && dies == std::set<int32_t>({0, 1}) &&
        ((clusters_per_die[0] == 2 && clusters_per_die[1] == 1) ||
         (clusters_per_die[0] == 1 && clusters_per_die[1] == 2))) {
        return AicpuScenarioType::kPg1;
    }
    if (clusters.size() == 2 && dies == std::set<int32_t>({0, 1}) && clusters_per_die[0] == 1 &&
        clusters_per_die[1] == 1) {
        return AicpuScenarioType::kPg2;
    }
    return AicpuScenarioType::kUnknown;
}

bool compute_unknown_allowed_cpus(
    const AicpuTopology &topology, int32_t active_count, std::vector<int32_t> &out_allowed_cpus
) {
    out_allowed_cpus.clear();
    if (active_count < 2 || active_count > 5 || !validate_cpu_ids(topology.os_schedulable_cpus) ||
        topology.os_schedulable_cpus.size() < static_cast<size_t>(active_count)) {
        return false;
    }
    const bool has_topology = validate_cpu_topology(topology.os_schedulable_cpus);
    auto ordered = has_topology ? sorted_cpus(topology.os_schedulable_cpus) : topology.os_schedulable_cpus;
    if (!has_topology) {
        std::sort(ordered.begin(), ordered.end(), [](const auto &a, const auto &b) {
            return a.cpu_id < b.cpu_id;
        });
    }
    std::vector<int32_t> selected;
    selected.reserve(static_cast<size_t>(active_count));
    for (int32_t i = 0; i < active_count; ++i)
        selected.push_back(ordered[i].cpu_id);
    out_allowed_cpus = std::move(selected);
    return true;
}

bool compute_scenario_allowed_cpus(
    const AicpuTopology &topology, int32_t active_count, std::vector<int32_t> &out_allowed_cpus
) {
    out_allowed_cpus.clear();
    const auto &pool = topology.os_schedulable_cpus;
    if (active_count < 2 || active_count > 5 || !validate_cpu_topology(pool) ||
        pool.size() < static_cast<size_t>(active_count) || topology.scenario_type == AicpuScenarioType::kUnknown ||
        topology.scenario_type == AicpuScenarioType::kNotApplicable) {
        return false;
    }
    const size_t scheduler_count = static_cast<size_t>(active_count - 1);
    auto ordered = sorted_cpus(pool);
    std::vector<int32_t> selected;
    selected.reserve(static_cast<size_t>(active_count));

    if (topology.scenario_type == AicpuScenarioType::kPg2) {
        const AicpuLogicalCpu orch = ordered.back();
        std::vector<AicpuLogicalCpu> sched;
        for (const auto &cpu : ordered)
            if (cpu.cpu_id != orch.cpu_id) sched.push_back(cpu);
        std::sort(sched.begin(), sched.end(), [&](const auto &a, const auto &b) {
            return std::make_tuple(proximity_rank(a, orch), topology_key(a)) <
                   std::make_tuple(proximity_rank(b, orch), topology_key(b));
        });
        if (sched.size() < scheduler_count) return false;
        for (size_t i = 0; i < scheduler_count; ++i)
            selected.push_back(sched[i].cpu_id);
        selected.push_back(orch.cpu_id);
        out_allowed_cpus = std::move(selected);
        return true;
    }

    // FG / PG1: O on the die with the most schedulable threads (ht0 only).
    AicpuLogicalCpu orch{};
    if (!pick_orchestrator_primary(pool, orch)) return false;

    if (topology.scenario_type == AicpuScenarioType::kPg1) {
        // Minimise scheduler SMT sharing: place one primary per physical CPU
        // first, then consume siblings only when the requested scheduler count
        // cannot fit on distinct physical CPUs. Never share O's physical CPU.
        std::vector<AicpuLogicalCpu> sched;
        for (const auto &cpu : pool)
            if (cpu.phy_cpu_id != orch.phy_cpu_id) sched.push_back(cpu);
        std::sort(sched.begin(), sched.end(), [&](const auto &a, const auto &b) {
            return std::make_tuple(a.hyperthread_id, proximity_rank(a, orch), topology_key(a)) <
                   std::make_tuple(b.hyperthread_id, proximity_rank(b, orch), topology_key(b));
        });
        if (sched.size() < scheduler_count) return false;
        for (size_t i = 0; i < scheduler_count; ++i)
            selected.push_back(sched[i].cpu_id);
    } else {
        // FG: use N-1 dedicated physical-core primaries near O.
        std::vector<AicpuLogicalCpu> sched;
        for (const auto &cpu : pool) {
            if (cpu.hyperthread_id == 0 && cpu.phy_cpu_id != orch.phy_cpu_id) sched.push_back(cpu);
        }
        std::sort(sched.begin(), sched.end(), [&](const auto &a, const auto &b) {
            return std::make_tuple(proximity_rank(a, orch), topology_key(a)) <
                   std::make_tuple(proximity_rank(b, orch), topology_key(b));
        });
        if (sched.size() < scheduler_count) return false;
        for (size_t i = 0; i < scheduler_count; ++i)
            selected.push_back(sched[i].cpu_id);
    }
    selected.push_back(orch.cpu_id);
    out_allowed_cpus = std::move(selected);
    return true;
}

namespace {
// Pinned placements are [scheduler..., orchestrator]. A smaller active count
// keeps the leading scheduler slots and the orchestrator.
bool compute_pinned_allowed_cpus(
    const std::vector<int32_t> &pinned, int32_t active_count, std::vector<int32_t> &out_allowed_cpus
) {
    out_allowed_cpus.clear();
    if (active_count < 2 || pinned.size() < static_cast<size_t>(active_count)) return false;
    out_allowed_cpus.insert(out_allowed_cpus.end(), pinned.begin(), pinned.begin() + (active_count - 1));
    out_allowed_cpus.push_back(pinned.back());
    return true;
}
}  // namespace

bool build_aicpu_launch_plan(
    const AicpuTopology &topology, int32_t requested_active_count, AicpuLaunchPlan &out_plan, std::string &out_error
) {
    out_plan = {};
    out_error.clear();
    out_plan.requested_active_count = requested_active_count;
    const bool automatic = requested_active_count == 0;
    if (!automatic && (requested_active_count < 2 || requested_active_count > PLATFORM_MAX_AICPU_THREADS)) {
        out_error = "requested active count must be in [2, " + std::to_string(PLATFORM_MAX_AICPU_THREADS) + "]";
        return false;
    }

    const size_t stable_reachable = topology.os_schedulable_cpus.size();
    out_plan.stable_reachable_count = static_cast<int32_t>(stable_reachable);
    if (stable_reachable < 2) {
        out_error = "fewer than two stable reachable AICPU CPUs";
        return false;
    }
    if (!topology.device_occupancy.occupy_valid || topology.device_occupancy.occupy == 0) {
        out_error = "device-side AICPU OCCUPY is unavailable";
        return false;
    }
    if (!cpu_ids_are_covered_by_occupy(topology.os_schedulable_cpus, topology.device_occupancy.occupy)) {
        out_error = "stable reachable AICPU CPUs are not a subset of device-side OCCUPY";
        return false;
    }
    const size_t launch_population = count_set_bits(topology.device_occupancy.occupy);
    if (launch_population > static_cast<size_t>(PLATFORM_MAX_AICPU_THREADS_JUST_FOR_LAUNCH)) {
        out_error = "device-side AICPU OCCUPY population " + std::to_string(launch_population) +
                    " exceeds launch capacity " + std::to_string(PLATFORM_MAX_AICPU_THREADS_JUST_FOR_LAUNCH);
        return false;
    }

    int32_t desired = automatic ? PLATFORM_DEFAULT_AICPU_THREAD_NUM : requested_active_count;
    if (automatic && !topology.pinned_allowed_cpus.empty())
        desired = std::min(desired, static_cast<int32_t>(topology.pinned_allowed_cpus.size()));
    const int32_t effective = automatic ? std::min<int32_t>(desired, out_plan.stable_reachable_count) : desired;
    if (!automatic && stable_reachable < static_cast<size_t>(effective)) {
        out_error = "stable reachable AICPU count " + std::to_string(stable_reachable) +
                    " cannot satisfy requested active count " + std::to_string(effective);
        return false;
    }

    out_plan.effective_active_count = effective;
    // The affinity gate only sees every user CPU when CANN launches one
    // representative for every bit in the authoritative device-side OCCUPY
    // mask. CPU_TOPO may be incomplete, so its intersection is used only for
    // active-role selection, never for physical launch coverage.
    out_plan.launch_count = static_cast<int32_t>(launch_population);
    out_plan.warn_stable_reachable_below_default =
        stable_reachable < static_cast<size_t>(PLATFORM_DEFAULT_AICPU_THREAD_NUM);
    out_plan.warn_cpu_topology_unavailable = topology.source != AicpuTopologySource::kDriver;

    bool selected = false;
    if (!topology.pinned_allowed_cpus.empty()) {
        selected = compute_pinned_allowed_cpus(topology.pinned_allowed_cpus, effective, out_plan.allowed_cpus);
    } else if (topology.generic_selection_only) {
        selected = compute_allowed_cpus(topology.os_schedulable_cpus, effective - 1, 1, out_plan.allowed_cpus);
    } else if (topology.scenario_type == AicpuScenarioType::kUnknown) {
        selected = compute_unknown_allowed_cpus(topology, effective, out_plan.allowed_cpus);
    } else {
        selected = compute_scenario_allowed_cpus(topology, effective, out_plan.allowed_cpus);
    }
    if (!selected) {
        out_error = "AICPU selection policy cannot satisfy effective active count " + std::to_string(effective);
        out_plan.allowed_cpus.clear();
        return false;
    }
    return true;
}

const char *aicpu_scenario_name(AicpuScenarioType scenario) {
    switch (scenario) {
    case AicpuScenarioType::kNotApplicable:
        return "NOT_APPLICABLE";
    case AicpuScenarioType::kFg:
        return "FG";
    case AicpuScenarioType::kPg1:
        return "PG1";
    case AicpuScenarioType::kPg2:
        return "PG2";
    case AicpuScenarioType::kUnknown:
        return "UNKNOWN";
    }
    return "UNKNOWN";
}

const char *aicpu_topology_source_name(AicpuTopologySource source) {
    switch (source) {
    case AicpuTopologySource::kDriver:
        return "driver";
    case AicpuTopologySource::kJsonFallback:
        return "json_fallback";
    case AicpuTopologySource::kOccupyFallback:
        return "occupy_fallback";
    }
    return "unknown";
}

namespace {

constexpr char kCpuTopoFallbackDirectory[] = "src/a5/platform/onboard/host";
constexpr char kHbgAicpuFallbackFileName[] = "hbg_aicpu_cpu_topo_fallback.json";
constexpr char kCpuTopoFallbackFileName[] = "aicpu_cpu_topo_fallback.json";

std::string json_escape(const std::string &value) {
    constexpr char kHex[] = "0123456789abcdef";
    std::string escaped;
    escaped.reserve(value.size());
    for (const unsigned char c : value) {
        switch (c) {
        case '"':
            escaped += "\\\"";
            break;
        case '\\':
            escaped += "\\\\";
            break;
        case '\b':
            escaped += "\\b";
            break;
        case '\f':
            escaped += "\\f";
            break;
        case '\n':
            escaped += "\\n";
            break;
        case '\r':
            escaped += "\\r";
            break;
        case '\t':
            escaped += "\\t";
            break;
        default:
            if (c < 0x20) {
                escaped += "\\u00";
                escaped += kHex[c >> 4];
                escaped += kHex[c & 0x0f];
            } else {
                escaped += static_cast<char>(c);
            }
            break;
        }
    }
    return escaped;
}

const char *aicpu_selection_policy_name(AicpuSelectionPolicy policy) {
    switch (policy) {
    case AicpuSelectionPolicy::kScenario:
        return "scenario";
    case AicpuSelectionPolicy::kGeneric:
        return "generic";
    case AicpuSelectionPolicy::kSequentialFallback:
        return "sequential_fallback";
    case AicpuSelectionPolicy::kPinned:
        return "pinned";
    }
    return "unknown";
}

void append_json_int_array(std::ostringstream &out, const std::vector<int32_t> &values) {
    for (size_t i = 0; i < values.size(); ++i) {
        if (i != 0) out << ", ";
        out << values[i];
    }
}

void skip_json_ws(const char *&p) {
    while (*p != '\0' && std::isspace(static_cast<unsigned char>(*p)))
        ++p;
}

bool parse_json_uint(const char *&p, unsigned int &out) {
    skip_json_ws(p);
    if (!std::isdigit(static_cast<unsigned char>(*p))) return false;
    unsigned long v = 0;
    while (std::isdigit(static_cast<unsigned char>(*p))) {
        v = v * 10UL + static_cast<unsigned long>(*p - '0');
        if (v > 0xffffffffUL) return false;
        ++p;
    }
    out = static_cast<unsigned int>(v);
    return true;
}

bool parse_json_string(const char *&p, std::string &out) {
    skip_json_ws(p);
    if (*p != '"') return false;
    ++p;
    out.clear();
    while (*p != '\0' && *p != '"') {
        if (*p == '\\') {
            ++p;
            if (*p == '\0') return false;
        }
        out.push_back(*p++);
    }
    if (*p != '"') return false;
    ++p;
    return true;
}

// Parse one JSON array of non-negative integers; a trailing comma is invalid.
bool parse_json_uint_array(const char *&p, std::vector<int32_t> &out) {
    skip_json_ws(p);
    if (*p != '[') return false;
    ++p;
    out.clear();
    while (true) {
        skip_json_ws(p);
        if (*p == ']') {
            ++p;
            return true;
        }
        unsigned int value = 0;
        if (!parse_json_uint(p, value) || value > 255U) return false;
        out.push_back(static_cast<int32_t>(value));
        skip_json_ws(p);
        if (*p == ',') {
            ++p;
            skip_json_ws(p);
            if (*p == ']') return false;
            continue;
        }
        if (*p == ']') {
            ++p;
            return true;
        }
        return false;
    }
}

bool find_json_object_end(const char *start, const char *&end) {
    if (start == nullptr || *start != '{') return false;
    const char *cursor = start;
    int depth = 0;
    do {
        if (*cursor == '\0') return false;
        if (*cursor == '"') {
            std::string unused;
            if (!parse_json_string(cursor, unused)) return false;
            continue;
        }
        if (*cursor == '{') {
            ++depth;
        } else if (*cursor == '}') {
            --depth;
        }
        ++cursor;
    } while (depth > 0);
    end = cursor;
    return depth == 0;
}

// Find `"key"` then `:`, leave `p` on the value.
bool find_json_key(const char *&p, const char *key) {
    const std::string needle = std::string("\"") + key + "\"";
    const char *found = std::strstr(p, needle.c_str());
    if (found == nullptr) return false;
    p = found + needle.size();
    skip_json_ws(p);
    if (*p != ':') return false;
    ++p;
    skip_json_ws(p);
    return true;
}

// Skip one JSON value (number / string / true / false / null). Nested
// objects/arrays are not needed for cpu entries.
bool skip_json_value(const char *&p) {
    skip_json_ws(p);
    if (*p == '"') {
        std::string unused;
        return parse_json_string(p, unused);
    }
    if (std::strncmp(p, "true", 4) == 0) {
        p += 4;
        return true;
    }
    if (std::strncmp(p, "false", 5) == 0) {
        p += 5;
        return true;
    }
    if (std::strncmp(p, "null", 4) == 0) {
        p += 4;
        return true;
    }
    if (*p == '-' || std::isdigit(static_cast<unsigned char>(*p))) {
        if (*p == '-') ++p;
        if (!std::isdigit(static_cast<unsigned char>(*p))) return false;
        while (std::isdigit(static_cast<unsigned char>(*p)))
            ++p;
        return true;
    }
    return false;
}

bool parse_one_cpu_object(const char *&p, CpuTopologyEntry &out) {
    skip_json_ws(p);
    if (*p != '{') return false;
    ++p;
    out = {};
    bool got_cpu = false, got_phy = false, got_ht = false;
    while (true) {
        skip_json_ws(p);
        if (*p == '}') {
            ++p;
            return got_cpu && got_phy && got_ht;
        }
        std::string key;
        if (!parse_json_string(p, key)) return false;
        skip_json_ws(p);
        if (*p != ':') return false;
        ++p;
        skip_json_ws(p);
        // Topology wire fields are uints; role/available and other annotations
        // are documentation-only and must be skippable without failing the load.
        if (key == "cpu_id" || key == "phy_cpu_id" || key == "hyperthread_id") {
            unsigned int val = 0;
            if (!parse_json_uint(p, val) || val > 255U) return false;
            if (key == "cpu_id") {
                out.cpu_id = static_cast<uint8_t>(val);
                got_cpu = true;
            } else if (key == "phy_cpu_id") {
                out.phy_cpu_id = static_cast<uint8_t>(val);
                got_phy = true;
            } else {
                out.hyperthread_id = static_cast<uint8_t>(val);
                got_ht = true;
            }
        } else if (!skip_json_value(p)) {
            return false;
        }
        skip_json_ws(p);
        if (*p == ',') {
            ++p;
            continue;
        }
        if (*p == '}') {
            ++p;
            return got_cpu && got_phy && got_ht;
        }
        return false;
    }
}

const char *host_arch_name() {
#if defined(__x86_64__)
    return "x86_64";
#elif defined(__aarch64__)
    return "aarch64";
#else
    return "unsupported";
#endif
}

bool find_json_key_before(const char *start, const char *end, const char *key, const char *&value) {
    value = start;
    if (!find_json_key(value, key) || value >= end) return false;
    return true;
}

bool parse_cpu_topo_json_for_soc(
    const char *text, const char *soc_name, uint64_t occupy, CpuTopologyData &out, bool &out_generic_selection_only,
    std::vector<int32_t> &out_pinned_allowed_cpus, bool allow_pinned
) {
    if (text == nullptr || soc_name == nullptr || soc_name[0] == '\0') return false;
    out_generic_selection_only = false;
    out_pinned_allowed_cpus.clear();
    const char *p = text;
    if (!find_json_key(p, "socs")) return false;
    if (*p != '{') return false;
    ++p;

    // Walk soc entries until we find soc_name.
    while (true) {
        skip_json_ws(p);
        if (*p == '}') return false;
        std::string key;
        if (!parse_json_string(p, key)) return false;
        skip_json_ws(p);
        if (*p != ':') return false;
        ++p;
        skip_json_ws(p);
        if (*p != '{') return false;

        if (key != soc_name) {
            const char *obj_end = nullptr;
            if (!find_json_object_end(p, obj_end)) return false;
            p = obj_end;
            skip_json_ws(p);
            if (*p == ',') {
                ++p;
                continue;
            }
            if (*p == '}') return false;
            return false;
        }

        const char *obj_end = nullptr;
        if (!find_json_object_end(p, obj_end)) return false;

        const char *value = nullptr;
        if (find_json_key_before(p, obj_end, "host_arch", value)) {
            std::string required_arch;
            if (!parse_json_string(value, required_arch) || required_arch != host_arch_name()) return false;
        }
        if (find_json_key_before(p, obj_end, "occupy_mask", value)) {
            unsigned int required_occupy = 0;
            if (!parse_json_uint(value, required_occupy) || occupy != required_occupy) return false;
        }
        bool pinned_selection = false;
        if (find_json_key_before(p, obj_end, "selection_policy", value)) {
            std::string selection_policy;
            if (!parse_json_string(value, selection_policy)) return false;
            if (selection_policy == "generic") {
                out_generic_selection_only = true;
            } else if (allow_pinned && selection_policy == "pinned") {
                pinned_selection = true;
            } else {
                return false;
            }
        }

        // Parse matching soc object: look for "cpus" array inside.
        const char *obj = p;
        if (!find_json_key_before(obj, obj_end, "cpus", obj)) return false;
        if (*obj != '[') return false;
        ++obj;
        std::memset(&out, 0, sizeof(out));
        uint32_t n = 0;
        while (true) {
            skip_json_ws(obj);
            if (*obj == ']') {
                ++obj;
                break;
            }
            if (n >= kCpuOccupancyBits) return false;
            if (!parse_one_cpu_object(obj, out.cpus[n])) return false;
            ++n;
            skip_json_ws(obj);
            if (*obj == ',') {
                ++obj;
                continue;
            }
            if (*obj == ']') {
                ++obj;
                break;
            }
            return false;
        }
        if (n == 0) return false;
        out.total_nums = n;

        const char *allowed = p;
        const bool has_allowed = find_json_key_before(p, obj_end, "allowed_cpus", allowed);
        if (!pinned_selection) return true;

        std::vector<int32_t> pinned;
        if (!has_allowed || !parse_json_uint_array(allowed, pinned) || pinned.size() < 2) return false;
        std::set<int32_t> seen;
        for (int32_t cpu_id : pinned) {
            if (cpu_id < 0 || cpu_id >= static_cast<int32_t>(kCpuOccupancyBits)) return false;
            if (((occupy >> cpu_id) & 1ULL) == 0) return false;
            if (!seen.insert(cpu_id).second) return false;
        }
        out_pinned_allowed_cpus = std::move(pinned);
        return true;
    }
}

bool read_cpu_topo_json_text(const char *file_name, std::string &out_text) {
    Dl_info info{};
    if (dladdr(reinterpret_cast<const void *>(&read_cpu_topo_json_text), &info) == 0 || info.dli_fname == nullptr) {
        return false;
    }

    std::filesystem::path root = std::filesystem::absolute(info.dli_fname).parent_path();
    {
        std::ifstream input(root / file_name);
        if (input) {
            out_text.assign(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
            return input.good() || input.eof();
        }
    }
    while (!root.empty()) {
        const std::filesystem::path path = root / kCpuTopoFallbackDirectory / file_name;
        std::ifstream input(path);
        if (input) {
            out_text.assign(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
            return input.good() || input.eof();
        }
        const std::filesystem::path parent = root.parent_path();
        if (parent == root) break;
        root = parent;
    }
    return false;
}

bool fill_cpu_topo_from_json(
    const char *soc_name, uint64_t occupy, CpuTopologyData &out, bool &out_generic_selection_only,
    std::vector<int32_t> &out_pinned_allowed_cpus, bool hbg_aicpu_profile
) {
    std::string text;
    if (hbg_aicpu_profile && read_cpu_topo_json_text(kHbgAicpuFallbackFileName, text) &&
        parse_cpu_topo_json_for_soc(
            text.c_str(), soc_name, occupy, out, out_generic_selection_only, out_pinned_allowed_cpus, true
        )) {
        return true;
    }
    if (!read_cpu_topo_json_text(kCpuTopoFallbackFileName, text)) return false;
    return parse_cpu_topo_json_for_soc(
        text.c_str(), soc_name, occupy, out, out_generic_selection_only, out_pinned_allowed_cpus, false
    );
}

void cpu_topo_to_logical(const CpuTopologyData &topo, std::vector<AicpuLogicalCpu> &out) {
    out.clear();
    out.reserve(topo.total_nums);
    for (uint32_t i = 0; i < topo.total_nums; ++i) {
        const CpuTopologyEntry &cpu = topo.cpus[i];
        AicpuLogicalCpu entry{};
        entry.cpu_id = static_cast<int32_t>(cpu.cpu_id);
        entry.phy_cpu_id = static_cast<int32_t>(cpu.phy_cpu_id);
        entry.hyperthread_id = static_cast<int32_t>(cpu.hyperthread_id);
        entry.cluster_id = entry.phy_cpu_id / 2;
        entry.die_id = entry.phy_cpu_id / 4;
        out.push_back(entry);
    }
}

}  // namespace

bool load_cpu_topo_from_json(
    const char *soc_name, uint64_t occupy, std::vector<AicpuLogicalCpu> &out_all_cpus, bool *out_generic_selection_only,
    std::vector<int32_t> *out_pinned_allowed_cpus, bool hbg_aicpu_profile
) {
    out_all_cpus.clear();
    if (out_pinned_allowed_cpus != nullptr) out_pinned_allowed_cpus->clear();
    CpuTopologyData topo{};
    bool generic_selection_only = false;
    std::vector<int32_t> pinned_allowed_cpus;
    if (!fill_cpu_topo_from_json(
            soc_name, occupy, topo, generic_selection_only, pinned_allowed_cpus, hbg_aicpu_profile
        ))
        return false;
    if (out_generic_selection_only != nullptr) *out_generic_selection_only = generic_selection_only;
    for (uint32_t i = 0; i < topo.total_nums; ++i) {
        if (topo.cpus[i].cpu_id >= kCpuOccupancyBits) {
            out_all_cpus.clear();
            return false;
        }
    }
    cpu_topo_to_logical(topo, out_all_cpus);
    std::sort(out_all_cpus.begin(), out_all_cpus.end(), [](const AicpuLogicalCpu &a, const AicpuLogicalCpu &b) {
        return a.cpu_id < b.cpu_id;
    });
    if (out_all_cpus.empty()) return false;
    if (out_pinned_allowed_cpus != nullptr) *out_pinned_allowed_cpus = pinned_allowed_cpus;
    return true;
}

std::string format_aicpu_topology_json(
    const AicpuTopology &topology, AicpuSelectionPolicy policy, const AicpuLaunchPlan &launch_plan
) {
    std::ostringstream out;
    out << "{\n"
        << "  \"architecture\": \"a5\",\n"
        << "  \"soc_name\": \"" << json_escape(topology.soc_name) << "\",\n"
        << "  \"topology_source\": \"" << aicpu_topology_source_name(topology.source) << "\",\n"
        << "  \"scenario_type\": \"" << aicpu_scenario_name(topology.scenario_type) << "\",\n"
        << "  \"selection_policy\": \""
        << aicpu_selection_policy_name(topology.pinned_allowed_cpus.empty() ? policy : AicpuSelectionPolicy::kPinned)
        << "\",\n"
        << "  \"scheduler_smt_enabled\": " << (topology.scheduler_smt_enabled ? "true" : "false") << ",\n"
        << "  \"logical_cpu_count\": " << topology.logical_cpu_count << ",\n"
        << "  \"surviving_clusters\": [";
    append_json_int_array(out, topology.surviving_cluster_ids);
    out << "],\n"
        << "  \"device_masks\": {\n"
        << "    \"occupy\": {\"valid\": " << (topology.device_occupancy.occupy_valid ? "true" : "false")
        << ", \"value\": \"0x" << std::hex << topology.device_occupancy.occupy << "\"},\n"
        << "    \"pf_occupy\": {\"valid\": " << (topology.device_occupancy.pf_occupy_valid ? "true" : "false")
        << ", \"value\": \"0x" << topology.device_occupancy.pf_occupy << "\"},\n"
        << "    \"os_sched\": {\"valid\": " << (topology.device_occupancy.os_sched_valid ? "true" : "false")
        << ", \"value\": \"0x" << topology.device_occupancy.os_sched << "\"}\n"
        << std::dec << "  },\n"
        << "  \"os_schedulable_cpus\": [";
    for (size_t i = 0; i < topology.os_schedulable_cpus.size(); ++i) {
        const auto &cpu = topology.os_schedulable_cpus[i];
        if (i != 0) out << ',';
        out << "\n    {\"cpu_id\": " << cpu.cpu_id << ", \"phy_cpu_id\": " << cpu.phy_cpu_id
            << ", \"hyperthread_id\": " << cpu.hyperthread_id << ", \"cluster_id\": " << cpu.cluster_id
            << ", \"die_id\": " << cpu.die_id << '}';
    }
    if (!topology.os_schedulable_cpus.empty()) out << '\n';
    out << "  ],\n"
        << "  \"launch_plan\": {\n"
        << "    \"requested_active_count\": " << launch_plan.requested_active_count << ",\n"
        << "    \"effective_active_count\": " << launch_plan.effective_active_count << ",\n"
        << "    \"stable_reachable_count\": " << launch_plan.stable_reachable_count << ",\n"
        << "    \"launch_count\": " << launch_plan.launch_count << ",\n"
        << "    \"allowed_cpus\": [";
    append_json_int_array(out, launch_plan.allowed_cpus);
    out << "]\n  }\n}\n";
    return out.str();
}

}  // namespace simpler::a5
