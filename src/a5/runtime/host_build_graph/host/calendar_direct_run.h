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

/*
 * Host Builder, Verifier, Binder, and Exact Dual-Pass LP Meter
 * for Versioned Per-Role Direct-Call Runs (RUN_ABI v1).
 */
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "calendar_cache.h"
#include "calendar_event_score.h"
#include "calendar_image.h"
#include "calendar_phases.h"
#include "calendar_plan.h"
#include "calendar_protocol_score.h"
#include "scheduler/calendar_wire.h"
#include "scheduler/wire_types.h"

namespace simpler::percounter {

struct CalendarDirectEntrySpec {
    uint32_t kernel_id{0};
    uint64_t kernel_entry{0};
    uint16_t role{CALENDAR_DIRECT_ROLE_AIC};
    uint16_t entry_flags{0};
};

struct CalendarDirectPhaseSpec {
    uint32_t task_id{0};
    uint16_t reg_req_mask{0};
    uint16_t reg_dirty_mask{0};
    uint16_t phase_flags{0};
    uint32_t kernel_id{0};
    uint32_t lease_slot_mask{0};
    std::vector<CalendarDirectEdge> pre_edges;
    std::vector<CalendarDirectEdge> post_edges;
};

struct CalendarDirectChainCandidate {
    uint32_t entry_id{0};
    uint32_t worker{0};
    uint16_t role{CALENDAR_DIRECT_ROLE_AIC};
    uint32_t run_flags{
        CALENDAR_DIRECT_RUN_ALLOW_FALLBACK | CALENDAR_DIRECT_RUN_SELECTIVE_REGS | CALENDAR_DIRECT_RUN_SSA_BLOCK_WIDTH
    };
    uint64_t layout_hash{0};
    uint32_t ssbuf_seq_mask{0};
    uint32_t event_bank_mask{0};
    std::vector<uint32_t> sram_slot_indices;
    std::vector<CalendarDirectPhaseSpec> phases;
};

struct CalendarDirectBuildResult {
    std::vector<uint8_t> side_table_bytes;
    std::vector<uint32_t> arg_slot_local_tasks;
    std::vector<uint8_t> arg_slot_replicas;
    uint32_t accepted_chains{0};
    uint32_t fallback_chains{0};
    uint32_t covered_rows{0};
    uint64_t plan_layout_hash{0};
};

namespace direct_run_detail {

inline uint64_t align_up_u64(uint64_t v, uint64_t a) { return (v + a - 1ULL) & ~(a - 1ULL); }

inline bool chain_contracted_wait_graph_is_acyclic(
    const std::vector<TaskInput> &tasks, const std::vector<std::vector<uint32_t>> &chain_task_sets
) {
    const size_t n = tasks.size();
    std::vector<int32_t> group_of(n, -1);
    int32_t next_group = 0;
    for (const auto &set : chain_task_sets) {
        const int32_t g = next_group++;
        for (uint32_t t : set) {
            if (t >= n || group_of[t] != -1) return false;
            group_of[t] = g;
        }
    }
    for (size_t t = 0; t < n; ++t) {
        if (group_of[t] == -1) group_of[t] = next_group++;
    }
    const size_t gn = static_cast<size_t>(next_group);
    std::vector<std::vector<int32_t>> adj(gn);
    std::vector<uint32_t> indeg(gn, 0);
    for (size_t t = 0; t < n; ++t) {
        const int32_t dst = group_of[t];
        for (int32_t e = 0; e < tasks[t].fanin_count; ++e) {
            const int32_t src = group_of[static_cast<size_t>(tasks[t].fanin_ids[e])];
            if (src != dst) {
                adj[src].push_back(dst);
                ++indeg[dst];
            }
        }
    }
    std::vector<int32_t> q;
    q.reserve(gn);
    for (size_t i = 0; i < gn; ++i) {
        if (indeg[i] == 0) q.push_back(static_cast<int32_t>(i));
    }
    size_t head = 0;
    while (head < q.size()) {
        const int32_t u = q[head++];
        for (int32_t v : adj[u]) {
            if (--indeg[v] == 0) q.push_back(v);
        }
    }
    return head == gn;
}

}  // namespace direct_run_detail

inline bool build_calendar_direct_side_table(
    const CalendarPhase &phase, const CalendarPlan &plan, uint32_t clusters,
    const std::vector<CalendarDirectEntrySpec> &entries, const std::vector<uint64_t> &sram_slots,
    const std::vector<CalendarDirectChainCandidate> &candidates, uint64_t abi_digest, CalendarDirectBuildResult &out
) {
    out = {};
    const uint32_t workers = clusters * PLATFORM_CORES_PER_BLOCKDIM;
    if (clusters == 0 || !calendar_detail::valid_calendar_indices(plan, workers)) return false;

    std::vector<std::vector<uint32_t>> consumers(phase.tasks.size());
    for (uint32_t t = 0; t < phase.tasks.size(); ++t) {
        for (int32_t e = 0; e < phase.tasks[t].fanin_count; ++e) {
            const uint32_t p = static_cast<uint32_t>(phase.tasks[t].fanin_ids[e]);
            if (p < phase.tasks.size()) consumers[p].push_back(t);
        }
    }

    struct VerifiedChain {
        const CalendarDirectChainCandidate *cand;
        uint32_t worker;
        uint32_t first_packed_row;
        std::vector<uint16_t> blocks;
        std::vector<uint16_t> widths;
    };
    std::vector<VerifiedChain> verified;
    std::vector<std::vector<bool>> row_claimed(workers);
    for (uint32_t w = 0; w < workers; ++w)
        row_claimed[w].assign(plan.indices[w + 1] - plan.indices[w], false);
    std::vector<std::vector<uint32_t>> accepted_task_sets;

    for (const auto &cand : candidates) {
        const bool reject = [&]() -> bool {
            if (cand.phases.size() < 2 || cand.phases.size() > UINT16_MAX || cand.worker >= workers ||
                cand.entry_id >= entries.size())
                return true;
            if (cand.role > CALENDAR_DIRECT_ROLE_AIV_PURE || (cand.run_flags & ~CALENDAR_DIRECT_RUN_KNOWN_MASK) != 0)
                return true;
            const bool worker_is_cube = (cand.worker < clusters);
            if (calendar_direct_role_is_cube(cand.role) != worker_is_cube ||
                calendar_direct_role_is_cube(entries[cand.entry_id].role) != worker_is_cube)
                return true;

            const uint32_t w_beg = plan.indices[cand.worker];
            const uint32_t w_len = plan.indices[cand.worker + 1] - w_beg;
            const uint32_t k = static_cast<uint32_t>(cand.phases.size());
            if (k > w_len) return true;
            uint32_t match_pos = UINT32_MAX;
            for (uint32_t r = 0; r + k <= w_len; ++r) {
                bool ok = true;
                for (uint32_t p = 0; p < k; ++p) {
                    if (row_claimed[cand.worker][r + p]) {
                        ok = false;
                        break;
                    }
                    const auto tid = static_cast<uint32_t>(percounter_order_task_id(plan.rows[w_beg + r + p].entry));
                    if (tid != cand.phases[p].task_id) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    match_pos = r;
                    break;
                }
            }
            if (match_pos == UINT32_MAX) return true;

            std::vector<uint32_t> chain_tids;
            chain_tids.reserve(k);
            std::vector<uint16_t> blocks(k), widths(k);
            for (uint32_t p = 0; p < k; ++p) {
                const auto &ps = cand.phases[p];
                if (ps.task_id >= phase.tasks.size() || (ps.phase_flags & ~CALENDAR_PHASE_KNOWN_MASK) != 0 ||
                    ps.pre_edges.size() > UINT16_MAX || ps.post_edges.size() > UINT16_MAX)
                    return true;
                const auto &task = phase.tasks[ps.task_id];
                if (task.inline_completed || task.has_predicate || task.may_defer || task.graph_invocation >= 0)
                    return true;
                chain_tids.push_back(ps.task_id);
                const auto entry = plan.rows[w_beg + match_pos + p].entry;
                blocks[p] = static_cast<uint16_t>(percounter_order_block_idx(entry));
                widths[p] = static_cast<uint16_t>(percounter_order_block_num(entry));
            }
            // Bystander proof: external consumers of interior phases must be explicitly published with DSB_DDR/SRAM.
            for (uint32_t p = 0; p + 1 < k; ++p) {
                const uint32_t tid = cand.phases[p].task_id;
                bool has_external = false;
                for (uint32_t cons : consumers[tid]) {
                    if (std::find(chain_tids.begin(), chain_tids.end(), cons) == chain_tids.end()) {
                        has_external = true;
                        break;
                    }
                }
                if (has_external) {
                    const uint16_t need = CALENDAR_PHASE_EXT_CONSUMER | CALENDAR_PHASE_PUBLISH_GM;
                    if ((cand.phases[p].phase_flags & need) != need) return true;
                    bool has_fence = false;
                    bool has_release = false;
                    for (const auto &ed : cand.phases[p].post_edges) {
                        if (ed.kind == CALENDAR_EDGE_DDR_STORE_FENCE) has_fence = true;
                        if (ed.kind == CALENDAR_EDGE_SRAM_ADD) {
                            has_fence = true;
                            has_release = true;
                        }
                        if (ed.kind == CALENDAR_EDGE_FFTS_SAME_TYPE || ed.kind == CALENDAR_EDGE_FFTS_CLUSTER ||
                            ed.kind == CALENDAR_EDGE_MIX_FULL || ed.kind == CALENDAR_EDGE_INTRA_SET ||
                            ed.kind == CALENDAR_EDGE_SSBUF_SEQ_PUB) {
                            has_release = true;
                        }
                    }
                    if (has_fence && !has_release && p + 1 < k) {
                        // A barrier-only producer often relies on the immediately following phase's pre-edge
                        // hardware barrier (entry_b / prefix) or SSBUF release to publish its GM writes.
                        for (const auto &ed : cand.phases[p + 1].pre_edges) {
                            if (ed.kind == CALENDAR_EDGE_FFTS_SAME_TYPE || ed.kind == CALENDAR_EDGE_FFTS_CLUSTER ||
                                ed.kind == CALENDAR_EDGE_MIX_FULL || ed.kind == CALENDAR_EDGE_INTRA_SET ||
                                ed.kind == CALENDAR_EDGE_SSBUF_SEQ_PUB) {
                                has_release = true;
                                break;
                            }
                        }
                    }
                    if (!has_fence || !has_release) return true;
                }
            }
            for (size_t j = 0; j < cand.sram_slot_indices.size(); ++j) {
                const uint32_t si = cand.sram_slot_indices[j];
                if (si >= sram_slots.size()) return true;
                if (j > 0 && si != cand.sram_slot_indices[0] + static_cast<uint32_t>(j)) return true;
            }
            // Split into unsynchronized segments wherever an explicit interior sync edge
            // (FFTS / MIX_FULL / INTRA_WAIT / SRAM_WAIT / SRAM_ADD) separates consecutive phases.
            std::vector<std::vector<uint32_t>> segs;
            std::vector<uint32_t> cur_seg;
            for (uint32_t p = 0; p < k; ++p) {
                bool has_pre_sync = false;
                for (const auto &ed : cand.phases[p].pre_edges) {
                    if (ed.kind == CALENDAR_EDGE_FFTS_SAME_TYPE || ed.kind == CALENDAR_EDGE_FFTS_CLUSTER ||
                        ed.kind == CALENDAR_EDGE_MIX_FULL || ed.kind == CALENDAR_EDGE_INTRA_WAIT ||
                        ed.kind == CALENDAR_EDGE_SRAM_WAIT || ed.kind == CALENDAR_EDGE_SSBUF_SEQ_WAIT ||
                        ed.kind == CALENDAR_EDGE_SSBUF_SEQ_PUB || ed.kind == CALENDAR_EDGE_FOLLOWER_OR) {
                        has_pre_sync = true;
                        break;
                    }
                }
                if (has_pre_sync && !cur_seg.empty()) {
                    if (cur_seg.size() >= 2) segs.push_back(std::move(cur_seg));
                    cur_seg.clear();
                }
                cur_seg.push_back(chain_tids[p]);
                bool has_post_sync = false;
                for (const auto &ed : cand.phases[p].post_edges) {
                    if (ed.kind == CALENDAR_EDGE_FFTS_SAME_TYPE || ed.kind == CALENDAR_EDGE_FFTS_CLUSTER ||
                        ed.kind == CALENDAR_EDGE_MIX_FULL || ed.kind == CALENDAR_EDGE_SRAM_ADD ||
                        ed.kind == CALENDAR_EDGE_SSBUF_SEQ_PUB) {
                        has_post_sync = true;
                        break;
                    }
                }
                if (has_post_sync && !cur_seg.empty()) {
                    if (cur_seg.size() >= 2) segs.push_back(std::move(cur_seg));
                    cur_seg.clear();
                }
            }
            if (cur_seg.size() >= 2) segs.push_back(std::move(cur_seg));
            for (const auto &seg : segs) {
                bool any_dup = false;
                for (const auto &ex : accepted_task_sets) {
                    for (uint32_t t : seg) {
                        if (std::find(ex.begin(), ex.end(), t) != ex.end()) {
                            any_dup = true;
                            break;
                        }
                    }
                    if (any_dup) break;
                }
                if (!any_dup) {
                    auto trial_sets = accepted_task_sets;
                    trial_sets.push_back(seg);
                    if (!direct_run_detail::chain_contracted_wait_graph_is_acyclic(phase.tasks, trial_sets))
                        return true;
                    accepted_task_sets = std::move(trial_sets);
                }
            }

            for (uint32_t p = 0; p < k; ++p)
                row_claimed[cand.worker][match_pos + p] = true;
            verified.push_back({&cand, cand.worker, match_pos, std::move(blocks), std::move(widths)});
            return false;
        }();
        if (reject) ++out.fallback_chains;
    }

    std::sort(verified.begin(), verified.end(), [](const VerifiedChain &a, const VerifiedChain &b) {
        return a.worker != b.worker ? a.worker < b.worker : a.first_packed_row < b.first_packed_row;
    });

    const uint32_t run_count = static_cast<uint32_t>(verified.size());
    const uint32_t entry_count = static_cast<uint32_t>(entries.size());
    uint32_t total_phases = 0;

    // Deduplicate arg_sec per (task_id_sequence, die_replica) and edge_sec per identical edge vector.
    // Preserves 4-replica die locality on A5 while shrinking arg_sec ~24x and edge_sec ~32x-64x
    // with ZERO change to the frozen 32B CalendarDirectRun wire layout.
    std::vector<uint32_t> run_arg_slot_begin(run_count, 0);
    std::vector<uint32_t> run_edge_slot_begin(run_count, UINT32_MAX);
    std::vector<CalendarDirectEdge> unique_edges;
    std::unordered_map<std::string, uint32_t> arg_seq_map;
    std::unordered_map<std::string, uint32_t> edge_seq_map;
    arg_seq_map.reserve(run_count / 4U + 16U);
    edge_seq_map.reserve(run_count / 4U + 16U);

    for (uint32_t ri = 0; ri < run_count; ++ri) {
        const auto &v = verified[ri];
        const auto &cand = *v.cand;
        const uint16_t cnt = static_cast<uint16_t>(cand.phases.size());
        total_phases += cnt;

        const uint32_t cluster = calendar_detail::worker_cluster(clusters, v.worker);
        const uint8_t replica =
            static_cast<uint8_t>((cluster * CALENDAR_DISPATCH_REPLICAS) / std::max<uint32_t>(1U, clusters));
        std::string arg_key;
        arg_key.resize(1U + size_t{cnt} * sizeof(uint32_t));
        arg_key[0] = static_cast<char>(replica);
        for (uint16_t p = 0; p < cnt; ++p) {
            const uint32_t tid = cand.phases[p].task_id;
            std::memcpy(arg_key.data() + 1U + size_t{p} * sizeof(uint32_t), &tid, sizeof(uint32_t));
        }
        auto ait = arg_seq_map.find(arg_key);
        if (ait != arg_seq_map.end()) {
            run_arg_slot_begin[ri] = ait->second;
        } else {
            const uint32_t begin = static_cast<uint32_t>(out.arg_slot_local_tasks.size());
            arg_seq_map.emplace(std::move(arg_key), begin);
            run_arg_slot_begin[ri] = begin;
            for (uint16_t p = 0; p < cnt; ++p) {
                out.arg_slot_local_tasks.push_back(cand.phases[p].task_id);
                out.arg_slot_replicas.push_back(replica);
            }
        }

        uint32_t run_edges = 0;
        for (const auto &ps : cand.phases)
            run_edges += static_cast<uint32_t>(ps.pre_edges.size() + ps.post_edges.size());
        if (run_edges != 0) {
            std::string edge_key;
            edge_key.resize(size_t{run_edges} * sizeof(CalendarDirectEdge));
            size_t epos = 0;
            for (const auto &ps : cand.phases) {
                for (const auto &ed : ps.pre_edges) {
                    std::memcpy(edge_key.data() + epos, &ed, sizeof(CalendarDirectEdge));
                    epos += sizeof(CalendarDirectEdge);
                }
                for (const auto &ed : ps.post_edges) {
                    std::memcpy(edge_key.data() + epos, &ed, sizeof(CalendarDirectEdge));
                    epos += sizeof(CalendarDirectEdge);
                }
            }
            auto eit = edge_seq_map.find(edge_key);
            if (eit != edge_seq_map.end()) {
                run_edge_slot_begin[ri] = eit->second;
            } else {
                const uint32_t ebegin = static_cast<uint32_t>(unique_edges.size());
                edge_seq_map.emplace(std::move(edge_key), ebegin);
                run_edge_slot_begin[ri] = ebegin;
                for (const auto &ps : cand.phases) {
                    for (const auto &ed : ps.pre_edges)
                        unique_edges.push_back(ed);
                    for (const auto &ed : ps.post_edges)
                        unique_edges.push_back(ed);
                }
            }
        }
    }
    const uint32_t total_arg_slots = static_cast<uint32_t>(out.arg_slot_local_tasks.size());
    const uint32_t total_edges = static_cast<uint32_t>(unique_edges.size());

    CalendarDirectSideTableHeader hdr{};
    hdr.magic = CALENDAR_DIRECT_MAGIC;
    hdr.version = CALENDAR_DIRECT_ABI_VERSION;
    hdr.run_count = run_count;
    hdr.entry_count = entry_count;
    hdr.worker_count = workers;
    hdr.sram_slots_count = static_cast<uint32_t>(sram_slots.size());
    hdr.abi_digest = abi_digest;

    const auto alloc_section = [](uint64_t &cursor, uint64_t bytes, uint64_t align, uint32_t &off_out,
                                  uint32_t *bytes_out = nullptr) -> bool {
        if (bytes > UINT32_MAX) return false;
        if (bytes == 0) {
            off_out = 0;
            if (bytes_out != nullptr) *bytes_out = 0;
            return true;
        }
        const uint64_t aligned = direct_run_detail::align_up_u64(cursor, align);
        if (aligned > UINT32_MAX || aligned + bytes > UINT32_MAX) return false;
        off_out = static_cast<uint32_t>(aligned);
        if (bytes_out != nullptr) *bytes_out = static_cast<uint32_t>(bytes);
        cursor = aligned + bytes;
        return true;
    };

    uint64_t cursor = sizeof(CalendarDirectSideTableHeader);
    if (!alloc_section(cursor, uint64_t{run_count} * sizeof(CalendarDirectRun), 16, hdr.run_table_off) ||
        !alloc_section(cursor, uint64_t{entry_count} * sizeof(CalendarDirectEntry), 8, hdr.entry_table_off) ||
        !alloc_section(cursor, uint64_t{workers} * sizeof(CalendarDirectLaneDir), 8, hdr.lane_dir_off) ||
        !alloc_section(cursor, uint64_t{run_count} * sizeof(CalendarDirectLaneSpan), 8, hdr.span_table_off) ||
        !alloc_section(cursor, uint64_t{total_arg_slots} * sizeof(uint64_t), 8, hdr.arg_sec_off, &hdr.arg_sec_bytes) ||
        !alloc_section(
            cursor, uint64_t{total_phases} * sizeof(CalendarDirectPhase), 8, hdr.phase_sec_off, &hdr.phase_sec_bytes
        ) ||
        !alloc_section(
            cursor, uint64_t{total_edges} * sizeof(CalendarDirectEdge), 8, hdr.edge_sec_off, &hdr.edge_sec_bytes
        ) ||
        !alloc_section(
            cursor, uint64_t{run_count} * sizeof(CalendarDirectLease), 8, hdr.lease_sec_off, &hdr.lease_sec_bytes
        ) ||
        !alloc_section(cursor, uint64_t{hdr.sram_slots_count} * sizeof(uint64_t), 8, hdr.sram_slots_off))
        return false;

    const uint64_t aligned_total = direct_run_detail::align_up_u64(cursor, 16);
    if (aligned_total > UINT32_MAX) return false;
    hdr.total_bytes = static_cast<uint32_t>(aligned_total);
    std::vector<uint8_t> buf(hdr.total_bytes, 0);

    for (uint32_t e = 0; e < entry_count; ++e) {
        CalendarDirectEntry ent{};
        ent.kernel_entry = entries[e].kernel_entry;
        ent.kernel_id = entries[e].kernel_id;
        ent.role = entries[e].role;
        ent.entry_flags = entries[e].entry_flags;
        std::memcpy(buf.data() + hdr.entry_table_off + e * sizeof(CalendarDirectEntry), &ent, sizeof(ent));
    }
    for (uint32_t s = 0; s < hdr.sram_slots_count; ++s) {
        std::memcpy(buf.data() + hdr.sram_slots_off + s * sizeof(uint64_t), &sram_slots[s], sizeof(uint64_t));
    }
    if (!unique_edges.empty()) {
        std::memcpy(
            buf.data() + hdr.edge_sec_off, unique_edges.data(), unique_edges.size() * sizeof(CalendarDirectEdge)
        );
    }

    uint64_t hash = calendar_plan_id(plan);
    uint32_t phase_cur = hdr.phase_sec_off;
    uint32_t lease_cur = hdr.lease_sec_off;
    std::vector<CalendarDirectLaneDir> dirs(workers);

    for (uint32_t ri = 0; ri < run_count; ++ri) {
        const auto &v = verified[ri];
        const auto &cand = *v.cand;
        const uint16_t cnt = static_cast<uint16_t>(cand.phases.size());
        if (dirs[v.worker].span_count == 0) dirs[v.worker].span_begin = ri;
        ++dirs[v.worker].span_count;

        CalendarDirectLaneSpan sp{};
        sp.first_packed_row = v.first_packed_row;
        sp.covered_rows = cnt;
        sp.span_flags = 1U;
        sp.run_index = ri;
        std::memcpy(buf.data() + hdr.span_table_off + ri * sizeof(CalendarDirectLaneSpan), &sp, sizeof(sp));

        const uint32_t run_arg_off = hdr.arg_sec_off + run_arg_slot_begin[ri] * static_cast<uint32_t>(sizeof(uint64_t));
        const uint32_t run_edge_off =
            run_edge_slot_begin[ri] != UINT32_MAX ?
                (hdr.edge_sec_off + run_edge_slot_begin[ri] * static_cast<uint32_t>(sizeof(CalendarDirectEdge))) :
                0;

        CalendarDirectRun run{};
        run.entry_id = cand.entry_id;
        run.arg_off = run_arg_off;
        run.phase_off = phase_cur;
        run.edge_off = run_edge_off;
        run.count = cnt;
        run.role = cand.role;
        run.block = v.blocks[0];
        run.width = v.widths[0];
        run.lease_off = lease_cur;
        run.flags = cand.run_flags;
        std::memcpy(buf.data() + hdr.run_table_off + ri * sizeof(CalendarDirectRun), &run, sizeof(run));
        hash = graph_hash_bytes(hash, &run, sizeof(run));

        CalendarDirectLease lease{};
        lease.worker = static_cast<uint16_t>(v.worker);
        lease.cluster = static_cast<uint16_t>(calendar_detail::worker_cluster(clusters, v.worker));
        const uint32_t lane = calendar_detail::worker_lane(clusters, v.worker);
        lease.subblock = static_cast<uint16_t>(lane == 2 ? 1 : 0);
        lease.sram_slot_count = static_cast<uint16_t>(cand.sram_slot_indices.size());
        lease.sram_slot_begin = cand.sram_slot_indices.empty() ? 0U : cand.sram_slot_indices.front();
        lease.generation = 0;
        lease.ssbuf_seq_mask = cand.ssbuf_seq_mask;
        lease.event_bank_mask = cand.event_bank_mask;
        lease.layout_hash = cand.layout_hash;
        std::memcpy(buf.data() + lease_cur, &lease, sizeof(lease));
        hash = graph_hash_bytes(hash, &cand.layout_hash, sizeof(cand.layout_hash));
        lease_cur += sizeof(CalendarDirectLease);

        uint32_t local_edge_idx = 0;
        for (uint16_t p = 0; p < cnt; ++p) {
            const auto &ps = cand.phases[p];
            CalendarDirectPhase ph{};
            ph.task_id = ps.task_id;
            ph.block = v.blocks[p];
            ph.width = v.widths[p];
            ph.reg_req_mask = ps.reg_req_mask;
            ph.reg_dirty_mask = ps.reg_dirty_mask;
            ph.phase_flags = ps.phase_flags;
            ph.pre_edge_count = static_cast<uint16_t>(ps.pre_edges.size());
            ph.edge_begin = local_edge_idx;
            ph.post_edge_count = static_cast<uint16_t>(ps.post_edges.size());
            ph.subblock_mask = static_cast<uint16_t>(phase.tasks[ps.task_id].active_mask);
            ph.kernel_id = ps.kernel_id;
            ph.lease_slot_mask = ps.lease_slot_mask;
            std::memcpy(buf.data() + phase_cur, &ph, sizeof(ph));
            hash = graph_hash_bytes(hash, &ph, sizeof(ph));
            phase_cur += sizeof(CalendarDirectPhase);

            for (const auto &ed : ps.pre_edges) {
                hash = graph_hash_bytes(hash, &ed, offsetof(CalendarDirectEdge, addr_or_offset));
                ++local_edge_idx;
            }
            for (const auto &ed : ps.post_edges) {
                hash = graph_hash_bytes(hash, &ed, offsetof(CalendarDirectEdge, addr_or_offset));
                ++local_edge_idx;
            }
        }
        out.covered_rows += cnt;
    }
    std::memcpy(buf.data() + hdr.lane_dir_off, dirs.data(), workers * sizeof(CalendarDirectLaneDir));
    hdr.plan_layout_hash = hash;
    std::memcpy(buf.data(), &hdr, sizeof(hdr));

    if (!validate_calendar_direct_side_table(buf.data(), hdr.total_bytes, workers, clusters, false)) return false;
    out.side_table_bytes = std::move(buf);
    out.accepted_chains = run_count;
    out.plan_layout_hash = hash;
    return true;
}

inline bool bind_calendar_direct_side_table(
    std::vector<uint8_t> &side_table_bytes, uint32_t clusters, const std::vector<uint64_t> &bound_entries,
    uint64_t reloc_delta, const std::vector<uint64_t> &bound_phase_args, const std::vector<uint64_t> &bound_sram_slots,
    uint32_t generation
) {
    if (side_table_bytes.size() < sizeof(CalendarDirectSideTableHeader) || side_table_bytes.size() > UINT32_MAX)
        return false;
    auto &hdr = *reinterpret_cast<CalendarDirectSideTableHeader *>(side_table_bytes.data());
    if (!validate_calendar_direct_side_table(
            side_table_bytes.data(), static_cast<uint32_t>(side_table_bytes.size()), hdr.worker_count, clusters, false
        ))
        return false;
    if (bound_entries.size() != hdr.entry_count || bound_sram_slots.size() != hdr.sram_slots_count) return false;
    auto *entries = hdr.entry_count ?
                        reinterpret_cast<CalendarDirectEntry *>(side_table_bytes.data() + hdr.entry_table_off) :
                        nullptr;
    for (uint32_t e = 0; e < hdr.entry_count; ++e) {
        if (bound_entries[e] == 0) return false;
        entries[e].kernel_entry = bound_entries[e] + reloc_delta;
    }
    if (hdr.sram_slots_count) {
        auto *slots = reinterpret_cast<uint64_t *>(side_table_bytes.data() + hdr.sram_slots_off);
        for (uint32_t s = 0; s < hdr.sram_slots_count; ++s) {
            if (bound_sram_slots[s] == 0) return false;
            slots[s] = bound_sram_slots[s];
        }
    }
    const uint32_t total_phases = hdr.arg_sec_bytes / sizeof(uint64_t);
    if (bound_phase_args.size() != total_phases) return false;
    if (total_phases) {
        std::memcpy(side_table_bytes.data() + hdr.arg_sec_off, bound_phase_args.data(), hdr.arg_sec_bytes);
    }
    if (hdr.run_count) {
        auto *runs = reinterpret_cast<CalendarDirectRun *>(side_table_bytes.data() + hdr.run_table_off);
        for (uint32_t r = 0; r < hdr.run_count; ++r) {
            auto &lease = *reinterpret_cast<CalendarDirectLease *>(side_table_bytes.data() + runs[r].lease_off);
            lease.generation = generation;
        }
    }
    if (hdr.edge_sec_bytes != 0 && hdr.edge_sec_off != 0) {
        const uint32_t total_edges = hdr.edge_sec_bytes / sizeof(CalendarDirectEdge);
        auto *all_edges = reinterpret_cast<CalendarDirectEdge *>(side_table_bytes.data() + hdr.edge_sec_off);
        for (uint32_t ei = 0; ei < total_edges; ++ei) {
            auto &ed = all_edges[ei];
            if ((ed.kind == CALENDAR_EDGE_SRAM_ADD || ed.kind == CALENDAR_EDGE_SRAM_WAIT) &&
                ed.addr_or_offset < bound_sram_slots.size()) {
                ed.addr_or_offset = bound_sram_slots[ed.addr_or_offset];
            }
        }
    }
    return validate_calendar_direct_side_table(
        side_table_bytes.data(), static_cast<uint32_t>(side_table_bytes.size()), hdr.worker_count, clusters, true
    );
}

// =============================================================================
// RUN_ABI v1 Section 12: Full-Cut-1 Interior-Edge Binder from Materialized Calendar
//
// Derives rank-bindable interior synchronization edges (sync_start, FFTS 0x01/0x21,
// MIX_FULL, SoC SRAM ADD/WAIT, DSB_DDR) directly from the materialized RangeCalendarImage,
// verifies same-generation producer/consumer pairing, full-cohort barrier coverage,
// and event-bank ownership, and fails closed across entire dependent groups before START.
// =============================================================================
struct CalendarDirectRegistrationInput {
    uint32_t entry_func_id{0};
    uint16_t role{CALENDAR_DIRECT_ROLE_AIC};
    uint32_t run_flags{0};
    std::vector<int32_t> task_ids;
    std::string role_shape_json;
};

namespace direct_run_detail {
// Lightweight strict JSON parser for RUN_ABI v1 role_shape_v1 pre-START validation.
struct RoleShapeJsonCursor {
    const char *p{nullptr};
    const char *end{nullptr};
    void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r'))
            ++p;
    }
    bool consume(char ch) {
        skip_ws();
        if (p < end && *p == ch) {
            ++p;
            return true;
        }
        return false;
    }
    bool parse_uint(uint64_t &out) {
        skip_ws();
        if (p >= end || *p < '0' || *p > '9') return false;
        uint64_t v = 0;
        while (p < end && *p >= '0' && *p <= '9') {
            const uint64_t digit = static_cast<uint64_t>(*p - '0');
            if (v > (UINT64_MAX - digit) / 10ULL) return false;
            v = v * 10ULL + digit;
            ++p;
        }
        out = v;
        return true;
    }
    bool parse_string(std::string &out) {
        skip_ws();
        if (p >= end || *p != '"') return false;
        ++p;
        out.clear();
        while (p < end && *p != '"') {
            if (*p == '\\') {
                ++p;
                if (p >= end) return false;
            }
            out.push_back(*p++);
        }
        if (p >= end || *p != '"') return false;
        ++p;
        return true;
    }
    bool consume_null() {
        skip_ws();
        if (end - p >= 4 && std::memcmp(p, "null", 4) == 0) {
            p += 4;
            return true;
        }
        return false;
    }
    bool parse_uint_pairs(std::vector<std::pair<uint64_t, uint64_t>> &out) {
        out.clear();
        if (!consume('[')) return false;
        skip_ws();
        if (p < end && *p == ']') {
            ++p;
            return true;
        }
        while (true) {
            std::vector<uint64_t> pair_v;
            if (!parse_uint_array(pair_v) || pair_v.size() != 2) return false;
            out.emplace_back(pair_v[0], pair_v[1]);
            skip_ws();
            if (consume(',')) continue;
            return consume(']');
        }
    }
    bool parse_uint_array(std::vector<uint64_t> &out) {
        out.clear();
        if (!consume('[')) return false;
        skip_ws();
        if (p < end && *p == ']') {
            ++p;
            return true;
        }
        while (true) {
            uint64_t v = 0;
            if (!parse_uint(v)) return false;
            out.push_back(v);
            skip_ws();
            if (consume(',')) continue;
            return consume(']');
        }
    }
    bool skip_value(uint32_t depth = 0) {
        constexpr uint32_t kMaxJsonDepth = 32U;
        if (depth > kMaxJsonDepth) return false;
        skip_ws();
        if (p >= end) return false;
        if (*p == '"') {
            std::string tmp;
            return parse_string(tmp);
        }
        if (*p == '{') {
            ++p;
            skip_ws();
            if (p < end && *p == '}') {
                ++p;
                return true;
            }
            while (true) {
                std::string k;
                if (!parse_string(k) || !consume(':') || !skip_value(depth + 1U)) return false;
                if (consume(',')) continue;
                return consume('}');
            }
        }
        if (*p == '[') {
            ++p;
            skip_ws();
            if (p < end && *p == ']') {
                ++p;
                return true;
            }
            while (true) {
                if (!skip_value(depth + 1U)) return false;
                if (consume(',')) continue;
                return consume(']');
            }
        }
        if ((*p >= '0' && *p <= '9') || *p == '-') {
            if (*p == '-') ++p;
            while (p < end &&
                   ((*p >= '0' && *p <= '9') || *p == '.' || *p == 'e' || *p == 'E' || *p == '+' || *p == '-'))
                ++p;
            return true;
        }
        if (end - p >= 4 && std::memcmp(p, "true", 4) == 0) {
            p += 4;
            return true;
        }
        if (end - p >= 5 && std::memcmp(p, "false", 5) == 0) {
            p += 5;
            return true;
        }
        if (end - p >= 4 && std::memcmp(p, "null", 4) == 0) {
            p += 4;
            return true;
        }
        return false;
    }
};

struct ParsedCubePrefetchV1 {
    uint64_t phase_index{0};
    uint64_t l1_lo{0};
    uint64_t l1_hi{0};
    uint64_t pre_release_edges{0};
    bool has_phase{false};
    bool has_l1{false};
    bool has_pre_release_edges{false};

    // Anchored cross-phase, multi-range, and final-writer prefetch metadata (RUN_ABI v1).
    std::vector<std::pair<uint64_t, uint64_t>> l1_ranges;
    bool has_l1_ranges{false};
    std::vector<uint64_t> read_only_args;
    bool has_read_only_args{false};
    uint64_t mte2_mte1_event{0};
    bool has_mte2_mte1_event{false};
    bool has_resolved_anchor{false};
    uint64_t anchor_phase{0};
    uint64_t anchor_edge_side{0};
    uint64_t anchor_after_edges{0};
    bool has_release{false};
    std::string release_writer;
    bool has_prefetch_clusters{false};
    uint64_t cluster_lo{0};
    uint64_t cluster_hi{0};
    bool has_required_writer_count{false};
    uint64_t required_writer_count{0};
    std::vector<uint64_t> local_release_events;
};

// Validates a candidate chain against its RUN_ABI v1 role_shape_v1 JSON contract before START.
inline bool validate_direct_run_role_shape_v1(
    const std::string &json, const CalendarDirectChainCandidate &cand, const std::vector<uint16_t> &widths,
    const CalendarPhase *phase = nullptr, const RangeCalendarImage *calendar = nullptr,
    const std::vector<uint32_t> *local_notif_slots = nullptr, uint32_t clusters = 0
) {
    if (json.empty()) return true;
    RoleShapeJsonCursor cur{json.data(), json.data() + json.size()};
    if (!cur.consume('{')) return false;

    bool has_widths = false;
    std::vector<uint64_t> expect_widths;
    bool has_edge_shape = false;
    std::vector<std::pair<std::vector<uint64_t>, std::vector<uint64_t>>> expect_edges;
    std::vector<ParsedCubePrefetchV1> prefetches;
    bool has_role_key = false;
    uint64_t expect_role = 0;

    cur.skip_ws();
    if (!cur.consume('}')) {
        while (true) {
            std::string key;
            if (!cur.parse_string(key) || !cur.consume(':')) return false;
            if (key == "role") {
                if (!cur.parse_uint(expect_role)) return false;
                has_role_key = true;
            } else if (key == "phase_widths") {
                if (!cur.parse_uint_array(expect_widths)) return false;
                has_widths = true;
            } else if (key == "edge_shape") {
                if (!cur.consume('[')) return false;
                cur.skip_ws();
                if (!cur.consume(']')) {
                    while (true) {
                        std::vector<uint64_t> pre_k, post_k;
                        if (!cur.consume('[') || !cur.parse_uint_array(pre_k) || !cur.consume(',') ||
                            !cur.parse_uint_array(post_k) || !cur.consume(']'))
                            return false;
                        expect_edges.emplace_back(std::move(pre_k), std::move(post_k));
                        if (cur.consume(',')) continue;
                        if (!cur.consume(']')) return false;
                        break;
                    }
                }
                has_edge_shape = true;
            } else if (key == "edge_kinds") {
                // Object keyed by numeric role string: {"0": [[[pre],[post]], ...]}
                if (!cur.consume('{')) return false;
                const std::string want_role = std::to_string(cand.role);
                cur.skip_ws();
                if (!cur.consume('}')) {
                    while (true) {
                        std::string rk;
                        if (!cur.parse_string(rk) || !cur.consume(':')) return false;
                        if (rk == want_role && !has_edge_shape) {
                            if (!cur.consume('[')) return false;
                            cur.skip_ws();
                            if (!cur.consume(']')) {
                                while (true) {
                                    std::vector<uint64_t> pre_k, post_k;
                                    if (!cur.consume('[') || !cur.parse_uint_array(pre_k) || !cur.consume(',') ||
                                        !cur.parse_uint_array(post_k) || !cur.consume(']'))
                                        return false;
                                    expect_edges.emplace_back(std::move(pre_k), std::move(post_k));
                                    if (cur.consume(',')) continue;
                                    if (!cur.consume(']')) return false;
                                    break;
                                }
                            }
                            has_edge_shape = true;
                        } else {
                            if (!cur.skip_value()) return false;
                        }
                        if (cur.consume(',')) continue;
                        if (!cur.consume('}')) return false;
                        break;
                    }
                }
            } else if (key == "cube_prefetches") {
                if (!cur.consume('[')) return false;
                cur.skip_ws();
                if (!cur.consume(']')) {
                    while (true) {
                        ParsedCubePrefetchV1 pf{};
                        if (!cur.consume('{')) return false;
                        cur.skip_ws();
                        if (!cur.consume('}')) {
                            while (true) {
                                std::string pk;
                                if (!cur.parse_string(pk) || !cur.consume(':')) return false;
                                if (pk == "phase" || pk == "phase_index") {
                                    if (!cur.parse_uint(pf.phase_index)) return false;
                                    pf.has_phase = true;
                                } else if (pk == "l1") {
                                    std::vector<uint64_t> rng;
                                    if (!cur.parse_uint_array(rng) || rng.size() != 2) return false;
                                    pf.l1_lo = rng[0];
                                    pf.l1_hi = rng[1];
                                    pf.has_l1 = true;
                                } else if (pk == "l1_ranges") {
                                    if (!cur.parse_uint_pairs(pf.l1_ranges)) return false;
                                    pf.has_l1_ranges = true;
                                } else if (pk == "read_only_args") {
                                    if (!cur.parse_uint_array(pf.read_only_args)) return false;
                                    pf.has_read_only_args = true;
                                } else if (pk == "mte2_mte1_event") {
                                    if (cur.consume_null()) {
                                        pf.has_mte2_mte1_event = false;
                                    } else {
                                        if (!cur.parse_uint(pf.mte2_mte1_event) || pf.mte2_mte1_event >= 8ULL)
                                            return false;
                                        pf.has_mte2_mte1_event = true;
                                    }
                                } else if (pk == "pre_release_edges") {
                                    if (!cur.parse_uint(pf.pre_release_edges)) return false;
                                    pf.has_pre_release_edges = true;
                                } else if (pk == "resolved_anchor") {
                                    if (!cur.consume('{')) return false;
                                    bool got_phase = false;
                                    bool got_side = false;
                                    bool got_after = false;
                                    cur.skip_ws();
                                    if (!cur.consume('}')) {
                                        while (true) {
                                            std::string ak;
                                            if (!cur.parse_string(ak) || !cur.consume(':')) return false;
                                            if (ak == "phase" || ak == "phase_ordinal") {
                                                if (!cur.parse_uint(pf.anchor_phase)) return false;
                                                got_phase = true;
                                            } else if (ak == "edge_side") {
                                                cur.skip_ws();
                                                if (cur.p < cur.end && *cur.p == '"') {
                                                    std::string side_s;
                                                    if (!cur.parse_string(side_s)) return false;
                                                    if (side_s == "pre") pf.anchor_edge_side = 0;
                                                    else if (side_s == "post") pf.anchor_edge_side = 1;
                                                    else return false;
                                                } else {
                                                    if (!cur.parse_uint(pf.anchor_edge_side) ||
                                                        pf.anchor_edge_side > 1ULL)
                                                        return false;
                                                }
                                                got_side = true;
                                            } else if (ak == "after_edges") {
                                                if (!cur.parse_uint(pf.anchor_after_edges)) return false;
                                                got_after = true;
                                            } else {
                                                if (!cur.skip_value()) return false;
                                            }
                                            if (cur.consume(',')) continue;
                                            if (!cur.consume('}')) return false;
                                            break;
                                        }
                                    }
                                    if (!got_phase || !got_side || !got_after) return false;
                                    pf.has_resolved_anchor = true;
                                } else if (pk == "release") {
                                    if (!cur.consume('{')) return false;
                                    pf.has_release = true;
                                    cur.skip_ws();
                                    if (!cur.consume('}')) {
                                        while (true) {
                                            std::string rk;
                                            if (!cur.parse_string(rk) || !cur.consume(':')) return false;
                                            if (rk == "writer") {
                                                if (!cur.parse_string(pf.release_writer)) return false;
                                            } else if (rk == "prefetch_clusters") {
                                                std::vector<uint64_t> cl;
                                                if (!cur.parse_uint_array(cl) || cl.size() != 2) return false;
                                                pf.cluster_lo = cl[0];
                                                pf.cluster_hi = cl[1];
                                                pf.has_prefetch_clusters = true;
                                            } else if (rk == "required_writer_count") {
                                                if (!cur.parse_uint(pf.required_writer_count)) return false;
                                                pf.has_required_writer_count = true;
                                            } else if (rk == "local_release_events") {
                                                if (!cur.parse_uint_array(pf.local_release_events)) return false;
                                            } else {
                                                if (!cur.skip_value()) return false;
                                            }
                                            if (cur.consume(',')) continue;
                                            if (!cur.consume('}')) return false;
                                            break;
                                        }
                                    }
                                } else {
                                    if (!cur.skip_value()) return false;
                                }
                                if (cur.consume(',')) continue;
                                if (!cur.consume('}')) return false;
                                break;
                            }
                        }
                        prefetches.push_back(std::move(pf));
                        if (cur.consume(',')) continue;
                        if (!cur.consume(']')) return false;
                        break;
                    }
                }
            } else {
                if (!cur.skip_value()) return false;
            }
            if (cur.consume(',')) continue;
            if (!cur.consume('}')) return false;
            break;
        }
    }
    cur.skip_ws();
    if (cur.p != cur.end) return false;

    const size_t k = cand.phases.size();
    if (has_role_key && expect_role != cand.role) return false;
    if (has_widths) {
        if (expect_widths.size() != k || widths.size() != k) return false;
        for (size_t p = 0; p < k; ++p) {
            if (expect_widths[p] != widths[p]) return false;
        }
    }
    if (has_edge_shape) {
        if (expect_edges.size() != k) return false;
        for (size_t p = 0; p < k; ++p) {
            const auto &ps = cand.phases[p];
            // Strip first pre and final post (owned by outer calendar_loop) when comparing template edge_kinds.
            const auto &exp_pre = (p == 0) ? std::vector<uint64_t>{} : expect_edges[p].first;
            const auto &exp_post = (p + 1 == k) ? std::vector<uint64_t>{} : expect_edges[p].second;
            if (ps.pre_edges.size() != exp_pre.size() || ps.post_edges.size() != exp_post.size()) return false;
            for (size_t i = 0; i < exp_pre.size(); ++i) {
                if (ps.pre_edges[i].kind != exp_pre[i]) return false;
            }
            for (size_t i = 0; i < exp_post.size(); ++i) {
                if (ps.post_edges[i].kind != exp_post[i]) return false;
            }
        }
    }
    // Validate cube_prefetches (in-phase and anchored cross-phase / final-writer / multi-range).
    constexpr uint64_t kA5L1Bytes = 524288ULL;
    const auto is_pre_acquire = [](uint8_t kd) {
        return kd == CALENDAR_EDGE_FFTS_SAME_TYPE || kd == CALENDAR_EDGE_FFTS_CLUSTER ||
               kd == CALENDAR_EDGE_INTRA_WAIT || kd == CALENDAR_EDGE_MIX_FULL || kd == CALENDAR_EDGE_SSBUF_SEQ_WAIT ||
               kd == CALENDAR_EDGE_SRAM_WAIT;
    };
    const auto is_post_release = [](uint8_t kd) {
        return kd == CALENDAR_EDGE_FFTS_SAME_TYPE || kd == CALENDAR_EDGE_FFTS_CLUSTER ||
               kd == CALENDAR_EDGE_INTRA_SET || kd == CALENDAR_EDGE_MIX_FULL || kd == CALENDAR_EDGE_SSBUF_SEQ_PUB ||
               kd == CALENDAR_EDGE_SRAM_ADD;
    };
    const auto has_any_pre_acquire = [&](const std::vector<CalendarDirectEdge> &edges, size_t start_idx) {
        for (size_t i = start_idx; i < edges.size(); ++i) {
            if (is_pre_acquire(edges[i].kind)) return true;
        }
        return false;
    };

    struct ValidatedPrefetchSpan {
        uint64_t start_pos{0};
        uint64_t end_pos{0};
        size_t anchor_phase{0};
        size_t consume_phase{0};
        std::vector<std::pair<uint64_t, uint64_t>> ranges;
        bool anchored{false};
        bool has_event{false};
        uint64_t event_id{0};
    };
    std::vector<ValidatedPrefetchSpan> spans;
    spans.reserve(prefetches.size());
    std::vector<bool> phase_has_prefetch(k, false);

    for (const auto &pf : prefetches) {
        if (cand.role != CALENDAR_DIRECT_ROLE_AIC) return false;
        const size_t consume_phase = pf.has_phase ? static_cast<size_t>(pf.phase_index) : 1U;
        if (consume_phase == 0 || consume_phase >= k) return false;
        if (phase_has_prefetch[consume_phase]) return false;
        phase_has_prefetch[consume_phase] = true;

        std::vector<std::pair<uint64_t, uint64_t>> ranges;
        if (pf.has_l1_ranges) {
            if (pf.l1_ranges.empty()) return false;
            ranges = pf.l1_ranges;
            if (pf.has_l1) {
                uint64_t min_lo = UINT64_MAX;
                uint64_t max_hi = 0;
                for (const auto &rg : ranges) {
                    min_lo = std::min(min_lo, rg.first);
                    max_hi = std::max(max_hi, rg.second);
                }
                if (pf.l1_lo != min_lo || pf.l1_hi != max_hi) return false;
            }
        } else {
            if (!pf.has_l1) return false;
            ranges.emplace_back(pf.l1_lo, pf.l1_hi);
        }
        for (size_t ri = 0; ri < ranges.size(); ++ri) {
            const uint64_t lo = ranges[ri].first;
            const uint64_t hi = ranges[ri].second;
            if (lo >= hi || hi > kA5L1Bytes || (lo % 128ULL) != 0) return false;
            for (size_t rj = 0; rj < ri; ++rj) {
                if (lo < ranges[rj].second && ranges[rj].first < hi) return false;
            }
        }
        if (pf.has_read_only_args) {
            if (pf.read_only_args.empty()) return false;
            for (uint64_t slot : pf.read_only_args) {
                if (slot >= 64ULL) return false;
            }
        }

        const bool anchored_mode =
            pf.has_resolved_anchor || pf.has_release || pf.has_l1_ranges || pf.has_mte2_mte1_event;
        const size_t site = pf.has_resolved_anchor ? static_cast<size_t>(pf.anchor_phase) : consume_phase;
        const uint64_t side = pf.has_resolved_anchor ? pf.anchor_edge_side : 0ULL;
        const uint64_t cut = pf.has_resolved_anchor ? pf.anchor_after_edges : pf.pre_release_edges;
        if (site >= k || side > 1ULL) return false;

        const uint64_t start_pos = static_cast<uint64_t>(site) * 3ULL + (side == 1ULL ? 2ULL : 0ULL);
        const uint64_t end_pos = static_cast<uint64_t>(consume_phase) * 3ULL + 1ULL;
        if (start_pos >= end_pos) return false;

        if (pf.has_prefetch_clusters) {
            if (clusters == 0 || pf.cluster_lo >= pf.cluster_hi || pf.cluster_hi > clusters) return false;
            const uint32_t worker_cl = calendar_detail::worker_cluster(clusters, cand.worker);
            if (worker_cl < pf.cluster_lo || worker_cl >= pf.cluster_hi) return false;
        }

        const bool want_aiv_writer = pf.has_required_writer_count || pf.release_writer.find("AIV") != std::string::npos;
        const bool want_cube_writer =
            pf.release_writer.find("Cube") != std::string::npos || pf.release_writer.find("AIC") != std::string::npos;

        const auto &cut_edges = (side == 1ULL) ? cand.phases[site].post_edges : cand.phases[site].pre_edges;
        if (anchored_mode) {
            if (cut == 0 || cut > cut_edges.size()) return false;
        } else {
            if (cut > cut_edges.size()) return false;
        }

        if (side == 1ULL) {
            // Post-edge cut: requires an active Cube anchor, GM store publish and rendezvous before the cut,
            // and a later activation acquire edge before the consumer phase body.
            if (want_aiv_writer || site >= consume_phase) return false;
            bool has_gm_pub = false;
            for (size_t i = 0; i < cut; ++i) {
                const uint8_t kd = cut_edges[i].kind;
                if (!is_post_release(kd) && kd != CALENDAR_EDGE_DDR_STORE_FENCE) return false;
                if (kd == CALENDAR_EDGE_DDR_STORE_FENCE || kd == CALENDAR_EDGE_SRAM_ADD) has_gm_pub = true;
            }
            if (!is_post_release(cut_edges[cut - 1].kind)) return false;
            if (!has_gm_pub) return false;
            if (phase == nullptr) return false;
            const uint32_t anchor_ltid = cand.phases[site].task_id;
            if (anchor_ltid >= phase->tasks.size()) return false;
            const auto &anchor_t = phase->tasks[anchor_ltid];
            if (anchor_t.inline_completed || (anchor_t.active_mask & 1U) == 0) return false;
            if (!has_any_pre_acquire(cand.phases[consume_phase].pre_edges, 0)) return false;
        } else {
            // Pre-edge cut (final-writer AIV release or in-phase release cut):
            if (want_cube_writer) return false;
            for (size_t i = 0; i < cut; ++i) {
                if (!is_pre_acquire(cut_edges[i].kind)) return false;
            }
            if (site == consume_phase) {
                if ((anchored_mode || cut > 0) && !has_any_pre_acquire(cut_edges, static_cast<size_t>(cut)))
                    return false;
            } else {
                if (!has_any_pre_acquire(cand.phases[consume_phase].pre_edges, 0)) return false;
            }
            if (want_aiv_writer) {
                if (phase == nullptr || calendar == nullptr || local_notif_slots == nullptr || clusters == 0 ||
                    cut == 0)
                    return false;
                const uint64_t req_writers = pf.has_required_writer_count ? pf.required_writer_count : 1ULL;
                if (req_writers == 0) return false;
                const auto &last_ed = cut_edges[cut - 1];
                if (last_ed.kind == CALENDAR_EDGE_SRAM_WAIT) {
                    if (last_ed.addr_or_offset >= local_notif_slots->size()) return false;
                    const uint32_t notif_idx = (*local_notif_slots)[static_cast<size_t>(last_ed.addr_or_offset)];
                    bool matched_aiv_writer = false;
                    for (size_t ltid = 0; ltid < phase->tasks.size() && ltid < phase->task_ids.size(); ++ltid) {
                        const uint32_t gtid = phase->task_ids[ltid];
                        if (gtid >= calendar->completion.tasks.size()) continue;
                        const auto &ct = calendar->completion.tasks[gtid];
                        if (ct.slot != notif_idx || ct.target != last_ed.target_value) continue;
                        const auto &pt = phase->tasks[ltid];
                        if (pt.inline_completed || pt.may_defer || pt.block_num <= 0 || pt.subtask_count <= 0) continue;
                        const uint32_t aiv_roles = ((pt.active_mask >> 1) & 1U) + ((pt.active_mask >> 2) & 1U);
                        if (aiv_roles == 0) continue;
                        const uint64_t aiv_writers =
                            static_cast<uint64_t>(pt.block_num) * static_cast<uint64_t>(aiv_roles);
                        const uint64_t total_credits =
                            static_cast<uint64_t>(pt.block_num) * static_cast<uint64_t>(pt.subtask_count);
                        if (aiv_writers >= req_writers && total_credits >= aiv_writers) {
                            matched_aiv_writer = true;
                            break;
                        }
                    }
                    if (!matched_aiv_writer) return false;
                } else if (last_ed.kind == CALENDAR_EDGE_MIX_FULL || last_ed.kind == CALENDAR_EDGE_FFTS_CLUSTER ||
                           last_ed.kind == CALENDAR_EDGE_SSBUF_SEQ_WAIT) {
                    if (last_ed.kind == CALENDAR_EDGE_FFTS_CLUSTER &&
                        last_ed.event_id != CALENDAR_DIRECT_EV_VEC_HANDOFF)
                        return false;
                    if (last_ed.kind == CALENDAR_EDGE_SSBUF_SEQ_WAIT) {
                        // Only a global Vector barrier relay (vector_progress[]) proves all AIV writers;
                        // cluster-local mix.arrive/release waits only synchronize within one cluster.
                        const uint64_t vp_lo =
                            PERCOUNTER_SSBUF_REGION_OFFSET + offsetof(PercounterSsbufRegion, vector_progress);
                        const uint64_t vp_hi = vp_lo + sizeof(PercounterSsbufRegion::vector_progress);
                        if (last_ed.addr_or_offset < vp_lo || last_ed.addr_or_offset >= vp_hi) return false;
                    }
                    if (static_cast<uint64_t>(clusters) * 2ULL < req_writers) return false;
                    const auto check_fanin_aiv = [&](uint32_t target_ltid) {
                        if (target_ltid >= phase->fanins.size()) return false;
                        for (int32_t pred_id : phase->fanins[target_ltid]) {
                            if (pred_id < 0 || static_cast<size_t>(pred_id) >= phase->tasks.size()) continue;
                            const auto &pt = phase->tasks[static_cast<size_t>(pred_id)];
                            if (pt.inline_completed || pt.may_defer || pt.block_num <= 0) continue;
                            const uint32_t aiv_roles = ((pt.active_mask >> 1) & 1U) + ((pt.active_mask >> 2) & 1U);
                            if (aiv_roles == 0) continue;
                            if (static_cast<uint64_t>(pt.block_num) * static_cast<uint64_t>(aiv_roles) >= req_writers)
                                return true;
                        }
                        return false;
                    };
                    if (!check_fanin_aiv(cand.phases[site].task_id) &&
                        !check_fanin_aiv(cand.phases[consume_phase].task_id))
                        return false;
                } else {
                    return false;
                }
            }
        }

        spans.push_back(
            ValidatedPrefetchSpan{
                start_pos, end_pos, site, consume_phase, std::move(ranges), anchored_mode, pf.has_mte2_mte1_event,
                pf.mte2_mte1_event
            }
        );
    }

    // No unverified intervening Cube phase strictly inside (anchor_phase, consume_phase).
    for (const auto &sp : spans) {
        for (size_t m = sp.anchor_phase + 1; m < sp.consume_phase; ++m) {
            if (!phase_has_prefetch[m]) return false;
        }
    }

    // Overlapping live prefixes must have pairwise disjoint L1 ranges and distinct MTE2->MTE1 events.
    for (size_t i = 0; i < spans.size(); ++i) {
        for (size_t j = i + 1; j < spans.size(); ++j) {
            if (spans[i].start_pos >= spans[j].end_pos || spans[j].start_pos >= spans[i].end_pos) continue;
            for (const auto &ra : spans[i].ranges) {
                for (const auto &rb : spans[j].ranges) {
                    if (ra.first < rb.second && rb.first < ra.second) return false;
                }
            }
            if (spans[i].has_event && spans[j].has_event) {
                if (spans[i].event_id == spans[j].event_id) return false;
            } else if (spans[i].anchored || spans[j].anchored) {
                return false;
            }
        }
    }
    return true;
}
}  // namespace direct_run_detail

struct CalendarDirectDerivedSet {
    std::vector<CalendarDirectEntrySpec> entries;
    std::vector<uint32_t> entry_func_ids;
    std::vector<CalendarDirectChainCandidate> candidates;
    std::vector<uint32_t> sram_notify_slots;  // 1:1 with hdr.sram_slots[] -> index into notifications[]
    uint32_t interior_edges{0};
    uint32_t rejected_registrations{0};
    std::vector<uint32_t>
        reg_reject_code;  // 0=accepted, 1=bad_reg, 2=bad_lane, 3=bad_flags, 4=bad_owner_role, 5=cube_prog_replay,
                          // 6=sram_wait_replay, 7=bad_disp, 8=missing_wait_patch, 9=bad_wait_kind, 10=bad_done_slot,
                          // 11=no_match, 12=sibling_uncovered, 13=barrier_cohort_partial, 14=dep_group_cascade
};

inline bool derive_calendar_direct_chains_from_image(
    const RangeCalendarImage &calendar, const CalendarPhase &phase, const CalendarPlan &plan, uint32_t clusters,
    const std::vector<CalendarDirectRegistrationInput> &registrations, CalendarDirectDerivedSet &out
) {
    out = {};
    const uint32_t workers = clusters * PLATFORM_CORES_PER_BLOCKDIM;
    if (clusters == 0 || registrations.empty() || calendar.bytes.size() < sizeof(CalendarRangeHeader) ||
        !calendar_detail::valid_calendar_indices(plan, workers))
        return false;

    const auto cal_hdr = calendar.load<CalendarRangeHeader>(0);
    if (cal_hdr.worker_count != workers ||
        cal_hdr.lanes_offset + uint64_t{workers} * sizeof(CalendarLane) > calendar.bytes.size())
        return false;
    const auto *lanes = reinterpret_cast<const CalendarLane *>(calendar.bytes.data() + cal_hdr.lanes_offset);

    std::unordered_map<uint32_t, const RangeCalendarImage::WaitPatch *> wait_by_off;
    wait_by_off.reserve(calendar.waits.size() * 2U + 1U);
    for (const auto &wp : calendar.waits)
        wait_by_off.emplace(wp.offset, &wp);

    std::vector<std::vector<uint32_t>> consumers(phase.tasks.size());
    for (uint32_t t = 0; t < phase.tasks.size(); ++t) {
        for (int32_t e = 0; e < phase.tasks[t].fanin_count; ++e) {
            const uint32_t pr = static_cast<uint32_t>(phase.tasks[t].fanin_ids[e]);
            if (pr < phase.tasks.size()) consumers[pr].push_back(t);
        }
    }

    // Count how many workers of each role (0=AIC, 1=AIV0, 2=AIV1, 3=AIV_PURE) run each local task_id.
    std::vector<std::array<uint32_t, 4>> task_role_workers(phase.tasks.size(), {0, 0, 0, 0});
    for (uint32_t w = 0; w < workers; ++w) {
        const bool is_cube = (w < clusters);
        const uint32_t cl_lane = calendar_detail::worker_lane(clusters, w);  // 0=AIC, 1=AIV0, 2=AIV1
        for (uint32_t i = plan.indices[w]; i < plan.indices[w + 1]; ++i) {
            const auto ltid = static_cast<uint32_t>(percounter_order_task_id(plan.rows[i].entry));
            if (ltid >= phase.tasks.size()) continue;
            if (is_cube) {
                ++task_role_workers[ltid][CALENDAR_DIRECT_ROLE_AIC];
            } else {
                ++task_role_workers[ltid][cl_lane == 1 ? CALENDAR_DIRECT_ROLE_AIV0 : CALENDAR_DIRECT_ROLE_AIV1];
                ++task_role_workers[ltid][CALENDAR_DIRECT_ROLE_AIV_PURE];
            }
        }
    }

    // Pre-scan exact (cluster, relay_slot, row_ord) barrier-relay consumers across all lanes so
    // interior DirectRun barriers only emit SSBUF_SEQ_PUB(cube_exit / vector_progress[slot]) + DSB #0
    // on rows that an actual barrier-relay follower waits on (eliminating dead DSB #0s when no relay exists).
    std::unordered_set<uint64_t> relay_cube_exit_needed;
    std::unordered_set<uint64_t> relay_vec_needed;
    if (calendar.uses_cluster_input_share) {
        for (uint32_t w = 0; w < workers; ++w) {
            const auto &ln = lanes[w];
            if (ln.row_count == 0) continue;
            if (ln.rows_offset + uint64_t{ln.row_count} * sizeof(CalendarExecutionRow) > calendar.bytes.size())
                return false;
            const auto *lrows = reinterpret_cast<const CalendarExecutionRow *>(calendar.bytes.data() + ln.rows_offset);
            const bool is_cube_w = (w < clusters);
            const uint32_t cl = calendar_detail::worker_cluster(clusters, w);
            for (uint32_t i = 0; i < ln.row_count; ++i) {
                const auto &er = lrows[i];
                if ((er.flags & CALENDAR_EXEC_INPUT_FOLLOWER) == 0) continue;
                const uint32_t raw_mix = calendar_mix_payload(er, er.flags);
                const uint32_t rslot = raw_mix >> CALENDAR_RELAY_SLOT_SHIFT;
                const uint32_t rpos = raw_mix & ((1U << CALENDAR_RELAY_SLOT_SHIFT) - 1U);
                if (rpos == 0 || rslot > CALENDAR_RELAY_EXIT_SLOT) continue;
                if (is_cube_w) {
                    relay_vec_needed.insert((uint64_t{cl} << 34) | (uint64_t{rslot} << 32) | uint64_t{rpos});
                } else if (rslot == CALENDAR_RELAY_EXIT_SLOT) {
                    relay_cube_exit_needed.insert((uint64_t{cl} << 32) | uint64_t{rpos});
                }
            }
        }
    }

    const size_t n_reg = registrations.size();
    std::vector<bool> reg_valid(n_reg, true);
    out.reg_reject_code.assign(n_reg, 0U);
    const auto reject_reg = [&](size_t idx, uint32_t code) {
        reg_valid[idx] = false;
        if (out.reg_reject_code[idx] == 0) out.reg_reject_code[idx] = code;
    };
    std::vector<uint32_t> reg_entry_id(n_reg, UINT32_MAX);

    struct DraftCandidate {
        size_t reg_idx{0};
        CalendarDirectChainCandidate cand;
        std::vector<uint32_t> local_notif_slots;  // deduplicated notif_idx for this chain
    };
    std::vector<DraftCandidate> drafts;

    // Track interior barrier coverage and cross-registration dependency links for union-find fail-closed.
    std::unordered_map<uint64_t, uint32_t> barrier_task_covered;  // key = (reg_idx << 32) | ltid
    std::vector<uint32_t> reg_matched_workers(n_reg, 0);
    std::vector<std::vector<size_t>> sram_add_regs(cal_hdr.notify_slots_count);
    std::vector<std::vector<size_t>> sram_wait_regs(cal_hdr.notify_slots_count);

    const auto worker_matches_role = [&](uint32_t w, uint16_t role) -> bool {
        if (role == CALENDAR_DIRECT_ROLE_AIC) return w < clusters;
        if (role == CALENDAR_DIRECT_ROLE_AIV_PURE) return w >= clusters;
        if (w < clusters) return false;
        const uint32_t cl_lane = calendar_detail::worker_lane(clusters, w);
        return (role == CALENDAR_DIRECT_ROLE_AIV0 && cl_lane == 1) ||
               (role == CALENDAR_DIRECT_ROLE_AIV1 && cl_lane == 2);
    };

    constexpr uint16_t kDisallowedRowFlags = CALENDAR_EXEC_CONTROL | CALENDAR_EXEC_PREDICATE | CALENDAR_EXEC_FANIN;

    for (size_t ri = 0; ri < n_reg; ++ri) {
        const auto &reg = registrations[ri];
        if (reg.task_ids.size() < 2 || reg.role > CALENDAR_DIRECT_ROLE_AIV_PURE ||
            (reg.run_flags & ~CALENDAR_DIRECT_RUN_KNOWN_MASK) != 0) {
            reject_reg(ri, 1);
            continue;
        }
        const uint32_t eid = static_cast<uint32_t>(out.entries.size());
        reg_entry_id[ri] = eid;
        out.entries.push_back({reg.entry_func_id, 0, reg.role, 0});
        out.entry_func_ids.push_back(reg.entry_func_id);

        const uint32_t k = static_cast<uint32_t>(reg.task_ids.size());
        const bool want_cube = calendar_direct_role_is_cube(reg.role);
        const uint32_t mix_mask =
            want_cube ? ((1U << 6) | (1U << 7) | (1U << 22) | (1U << 23) | (1U << CALENDAR_DIRECT_EV_CUBE_BARRIER)) :
                        ((1U << 6) | (1U << 7) | (1U << CALENDAR_DIRECT_EV_VEC_BARRIER));
        uint32_t matched_workers = 0;

        for (uint32_t w = 0; w < workers; ++w) {
            if (!worker_matches_role(w, reg.role)) continue;
            const uint32_t w_beg = plan.indices[w];
            const uint32_t w_len = plan.indices[w + 1] - w_beg;
            if (k > w_len) continue;
            if (lanes[w].row_count < w_len ||
                lanes[w].rows_offset + uint64_t{lanes[w].row_count} * sizeof(CalendarExecutionRow) >
                    calendar.bytes.size()) {
                reject_reg(ri, 2);
                break;
            }
            const auto *lane_rows =
                reinterpret_cast<const CalendarExecutionRow *>(calendar.bytes.data() + lanes[w].rows_offset);

            for (uint32_t r = 0; r + k <= w_len; ++r) {
                bool match = true;
                for (uint32_t p = 0; p < k; ++p) {
                    const auto ltid = static_cast<uint32_t>(percounter_order_task_id(plan.rows[w_beg + r + p].entry));
                    if (ltid >= phase.task_ids.size() ||
                        static_cast<int32_t>(phase.task_ids[ltid]) != reg.task_ids[p]) {
                        match = false;
                        break;
                    }
                }
                if (!match) continue;
                ++matched_workers;

                DraftCandidate draft{};
                draft.reg_idx = ri;
                auto &cand = draft.cand;
                cand.entry_id = eid;
                cand.worker = w;
                cand.role = reg.role;
                cand.run_flags = reg.run_flags != 0 ?
                                     reg.run_flags :
                                     (CALENDAR_DIRECT_RUN_ALLOW_FALLBACK | CALENDAR_DIRECT_RUN_SELECTIVE_REGS |
                                      CALENDAR_DIRECT_RUN_SSA_BLOCK_WIDTH | CALENDAR_DIRECT_RUN_EXT_PUBLISH);
                cand.layout_hash = 0xD1EC0000ULL ^ (uint64_t{eid} << 32) ^ (uint64_t{w} << 16) ^ r;

                std::vector<uint32_t> chain_ltids(k);
                for (uint32_t p = 0; p < k; ++p) {
                    chain_ltids[p] = static_cast<uint32_t>(percounter_order_task_id(plan.rows[w_beg + r + p].entry));
                }

                const auto get_local_sram_slot = [&](uint32_t notif_idx) -> uint32_t {
                    for (uint32_t idx = 0; idx < draft.local_notif_slots.size(); ++idx) {
                        if (draft.local_notif_slots[idx] == notif_idx) return idx;
                    }
                    draft.local_notif_slots.push_back(notif_idx);
                    return static_cast<uint32_t>(draft.local_notif_slots.size() - 1U);
                };

                bool cand_ok = true;
                for (uint32_t p = 0; p < k && cand_ok; ++p) {
                    const uint32_t ltid = chain_ltids[p];
                    const uint32_t gtid = phase.task_ids[ltid];
                    const auto &plan_row = plan.rows[w_beg + r + p];
                    const auto &er = lane_rows[r + p];

                    const uint32_t cl_lane = calendar_detail::worker_lane(clusters, w);
                    const uint32_t cl_idx = calendar_detail::worker_cluster(clusters, w);
                    const uint32_t clean_mix_delta = calendar_mix_payload(er, er.flags);
                    const bool has_collect_action =
                        (er.flags & CALENDAR_ROW_AUX) != 0 && (er.mix_delta & CALENDAR_ROW_ACTIONS) != 0;
                    const bool bad_owner = want_cube && (er.flags & CALENDAR_EXEC_INPUT_OWNER) != 0;
                    if ((er.flags & kDisallowedRowFlags) != 0 || bad_owner || has_collect_action ||
                        phase.tasks[ltid].may_defer || phase.tasks[ltid].has_predicate ||
                        phase.tasks[ltid].inline_completed || phase.tasks[ltid].graph_invocation >= 0) {
                        reject_reg(ri, 3);
                        cand_ok = false;
                        break;
                    }
                    const bool interior_cube_progress =
                        want_cube && p + 1 < k && (er.dispatch_and_barriers & CALENDAR_CUBE_PROGRESS) != 0;

                    CalendarDirectPhaseSpec ps{};
                    ps.task_id = ltid;
                    ps.reg_req_mask = want_cube ? CALENDAR_REG_ALL_AIC : CALENDAR_REG_ALL_AIV;
                    ps.reg_dirty_mask = 0;
                    ps.kernel_id = gtid;
                    if (!want_cube && reg.role == CALENDAR_DIRECT_ROLE_AIV_PURE)
                        ps.phase_flags |= CALENDAR_PHASE_PURE_VECTOR_AXIS;
                    if (phase.tasks[ltid].sync_start) ps.phase_flags |= CALENDAR_PHASE_SYNC_START;

                    // Interior pre-edges (p > 0): entry barrier, prefix, barrier relay / cluster input share, and SoC
                    // SRAM waits.
                    if (p > 0) {
                        if (calendar_has_prefix(er.dispatch_and_barriers, want_cube)) {
                            const bool vec_prefix =
                                !want_cube && (er.dispatch_and_barriers & CALENDAR_VECTOR_PREFIX) != 0;
                            if (vec_prefix) {
                                ps.pre_edges.push_back(
                                    {CALENDAR_EDGE_FFTS_SAME_TYPE, CALENDAR_EDGE_DIR_PRE,
                                     CALENDAR_DIRECT_EV_VEC_BARRIER, 0, 0}
                                );
                                cand.event_bank_mask |= (1U << CALENDAR_DIRECT_EV_VEC_BARRIER);
                                if (cl_lane == 1 &&
                                    relay_vec_needed.count(
                                        (uint64_t{cl_idx} << 34) | (uint64_t{CALENDAR_RELAY_PREFIX_SLOT} << 32) |
                                        uint64_t{r + p + 1U}
                                    )) {
                                    const uint64_t off = PERCOUNTER_SSBUF_REGION_OFFSET +
                                                         offsetof(PercounterSsbufRegion, vector_progress) +
                                                         CALENDAR_RELAY_PREFIX_SLOT * sizeof(uint32_t);
                                    ps.pre_edges.push_back(
                                        {CALENDAR_EDGE_SSBUF_SEQ_PUB, CALENDAR_EDGE_DIR_PRE, 0, r + p + 1U, off}
                                    );
                                    cand.ssbuf_seq_mask |= (1U << 2);
                                }
                            } else {
                                const uint16_t ev =
                                    want_cube ? CALENDAR_DIRECT_EV_CUBE_BARRIER : CALENDAR_DIRECT_EV_VEC_BARRIER;
                                ps.pre_edges.push_back({CALENDAR_EDGE_MIX_FULL, CALENDAR_EDGE_DIR_PRE, ev, 0, 0});
                                cand.event_bank_mask |= mix_mask;
                            }
                            ++barrier_task_covered[(uint64_t{ri} << 32) | ltid];
                        }
                        const auto entry_b = calendar_decode_barrier(
                            er.dispatch_and_barriers & CALENDAR_BARRIER_TAG_MASK, want_cube, true
                        );
                        if (entry_b == CalendarBarrierKind::Cube) {
                            ps.pre_edges.push_back(
                                {CALENDAR_EDGE_FFTS_SAME_TYPE, CALENDAR_EDGE_DIR_PRE, CALENDAR_DIRECT_EV_CUBE_BARRIER,
                                 0, 0}
                            );
                            cand.event_bank_mask |= (1U << CALENDAR_DIRECT_EV_CUBE_BARRIER);
                            ++barrier_task_covered[(uint64_t{ri} << 32) | ltid];
                        } else if (entry_b == CalendarBarrierKind::Vector) {
                            ps.pre_edges.push_back(
                                {CALENDAR_EDGE_FFTS_SAME_TYPE, CALENDAR_EDGE_DIR_PRE, CALENDAR_DIRECT_EV_VEC_BARRIER, 0,
                                 0}
                            );
                            cand.event_bank_mask |= (1U << CALENDAR_DIRECT_EV_VEC_BARRIER);
                            if (cl_lane == 1 && relay_vec_needed.count(
                                                    (uint64_t{cl_idx} << 34) |
                                                    (uint64_t{CALENDAR_RELAY_ENTRY_SLOT} << 32) | uint64_t{r + p + 1U}
                                                )) {
                                const uint64_t off = PERCOUNTER_SSBUF_REGION_OFFSET +
                                                     offsetof(PercounterSsbufRegion, vector_progress) +
                                                     CALENDAR_RELAY_ENTRY_SLOT * sizeof(uint32_t);
                                ps.pre_edges.push_back(
                                    {CALENDAR_EDGE_SSBUF_SEQ_PUB, CALENDAR_EDGE_DIR_PRE, 0, r + p + 1U, off}
                                );
                                cand.ssbuf_seq_mask |= (1U << 3);
                            }
                            ++barrier_task_covered[(uint64_t{ri} << 32) | ltid];
                        } else if (entry_b == CalendarBarrierKind::CubeToMix) {
                            ps.pre_edges.push_back(
                                {CALENDAR_EDGE_FFTS_CLUSTER, CALENDAR_EDGE_DIR_PRE, CALENDAR_DIRECT_EV_CUBE_HANDOFF, 0,
                                 0}
                            );
                            cand.event_bank_mask |= (1U << CALENDAR_DIRECT_EV_CUBE_HANDOFF);
                            ++barrier_task_covered[(uint64_t{ri} << 32) | ltid];
                        } else if (entry_b == CalendarBarrierKind::VectorToMix) {
                            ps.pre_edges.push_back(
                                {CALENDAR_EDGE_FFTS_CLUSTER, CALENDAR_EDGE_DIR_PRE, CALENDAR_DIRECT_EV_VEC_HANDOFF, 0,
                                 0}
                            );
                            cand.event_bank_mask |= (1U << CALENDAR_DIRECT_EV_VEC_HANDOFF);
                            ++barrier_task_covered[(uint64_t{ri} << 32) | ltid];
                        } else if (entry_b == CalendarBarrierKind::Mix) {
                            const uint16_t ev =
                                want_cube ? CALENDAR_DIRECT_EV_CUBE_BARRIER : CALENDAR_DIRECT_EV_VEC_BARRIER;
                            ps.pre_edges.push_back({CALENDAR_EDGE_MIX_FULL, CALENDAR_EDGE_DIR_PRE, ev, 0, 0});
                            cand.event_bank_mask |= mix_mask;
                            ++barrier_task_covered[(uint64_t{ri} << 32) | ltid];
                        }

                        // Interior INPUT_FOLLOWER: either Barrier Relay (vector_progress/cube_exit) or pure-AIV Cluster
                        // Share (mix.release[peer]).
                        const uint32_t relay_slot = clean_mix_delta >> CALENDAR_RELAY_SLOT_SHIFT;
                        const bool is_follower = (er.flags & CALENDAR_EXEC_INPUT_FOLLOWER) != 0;
                        const bool is_barrier_relay =
                            is_follower && (want_cube || relay_slot == CALENDAR_RELAY_EXIT_SLOT);
                        const bool is_cluster_follower = is_follower && !is_barrier_relay;
                        if (is_barrier_relay) {
                            const uint32_t pos = clean_mix_delta & ((1U << CALENDAR_RELAY_SLOT_SHIFT) - 1U);
                            if (relay_slot > CALENDAR_RELAY_EXIT_SLOT || er.wait_count != 0 || pos == 0) {
                                reject_reg(ri, 8);
                                cand_ok = false;
                                break;
                            }
                            const uint64_t off =
                                want_cube ?
                                    (PERCOUNTER_SSBUF_REGION_OFFSET + offsetof(PercounterSsbufRegion, vector_progress) +
                                     relay_slot * sizeof(uint32_t)) :
                                    (PERCOUNTER_SSBUF_REGION_OFFSET + offsetof(PercounterSsbufRegion, cube_exit));
                            ps.pre_edges.push_back({CALENDAR_EDGE_SSBUF_SEQ_WAIT, CALENDAR_EDGE_DIR_PRE, 0, pos, off});
                            cand.ssbuf_seq_mask |= (1U << 5);
                        } else if (is_cluster_follower) {
                            if (er.wait_count != 0 || clean_mix_delta == 0 || (cl_lane != 1 && cl_lane != 2)) {
                                reject_reg(ri, 8);
                                cand_ok = false;
                                break;
                            }
                            const uint32_t peer_lane = 3U - cl_lane;
                            const uint64_t off = PERCOUNTER_SSBUF_REGION_OFFSET + offsetof(PercounterSsbufRegion, mix) +
                                                 offsetof(PercounterMixSignal, release) + peer_lane * sizeof(uint32_t);
                            // The ordinary follower may use the original DONE counter when
                            // the owner is itself blocked on a peer. Preserve this escape.
                            if (!(cand.run_flags & CALENDAR_DIRECT_RUN_FOLLOWER_COUNTER) ||
                                !(cand.run_flags & CALENDAR_DIRECT_RUN_ROLE_STATUS)) {
                                reject_reg(ri, 8);
                                cand_ok = false;
                                break;
                            }
                            const uint32_t disp_off = calendar_dispatch_offset(er.dispatch_and_barriers);
                            if (disp_off + sizeof(CalendarDispatch) > calendar.bytes.size()) {
                                reject_reg(ri, 7);
                                cand_ok = false;
                                break;
                            }
                            const auto disp = calendar.load<CalendarDispatch>(disp_off);
                            const uint32_t wait_off =
                                (er.flags & CALENDAR_EXEC_INLINE_WAIT) ?
                                    static_cast<uint32_t>(disp_off + offsetof(CalendarDispatch, inline_wait)) :
                                    disp.waits_offset;
                            const auto alternative = wait_by_off.find(wait_off);
                            if (alternative == wait_by_off.end() ||
                                alternative->second->kind != RangeCalendarImage::WaitKind::COMPLETION ||
                                alternative->second->index >= calendar.completion.tasks.size()) {
                                reject_reg(ri, 8);
                                cand_ok = false;
                                break;
                            }
                            const auto &ct = calendar.completion.tasks[alternative->second->index];
                            if (ct.slot >= cal_hdr.notify_slots_count || ct.defer_bit != 0 || ct.target == 0 ||
                                ct.target > CALENDAR_COUNT_MASK) {
                                reject_reg(ri, 8);
                                cand_ok = false;
                                break;
                            }
                            const uint32_t local_si = get_local_sram_slot(ct.slot);
                            ps.pre_edges.push_back(
                                {CALENDAR_EDGE_FOLLOWER_OR, CALENDAR_EDGE_DIR_PRE, 0, clean_mix_delta, off}
                            );
                            ps.pre_edges.push_back(
                                {CALENDAR_EDGE_SRAM_WAIT, CALENDAR_EDGE_DIR_PRE, 0, ct.target, local_si}
                            );
                            sram_wait_regs[ct.slot].push_back(ri);
                            if (local_si < 32) ps.lease_slot_mask |= 1U << local_si;
                            cand.ssbuf_seq_mask |= (1U << 6);
                        } else {
                            // Interior MIX local_join (matches calendar_loop.h:835-903 & 1990-2010):
                            constexpr uint16_t kNonJoinFlags =
                                CALENDAR_EXEC_FANIN | CALENDAR_EXEC_INPUT_OWNER | CALENDAR_EXEC_INPUT_FOLLOWER;
                            const bool is_joined = clean_mix_delta != 0 && (er.flags & kNonJoinFlags) == 0;
                            uint32_t join_lead = cl_lane;
                            uint32_t join_leader_flags = 0;
                            uint32_t join_release_ord = 0;
                            bool join_is_follower = false;
                            if (is_joined) {
                                const uint32_t compact_join =
                                    (clean_mix_delta & CALENDAR_JOIN_TAG) != 0 ? clean_mix_delta : 0U;
                                CalendarLocalJoin full_join{};
                                if (compact_join == 0) {
                                    if (clean_mix_delta + sizeof(CalendarLocalJoin) > calendar.bytes.size()) {
                                        reject_reg(ri, 3);
                                        cand_ok = false;
                                        break;
                                    }
                                    full_join = calendar.load<CalendarLocalJoin>(clean_mix_delta);
                                }
                                join_leader_flags =
                                    compact_join != 0 ?
                                        (((compact_join & CALENDAR_JOIN_TAG) - 1U) |
                                         ((compact_join & CALENDAR_JOIN_RELEASE) != 0 ? CALENDAR_JOIN_RELEASE_ONLY :
                                                                                        0U)) :
                                        full_join.leader_lane;
                                join_lead = join_leader_flags & CALENDAR_JOIN_LANE_MASK;
                                if (join_lead != cl_lane) {
                                    join_is_follower = true;
                                    if ((join_leader_flags & CALENDAR_JOIN_RELEASE_ONLY) == 0) {
                                        const uint64_t arr_off =
                                            PERCOUNTER_SSBUF_REGION_OFFSET + offsetof(PercounterSsbufRegion, mix) +
                                            offsetof(PercounterMixSignal, arrive) + cl_lane * sizeof(uint32_t);
                                        ps.pre_edges.push_back(
                                            {CALENDAR_EDGE_SSBUF_SEQ_PUB, CALENDAR_EDGE_DIR_PRE, 0, r + p + 1U, arr_off}
                                        );
                                    }
                                    const uint32_t rel_ord = compact_join != 0 ?
                                                                 (compact_join >> CALENDAR_JOIN_PAYLOAD_SHIFT) :
                                                                 full_join.arrive[join_lead];
                                    const uint64_t rel_off =
                                        PERCOUNTER_SSBUF_REGION_OFFSET + offsetof(PercounterSsbufRegion, mix) +
                                        offsetof(PercounterMixSignal, release) + join_lead * sizeof(uint32_t);
                                    ps.pre_edges.push_back(
                                        {CALENDAR_EDGE_SSBUF_SEQ_WAIT, CALENDAR_EDGE_DIR_PRE, 0, rel_ord, rel_off}
                                    );
                                    cand.ssbuf_seq_mask |= (1U << 7);
                                } else {
                                    join_release_ord = compact_join != 0 ? (r + p + 1U) : full_join.arrive[cl_lane];
                                    if ((join_leader_flags & CALENDAR_JOIN_RELEASE_ONLY) == 0) {
                                        const uint32_t low_lane = cl_lane == 0 ? 1U : 0U;
                                        const uint32_t high_lane = cl_lane == 2 ? 1U : 2U;
                                        const uint32_t low_ord = compact_join != 0 ?
                                                                     ((compact_join >> CALENDAR_JOIN_PAYLOAD_SHIFT) &
                                                                      (CALENDAR_JOIN_LOW_LIMIT - 1U)) :
                                                                     full_join.arrive[low_lane];
                                        const uint32_t high_ord = compact_join != 0 ?
                                                                      (compact_join >> CALENDAR_JOIN_HIGH_SHIFT) :
                                                                      full_join.arrive[high_lane];
                                        if (low_ord != 0) {
                                            const uint64_t lo_off =
                                                PERCOUNTER_SSBUF_REGION_OFFSET + offsetof(PercounterSsbufRegion, mix) +
                                                offsetof(PercounterMixSignal, arrive) + low_lane * sizeof(uint32_t);
                                            ps.pre_edges.push_back(
                                                {CALENDAR_EDGE_SSBUF_SEQ_WAIT, CALENDAR_EDGE_DIR_PRE, 0, low_ord,
                                                 lo_off}
                                            );
                                        }
                                        if (high_ord != 0) {
                                            const uint64_t hi_off =
                                                PERCOUNTER_SSBUF_REGION_OFFSET + offsetof(PercounterSsbufRegion, mix) +
                                                offsetof(PercounterMixSignal, arrive) + high_lane * sizeof(uint32_t);
                                            ps.pre_edges.push_back(
                                                {CALENDAR_EDGE_SSBUF_SEQ_WAIT, CALENDAR_EDGE_DIR_PRE, 0, high_ord,
                                                 hi_off}
                                            );
                                        }
                                    }
                                    cand.ssbuf_seq_mask |= (1U << 7);
                                }
                            }
                            // Local Cube progress wait before SRAM wait on INPUT_OWNER (matches calendar_loop.h:2322).
                            if (!join_is_follower && !want_cube && (er.flags & CALENDAR_EXEC_INPUT_OWNER) != 0 &&
                                clean_mix_delta != 0) {
                                const uint64_t off =
                                    PERCOUNTER_SSBUF_REGION_OFFSET + offsetof(PercounterSsbufRegion, cube_progress);
                                ps.pre_edges.push_back(
                                    {CALENDAR_EDGE_SSBUF_SEQ_WAIT, CALENDAR_EDGE_DIR_PRE, 0, clean_mix_delta, off}
                                );
                                cand.ssbuf_seq_mask |= 1U;
                            }
                            if (!join_is_follower && er.wait_count != 0) {
                                const uint32_t disp_off = calendar_dispatch_offset(er.dispatch_and_barriers);
                                if (disp_off + sizeof(CalendarDispatch) > calendar.bytes.size()) {
                                    reject_reg(ri, 7);
                                    cand_ok = false;
                                    break;
                                }
                                const auto disp = calendar.load<CalendarDispatch>(disp_off);
                                const uint32_t waits_off =
                                    (er.flags & CALENDAR_EXEC_INLINE_WAIT) != 0 ?
                                        static_cast<uint32_t>(disp_off + offsetof(CalendarDispatch, inline_wait)) :
                                        disp.waits_offset;
                                for (uint32_t wi = 0; wi < er.wait_count; ++wi) {
                                    const uint32_t woff = waits_off + wi * static_cast<uint32_t>(sizeof(CalendarWait));
                                    const auto wit = wait_by_off.find(woff);
                                    if (wit == wait_by_off.end()) {
                                        reject_reg(ri, 8);
                                        cand_ok = false;
                                        break;
                                    }
                                    const auto &wp = *wit->second;
                                    uint32_t notif_idx = UINT32_MAX;
                                    uint32_t target = 0;
                                    if (wp.kind == RangeCalendarImage::WaitKind::COMPLETION) {
                                        if (wp.index >= calendar.completion.tasks.size()) {
                                            cand_ok = false;
                                            break;
                                        }
                                        const auto &ct = calendar.completion.tasks[wp.index];
                                        if (ct.slot == UINT32_MAX || ct.defer_bit != 0 ||
                                            ct.slot >= cal_hdr.notify_slots_count) {
                                            cand_ok = false;
                                            break;
                                        }
                                        notif_idx = ct.slot;
                                        target = ct.target;
                                    } else if (wp.kind == RangeCalendarImage::WaitKind::FANIN) {
                                        const uint32_t slot = calendar.completion.slot_count + wp.index;
                                        if (slot >= cal_hdr.notify_slots_count) {
                                            cand_ok = false;
                                            break;
                                        }
                                        notif_idx = slot;
                                        target = wp.target;
                                    } else {
                                        reject_reg(ri, 9);
                                        cand_ok = false;
                                        break;
                                    }
                                    if (target > CALENDAR_COUNT_MASK) {
                                        cand_ok = false;
                                        break;
                                    }
                                    const uint32_t local_si = get_local_sram_slot(notif_idx);
                                    ps.pre_edges.push_back(
                                        {CALENDAR_EDGE_SRAM_WAIT, CALENDAR_EDGE_DIR_PRE, 0, target, local_si}
                                    );
                                    ps.lease_slot_mask |= (local_si < 32 ? (1U << local_si) : 0U);
                                    sram_wait_regs[notif_idx].push_back(ri);
                                }
                            }
                            if (cand_ok && !want_cube && (er.flags & CALENDAR_EXEC_INPUT_OWNER) != 0) {
                                const uint64_t off =
                                    PERCOUNTER_SSBUF_REGION_OFFSET + offsetof(PercounterSsbufRegion, mix) +
                                    offsetof(PercounterMixSignal, release) + cl_lane * sizeof(uint32_t);
                                ps.pre_edges.push_back(
                                    {CALENDAR_EDGE_SSBUF_SEQ_PUB, CALENDAR_EDGE_DIR_PRE, 0, r + p + 1U, off}
                                );
                                cand.ssbuf_seq_mask |= (1U << 6);
                            }
                            if (cand_ok && is_joined && !join_is_follower) {
                                const uint64_t off =
                                    PERCOUNTER_SSBUF_REGION_OFFSET + offsetof(PercounterSsbufRegion, mix) +
                                    offsetof(PercounterMixSignal, release) + cl_lane * sizeof(uint32_t);
                                ps.pre_edges.push_back(
                                    {CALENDAR_EDGE_SSBUF_SEQ_PUB, CALENDAR_EDGE_DIR_PRE, 0, join_release_ord, off}
                                );
                            }
                        }
                    }

                    // Interior post-edges (p < k - 1): completion notification (SRAM_ADD), external publish (DSB_DDR),
                    // exit barrier + barrier progress.
                    if (p + 1 < k && cand_ok) {
                        bool has_ext = false;
                        for (uint32_t cons : consumers[ltid]) {
                            if (std::find(chain_ltids.begin(), chain_ltids.end(), cons) == chain_ltids.end()) {
                                has_ext = true;
                                break;
                            }
                        }
                        const bool barrier_only =
                            (er.flags & CALENDAR_EXEC_BARRIER_ONLY_COMPLETION) != 0 ||
                            (!calendar.barrier_only_completion.empty() &&
                             gtid < calendar.barrier_only_completion.size() && calendar.barrier_only_completion[gtid]);
                        const bool has_sram_done = !barrier_only && gtid < calendar.completion.tasks.size() &&
                                                   calendar.completion.tasks[gtid].slot != UINT32_MAX;
                        if (has_sram_done) {
                            const auto &ct = calendar.completion.tasks[gtid];
                            if (ct.defer_bit != 0 || ct.slot >= cal_hdr.notify_slots_count) {
                                reject_reg(ri, 10);
                                cand_ok = false;
                                break;
                            }
                            const uint32_t local_si = get_local_sram_slot(ct.slot);
                            ps.phase_flags |= CALENDAR_PHASE_PUBLISH_GM | CALENDAR_PHASE_EXT_CONSUMER;
                            ps.post_edges.push_back({CALENDAR_EDGE_SRAM_ADD, CALENDAR_EDGE_DIR_POST, 0, 1, local_si});
                            ps.lease_slot_mask |= (local_si < 32 ? (1U << local_si) : 0U);
                            sram_add_regs[ct.slot].push_back(ri);
                        } else if (has_ext) {
                            ps.phase_flags |= CALENDAR_PHASE_PUBLISH_GM | CALENDAR_PHASE_EXT_CONSUMER;
                            ps.post_edges.push_back({CALENDAR_EDGE_DDR_STORE_FENCE, CALENDAR_EDGE_DIR_POST, 0, 0, 0});
                        }

                        if (interior_cube_progress) {
                            const uint64_t ssbuf_off =
                                PERCOUNTER_SSBUF_REGION_OFFSET + offsetof(PercounterSsbufRegion, cube_progress);
                            ps.post_edges.push_back(
                                {CALENDAR_EDGE_SSBUF_SEQ_PUB, CALENDAR_EDGE_DIR_POST, 0, r + p + 1U, ssbuf_off}
                            );
                            cand.ssbuf_seq_mask |= 1U;
                        }

                        const auto exit_b = calendar_decode_barrier(
                            (er.dispatch_and_barriers >> CALENDAR_BARRIER_EXIT_SHIFT) & CALENDAR_BARRIER_TAG_MASK,
                            want_cube, false
                        );
                        if (exit_b == CalendarBarrierKind::Cube) {
                            ps.post_edges.push_back(
                                {CALENDAR_EDGE_FFTS_SAME_TYPE, CALENDAR_EDGE_DIR_POST, CALENDAR_DIRECT_EV_CUBE_BARRIER,
                                 0, 0}
                            );
                            cand.event_bank_mask |= (1U << CALENDAR_DIRECT_EV_CUBE_BARRIER);
                            if (relay_cube_exit_needed.count((uint64_t{cl_idx} << 32) | uint64_t{r + p + 1U})) {
                                const uint64_t off =
                                    PERCOUNTER_SSBUF_REGION_OFFSET + offsetof(PercounterSsbufRegion, cube_exit);
                                ps.post_edges.push_back(
                                    {CALENDAR_EDGE_SSBUF_SEQ_PUB, CALENDAR_EDGE_DIR_POST, 0, r + p + 1U, off}
                                );
                                cand.ssbuf_seq_mask |= (1U << 1);
                            }
                            ++barrier_task_covered[(uint64_t{ri} << 32) | ltid];
                        } else if (exit_b == CalendarBarrierKind::Vector) {
                            ps.post_edges.push_back(
                                {CALENDAR_EDGE_FFTS_SAME_TYPE, CALENDAR_EDGE_DIR_POST, CALENDAR_DIRECT_EV_VEC_BARRIER,
                                 0, 0}
                            );
                            cand.event_bank_mask |= (1U << CALENDAR_DIRECT_EV_VEC_BARRIER);
                            if (cl_lane == 1 && relay_vec_needed.count(
                                                    (uint64_t{cl_idx} << 34) |
                                                    (uint64_t{CALENDAR_RELAY_EXIT_SLOT} << 32) | uint64_t{r + p + 1U}
                                                )) {
                                const uint64_t off = PERCOUNTER_SSBUF_REGION_OFFSET +
                                                     offsetof(PercounterSsbufRegion, vector_progress) +
                                                     CALENDAR_RELAY_EXIT_SLOT * sizeof(uint32_t);
                                ps.post_edges.push_back(
                                    {CALENDAR_EDGE_SSBUF_SEQ_PUB, CALENDAR_EDGE_DIR_POST, 0, r + p + 1U, off}
                                );
                                cand.ssbuf_seq_mask |= (1U << 4);
                            }
                            ++barrier_task_covered[(uint64_t{ri} << 32) | ltid];
                        } else if (exit_b == CalendarBarrierKind::CubeToMix) {
                            ps.post_edges.push_back(
                                {CALENDAR_EDGE_FFTS_SAME_TYPE, CALENDAR_EDGE_DIR_POST, CALENDAR_DIRECT_EV_CUBE_BARRIER,
                                 0, 0}
                            );
                            ps.post_edges.push_back(
                                {CALENDAR_EDGE_FFTS_CLUSTER, CALENDAR_EDGE_DIR_POST, CALENDAR_DIRECT_EV_CUBE_HANDOFF, 0,
                                 0}
                            );
                            cand.event_bank_mask |=
                                (1U << CALENDAR_DIRECT_EV_CUBE_BARRIER) | (1U << CALENDAR_DIRECT_EV_CUBE_HANDOFF);
                            ++barrier_task_covered[(uint64_t{ri} << 32) | ltid];
                        } else if (exit_b == CalendarBarrierKind::VectorToMix) {
                            ps.post_edges.push_back(
                                {CALENDAR_EDGE_FFTS_SAME_TYPE, CALENDAR_EDGE_DIR_POST, CALENDAR_DIRECT_EV_VEC_BARRIER,
                                 0, 0}
                            );
                            ps.post_edges.push_back(
                                {CALENDAR_EDGE_FFTS_CLUSTER, CALENDAR_EDGE_DIR_POST, CALENDAR_DIRECT_EV_VEC_HANDOFF, 0,
                                 0}
                            );
                            cand.event_bank_mask |=
                                (1U << CALENDAR_DIRECT_EV_VEC_BARRIER) | (1U << CALENDAR_DIRECT_EV_VEC_HANDOFF);
                            ++barrier_task_covered[(uint64_t{ri} << 32) | ltid];
                        } else if (exit_b == CalendarBarrierKind::Mix) {
                            const uint16_t ev =
                                want_cube ? CALENDAR_DIRECT_EV_CUBE_BARRIER : CALENDAR_DIRECT_EV_VEC_BARRIER;
                            ps.post_edges.push_back({CALENDAR_EDGE_MIX_FULL, CALENDAR_EDGE_DIR_POST, ev, 0, 0});
                            cand.event_bank_mask |= mix_mask;
                            ++barrier_task_covered[(uint64_t{ri} << 32) | ltid];
                        }
                    }

                    if (p + 1 == k) ps.phase_flags |= CALENDAR_PHASE_PUBLISH_GM;
                    cand.phases.push_back(std::move(ps));
                }
                if (cand_ok && !reg.role_shape_json.empty()) {
                    std::vector<uint16_t> cand_widths(k, 0);
                    for (uint32_t p = 0; p < k; ++p) {
                        cand_widths[p] =
                            static_cast<uint16_t>(percounter_order_block_num(plan.rows[w_beg + r + p].entry));
                    }
                    if (!direct_run_detail::validate_direct_run_role_shape_v1(
                            reg.role_shape_json, cand, cand_widths, &phase, &calendar, &draft.local_notif_slots,
                            clusters
                        )) {
                        reject_reg(ri, 15);
                        cand_ok = false;
                    }
                }
                if (!cand_ok) {
                    reg_valid[ri] = false;
                    break;
                }
                drafts.push_back(std::move(draft));
                break;
            }
            if (!reg_valid[ri]) break;
        }
        reg_matched_workers[ri] = matched_workers;
        if (matched_workers == 0) reject_reg(ri, 11);
    }

    // Cohort consistency check for interior FFTS / MIX barriers:
    // every matched worker of the registration must agree on the interior barrier edge;
    // any non-matched worker on the ordinary path executes the hardware-identical FFTS/MIX event ID
    // and identical SSBUF sequence publications (mix.release / vector_progress / cube_exit).
    for (const auto &kv : barrier_task_covered) {
        const size_t ri = static_cast<size_t>(kv.first >> 32);
        const uint32_t expected = reg_matched_workers[ri];
        if (expected == 0 || kv.second < expected) reject_reg(ri, 13);
    }

    // Union-find dependent-group fail-closed strictly across coupled interior SRAM slots.
    std::vector<size_t> uf(n_reg);
    for (size_t i = 0; i < n_reg; ++i)
        uf[i] = i;
    const auto uf_find = [&](size_t x) {
        while (uf[x] != x) {
            uf[x] = uf[uf[x]];
            x = uf[x];
        }
        return x;
    };
    const auto uf_union = [&](size_t a, size_t b) {
        a = uf_find(a);
        b = uf_find(b);
        if (a != b) uf[a] = b;
    };
    for (uint32_t s = 0; s < cal_hdr.notify_slots_count; ++s) {
        for (size_t ra : sram_add_regs[s]) {
            for (size_t rw : sram_wait_regs[s])
                uf_union(ra, rw);
        }
    }
    std::vector<bool> root_ok(n_reg, true);
    for (size_t ri = 0; ri < n_reg; ++ri) {
        if (!reg_valid[ri]) root_ok[uf_find(ri)] = false;
    }
    for (size_t ri = 0; ri < n_reg; ++ri) {
        if (!root_ok[uf_find(ri)]) {
            reject_reg(ri, 14);
            ++out.rejected_registrations;
        }
    }

    // Materialize surviving candidates with contiguous per-chain SRAM slot slices.
    for (auto &d : drafts) {
        if (!reg_valid[d.reg_idx]) continue;
        const uint32_t base_slot = static_cast<uint32_t>(out.sram_notify_slots.size());
        d.cand.sram_slot_indices.clear();
        d.cand.sram_slot_indices.reserve(d.local_notif_slots.size());
        for (uint32_t li = 0; li < d.local_notif_slots.size(); ++li) {
            out.sram_notify_slots.push_back(d.local_notif_slots[li]);
            d.cand.sram_slot_indices.push_back(base_slot + li);
        }
        for (auto &ps : d.cand.phases) {
            for (auto &ed : ps.pre_edges) {
                if (ed.kind == CALENDAR_EDGE_SRAM_WAIT || ed.kind == CALENDAR_EDGE_SRAM_ADD)
                    ed.addr_or_offset = base_slot + ed.addr_or_offset;
                ++out.interior_edges;
            }
            for (auto &ed : ps.post_edges) {
                if (ed.kind == CALENDAR_EDGE_SRAM_WAIT || ed.kind == CALENDAR_EDGE_SRAM_ADD)
                    ed.addr_or_offset = base_slot + ed.addr_or_offset;
                ++out.interior_edges;
            }
        }
        out.candidates.push_back(std::move(d.cand));
    }
    return !out.candidates.empty();
}

// Exact graph-level two-pass LP comparison (recomputes longest path on the exact same frozen plan!).
inline bool evaluate_direct_run_dual_pass_lp(
    const CalendarPhase &phase, uint32_t clusters, const CalendarPlan &plan, const std::vector<CalendarRowCost> &costs,
    const CalendarEventCosts &events, const std::vector<uint8_t> &side_table_bytes,
    CalendarDualPassLpMetrics &base_metrics, CalendarDualPassLpMetrics &direct_metrics
) {
    range_calendar_detail::PreparedOrdinaryCalendar prep;
    if (!range_calendar_detail::prepare_ordinary_calendar(phase, plan, clusters, prep)) return false;
    if (!evaluate_calendar_dual_pass_lp(phase, clusters, plan, costs, events, &base_metrics, true, &prep)) return false;
    std::vector<bool> interior_rows(plan.rows.size(), false);
    if (side_table_bytes.size() >= sizeof(CalendarDirectSideTableHeader)) {
        const auto &hdr = *reinterpret_cast<const CalendarDirectSideTableHeader *>(side_table_bytes.data());
        if (!validate_calendar_direct_side_table(
                side_table_bytes.data(), static_cast<uint32_t>(side_table_bytes.size()), hdr.worker_count, clusters,
                false
            ))
            return false;
        const auto *dirs = reinterpret_cast<const CalendarDirectLaneDir *>(side_table_bytes.data() + hdr.lane_dir_off);
        const auto *spans =
            hdr.run_count ?
                reinterpret_cast<const CalendarDirectLaneSpan *>(side_table_bytes.data() + hdr.span_table_off) :
                nullptr;
        for (uint32_t w = 0; w < hdr.worker_count; ++w) {
            for (uint32_t s = 0; s < dirs[w].span_count; ++s) {
                const auto &sp = spans[dirs[w].span_begin + s];
                if ((sp.span_flags & 1U) == 0 || sp.covered_rows < 2) continue;
                const uint32_t base_r = plan.indices[w] + sp.first_packed_row;
                for (uint16_t p = 1; p < sp.covered_rows; ++p) {
                    if (base_r + p < interior_rows.size()) interior_rows[base_r + p] = true;
                }
            }
        }
    }
    return evaluate_calendar_dual_pass_lp(
        phase, clusters, plan, costs, events, &direct_metrics, true, &prep, &interior_rows
    );
}

}  // namespace simpler::percounter
