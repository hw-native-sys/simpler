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

#include "host_build_graph/host/heap_planner.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>
#include <map>
#include <utility>
#include <vector>

#include "assert_compat.h"
#include "host_build_graph/host/orchestrator.h"
#include "host_build_graph/runtime_types.h"

namespace simpler::hbg {

namespace {

struct CompAncGraph {
    int32_t task_count{0};
    size_t words{0};
    bool respect_early_dispatch{false};
    std::vector<uint64_t> bits;

    bool init(
        int32_t count, const std::vector<std::vector<int32_t>> &fanins, const std::vector<uint8_t> &ed_flags,
        bool respect_ed
    ) {
        if (count < 0 || static_cast<size_t>(count) != fanins.size() || static_cast<size_t>(count) != ed_flags.size()) {
            return false;
        }
        task_count = count;
        words = (static_cast<size_t>(count) + 63u) / 64u;
        respect_early_dispatch = respect_ed;
        bits.assign(static_cast<size_t>(count) * words, 0ULL);
        for (int32_t v = 0; v < count; ++v) {
            for (int32_t p : fanins[v]) {
                if (p < 0 || p >= v) return false;
            }
        }
        recompute_from(0, fanins, ed_flags);
        return true;
    }

    uint64_t *row(int32_t v) { return bits.data() + static_cast<size_t>(v) * words; }
    const uint64_t *row(int32_t v) const { return bits.data() + static_cast<size_t>(v) * words; }

    bool has(int32_t anc, int32_t node) const {
        return ((row(node)[static_cast<size_t>(anc) >> 6] >> (static_cast<unsigned>(anc) & 63u)) & 1ULL) != 0;
    }

    void recompute_from(
        int32_t start_task, const std::vector<std::vector<int32_t>> &fanins, const std::vector<uint8_t> &ed_flags
    ) {
        if (words == 0) return;
        for (int32_t v = start_task; v < task_count; ++v) {
            uint64_t *dst = row(v);
            std::fill(dst, dst + words, 0ULL);
            const bool is_ed = respect_early_dispatch && (ed_flags[v] & ED_FLAG_CANDIDATE) != 0;
            for (int32_t p : fanins[v]) {
                const uint64_t *src = row(p);
                for (size_t w = 0; w < words; ++w)
                    dst[w] |= src[w];
                if (!is_ed) {
                    dst[static_cast<size_t>(p) >> 6] |= (1ULL << (static_cast<unsigned>(p) & 63u));
                }
            }
        }
    }
};

struct BufferLifetime {
    int32_t min_user{-1};
    int32_t max_user{-1};
    std::vector<int32_t> max_users;
    std::vector<int32_t> min_users;
    std::vector<uint64_t> common_comp_anc;
};

void refresh_buffer_lifetime(const HeapBuffer &buf, const CompAncGraph &graph, BufferLifetime &lt) {
    lt.max_users.clear();
    lt.min_users.clear();
    lt.common_comp_anc.clear();
    lt.min_user = -1;
    lt.max_user = -1;
    if (buf.pinned || buf.aligned_size == 0 || buf.users.empty()) return;

    lt.min_user = buf.users.front();
    lt.max_user = buf.users.back();
    lt.common_comp_anc.assign(graph.words, ~0ULL);
    if (buf.users.size() == 1) {
        const auto *row = graph.row(lt.min_user);
        std::copy_n(row, graph.words, lt.common_comp_anc.begin());
        lt.min_users.push_back(lt.min_user);
        lt.max_users.push_back(lt.min_user);
        return;
    }

    std::vector<uint64_t> earlier_users(graph.words, 0);
    std::vector<uint64_t> ancestor_union(graph.words, 0);
    for (int32_t user : buf.users) {
        const uint64_t *ancestors = graph.row(user);
        bool has_earlier_user = false;
        for (size_t w = 0; w < graph.words; ++w) {
            lt.common_comp_anc[w] &= ancestors[w];
            ancestor_union[w] |= ancestors[w];
            has_earlier_user |= (ancestors[w] & earlier_users[w]) != 0;
        }
        if (!has_earlier_user) lt.min_users.push_back(user);
        earlier_users[static_cast<size_t>(user) >> 6] |= 1ULL << (static_cast<unsigned>(user) & 63u);
    }
    for (int32_t user : buf.users) {
        if ((ancestor_union[static_cast<size_t>(user) >> 6] & (1ULL << (static_cast<unsigned>(user) & 63u))) == 0)
            lt.max_users.push_back(user);
    }
}

bool strictly_before(const BufferLifetime &a, const BufferLifetime &b) {
    if (a.max_user >= b.min_user) return false;
    for (int32_t u : a.max_users) {
        if (((b.common_comp_anc[static_cast<size_t>(u) >> 6] >> (static_cast<unsigned>(u) & 63u)) & 1ULL) == 0) {
            return false;
        }
    }
    return true;
}

bool buffers_conflict(
    const std::vector<HeapBuffer> &buffers, const std::vector<BufferLifetime> &lifetimes, size_t a, size_t b
) {
    if (buffers[a].pinned || buffers[b].pinned) return true;
    return !strictly_before(lifetimes[a], lifetimes[b]) && !strictly_before(lifetimes[b], lifetimes[a]);
}

bool intervals_overlap(uint64_t a_begin, uint64_t a_end, uint64_t b_begin, uint64_t b_end) {
    return a_begin < b_end && b_begin < a_end;
}

uint64_t find_lowest_offset(
    size_t idx, const std::vector<HeapBuffer> &buffers, const std::vector<BufferLifetime> &lifetimes,
    const std::vector<size_t> &placed, uint64_t align, std::vector<std::pair<uint64_t, uint64_t>> &blocked
) {
    blocked.clear();
    for (size_t p_idx : placed) {
        if (buffers_conflict(buffers, lifetimes, idx, p_idx)) {
            blocked.emplace_back(buffers[p_idx].new_offset, buffers[p_idx].new_offset + buffers[p_idx].aligned_size);
        }
    }
    std::sort(blocked.begin(), blocked.end());
    const uint64_t size = buffers[idx].aligned_size;
    uint64_t candidate = 0;
    for (const auto &iv : blocked) {
        if (candidate + size <= iv.first) break;
        if (iv.second > candidate) candidate = CHIP_ALIGN_UP(iv.second, align);
    }
    return candidate;
}

bool overlaps_any_placed(
    uint64_t offset, uint64_t size, const std::vector<HeapBuffer> &buffers, const std::vector<size_t> &placed
) {
    const uint64_t end = offset + size;
    for (size_t p_idx : placed) {
        const auto &p = buffers[p_idx];
        if (intervals_overlap(offset, end, p.new_offset, p.new_offset + p.aligned_size)) return true;
    }
    return false;
}

void prepare_buffers_and_order(
    std::vector<HeapBuffer> &buffers, const CompAncGraph &graph, std::vector<BufferLifetime> &lifetimes,
    std::vector<size_t> &order
) {
    lifetimes.resize(buffers.size());
    order.clear();
    order.reserve(buffers.size());
    for (size_t i = 0; i < buffers.size(); ++i) {
        auto &buf = buffers[i];
        std::sort(buf.users.begin(), buf.users.end());
        buf.users.erase(std::unique(buf.users.begin(), buf.users.end()), buf.users.end());
        buf.new_offset = 0;
        if (buf.pinned) {
            buf.aligned_size = CHIP_ALIGN_UP(buf.vsize, CHIP_ALIGN_SIZE);
        } else if (buf.users.empty()) {
            buf.aligned_size = 0;
        } else {
            buf.aligned_size = CHIP_ALIGN_UP(buf.vsize, CHIP_ALIGN_SIZE);
        }
        refresh_buffer_lifetime(buf, graph, lifetimes[i]);
        if (buf.aligned_size > 0) order.push_back(i);
    }

    std::sort(order.begin(), order.end(), [&](size_t lhs, size_t rhs) {
        const auto &a = buffers[lhs];
        const auto &b = buffers[rhs];
        if (a.pinned != b.pinned) return a.pinned > b.pinned;
        if (a.aligned_size != b.aligned_size) return a.aligned_size > b.aligned_size;
        return a.vaddr < b.vaddr;
    });
}

void pack_pure_dag(
    std::vector<HeapBuffer> &buffers, const std::vector<BufferLifetime> &lifetimes, const std::vector<size_t> &order,
    uint64_t align, uint64_t &peak_out, uint32_t &reused_out
) {
    std::vector<size_t> placed;
    placed.reserve(order.size());
    std::vector<std::pair<uint64_t, uint64_t>> blocked;
    blocked.reserve(order.size());

    uint64_t peak = 0;
    uint32_t reused = 0;
    for (size_t idx : order) {
        const uint64_t offset = find_lowest_offset(idx, buffers, lifetimes, placed, align, blocked);
        if (!buffers[idx].pinned && overlaps_any_placed(offset, buffers[idx].aligned_size, buffers, placed)) {
            ++reused;
        }
        buffers[idx].new_offset = offset;
        peak = std::max(peak, offset + buffers[idx].aligned_size);
        placed.push_back(idx);
    }
    peak_out = CHIP_ALIGN_UP(peak, CHIP_ALIGN_SIZE);
    reused_out = reused;
}

// Placement permits overlapping storage only for strictly ordered lifetimes.
std::vector<uint8_t> cache_observation_tasks(
    const std::vector<HeapBuffer> &buffers, const std::vector<BufferLifetime> &lifetimes, size_t task_count
) {
    std::vector<size_t> order;
    order.reserve(buffers.size());
    for (size_t i = 0; i < buffers.size(); ++i) {
        if (!buffers[i].pinned && buffers[i].aligned_size != 0) order.push_back(i);
    }
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return lifetimes[a].min_user < lifetimes[b].min_user;
    });

    // The union of physical intervals previously used, in first-use order.
    std::map<uint64_t, uint64_t> earlier_spans;
    std::vector<uint8_t> observed;
    for (size_t i : order) {
        const auto &buffer = buffers[i];
        uint64_t begin = buffer.new_offset;
        uint64_t end = begin + buffer.aligned_size;
        auto span = earlier_spans.lower_bound(begin);
        if (span != earlier_spans.begin() && std::prev(span)->second > begin) --span;
        if (span != earlier_spans.end() && span->first < end) {
            if (observed.empty()) observed.resize(task_count, 0);
            for (int32_t user : buffer.users)
                observed[static_cast<size_t>(user)] = 1;
            begin = std::min(begin, span->first);
            do {
                end = std::max(end, span->second);
                span = earlier_spans.erase(span);
            } while (span != earlier_spans.end() && span->first < end);
        }
        earlier_spans.emplace_hint(span, begin, end);
    }
    return observed;
}

struct ConsumerEdgeBatch {
    int32_t consumer{-1};
    std::vector<int32_t> producers;
};

bool try_build_war_edges_for_offset(
    size_t idx, uint64_t cand_off, const std::vector<HeapBuffer> &buffers, const std::vector<BufferLifetime> &lifetimes,
    const std::vector<size_t> &placed, const CompAncGraph &graph, const std::vector<std::vector<int32_t>> &fanins,
    const std::vector<uint8_t> &ed_flags, const std::vector<bool> &can_accept_war,
    const std::vector<bool> &fanin_modified, uint64_t projected_fanin_cursor, uint64_t max_fanin_elems,
    std::vector<ConsumerEdgeBatch> &batches_out, uint32_t &new_edge_count_out
) {
    constexpr uint64_t kFaninAlignElems = ARG_POOL_ALIGN / sizeof(int32_t);
    const uint64_t cand_end = cand_off + buffers[idx].aligned_size;

    // Collect raw candidate (consumer -> producer) edges needed for every
    // conflicting overlapping buffer.
    std::vector<std::pair<int32_t, int32_t>> raw_edges;
    for (size_t p_idx : placed) {
        const auto &p = buffers[p_idx];
        if (!intervals_overlap(cand_off, cand_end, p.new_offset, p.new_offset + p.aligned_size)) continue;
        if (!buffers_conflict(buffers, lifetimes, idx, p_idx)) continue;
        if (p.pinned) return false;

        const auto &lt_cur = lifetimes[idx];
        const auto &lt_p = lifetimes[p_idx];
        if (lt_p.max_user < lt_cur.min_user) {
            for (int32_t u : lt_p.max_users) {
                for (int32_t v : lt_cur.min_users) {
                    if (!graph.has(u, v)) raw_edges.emplace_back(v, u);
                }
            }
        } else if (lt_cur.max_user < lt_p.min_user) {
            for (int32_t u : lt_cur.max_users) {
                for (int32_t v : lt_p.min_users) {
                    if (!graph.has(u, v)) raw_edges.emplace_back(v, u);
                }
            }
        } else {
            return false;
        }
    }

    if (raw_edges.empty()) return false;
    std::sort(raw_edges.begin(), raw_edges.end());
    raw_edges.erase(std::unique(raw_edges.begin(), raw_edges.end()), raw_edges.end());

    batches_out.clear();
    uint32_t total_new_edges = 0;
    uint64_t pool_delta = 0;

    size_t pos = 0;
    while (pos < raw_edges.size()) {
        const int32_t v = raw_edges[pos].first;
        if (v < 0 || static_cast<size_t>(v) >= can_accept_war.size() || !can_accept_war[v]) return false;

        std::vector<int32_t> prods;
        while (pos < raw_edges.size() && raw_edges[pos].first == v) {
            const int32_t u = raw_edges[pos].second;
            if (u < 0 || u >= v) return false;
            prods.push_back(u);
            ++pos;
        }

        // Prune producers dominated by another producer in the same batch.
        std::vector<int32_t> minimal_prods;
        minimal_prods.reserve(prods.size());
        for (size_t i = 0; i < prods.size(); ++i) {
            bool dominated = false;
            for (size_t j = i + 1; j < prods.size(); ++j) {
                if (graph.has(prods[i], prods[j])) {
                    dominated = true;
                    break;
                }
            }
            if (!dominated) minimal_prods.push_back(prods[i]);
        }

        const auto &existing = fanins[v];
        std::vector<int32_t> to_add;
        bool clears_ed_only = false;
        for (int32_t u : minimal_prods) {
            if (std::find(existing.begin(), existing.end(), u) == existing.end()) {
                to_add.push_back(u);
            } else if ((ed_flags[v] & ED_FLAG_CANDIDATE) != 0) {
                clears_ed_only = true;
            }
        }

        if (to_add.empty() && !clears_ed_only) continue;

        const uint64_t old_count = static_cast<uint64_t>(existing.size());
        const uint64_t new_count = old_count + static_cast<uint64_t>(to_add.size());
        if (new_count > static_cast<uint64_t>(CHIP_MAX_FANIN)) return false;

        if (!to_add.empty()) {
            const uint64_t new_aligned = CHIP_ALIGN_UP(new_count, kFaninAlignElems);
            if (!fanin_modified[v]) {
                pool_delta += new_aligned;
            } else {
                const uint64_t old_aligned = CHIP_ALIGN_UP(old_count, kFaninAlignElems);
                if (new_aligned > old_aligned) pool_delta += (new_aligned - old_aligned);
            }
        }

        total_new_edges += static_cast<uint32_t>(to_add.size());
        batches_out.push_back({v, std::move(to_add)});
    }

    if (projected_fanin_cursor > max_fanin_elems || pool_delta > max_fanin_elems - projected_fanin_cursor) {
        return false;
    }
    new_edge_count_out = total_new_edges;
    return !batches_out.empty();
}

}  // namespace

bool append_heap_buffers(
    std::vector<HeapBuffer> &buffers, uint64_t base, uint64_t end, std::vector<uint64_t> addresses
) {
    if (end <= base) return false;
    std::sort(addresses.begin(), addresses.end());
    addresses.erase(std::unique(addresses.begin(), addresses.end()), addresses.end());
    if (addresses.empty() || addresses.front() != base) {
        HeapBuffer buf{};
        buf.vaddr = base;
        buf.vsize = end - base;
        buffers.push_back(std::move(buf));
        return true;
    }
    for (size_t i = 0; i < addresses.size(); ++i) {
        const uint64_t start = addresses[i];
        const uint64_t next = (i + 1 < addresses.size()) ? addresses[i + 1] : end;
        HeapBuffer buf{};
        buf.vaddr = start;
        buf.vsize = next - start;
        buffers.push_back(std::move(buf));
    }
    return false;
}

HeapBuffer *find_heap_buffer(std::vector<HeapBuffer> &buffers, uint64_t addr) {
    auto it = std::upper_bound(buffers.begin(), buffers.end(), addr, [](uint64_t value, const HeapBuffer &buf) {
        return value < buf.vaddr;
    });
    if (it == buffers.begin()) return nullptr;
    --it;
    if (addr - it->vaddr >= it->vsize) return nullptr;
    return &(*it);
}

const HeapBuffer *find_heap_buffer(const std::vector<HeapBuffer> &buffers, uint64_t addr) {
    auto it = std::upper_bound(buffers.begin(), buffers.end(), addr, [](uint64_t value, const HeapBuffer &buf) {
        return value < buf.vaddr;
    });
    if (it == buffers.begin()) return nullptr;
    --it;
    if (addr - it->vaddr >= it->vsize) return nullptr;
    return &(*it);
}

bool pack_graph_heap(
    std::vector<HeapBuffer> &buffers, const std::vector<std::vector<int32_t>> &fanins,
    const std::vector<uint8_t> &ed_flags, uint64_t &peak_out, std::vector<uint8_t> *task_observe_cache
) {
    peak_out = 0;
    if (task_observe_cache != nullptr) task_observe_cache->clear();
    if (buffers.empty()) return true;
    if (fanins.size() != ed_flags.size()) return false;

    CompAncGraph graph;
    if (!graph.init(static_cast<int32_t>(fanins.size()), fanins, ed_flags, /*respect_ed=*/true)) {
        return false;
    }

    std::vector<BufferLifetime> lifetimes;
    std::vector<size_t> order;
    prepare_buffers_and_order(buffers, graph, lifetimes, order);

    uint32_t reused = 0;
    pack_pure_dag(buffers, lifetimes, order, PACKED_OUTPUT_ALIGN, peak_out, reused);
    if (reused != 0 && task_observe_cache != nullptr)
        *task_observe_cache = cache_observation_tasks(buffers, lifetimes, fanins.size());
    return true;
}

bool plan_and_rewrite_host_heap(
    OrchestratorState &orch, int32_t total_tasks, const HeapPlanOptions &options, HeapPlanStats *stats
) {
    if (total_tasks < 0 || orch.sm_header == nullptr) return false;
    if (total_tasks > orch.task_allocator.capacity()) return false;

    const uint64_t raw_heap_bytes = orch.task_allocator.heap_used_bytes();
    if (stats != nullptr) {
        *stats = HeapPlanStats{};
        stats->raw_heap_bytes = raw_heap_bytes;
    }

    if (total_tasks == 0 || raw_heap_bytes == 0) {
        // Normalize any zero-size task descriptors still carrying HEAP_VIRTUAL_BASE.
        for (int32_t i = 0; i < total_tasks; ++i) {
            auto &storage = orch.sm_header->tasks.storage_at(i);
            const uint64_t base = reinterpret_cast<uint64_t>(storage.task.packed_buffer_base);
            const uint64_t end = reinterpret_cast<uint64_t>(storage.task.packed_buffer_end);
            if (base >= HEAP_VIRTUAL_BASE || end >= HEAP_VIRTUAL_BASE) {
                storage.task.packed_buffer_base = reinterpret_cast<void *>(HEAP_VIRTUAL_BASE);
                storage.task.packed_buffer_end = reinterpret_cast<void *>(HEAP_VIRTUAL_BASE);
            }
            for (int32_t j = 0; j < storage.payload.tensor_count; ++j) {
                auto &t = storage.payload.tensor_data()[j];
                if (t.buffer.addr >= HEAP_VIRTUAL_BASE && t.buffer.size == 0) {
                    t.buffer.addr = HEAP_VIRTUAL_BASE;
                }
            }
        }
        return true;
    }

    // Collect per-task fanins, early-dispatch flags, and owned heap buffers.
    std::vector<HeapBuffer> buffers;
    // A5 binds each Graph's execution state separately and shares one packed-output region among shells.
    std::map<uint64_t, uint64_t> graph_output_ranges;
    std::vector<std::vector<int32_t>> fanins(static_cast<size_t>(total_tasks));
    std::vector<uint8_t> ed_flags(static_cast<size_t>(total_tasks), 0);
    std::vector<bool> is_completed(static_cast<size_t>(total_tasks), false);
    std::vector<bool> can_accept_war(static_cast<size_t>(total_tasks), false);

    for (int32_t i = 0; i < total_tasks; ++i) {
        const auto &storage = orch.sm_header->tasks.storage_at(i);
        const auto &desc = storage.task;
        const auto &slot = storage.slot;
        const auto &payload = storage.payload;

        is_completed[i] = orch.sm_header->tasks.is_completed(i);
        ed_flags[i] = slot.ed_flags;
        can_accept_war[i] =
            !is_completed[i] && slot.task_kind != TaskKind::GRAPH && !slot.task_attrs.requires_sync_start();

        if (payload.fanin_count < 0 || payload.fanin_count > CHIP_MAX_FANIN) return false;
        if (payload.fanin_count > 0) {
            const int32_t *fanin_ptr = payload.fanin_data();
            if (fanin_ptr == nullptr) return false;
            fanins[i].assign(fanin_ptr, fanin_ptr + payload.fanin_count);
            for (int32_t p : fanins[i]) {
                if (p < 0 || p >= i) return false;
            }
        }

        const uint64_t base = reinterpret_cast<uint64_t>(desc.packed_buffer_base);
        const uint64_t end = reinterpret_cast<uint64_t>(desc.packed_buffer_end);
        if (slot.task_kind == TaskKind::GRAPH && desc.graph_execution_bytes != 0) {
            const uint64_t address = desc.graph_execution_address;
            if (address < HEAP_VIRTUAL_BASE || address > HEAP_VIRTUAL_BASE + raw_heap_bytes ||
                desc.graph_execution_bytes > HEAP_VIRTUAL_BASE + raw_heap_bytes - address)
                return false;
            HeapBuffer execution{};
            execution.vaddr = address;
            execution.vsize = desc.graph_execution_bytes;
            execution.pinned = true;
            buffers.push_back(std::move(execution));
        }
        if (end < base) return false;
        if (end == base) continue;
        if (base < HEAP_VIRTUAL_BASE || end > HEAP_VIRTUAL_BASE + MAX_HEAP_CAPACITY) return false;

        const size_t before = buffers.size();
        if (slot.task_kind == TaskKind::GRAPH) {
            auto [range, inserted] = graph_output_ranges.emplace(base, end);
            if (!inserted) {
                if (range->second != end || desc.graph_execution_bytes == 0) return false;
                continue;
            }
            HeapBuffer buf{};
            buf.vaddr = base;
            buf.vsize = end - base;
            buf.pinned = true;
            buf.owner_task = i;
            if (!is_completed[i]) buf.users.push_back(i);
            buffers.push_back(std::move(buf));
        } else {
            std::vector<uint64_t> addresses;
            for (int32_t j = 0; j < payload.tensor_count; ++j) {
                const auto &t = payload.tensor_data()[j];
                if (t.buffer.size > 0 && t.owner_task_id.is_global() && t.owner_task_id.local_id() == i &&
                    t.buffer.addr >= base && t.buffer.addr < end) {
                    addresses.push_back(t.buffer.addr);
                }
            }
            const bool fallback = append_heap_buffers(buffers, base, end, std::move(addresses));
            for (size_t b = before; b < buffers.size(); ++b)
                buffers[b].owner_task = i;
            if (fallback && !is_completed[i]) buffers.back().users.push_back(i);
        }
    }

    if (buffers.empty()) return true;

    // Sort buffers by virtual address because deferred-heap Graph tasks may allocate
    // their backing storage after tasks with higher task IDs.
    std::sort(buffers.begin(), buffers.end(), [](const HeapBuffer &a, const HeapBuffer &b) {
        return a.vaddr < b.vaddr;
    });
    for (size_t i = 1; i < buffers.size(); ++i) {
        if (buffers[i - 1].vaddr + buffers[i - 1].vsize > buffers[i].vaddr) return false;
    }

    std::vector<uint32_t> task_buffer_count(static_cast<size_t>(total_tasks), 0);
    std::vector<size_t> task_single_buffer_idx(static_cast<size_t>(total_tasks), 0);
    for (size_t b = 0; b < buffers.size(); ++b) {
        const int32_t owner = buffers[b].owner_task;
        if (owner >= 0 && owner < total_tasks) {
            if (task_buffer_count[owner] == 0) task_single_buffer_idx[owner] = b;
            task_buffer_count[owner]++;
        }
    }

    // Collect execution users across tensor arguments, views, and dispatch predicates.
    for (int32_t i = 0; i < total_tasks; ++i) {
        const auto &payload = orch.sm_header->tasks.storage_at(i).payload;
        for (int32_t j = 0; j < payload.tensor_count; ++j) {
            const auto &t = payload.tensor_data()[j];
            if (t.buffer.addr < HEAP_VIRTUAL_BASE || t.buffer.size == 0) continue;
            auto *buf = find_heap_buffer(buffers, t.buffer.addr);
            if (buf == nullptr || t.buffer.size > buf->vsize - (t.buffer.addr - buf->vaddr)) return false;
            if (!is_completed[i]) buf->users.push_back(i);
        }
        if (payload.predicate.op != PredicateOp::NONE && payload.predicate.addr >= HEAP_VIRTUAL_BASE) {
            auto *buf = find_heap_buffer(buffers, payload.predicate.addr);
            const uint64_t width = static_cast<uint64_t>(payload.predicate.elem_size);
            if (buf == nullptr || width > buf->vsize - (payload.predicate.addr - buf->vaddr)) return false;
            if (!is_completed[i]) buf->users.push_back(i);
        }
    }

    // First pass: pure-DAG lifetime reuse with zero added dependencies.
    CompAncGraph graph;
    if (!graph.init(total_tasks, fanins, ed_flags, options.respect_early_dispatch)) return false;

    std::vector<BufferLifetime> lifetimes;
    std::vector<size_t> order;
    prepare_buffers_and_order(buffers, graph, lifetimes, order);

    uint64_t planned_peak = 0;
    uint32_t reused_count = 0;
    pack_pure_dag(buffers, lifetimes, order, PACKED_OUTPUT_ALIGN, planned_peak, reused_count);

    // Budget-guided WAR pass: serialize conflicting lifetimes only when pure-DAG peak exceeds heap_capacity.
    // If large buffers fill [0, heap_capacity) before smaller spanning buffers are
    // placed, tighten the per-buffer target budget iteratively so large buffers
    // WAR-reuse earlier and leave headroom inside heap_capacity.
    uint32_t war_edges_added = 0;
    if (options.heap_capacity > 0 && planned_peak > options.heap_capacity) {
        constexpr uint64_t kFaninAlignElems = ARG_POOL_ALIGN / sizeof(int32_t);
        constexpr int kMaxBackoffAttempts = 6;
        const uint64_t max_fanin_elems =
            static_cast<uint64_t>(orch.task_allocator.capacity()) * static_cast<uint64_t>(CHIP_MAX_FANIN);

        struct Tier2Result {
            uint64_t peak{0};
            uint32_t reused{0};
            uint32_t war_edges{0};
            std::vector<HeapBuffer> buffers;
            std::vector<BufferLifetime> lifetimes;
            std::vector<std::vector<int32_t>> fanins;
            std::vector<bool> fanin_modified;
            std::vector<bool> ed_cleared;
        };

        auto run_tier2_pass = [&](uint64_t target_budget) {
            Tier2Result res{};
            res.buffers = buffers;
            res.fanins = fanins;
            std::vector<uint8_t> t2_ed_flags = ed_flags;
            CompAncGraph t2_graph = graph;
            std::vector<BufferLifetime> t2_lifetimes = lifetimes;

            res.fanin_modified.assign(static_cast<size_t>(total_tasks), false);
            res.ed_cleared.assign(static_cast<size_t>(total_tasks), false);
            uint64_t projected_fanin_cursor = static_cast<uint64_t>(orch.fanin_pool_cursor);

            std::vector<size_t> placed;
            placed.reserve(order.size());
            std::vector<std::pair<uint64_t, uint64_t>> blocked;
            blocked.reserve(order.size());
            std::vector<uint64_t> cand_offsets;
            std::vector<ConsumerEdgeBatch> cand_batches;
            std::vector<ConsumerEdgeBatch> best_batches;

            for (size_t idx : order) {
                const uint64_t size = res.buffers[idx].aligned_size;
                const uint64_t off_no_war =
                    find_lowest_offset(idx, res.buffers, t2_lifetimes, placed, PACKED_OUTPUT_ALIGN, blocked);

                uint64_t chosen_off = off_no_war;
                if (!res.buffers[idx].pinned && off_no_war + size > target_budget && size <= options.heap_capacity) {
                    const uint64_t limit = (size <= target_budget) ? target_budget : options.heap_capacity;
                    cand_offsets.clear();
                    cand_offsets.push_back(0);
                    for (size_t p_idx : placed) {
                        const uint64_t after = CHIP_ALIGN_UP(
                            res.buffers[p_idx].new_offset + res.buffers[p_idx].aligned_size, PACKED_OUTPUT_ALIGN
                        );
                        if (after + size <= options.heap_capacity) cand_offsets.push_back(after);
                    }
                    std::sort(cand_offsets.begin(), cand_offsets.end());
                    cand_offsets.erase(std::unique(cand_offsets.begin(), cand_offsets.end()), cand_offsets.end());

                    auto search_within = [&](uint64_t cap, uint64_t &best_off_out) {
                        bool found = false;
                        uint32_t best_edges = std::numeric_limits<uint32_t>::max();
                        best_batches.clear();
                        for (uint64_t cand_off : cand_offsets) {
                            if (cand_off + size > cap) break;
                            uint32_t cand_edge_count = 0;
                            if (!try_build_war_edges_for_offset(
                                    idx, cand_off, res.buffers, t2_lifetimes, placed, t2_graph, res.fanins, t2_ed_flags,
                                    can_accept_war, res.fanin_modified, projected_fanin_cursor, max_fanin_elems,
                                    cand_batches, cand_edge_count
                                )) {
                                continue;
                            }
                            if (!found || cand_edge_count < best_edges ||
                                (cand_edge_count == best_edges && cand_off < best_off_out)) {
                                found = true;
                                best_edges = cand_edge_count;
                                best_off_out = cand_off;
                                best_batches = cand_batches;
                            }
                        }
                        return found;
                    };

                    uint64_t best_off = 0;
                    bool found_war = search_within(limit, best_off);
                    if (!found_war && limit < options.heap_capacity && off_no_war + size > options.heap_capacity) {
                        found_war = search_within(options.heap_capacity, best_off);
                    }

                    if (found_war) {
                        int32_t min_changed_v = total_tasks;
                        for (const auto &batch : best_batches) {
                            const int32_t v = batch.consumer;
                            min_changed_v = std::min(min_changed_v, v);
                            if ((t2_ed_flags[v] & ED_FLAG_CANDIDATE) != 0) {
                                t2_ed_flags[v] &= static_cast<uint8_t>(~ED_FLAG_CANDIDATE);
                                res.ed_cleared[v] = true;
                            }
                            if (!batch.producers.empty()) {
                                const uint64_t old_count = static_cast<uint64_t>(res.fanins[v].size());
                                const uint64_t new_count = old_count + static_cast<uint64_t>(batch.producers.size());
                                const uint64_t new_aligned = CHIP_ALIGN_UP(new_count, kFaninAlignElems);
                                if (!res.fanin_modified[v]) {
                                    projected_fanin_cursor += new_aligned;
                                    res.fanin_modified[v] = true;
                                } else {
                                    const uint64_t old_aligned = CHIP_ALIGN_UP(old_count, kFaninAlignElems);
                                    if (new_aligned > old_aligned) {
                                        projected_fanin_cursor += (new_aligned - old_aligned);
                                    }
                                }
                                res.fanins[v].insert(
                                    res.fanins[v].end(), batch.producers.begin(), batch.producers.end()
                                );
                                res.war_edges += static_cast<uint32_t>(batch.producers.size());
                            }
                        }

                        if (min_changed_v < total_tasks) {
                            t2_graph.recompute_from(min_changed_v, res.fanins, t2_ed_flags);
                            for (size_t b = 0; b < res.buffers.size(); ++b) {
                                if (t2_lifetimes[b].max_user >= min_changed_v) {
                                    refresh_buffer_lifetime(res.buffers[b], t2_graph, t2_lifetimes[b]);
                                }
                            }
                        }
                        chosen_off = best_off;
                    }
                }

                if (!res.buffers[idx].pinned && overlaps_any_placed(chosen_off, size, res.buffers, placed)) {
                    ++res.reused;
                }
                res.buffers[idx].new_offset = chosen_off;
                res.peak = std::max(res.peak, chosen_off + size);
                placed.push_back(idx);
            }

            res.peak = CHIP_ALIGN_UP(res.peak, CHIP_ALIGN_SIZE);
            res.lifetimes = std::move(t2_lifetimes);
            return res;
        };

        Tier2Result best{};
        bool have_best = false;
        uint64_t target = options.heap_capacity;
        for (int attempt = 0; attempt < kMaxBackoffAttempts && target > 0; ++attempt) {
            Tier2Result cand = run_tier2_pass(target);
            if (!have_best || cand.peak < best.peak || (cand.peak == best.peak && cand.war_edges < best.war_edges)) {
                best = std::move(cand);
                have_best = true;
                if (best.peak <= options.heap_capacity) break;
            }
            const uint64_t overshoot = (best.peak > options.heap_capacity) ? (best.peak - options.heap_capacity) : 0;
            if (overshoot == 0) break;
            const uint64_t step = (attempt == 0) ? overshoot : std::max<uint64_t>(overshoot, target / 4);
            if (target <= step) break;
            const uint64_t next_target = ((target - step) / PACKED_OUTPUT_ALIGN) * PACKED_OUTPUT_ALIGN;
            if (next_target == 0 || next_target >= target) break;
            target = next_target;
        }

        if (have_best && best.peak < planned_peak) {
            buffers = std::move(best.buffers);
            lifetimes = std::move(best.lifetimes);
            planned_peak = best.peak;
            reused_count = best.reused;
            war_edges_added = best.war_edges;

            // Materialize added WAR edges and ED flag updates into shared memory.
            for (int32_t v = 0; v < total_tasks; ++v) {
                if (!best.fanin_modified[v] && !best.ed_cleared[v]) continue;
                auto &storage = orch.sm_header->tasks.storage_at(v);
                if (best.ed_cleared[v] || best.fanin_modified[v]) {
                    storage.slot.ed_flags &= static_cast<uint8_t>(~ED_FLAG_CANDIDATE);
                }
                if (best.fanin_modified[v]) {
                    auto &row = best.fanins[v];
                    std::sort(row.begin(), row.end());
                    row.erase(std::unique(row.begin(), row.end()), row.end());
                    const int32_t new_count = static_cast<int32_t>(row.size());
                    const int32_t aligned_elems = CHIP_ALIGN_UP(new_count, static_cast<int32_t>(kFaninAlignElems));
                    always_assert(
                        static_cast<uint64_t>(orch.fanin_pool_cursor) + static_cast<uint64_t>(aligned_elems) <=
                        max_fanin_elems
                    );
                    int32_t *dst = orch.fanin_pool + orch.fanin_pool_cursor;
                    std::memcpy(dst, row.data(), static_cast<size_t>(new_count) * sizeof(int32_t));
                    storage.payload.fanin.set(dst);
                    storage.payload.fanin_count = new_count;
                    orch.fanin_pool_cursor += aligned_elems;
                }
            }
        }
    }

    // Monotonicity guard: never exceed the raw bump allocation when no WAR edges were added.
    if (planned_peak > raw_heap_bytes && war_edges_added == 0) {
        planned_peak = 0;
        reused_count = 0;
        for (auto &buf : buffers) {
            if (buf.aligned_size == 0) continue;
            buf.new_offset = buf.vaddr - HEAP_VIRTUAL_BASE;
            planned_peak = std::max(planned_peak, buf.new_offset + buf.aligned_size);
        }
        planned_peak = CHIP_ALIGN_UP(planned_peak, CHIP_ALIGN_SIZE);
    }

    // Rewrite virtual heap addresses in place across task descriptors, tensors, and predicates.
    for (int32_t i = 0; i < total_tasks; ++i) {
        auto &storage = orch.sm_header->tasks.storage_at(i);
        auto &desc = storage.task;
        auto &payload = storage.payload;

        for (int32_t j = 0; j < payload.tensor_count; ++j) {
            auto &t = payload.tensor_data()[j];
            if (t.buffer.addr < HEAP_VIRTUAL_BASE) continue;
            if (t.buffer.size == 0) {
                t.buffer.addr = HEAP_VIRTUAL_BASE;
                continue;
            }
            const auto *buf = find_heap_buffer(buffers, t.buffer.addr);
            always_assert(buf != nullptr);
            if (buf->aligned_size == 0) {
                t.buffer.addr = HEAP_VIRTUAL_BASE;
                t.buffer.size = 0;
            } else {
                t.buffer.addr = HEAP_VIRTUAL_BASE + buf->new_offset + (t.buffer.addr - buf->vaddr);
            }
        }

        if (payload.predicate.op != PredicateOp::NONE && payload.predicate.addr >= HEAP_VIRTUAL_BASE) {
            const auto *buf = find_heap_buffer(buffers, payload.predicate.addr);
            always_assert(buf != nullptr);
            payload.predicate.addr = HEAP_VIRTUAL_BASE + buf->new_offset + (payload.predicate.addr - buf->vaddr);
        }

        if (storage.slot.task_kind == TaskKind::GRAPH) {
            if (desc.graph_execution_bytes != 0) {
                const auto *execution = find_heap_buffer(buffers, desc.graph_execution_address);
                always_assert(execution != nullptr);
                desc.graph_execution_address = HEAP_VIRTUAL_BASE + execution->new_offset;
            }
            const uint64_t base = reinterpret_cast<uint64_t>(desc.packed_buffer_base);
            const uint64_t end = reinterpret_cast<uint64_t>(desc.packed_buffer_end);
            if (end > base) {
                const auto *output = find_heap_buffer(buffers, base);
                always_assert(output != nullptr);
                desc.packed_buffer_base = reinterpret_cast<void *>(HEAP_VIRTUAL_BASE + output->new_offset);
                desc.packed_buffer_end = static_cast<char *>(desc.packed_buffer_base) + (end - base);
                continue;
            }
        }
        if (task_buffer_count[i] == 1) {
            const auto &buf = buffers[task_single_buffer_idx[i]];
            if (buf.aligned_size > 0) {
                desc.packed_buffer_base = reinterpret_cast<void *>(HEAP_VIRTUAL_BASE + buf.new_offset);
                desc.packed_buffer_end =
                    reinterpret_cast<void *>(HEAP_VIRTUAL_BASE + buf.new_offset + buf.aligned_size);
                continue;
            }
        }
        const uint64_t orig_base = reinterpret_cast<uint64_t>(desc.packed_buffer_base);
        const uint64_t orig_end = reinterpret_cast<uint64_t>(desc.packed_buffer_end);
        if (orig_base >= HEAP_VIRTUAL_BASE || orig_end >= HEAP_VIRTUAL_BASE) {
            desc.packed_buffer_base = reinterpret_cast<void *>(HEAP_VIRTUAL_BASE);
            desc.packed_buffer_end = reinterpret_cast<void *>(HEAP_VIRTUAL_BASE);
        }
    }

    if (stats != nullptr) {
        stats->raw_heap_bytes = raw_heap_bytes;
        stats->planned_heap_bytes = planned_peak;
        stats->buffer_count = static_cast<uint32_t>(buffers.size());
        stats->reused_buffer_count = reused_count;
        stats->war_edges_added = war_edges_added;
        if (reused_count > 0) {
            stats->task_observe_cache = cache_observation_tasks(buffers, lifetimes, static_cast<size_t>(total_tasks));
        }
    }
    return true;
}

}  // namespace simpler::hbg
