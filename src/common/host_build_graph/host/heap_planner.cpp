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
#include <chrono>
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

    static uint64_t required_bytes(int32_t count) {
        if (count <= 0) return 0;
        const uint64_t w = (static_cast<uint64_t>(count) + 63u) / 64u;
        return static_cast<uint64_t>(count) * w * sizeof(uint64_t);
    }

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
    // Points directly into CompAncGraph::row() when a buffer has a single minimal user,
    // or into owned_common_comp_anc when multiple unordered minimal users exist.
    const uint64_t *common_comp_anc{nullptr};
    std::vector<uint64_t> owned_common_comp_anc;
};

bool refresh_buffer_lifetime(
    const HeapBuffer &buf, const CompAncGraph &graph, BufferLifetime &lt, std::vector<uint64_t> &earlier_users,
    std::vector<uint64_t> &ancestor_union, std::vector<int32_t> &min_users, uint64_t &host_bytes,
    uint64_t max_host_bytes
) {
    lt.max_users.clear();
    lt.common_comp_anc = nullptr;
    lt.owned_common_comp_anc.clear();
    lt.min_user = -1;
    lt.max_user = -1;
    if (buf.pinned || buf.aligned_size == 0 || buf.users.empty()) return true;

    lt.min_user = buf.users.front();
    lt.max_user = buf.users.back();
    if (buf.users.size() == 1) {
        lt.common_comp_anc = graph.row(lt.min_user);
        lt.max_users.push_back(lt.min_user);
        return true;
    }

    std::fill(earlier_users.begin(), earlier_users.end(), 0ULL);
    std::fill(ancestor_union.begin(), ancestor_union.end(), 0ULL);
    min_users.clear();

    for (int32_t user : buf.users) {
        const uint64_t *ancestors = graph.row(user);
        bool has_earlier_user = false;
        for (size_t w = 0; w < graph.words; ++w) {
            ancestor_union[w] |= ancestors[w];
            has_earlier_user |= (ancestors[w] & earlier_users[w]) != 0;
        }
        if (!has_earlier_user) min_users.push_back(user);
        earlier_users[static_cast<size_t>(user) >> 6] |= 1ULL << (static_cast<unsigned>(user) & 63u);
    }
    for (int32_t user : buf.users) {
        if ((ancestor_union[static_cast<size_t>(user) >> 6] & (1ULL << (static_cast<unsigned>(user) & 63u))) == 0)
            lt.max_users.push_back(user);
    }

    // Because completion ancestry is transitive, intersecting over all users equals
    // intersecting over minimal users alone. When there is a single minimal user,
    // its row in CompAncGraph can be borrowed with zero extra allocation.
    if (min_users.size() == 1) {
        lt.common_comp_anc = graph.row(min_users.front());
        return true;
    }

    const uint64_t extra_bytes = static_cast<uint64_t>(graph.words) * sizeof(uint64_t);
    if (max_host_bytes > 0 && (extra_bytes > max_host_bytes || host_bytes > max_host_bytes - extra_bytes)) {
        return false;
    }
    host_bytes += extra_bytes;
    lt.owned_common_comp_anc.assign(graph.words, ~0ULL);
    for (int32_t user : min_users) {
        const uint64_t *ancestors = graph.row(user);
        for (size_t w = 0; w < graph.words; ++w)
            lt.owned_common_comp_anc[w] &= ancestors[w];
    }
    lt.common_comp_anc = lt.owned_common_comp_anc.data();
    return true;
}

bool strictly_before(const BufferLifetime &a, const BufferLifetime &b) {
    if (a.max_user >= b.min_user) return false;
    const uint64_t *b_anc = b.common_comp_anc;
    for (int32_t u : a.max_users) {
        if (((b_anc[static_cast<size_t>(u) >> 6] >> (static_cast<unsigned>(u) & 63u)) & 1ULL) == 0) {
            return false;
        }
    }
    return true;
}

struct SlotMember {
    int32_t max_user{-1};
    size_t idx{0};
};

// All non-pinned buffers sharing the same physical span [begin, end) are pairwise
// strictly ordered in completion ancestry, so keeping them sorted by max_user lets
// conflict queries check only the immediate predecessor and successor in O(log k).
struct PhysicalSlot {
    bool has_pinned{false};
    std::vector<SlotMember> members;
};

using SlotMap = std::map<std::pair<uint64_t, uint64_t>, PhysicalSlot>;

bool slot_conflicts(
    const PhysicalSlot &slot, const BufferLifetime &lt_cur, bool cur_pinned,
    const std::vector<BufferLifetime> &lifetimes
) {
    if (cur_pinned || slot.has_pinned) return true;
    const auto it = std::lower_bound(
        slot.members.begin(), slot.members.end(), lt_cur.min_user, [](const SlotMember &m, int32_t min_user) {
            return m.max_user < min_user;
        }
    );
    if (it != slot.members.begin() && !strictly_before(lifetimes[std::prev(it)->idx], lt_cur)) return true;
    if (it != slot.members.end() && !strictly_before(lt_cur, lifetimes[it->idx])) return true;
    return false;
}

bool find_lowest_offset(
    size_t idx, const std::vector<HeapBuffer> &buffers, const std::vector<BufferLifetime> &lifetimes,
    const SlotMap &slots, uint64_t align, uint64_t &conflict_checks, uint64_t max_conflict_checks, uint64_t &offset_out
) {
    const bool cur_pinned = buffers[idx].pinned;
    const auto &lt_cur = lifetimes[idx];
    const uint64_t size = buffers[idx].aligned_size;
    uint64_t candidate = 0;

    // Slots are ordered by (begin, end). Any slot with begin >= candidate + size (and
    // all subsequent slots) cannot overlap [candidate, candidate + size), and any
    // earlier conflicting slot already pushed candidate past its end.
    for (const auto &[span, slot] : slots) {
        if (span.first >= candidate && span.first - candidate >= size) break;
        if (span.second <= candidate) continue;
        if (max_conflict_checks > 0 && conflict_checks >= max_conflict_checks) return false;
        ++conflict_checks;
        if (slot_conflicts(slot, lt_cur, cur_pinned, lifetimes)) {
            candidate = CHIP_ALIGN_UP(span.second, align);
        }
    }
    offset_out = candidate;
    return true;
}

bool prepare_buffers_and_order(
    std::vector<HeapBuffer> &buffers, const CompAncGraph &graph, std::vector<BufferLifetime> &lifetimes,
    std::vector<size_t> &order, uint64_t &host_bytes, uint64_t max_host_bytes
) {
    lifetimes.resize(buffers.size());
    order.clear();
    order.reserve(buffers.size());
    std::vector<uint64_t> earlier_users(graph.words, 0ULL);
    std::vector<uint64_t> ancestor_union(graph.words, 0ULL);
    std::vector<int32_t> min_users;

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
        if (!refresh_buffer_lifetime(
                buf, graph, lifetimes[i], earlier_users, ancestor_union, min_users, host_bytes, max_host_bytes
            )) {
            return false;
        }
        if (buf.aligned_size > 0) order.push_back(i);
    }

    std::sort(order.begin(), order.end(), [&](size_t lhs, size_t rhs) {
        const auto &a = buffers[lhs];
        const auto &b = buffers[rhs];
        if (a.pinned != b.pinned) return a.pinned > b.pinned;
        if (a.aligned_size != b.aligned_size) return a.aligned_size > b.aligned_size;
        return a.vaddr < b.vaddr;
    });
    return true;
}

bool pack_pure_dag(
    std::vector<HeapBuffer> &buffers, const std::vector<BufferLifetime> &lifetimes, const std::vector<size_t> &order,
    uint64_t align, uint64_t max_conflict_checks, uint64_t &peak_out
) {
    SlotMap slots;
    uint64_t conflict_checks = 0;
    uint64_t peak = 0;
    for (size_t idx : order) {
        uint64_t offset = 0;
        if (!find_lowest_offset(idx, buffers, lifetimes, slots, align, conflict_checks, max_conflict_checks, offset)) {
            return false;
        }
        buffers[idx].new_offset = offset;
        const uint64_t end = offset + buffers[idx].aligned_size;
        peak = std::max(peak, end);
        auto &slot = slots[{offset, end}];
        if (buffers[idx].pinned) {
            slot.has_pinned = true;
        } else {
            const int32_t max_user = lifetimes[idx].max_user;
            const auto pos = std::lower_bound(
                slot.members.begin(), slot.members.end(), max_user, [](const SlotMember &m, int32_t value) {
                    return m.max_user < value;
                }
            );
            slot.members.insert(pos, SlotMember{max_user, idx});
        }
    }
    peak_out = CHIP_ALIGN_UP(peak, CHIP_ALIGN_SIZE);
    return true;
}

uint64_t restore_original_offsets(std::vector<HeapBuffer> &buffers, uint64_t base) {
    uint64_t peak = 0;
    for (auto &buffer : buffers) {
        if (buffer.aligned_size == 0) continue;
        buffer.new_offset = buffer.vaddr - base;
        peak = std::max(peak, buffer.new_offset + buffer.aligned_size);
    }
    return CHIP_ALIGN_UP(peak, CHIP_ALIGN_SIZE);
}

// Placement permits overlapping storage only for strictly ordered lifetimes.
uint32_t count_reused_buffers(const std::vector<HeapBuffer> &buffers, const std::vector<BufferLifetime> &lifetimes) {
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
    uint32_t reused = 0;
    for (size_t i : order) {
        const auto &buffer = buffers[i];
        uint64_t begin = buffer.new_offset;
        uint64_t end = begin + buffer.aligned_size;
        auto span = earlier_spans.lower_bound(begin);
        if (span != earlier_spans.begin() && std::prev(span)->second > begin) --span;
        if (span != earlier_spans.end() && span->first < end) {
            ++reused;
            begin = std::min(begin, span->first);
            do {
                end = std::max(end, span->second);
                span = earlier_spans.erase(span);
            } while (span != earlier_spans.end() && span->first < end);
        }
        earlier_spans.emplace_hint(span, begin, end);
    }
    return reused;
}

// When heap planning falls back to the raw bump layout under a configured
// heap_capacity, disjoint Graph packed-output ranges can still push the raw
// span past heap_capacity even though sharing one output span fits. Coalesce
// distinct Graph output ranges into one aligned span placed after all other
// heap allocations whenever no tensor/predicate references inside them and the
// coalesced peak is strictly smaller than raw_heap_bytes.
uint64_t coalesce_raw_graph_outputs_if_needed(
    OrchestratorState &orch, int32_t total_tasks, uint64_t raw_heap_bytes, uint64_t heap_capacity
) {
    if (heap_capacity == 0 || raw_heap_bytes <= heap_capacity) return raw_heap_bytes;

    std::map<uint64_t, uint64_t> graph_output_ranges;
    uint64_t max_graph_size = 0;
    uint64_t max_other_end = HEAP_VIRTUAL_BASE;
    const uint64_t raw_heap_end = HEAP_VIRTUAL_BASE + raw_heap_bytes;

    for (int32_t i = 0; i < total_tasks; ++i) {
        const auto &storage = orch.sm_header->tasks.storage_at(i);
        const auto &desc = storage.task;
        const auto &slot = storage.slot;
        const uint64_t base = reinterpret_cast<uint64_t>(desc.packed_buffer_base);
        const uint64_t end = reinterpret_cast<uint64_t>(desc.packed_buffer_end);
        if (slot.task_kind == TaskKind::GRAPH) {
            if (desc.graph_execution_bytes != 0) {
                if (desc.graph_execution_address < HEAP_VIRTUAL_BASE || desc.graph_execution_address > raw_heap_end ||
                    desc.graph_execution_bytes > raw_heap_end - desc.graph_execution_address) {
                    return raw_heap_bytes;
                }
                const uint64_t exec_end = desc.graph_execution_address + desc.graph_execution_bytes;
                max_other_end = std::max(max_other_end, exec_end);
            }
            if (end > base) {
                if (base < HEAP_VIRTUAL_BASE || end > raw_heap_end) return raw_heap_bytes;
                auto [it, inserted] = graph_output_ranges.emplace(base, end);
                if (!inserted && it->second != end) return raw_heap_bytes;
                max_graph_size = std::max(max_graph_size, end - base);
            }
        } else if (end > base && base >= HEAP_VIRTUAL_BASE) {
            if (end > raw_heap_end) return raw_heap_bytes;
            max_other_end = std::max(max_other_end, end);
        }
    }

    if (graph_output_ranges.size() <= 1 || max_graph_size == 0) return raw_heap_bytes;

    const auto overlaps_graph_output = [&](uint64_t addr, uint64_t size) {
        if (addr < HEAP_VIRTUAL_BASE || addr > raw_heap_end || size > raw_heap_end - addr) return true;
        const uint64_t ref_end = addr + size;
        auto it = graph_output_ranges.upper_bound(addr);
        if (it != graph_output_ranges.begin()) {
            const auto prev = std::prev(it);
            if (prev->second > addr) return true;
        }
        return it != graph_output_ranges.end() && it->first < ref_end;
    };

    for (int32_t i = 0; i < total_tasks; ++i) {
        const auto &storage = orch.sm_header->tasks.storage_at(i);
        const auto &desc = storage.task;
        const auto &payload = storage.payload;
        if (storage.slot.task_kind == TaskKind::GRAPH && desc.graph_execution_bytes != 0) {
            if (overlaps_graph_output(desc.graph_execution_address, desc.graph_execution_bytes)) {
                return raw_heap_bytes;
            }
        }
        for (int32_t j = 0; j < payload.tensor_count; ++j) {
            const auto &t = payload.tensor_data()[j];
            if (t.buffer.addr < HEAP_VIRTUAL_BASE || t.buffer.size == 0) continue;
            if (overlaps_graph_output(t.buffer.addr, t.buffer.size)) return raw_heap_bytes;
            max_other_end = std::max(max_other_end, t.buffer.addr + t.buffer.size);
        }
        if (payload.predicate.op != PredicateOp::NONE && payload.predicate.addr >= HEAP_VIRTUAL_BASE) {
            const uint64_t width = static_cast<uint64_t>(payload.predicate.elem_size);
            if (overlaps_graph_output(payload.predicate.addr, width)) return raw_heap_bytes;
            max_other_end = std::max(max_other_end, payload.predicate.addr + width);
        }
    }

    const uint64_t other_bytes = max_other_end - HEAP_VIRTUAL_BASE;
    const uint64_t shared_offset = CHIP_ALIGN_UP(other_bytes, PACKED_OUTPUT_ALIGN);
    if (shared_offset > MAX_HEAP_CAPACITY || max_graph_size > MAX_HEAP_CAPACITY - shared_offset) {
        return raw_heap_bytes;
    }
    const uint64_t coalesced_peak = shared_offset + max_graph_size;
    if (coalesced_peak >= raw_heap_bytes) return raw_heap_bytes;

    void *const shared_base = reinterpret_cast<void *>(HEAP_VIRTUAL_BASE + shared_offset);
    void *const shared_end = static_cast<char *>(shared_base) + max_graph_size;
    void *const empty_base = reinterpret_cast<void *>(HEAP_VIRTUAL_BASE);
    const uint64_t coalesced_end = HEAP_VIRTUAL_BASE + coalesced_peak;
    for (int32_t i = 0; i < total_tasks; ++i) {
        auto &storage = orch.sm_header->tasks.storage_at(i);
        const uint64_t base = reinterpret_cast<uint64_t>(storage.task.packed_buffer_base);
        const uint64_t end = reinterpret_cast<uint64_t>(storage.task.packed_buffer_end);
        if (storage.slot.task_kind == TaskKind::GRAPH && end > base) {
            storage.task.packed_buffer_base = shared_base;
            storage.task.packed_buffer_end = shared_end;
        } else if (end <= base && (base > coalesced_end || end > coalesced_end)) {
            storage.task.packed_buffer_base = empty_base;
            storage.task.packed_buffer_end = empty_base;
        }
        if (storage.slot.task_kind == TaskKind::GRAPH && storage.task.graph_execution_bytes == 0 &&
            storage.task.graph_execution_address > coalesced_end) {
            storage.task.graph_execution_address = HEAP_VIRTUAL_BASE;
        }
        for (int32_t j = 0; j < storage.payload.tensor_count; ++j) {
            auto &t = storage.payload.tensor_data()[j];
            if (t.buffer.size == 0 && t.buffer.addr > coalesced_end) {
                t.buffer.addr = HEAP_VIRTUAL_BASE;
            }
        }
        if ((storage.payload.predicate.op == PredicateOp::NONE || storage.payload.predicate.elem_size == 0) &&
            storage.payload.predicate.addr > coalesced_end) {
            storage.payload.predicate.addr = HEAP_VIRTUAL_BASE;
        }
    }
    return coalesced_peak;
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
    const std::vector<uint8_t> &ed_flags, uint64_t &peak_out, uint64_t max_conflict_checks
) {
    peak_out = 0;
    if (buffers.empty()) return true;
    if (fanins.size() != ed_flags.size()) return false;

    CompAncGraph graph;
    if (!graph.init(static_cast<int32_t>(fanins.size()), fanins, ed_flags, /*respect_ed=*/true)) {
        return false;
    }

    std::vector<BufferLifetime> lifetimes;
    std::vector<size_t> order;
    uint64_t host_bytes = CompAncGraph::required_bytes(static_cast<int32_t>(fanins.size()));
    if (!prepare_buffers_and_order(buffers, graph, lifetimes, order, host_bytes, /*max_host_bytes=*/0)) {
        return false;
    }

    const uint64_t original_peak = restore_original_offsets(buffers, 0);
    if (!pack_pure_dag(buffers, lifetimes, order, PACKED_OUTPUT_ALIGN, max_conflict_checks, peak_out) ||
        peak_out > original_peak) {
        peak_out = restore_original_offsets(buffers, 0);
    }
    return true;
}

bool plan_and_rewrite_host_heap(
    OrchestratorState &orch, int32_t total_tasks, const HeapPlanOptions &options, HeapPlanStats *stats
) {
    const auto plan_start = std::chrono::steady_clock::now();
    const auto finish_timing = [&](HeapPlanStats *out) {
        if (out == nullptr) return;
        const auto elapsed = std::chrono::steady_clock::now() - plan_start;
        out->plan_ns = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count());
    };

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
        finish_timing(stats);
        return true;
    }

    const auto finish_raw_fallback = [&](uint32_t buffer_count, uint64_t estimated_host_bytes) {
        const uint64_t fallback_heap_bytes =
            coalesce_raw_graph_outputs_if_needed(orch, total_tasks, raw_heap_bytes, options.heap_capacity);
        if (stats != nullptr) {
            stats->planned_heap_bytes = fallback_heap_bytes;
            stats->buffer_count = buffer_count;
            stats->estimated_host_bytes = estimated_host_bytes;
            stats->fell_back_to_raw = true;
            finish_timing(stats);
        }
        return true;
    };

    const uint64_t graph_bytes = CompAncGraph::required_bytes(total_tasks);
    uint64_t host_bytes = graph_bytes;
    if (options.max_host_bytes > 0 && graph_bytes > options.max_host_bytes) {
        return finish_raw_fallback(0, graph_bytes);
    }

    // Collect per-task fanins, early-dispatch flags, and owned heap buffers.
    std::vector<HeapBuffer> buffers;
    // A5 binds Graph execution state separately from packed outputs.
    std::map<uint64_t, uint64_t> graph_output_ranges;
    std::vector<std::vector<int32_t>> fanins(static_cast<size_t>(total_tasks));
    std::vector<uint8_t> ed_flags(static_cast<size_t>(total_tasks), 0);
    std::vector<bool> is_completed(static_cast<size_t>(total_tasks), false);

    for (int32_t i = 0; i < total_tasks; ++i) {
        const auto &storage = orch.sm_header->tasks.storage_at(i);
        const auto &desc = storage.task;
        const auto &slot = storage.slot;
        const auto &payload = storage.payload;

        is_completed[i] = orch.sm_header->tasks.is_completed(i);
        ed_flags[i] = slot.ed_flags;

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

    if (buffers.empty()) {
        finish_timing(stats);
        return true;
    }

    host_bytes += static_cast<uint64_t>(buffers.size()) * (sizeof(HeapBuffer) + sizeof(BufferLifetime));
    if (options.max_host_bytes > 0 && host_bytes > options.max_host_bytes) {
        return finish_raw_fallback(static_cast<uint32_t>(buffers.size()), host_bytes);
    }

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

    // Pure-DAG lifetime reuse with zero added dependencies.
    CompAncGraph graph;
    if (!graph.init(total_tasks, fanins, ed_flags, options.respect_early_dispatch)) return false;

    std::vector<BufferLifetime> lifetimes;
    std::vector<size_t> order;
    if (!prepare_buffers_and_order(buffers, graph, lifetimes, order, host_bytes, options.max_host_bytes)) {
        return finish_raw_fallback(static_cast<uint32_t>(buffers.size()), host_bytes);
    }

    uint64_t planned_peak = 0;
    if (!pack_pure_dag(buffers, lifetimes, order, PACKED_OUTPUT_ALIGN, options.max_conflict_checks, planned_peak)) {
        return finish_raw_fallback(static_cast<uint32_t>(buffers.size()), host_bytes);
    }

    const HeapBuffer *shared_graph_output = nullptr;
    if (options.heap_capacity != 0 && planned_peak > options.heap_capacity && graph_output_ranges.size() > 1) {
        size_t shared_index = buffers.size();
        for (size_t idx : order) {
            const auto &buffer = buffers[idx];
            if (graph_output_ranges.find(buffer.vaddr) != graph_output_ranges.end() &&
                (shared_index == buffers.size() || buffer.vsize > buffers[shared_index].vsize)) {
                shared_index = idx;
            }
        }
        always_assert(shared_index < buffers.size());
        // Keep the virtual ranges for address lookup but place only the largest
        // pinned output buffer. Every original range maps into that physical span.
        order.erase(
            std::remove_if(
                order.begin(), order.end(),
                [&](size_t idx) {
                    return idx != shared_index &&
                           graph_output_ranges.find(buffers[idx].vaddr) != graph_output_ranges.end();
                }
            ),
            order.end()
        );
        if (!pack_pure_dag(buffers, lifetimes, order, PACKED_OUTPUT_ALIGN, options.max_conflict_checks, planned_peak)) {
            return finish_raw_fallback(static_cast<uint32_t>(buffers.size()), host_bytes);
        }
        shared_graph_output = &buffers[shared_index];
        for (const auto &range : graph_output_ranges) {
            find_heap_buffer(buffers, range.first)->new_offset = shared_graph_output->new_offset;
        }
    }

    // Monotonicity guard: never exceed the raw bump allocation.
    bool fell_back_to_raw = false;
    if (planned_peak > raw_heap_bytes) {
        shared_graph_output = nullptr;
        fell_back_to_raw = true;
        planned_peak = restore_original_offsets(buffers, HEAP_VIRTUAL_BASE);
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
                const uint64_t bytes = shared_graph_output != nullptr ? shared_graph_output->vsize : end - base;
                desc.packed_buffer_end = static_cast<char *>(desc.packed_buffer_base) + bytes;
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
        desc.packed_buffer_base = reinterpret_cast<void *>(HEAP_VIRTUAL_BASE);
        desc.packed_buffer_end = reinterpret_cast<void *>(HEAP_VIRTUAL_BASE);
    }

    if (fell_back_to_raw) {
        planned_peak = coalesce_raw_graph_outputs_if_needed(orch, total_tasks, planned_peak, options.heap_capacity);
    }

    if (stats != nullptr) {
        stats->planned_heap_bytes = planned_peak;
        stats->buffer_count = static_cast<uint32_t>(buffers.size());
        stats->reused_buffer_count = fell_back_to_raw ? 0 : count_reused_buffers(buffers, lifetimes);
        stats->estimated_host_bytes = host_bytes;
        stats->fell_back_to_raw = fell_back_to_raw;
        finish_timing(stats);
    }
    return true;
}

}  // namespace simpler::hbg
