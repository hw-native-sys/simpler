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
#include "auto_sram.h"
#include <algorithm>
#include <array>
#include <iterator>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include "submission.h"
#include "calendar_plan.h"
#include "sram_access.h"
#include "hardware_defaults.h"
#include "host_build_graph/host/heap_planner.h"
#include "sim_counter_bindings.h"

namespace wse {
namespace {
using View = simpler::hbg::Tensor;
using simpler::hbg::HeapBuffer;
using Fanins = std::vector<std::vector<int32_t>>;
using simpler::hbg::HeapPlacementStrategy;
constexpr uint64_t logical_base = HEAP_VIRTUAL_BASE + MAX_HEAP_CAPACITY;

void require(bool condition, const char *reason) {
    if (!condition) throw std::invalid_argument(reason);
}

void place_virtual(HeapBuffer &buf, uint64_t &next) {
    buf.vaddr = next;
    next += CHIP_ALIGN_UP(buf.vsize, PACKED_OUTPUT_ALIGN);
}

enum class LocalOrder { CHAIN, GROUP, EXCLUDED };

LocalOrder local_order(const WseLaunchRecords &records, const CalendarTask &task, uint32_t id, uint32_t core) {
    if (task.block_cores.empty()) return LocalOrder::EXCLUDED;
    for (auto c : task.block_cores)
        if (c != core) return LocalOrder::EXCLUDED;
    if (!task.uses_group) return LocalOrder::CHAIN;
    if (task.block_cores.size() != 1) return LocalOrder::EXCLUDED;
    const auto &launch = records.ordinary.at(id);
    const auto &block = launch.blocks.front().plan;
    const auto *end = block.thread_pes + block.thread_num;
    auto order = LocalOrder::CHAIN;
    for (auto index : launch.groups) {
        for (const auto &member : records.groups.at(index).members) {
            if (member.core_id != core || std::find(block.thread_pes, end, member.pe_id) == end)
                order = LocalOrder::GROUP;
        }
    }
    return order;
}

// A Task sharing a barrier with another Task may follow a local reader,
// but must not force the rest of the Core to wait behind that barrier.
bool order_core(WseLaunchRecords &records, const std::vector<CalendarTask> &tasks, uint32_t core) {
    const auto start = records.local_order.size();
    uint32_t previous = UINT32_MAX;
    for (uint32_t t = 0; t < tasks.size(); ++t) {
        const auto order = local_order(records, tasks[t], t, core);
        if (order == LocalOrder::EXCLUDED) continue;
        if (previous != UINT32_MAX) records.local_order.emplace_back(previous, t);
        if (order == LocalOrder::CHAIN) previous = t;
    }
    return records.local_order.size() > start;
}

// A round may need a local edge at either end of a cross-Core dependency.
// Only the rebuilt Block calendar proves that every reader has retired.
void order_round(
    WseLaunchRecords &records, const std::vector<CalendarTask> &tasks, uint32_t reader, uint32_t block,
    const WseTensorNotify &next
) {
    const auto writer = next.producer;
    const auto reader_core = tasks[reader].block_cores[block];
    const auto writer_core = tasks[writer].block_cores[next.block];
    const auto local = [&](uint32_t id, uint32_t core) {
        return local_order(records, tasks[id], id, core) == LocalOrder::CHAIN;
    };
    if (reader_core == writer_core) {
        if (local(reader, reader_core) && local(writer, writer_core)) records.local_order.emplace_back(reader, writer);
        return;
    }

    // Track the first Task on each path from the reader Core. Use submitted
    // dependencies only, since the order of unrelated rows can change.
    std::vector<uint32_t> from(writer - reader + 1, UINT32_MAX);
    from.front() = reader;
    const auto &waits = records.tensor_waits;
    auto wait = std::upper_bound(waits.begin(), waits.end(), reader, [](uint32_t id, const auto &w) {
        return id < w.consumer;
    });
    const bool can_order_reader = local(reader, reader_core);
    for (auto t = reader + 1; t <= writer; ++t) {
        auto &origin = from[t - reader];
        for (auto pred : tasks[t].waits)
            if (pred >= reader) origin = std::min(origin, from[pred - reader]);
        for (; wait != waits.end() && wait->consumer == t; ++wait) {
            for (uint32_t i = 0; i < wait->count; ++i) {
                const auto pred = records.notifications[wait->notify_index + i].producer;
                // Ready carries prerequisites, never the reader's own finish.
                if (pred > reader) origin = std::min(origin, from[pred - reader]);
            }
        }
        if (origin == UINT32_MAX && t < writer && can_order_reader && local(t, reader_core)) origin = t;
    }

    // Prefer an existing dependency into the writer over a second local edge.
    if (from.back() != UINT32_MAX) {
        if (from.back() != reader) records.local_order.emplace_back(reader, from.back());
        return;
    }
    if (!local(writer, writer_core)) return;
    for (auto t = reader + 1; t < writer; ++t) {
        const auto origin = from[t - reader];
        if (origin == UINT32_MAX || !local(t, writer_core)) continue;
        if (origin != reader) records.local_order.emplace_back(reader, origin);
        records.local_order.emplace_back(t, writer);
        return;
    }
}

// The common packer breaks equal-size ties by virtual address. Keep the
// buffer-to-root mapping and a disjoint raw layout for its fallback.
bool order_by_first_use(std::vector<HeapBuffer> &buffers) {
    std::vector<HeapBuffer *> order;
    order.reserve(buffers.size());
    for (auto &buf : buffers)
        order.push_back(&buf);
    const auto earlier = [](const auto *a, const auto *b) {
        return a->users.front() < b->users.front();
    };
    if (std::is_sorted(order.begin(), order.end(), earlier)) return false;
    std::stable_sort(order.begin(), order.end(), earlier);
    uint64_t next = 0;
    for (auto *buf : order)
        place_virtual(*buf, next);
    return true;
}

// Project the event graph onto the accesses to this Core's buffers.
// Propagate the nearest users along each path, including paths across Cores.
// The common packer only needs an ancestry matrix for the projected graph.
Fanins project_accesses(std::vector<HeapBuffer> &buffers, const Fanins &fanins) {
    if (buffers.size() == 1) {
        buffers.front().users = {0};
        return Fanins(1);
    }
    std::vector<int32_t> users;
    for (const auto &buf : buffers)
        users.insert(users.end(), buf.users.begin(), buf.users.end());
    std::sort(users.begin(), users.end());
    users.erase(std::unique(users.begin(), users.end()), users.end());
    Fanins projected(users.size());
    std::vector<uint64_t> last(users.back() + 1);
    constexpr size_t bits = std::numeric_limits<uint64_t>::digits;
    for (size_t base = 0; base < users.size(); base += bits) {
        size_t next = 0;
        for (int32_t event = 0; event <= users.back(); ++event) {
            uint64_t mask = 0;
            for (auto pred : fanins[event])
                mask |= last[pred];
            if (event != users[next]) {
                last[event] = mask;
                continue;
            }
            for (; mask; mask &= mask - 1)
                projected[next].push_back(base + __builtin_ctzll(mask));
            last[event] = next >= base && next - base < bits ? uint64_t{1} << (next - base) : 0;
            ++next;
        }
    }
    for (auto &buf : buffers)
        for (auto &id : buf.users)
            id = static_cast<int32_t>(std::lower_bound(users.begin(), users.end(), id) - users.begin());
    return projected;
}

// A different tag starts a fresh query without clearing the whole graph.
void mark_ancestors(const Fanins &fanins, int32_t start, int32_t earliest, std::vector<uint32_t> &seen, uint32_t tag) {
    std::vector<int32_t> pending{start};
    while (!pending.empty()) {
        const auto id = pending.back();
        pending.pop_back();
        if (id < earliest || seen[id] == tag) continue;
        seen[id] = tag;
        pending.insert(pending.end(), fanins[id].begin(), fanins[id].end());
    }
}

// Number events in a topological order. A tick is useful for sorting, but
// creates no dependency between Cores. The heap planner sees Block finishes.
struct SramOrder {
    Fanins fanins;
    std::vector<std::vector<int32_t>> blocks;

    SramOrder(const std::vector<CalendarTask> &tasks, const CoreCalendar &calendar, const WseLaunchRecords &records) :
        blocks(tasks.size()) {
        const auto &rows = calendar.rows;
        const auto count = tasks.size();
        require(count + 2 * rows.size() <= INT32_MAX, "WSE SRAM calendar is too large");
        // At each tick process Task completions (including rowless controls)
        // before the Blocks they unblock. Task IDs order chains of controls.
        std::vector<std::pair<uint32_t, uint32_t>> events;
        events.reserve(count + rows.size());
        std::vector<uint32_t> finish(count);
        for (uint32_t i = 0; i < rows.size(); ++i) {
            const auto &row = rows[i];
            events.emplace_back(row.tick, count + i);
            finish[row.task] = std::max(finish[row.task], row.tick + 1);
        }
        for (uint32_t t = 0; t < count; ++t) {
            blocks[t].resize(tasks[t].block_cores.size());
            for (auto pred : tasks[t].waits)
                finish[t] = std::max(finish[t], finish[pred]);
            events.emplace_back(finish[t], t);
        }
        std::sort(events.begin(), events.end());

        fanins.reserve(count + 2 * rows.size());
        std::vector<int32_t> done(count), previous(calendar.indices.size() - 1, -1);
        for (const auto &[tick, id] : events) {
            const auto event = static_cast<int32_t>(fanins.size());
            auto &deps = fanins.emplace_back();
            if (id < count) {
                done[id] = event;
                deps = blocks[id];
                if (deps.empty())
                    for (auto pred : tasks[id].waits)
                        deps.push_back(done[pred]);
                continue;
            }
            const auto &row = rows[id - count];
            const auto &task = tasks[row.task];
            const auto core = task.block_cores[row.block];
            for (auto pred : task.waits)
                deps.push_back(done[pred]);
            if (previous[core] >= 0) deps.push_back(previous[core]);
            // Ready implies the writer started, including its prerequisites.
            // Its other inputs may still be in use after publication.
            WseTensorWait::for_row(records.tensor_waits.data(), records.tensor_waits.size(), row, [&](uint32_t i) {
                const auto &n = records.notifications[i];
                deps.push_back(blocks[n.producer][n.block] - 1);
            });
            const auto end = event + 1;
            fanins.push_back({event});
            blocks[row.task][row.block] = end;
            // The issuing kernel consumes all DMA tickets before its Block retires.
            previous[core] = end;
        }
    }

    // Every previous reader must retire before any writer starts the next round.
    template <class Report>
    void for_each_round_conflict(const WseLaunchRecords &records, Report report) const {
        std::vector<uint32_t> seen;
        std::vector<std::pair<uint32_t, uint32_t>> readers;
        for (const auto &[key, root] : records.layout.roots) {
            if (root.rounds.empty()) continue;
            seen.resize(fanins.size(), UINT32_MAX);
            size_t user = 0;
            for (size_t r = 1; r < root.rounds.size(); ++r) {
                readers.clear();
                int32_t earliest = INT32_MAX;
                for (; user < root.rounds[r - 1].users_end; ++user) {
                    const auto &use = root.users[user];
                    if (!use.read) continue;
                    use.for_blocks(blocks[use.task].size(), [&](uint32_t b) {
                        readers.emplace_back(use.task, b);
                        earliest = std::min(earliest, blocks[use.task][b]);
                    });
                }
                for (auto writer : root.rounds[r].writers) {
                    const auto &n = records.notifications[writer];
                    mark_ancestors(fanins, blocks[n.producer][n.block] - 1, earliest, seen, writer);
                    for (auto [task, block] : readers)
                        if (seen[blocks[task][block]] != writer) report(task, block, n);
                }
            }
        }
    }
};

SramView span(const View &v) {
    SramView region;
    require(v.is_device_memory() && tensor_span(v, region.address, region.bytes), "invalid WSE SRAM view");
    return region;
}

uint64_t offset(const View &v) { return v.start_offset * get_element_size(v.dtype); }

bool overlaps(uint64_t a, uint64_t n, uint64_t b, uint64_t m) { return a < b ? b - a < n : a - b < m; }

// Enumerate only occupied runs, preserving holes in pitched and transposed views.
template <class Emit>
void ranges(const View &view, Emit emit) {
    // Traverse in physical order so a dense transpose still emits a single range.
    std::array<unsigned, MAX_TENSOR_DIMS> order{};
    unsigned dims = 0;
    for (unsigned i = 0; i < view.ndims; ++i)
        if (view.shapes[i] > 1) order[dims++] = i;
    std::sort(order.begin(), order.begin() + dims, [&](unsigned a, unsigned b) {
        return view.strides[a] > view.strides[b];
    });
    const uint64_t unit = get_element_size(view.dtype);
    uint64_t width = unit;
    while (dims && uint64_t(view.strides[order[dims - 1]]) * unit == width)
        width *= view.shapes[order[--dims]];
    auto visit = [&](auto &self, unsigned dim, uint64_t pos) -> void {
        if (dim == dims) return emit(pos, width);
        const auto axis = order[dim];
        for (uint32_t i = 0; i < view.shapes[axis]; ++i)
            self(self, dim + 1, pos + uint64_t(i) * view.strides[axis] * unit);
    };
    visit(visit, 0, 0);
}
}  // namespace

SramView AutoSram::resolve_pool(const View &v) const {
    const auto [start, bytes, owner] = span(v);
    require(
        v.buffer.addr < HEAP_VIRTUAL_BASE && v.buffer.size <= HEAP_VIRTUAL_BASE - v.buffer.addr, "unbound WSE SRAM root"
    );
    for (const auto &window : windows_) {
        if (start >= window.base && bytes <= window.bytes && start - window.base <= window.bytes - bytes)
            return {start, bytes, window.owner};
    }
    throw std::invalid_argument("WSE SRAM view must be in an application window on the executing Device");
}

void AutoSram::bind(int32_t external_tensors) {
    const auto count = boundary_.tensor_count();
    require(pools_.empty(), "WSE SRAM pools already bound");
    require(
        pool_count_ > 0 && count >= pool_count_ && count == accepted_.tensor_count(),
        "missing registered WSE graph storage operands"
    );
    if (external_tensors != count - pool_count_)
        throw std::invalid_argument(
            "WSE SRAM boundary mismatch: orchestration declares " + std::to_string(external_tensors) +
            " external tensors, deployment expects " + std::to_string(count - pool_count_)
        );
    for (auto i = external_tensors; i < count; ++i) {
        const auto &view = boundary_.tensor(i).ref();
        require(
            accepted_.tensor(i).direction() == ArgDirection::INOUT && view.is_contiguous &&
                view.dtype == DataType::UINT8,
            "WSE SRAM pool must be a contiguous INOUT byte argument"
        );
        const auto [base, bytes, core] = resolve_pool(view);
        require(
            view.buffer.addr < HEAP_VIRTUAL_BASE && !(base % CHIP_ALIGN_SIZE) && !(bytes % alignof(uint32_t)),
            "WSE SRAM pool must be an aligned contiguous byte view"
        );
        require(core < DEFAULT_CORES, "missing WSE Core counter configuration");
        const auto capacity = static_cast<uint32_t>(DEFAULT_NOTIFY_COUNTERS[core]);
        require(pools_.emplace(core, Pool{base, bytes, {core, capacity}}).second, "duplicate WSE SRAM pool for Core");
    }
}

WseCounterRef AutoSram::CoreCounters::allocate() {
    if (count >= capacity)
        throw std::length_error(
            "WSE notification counters exhausted on Core " + std::to_string(core) +
            " capacity=" + std::to_string(capacity)
        );
    return {core, count++};
}

View AutoSram::create(uint32_t core, const TensorCreateInfo &info, DepMode mode) {
    require(mode == DepMode::AUTO || mode == DepMode::DATA_DRIVEN, "invalid WSE Tensor dependency mode");
    require(pools_.count(core), "no WSE SRAM pool for intermediate Tensor Core");
    require(
        info.ndims && info.ndims <= MAX_TENSOR_DIMS && !info.manual_dep, "invalid automatic WSE Tensor specification"
    );
    uint64_t bytes = get_element_size(info.dtype);
    for (unsigned i = 0; i < info.ndims; ++i) {
        require(info.shapes[i] && bytes && bytes <= UINT32_MAX / info.shapes[i], "invalid WSE Tensor size");
        bytes *= info.shapes[i];
    }
    const auto key = logical_base + roots_.size() * PACKED_OUTPUT_ALIGN;
    roots_.emplace(key, Root{core, bytes, mode, {}, {}});
    View view{};
    init_tensor_from_create_info(view, info, reinterpret_cast<void *>(key), bytes);
    return view;
}

// A boundary OUT can be forwarded only after the graph has written the exact run.
bool AutoSram::external_input(uint64_t start, uint64_t bytes, bool write) const {
    // An explicit boundary view constrains access even inside a writable GM mapping.
    bool touches_boundary = false;
    for (int i = 0; i < boundary_.tensor_count(); ++i) {
        const auto &arg = boundary_.tensor(i).ref();
        if (!arg.is_device_memory() || !arg.buffer.size || !overlaps(arg.buffer.addr, arg.buffer.size, start, bytes))
            continue;
        const auto [base, length, owner] = span(arg);
        if (!overlaps(base, length, start, bytes)) continue;
        touches_boundary = true;
        const auto direction = accepted_.tensor(i).direction();
        if (direction != ArgDirection::INOUT && direction != ArgDirection::OUT &&
            (write || direction != ArgDirection::IN))
            continue;
        if (start < base) continue;
        const auto delta = start - base;
        if (delta >= length || bytes > length - delta) continue;
        if (!arg.is_contiguous) {
            bool covered = false;
            ranges(arg, [&](uint64_t pos, uint64_t width) {
                if (pos <= delta && bytes <= width && delta - pos <= width - bytes) covered = true;
            });
            if (!covered) continue;
        }
        return direction != ArgDirection::OUT;
    }
    // Independent GM views (rt_global_tensor) use the existing mapping and grant checks.
    if (!touches_boundary && std::none_of(windows_.begin(), windows_.end(), [&](const auto &window) {
            return start >= window.base && start - window.base < window.bytes;
        }))
        return true;
    throw std::invalid_argument(
        "WSE operand outside " + std::string(write ? "writable" : "readable") + " boundary at [" +
        std::to_string(start) + "," + std::to_string(start + bytes) + ")"
    );
}

// Only the suffix since the last covering write is relevant to a read. A
// partial write consumes just its intersection with the outstanding runs.
void AutoSram::access(uint64_t key, Access op, bool read, bool initialized, std::vector<TaskId> &deps) {
    auto &history = history_[key];
    std::vector<std::pair<uint64_t, uint64_t>> uncovered{{op.begin, op.end}};
    for (auto it = history.rbegin(); it != history.rend() && !uncovered.empty(); ++it) {
        if (it->end <= op.begin || it->begin >= op.end) continue;
        for (size_t i = uncovered.size(); i-- > 0;) {
            auto [begin, end] = uncovered[i];
            if (it->end <= begin || it->begin >= end) continue;
            if (it->task == op.task && it->block != op.block && (op.write || it->write))
                throw std::invalid_argument(
                    "conflicting WSE Blocks in task " + std::to_string(op.task) + " at [" +
                    std::to_string(std::max(begin, it->begin)) + "," + std::to_string(std::min(end, it->end)) + ")"
                );
            // Manual hazards and successive write-only outputs must already be
            // ordered in the submitted graph. Check their paths after all fanins are known.
            if (it->task != op.task && (op.write || it->write)) {
                if (op.manual || it->manual || (op.write && !read && it->write))
                    order_checks_.push_back({it->task, op.task, std::max(begin, it->begin), std::min(end, it->end)});
                else deps.push_back(TaskId::make_global(it->task));
            }
            if (!it->write) continue;
            require(it->task != op.task, "overlapping WSE outputs in one Task");
            if (key)
                require(
                    it->version == op.version || (!read && op.version > it->version), "ambiguous WSE storage version"
                );
            uncovered.erase(uncovered.begin() + i);
            if (it->begin > begin) uncovered.emplace_back(begin, it->begin);
            if (it->end < end) uncovered.emplace_back(it->end, end);
        }
    }
    if (!initialized && read && !uncovered.empty())
        throw std::invalid_argument(
            "unwritten WSE storage " + (key ? std::to_string((key - logical_base) / PACKED_OUTPUT_ALIGN) : "external") +
            " in task " + std::to_string(op.task) + " at [" + std::to_string(uncovered.front().first) + "," +
            std::to_string(uncovered.front().second) + ")"
        );
    history.push_back(op);
}

void AutoSram::track_delivery(Root &root, const Access &op, uint32_t slot, WseLaunchRecords &records) {
    const auto task = static_cast<uint32_t>(op.task);
    auto &parts = root.deliveries;
    // The first possible intersection is the first interval ending after op.begin.
    auto it = std::upper_bound(parts.begin(), parts.end(), op.begin, [](uint64_t pos, const Delivery &part) {
        return pos < part.end;
    });
    if (op.write) {
        if (it == parts.end() || it->begin >= op.end) {
            require(root.rounds.empty(), "WSE Tensor output layout changed between rounds");
            it = parts.insert(it, Delivery{op.begin, op.end, UINT32_MAX});
        }
        require(it->begin == op.begin && it->end == op.end, "overlapping data-driven WSE outputs");
        if (it->notify_index != UINT32_MAX) {
            // Freeze the intervals on first reuse. Clear each binding so a
            // later reader cannot pick up a still missing part from an old round.
            require(it->last_consumer != UINT32_MAX, "overlapping data-driven WSE outputs");
            auto &prior = root.rounds.emplace_back();
            prior.users_end = root.users.size() - 1;
            for (auto &part : parts) {
                require(part.last_consumer != UINT32_MAX, "unconsumed WSE Tensor round output");
                require(part.last_consumer < task, "WSE Tensor cannot change rounds within a Task");
                prior.writers.push_back(part.notify_index);
                part = {part.begin, part.end, UINT32_MAX};
            }
        }
        require(records.notifications.size() < UINT32_MAX, "too many WSE Tensor notifications");
        const auto index = static_cast<uint32_t>(records.notifications.size());
        records.notifications.push_back(
            {task, static_cast<uint32_t>(op.block), slot, {root.core}, static_cast<uint32_t>(op.end - op.begin)}
        );
        it->notify_index = index;
        return;
    }
    // Blocks are submitted in order. Repeated slots and strided runs within a Block share a wait.
    const auto block = static_cast<uint32_t>(op.block);
    for (auto cursor = op.begin; cursor < op.end; ++it) {
        require(
            it != parts.end() && it->begin <= cursor && it->notify_index != UINT32_MAX,
            "unwritten data-driven WSE Tensor range"
        );
        require(records.notifications[it->notify_index].producer < task, "WSE Tensor depends on its own writer");
        if (it->last_consumer != task || it->last_block != block) {
            auto &waits = records.tensor_waits;
            if (!waits.empty() && waits.back().consumer == task && waits.back().block == block &&
                waits.back().notify_index + waits.back().count == it->notify_index)
                ++waits.back().count;
            else waits.push_back({task, block, it->notify_index});
            it->last_consumer = task;
            it->last_block = block;
        }
        cursor = it->end;
    }
}

void AutoSram::track_block(
    const CoreTaskArgs &args, int32_t task, uint32_t block_id, bool sync_start, std::vector<TaskId> &deps,
    WseLaunchRecords &records
) {
    for (int32_t i = 0; i < args.tensor_count(); ++i) {
        const auto &v = args.tensor(i).ref();
        const auto dir = args.tag(i);
        auto root = roots_.find(v.buffer.addr);
        const bool managed = root != roots_.end();
        const auto region = span(v);
        if (managed) {
            require(v.buffer.size == root->second.bytes, "changed logical WSE SRAM extent");
            require(!v.manual_dep && dir != TensorArgType::NO_DEP, "untracked use of WSE intermediate");
            auto &storage = root->second;
            if (storage.mode == DepMode::DATA_DRIVEN) {
                if (dir != TensorArgType::INPUT) {
                    require(
                        dir == TensorArgType::OUTPUT_EXISTING && block_id != WseTensorWait::ALL_BLOCKS,
                        "each data-driven WSE output requires a single producing kernel Block"
                    );
                    require(v.is_contiguous && v.nbytes() == region.bytes, "data-driven WSE output must be contiguous");
                }
                require(storage.users.empty() || v.version == storage.version, "ambiguous WSE storage version");
            }
            auto &users = storage.users;
            const auto id = static_cast<uint32_t>(task);
            if (users.empty() || users.back().task != id || users.back().block != block_id)
                users.push_back({id, block_id, false});
            users.back().write |= dir != TensorArgType::INPUT;
            users.back().read |= dir == TensorArgType::INPUT;
            storage.version = v.version;
        } else {
            require(v.buffer.addr < logical_base, "foreign WSE logical storage");
            for (const auto &entry : pools_) {
                const auto &pool = entry.second;
                require(
                    !overlaps(pool.base, pool.bytes, region.address, region.bytes),
                    "fixed operand overlaps WSE graph pool"
                );
            }
            if (v.manual_dep || dir == TensorArgType::NO_DEP) {
                ranges(v, [&](uint64_t pos, uint64_t size) {
                    const auto start = region.address + pos;
                    const bool write = dir != TensorArgType::INPUT;
                    const bool initialized = external_input(start, size, write);
                    const Access op{start, start + size, task, v.version, write, true, block_id};
                    if (!initialized) {
                        require(dir != TensorArgType::NO_DEP, "untracked access to WSE OUT");
                        access(0, op, dir != TensorArgType::OUTPUT_EXISTING, false, deps);
                    }
                });
                continue;
            }
        }
        const uint64_t start = managed ? offset(v) : region.address;
        auto emit = [&](uint64_t pos, uint64_t size) {
            const bool write = dir != TensorArgType::INPUT;
            const bool initialized = !managed && external_input(start + pos, size, write);
            Access op{start + pos, start + pos + size, task, v.version, write, false, block_id};
            if (managed && root->second.mode == DepMode::DATA_DRIVEN) {
                // Synchronized readers require the union before any member starts. Writers still own distinct outputs.
                if (!write && sync_start) op.block = WseTensorWait::ALL_BLOCKS;
                track_delivery(root->second, op, i, records);
                return;
            }
            access(managed ? v.buffer.addr : 0, op, dir != TensorArgType::OUTPUT_EXISTING, initialized, deps);
        };
        ranges(v, emit);
    }
}

void AutoSram::bind_rounds(Root &root, std::vector<uint64_t> &labels, uint64_t base, std::vector<uint32_t> &previous) {
    auto &rounds = root.rounds;
    auto &last = rounds.emplace_back().writers;
    for (const auto &part : root.deliveries) {
        require(part.notify_index != UINT32_MAX, "WSE Tensor output layout changed between rounds");
        last.push_back(part.notify_index);
    }
    // Share a counter only if the same readers consume both parts in every round.
    std::map<std::vector<uint64_t>, uint64_t> groups;
    for (size_t i = 0; i < last.size(); ++i) {
        std::vector<uint64_t> readers;
        readers.reserve(rounds.size());
        for (const auto &round : rounds)
            readers.push_back(labels[round.writers[i]]);
        auto [group, added] = groups.emplace(std::move(readers), base + previous.size());
        for (size_t r = 0; r < rounds.size(); ++r) {
            labels[rounds[r].writers[i]] = group->second + r;
            if (added) previous.push_back(r ? rounds[r - 1].writers[i] : UINT32_MAX);
        }
    }
}

// Refine the partition once per reader. Outputs have the same final
// label exactly when every reader waits for both or neither.
void AutoSram::bind_counters(WseLaunchRecords &records) {
    auto &outputs = records.notifications;
    std::vector<uint64_t> labels(outputs.size());
    uint64_t next = 1;
    const auto &waits = records.tensor_waits;
    for (size_t i = 0; i < waits.size();) {
        const auto &reader = waits[i];
        std::map<uint64_t, uint64_t> split;
        for (; i < waits.size() && waits[i].consumer == reader.consumer && waits[i].block == reader.block; ++i) {
            const auto &wait = waits[i];
            for (uint32_t j = 0; j < wait.count; ++j) {
                auto &label = labels[wait.notify_index + j];
                auto [it, added] = split.emplace(label, next);
                if (added) ++next;
                label = it->second;
            }
        }
    }

    // Only repeated roots have labels starting at next, one per counter per round.
    std::vector<uint32_t> previous;
    for (auto &[key, root] : roots_)
        if (!root.rounds.empty()) bind_rounds(root, labels, next, previous);
    std::map<std::pair<uint32_t, uint64_t>, uint32_t> group;
    for (uint32_t i = 0; i < outputs.size(); ++i) {
        auto &out = outputs[i];
        auto &counters = pools_.at(out.counter.core).counters;
        out.leader = i;
        out.target = out.bytes;
        const auto prior = labels[i] < next ? UINT32_MAX : previous[labels[i] - next];
        if (labels[i]) {
            auto [it, added] = group.emplace(std::make_pair(out.counter.core, labels[i]), i);
            auto &first = outputs[it->second];
            if (!added && out.bytes <= UINT32_MAX - first.target) {
                first.target += out.bytes;
                out.leader = it->second;
                out.counter = first.counter;
                continue;
            }
            require(added || prior == UINT32_MAX, "WSE cumulative notification threshold overflow");
            it->second = i;
        }
        if (prior != UINT32_MAX) {
            const auto &old = outputs[outputs[prior].leader];
            require(old.target <= UINT32_MAX - out.bytes, "WSE cumulative notification threshold overflow");
            out.counter = old.counter;
            out.target += old.target;
        } else out.counter = counters.allocate();
    }
}

namespace {
// Distinct roots used by one Block event must fit together, before padding.
uint64_t payload_lower_bound(const std::vector<HeapBuffer> &buffers) {
    std::map<int32_t, uint64_t> event_bytes;
    uint64_t bound = 0;
    for (const auto &buf : buffers) {
        for (auto event : buf.users) {
            auto &bytes = event_bytes[event];
            bytes += buf.aligned_size;
            bound = std::max(bound, bytes);
        }
    }
    return bound;
}

}  // namespace

void AutoSram::prepare(OrchestratorState &orch, WseLaunchRecords &records, int32_t count) {
    Fanins fanins(count);
    for (int32_t i = 0; i < count; ++i) {
        auto &storage = orch.sm_header->tasks.storage_at(i);
        auto &payload = storage.payload;
        require(storage.slot.task_kind != TaskKind::GRAPH, "managed WSE SRAM cannot be captured or replayed");
        const auto launch = records.ordinary.find(i);
        require(
            !payload.tensor_count || launch != records.ordinary.end(), "untracked Tensor arguments in managed WSE graph"
        );
        if (payload.fanin_count) fanins[i].assign(payload.fanin_data(), payload.fanin_data() + payload.fanin_count);
        for (const auto pred : fanins[i])
            if (pred < 0 || pred >= i)
                throw std::invalid_argument(
                    "invalid WSE dependency from task " + std::to_string(pred) + " to task " + std::to_string(i)
                );
    }
    std::vector<uint32_t> seen(count, UINT32_MAX);
    for (auto [before, after, begin, end] : order_checks_) {
        const auto tag = static_cast<uint32_t>(after);
        if (seen[after] != tag) mark_ancestors(fanins, after, 0, seen, tag);
        if (seen[before] != tag)
            throw std::invalid_argument(
                "unordered overlapping WSE accesses by tasks " + std::to_string(before) + " and " +
                std::to_string(after) + " at [" + std::to_string(begin) + "," + std::to_string(end) + ")"
            );
    }
    bind_counters(records);
    for (const auto &[core, pool] : pools_) {
        const auto counters = pool.counters.count;
        require(SimCounterBindings::bytes(counters) <= pool.bytes, "WSE DMA counter pool exhausted");
        records.pools.push_back({core, pool.base, pool.bytes, counters, pool.counters.capacity});
    }
    records.layout.roots = std::move(roots_);
}

bool AutoSram::Layout::place(
    SharedMemoryHeader &sm, WseLaunchRecords &records, const std::vector<CalendarTask> &tasks,
    const CoreCalendar &calendar
) {
    const SramOrder order(tasks, calendar, records);
    const bool retry = !records.local_order.empty();
    std::string conflict;
    order.for_each_round_conflict(records, [&](uint32_t task, uint32_t block, const WseTensorNotify &n) {
        if (!retry) order_round(records, tasks, task, block, n);
        if (conflict.empty()) {
            // A capacity retry on another Core can change the path to this writer.
            conflict = "open WSE Tensor round: reader task=" + std::to_string(task) +
                       " block=" + std::to_string(block) + " may overlap writer task=" + std::to_string(n.producer) +
                       " block=" + std::to_string(n.block);
        }
    });
    std::set<uint32_t> round_cores;
    if (!retry) {
        auto &edges = records.local_order;
        std::sort(edges.begin(), edges.end());
        edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
        for (const auto &edge : edges)
            round_cores.insert(tasks[edge.first].block_cores.front());
    }
    records.storage.clear();
    std::map<uint32_t, std::vector<uint64_t>> roots_by_core;
    for (auto &[key, root] : roots) {
        if (root.users.empty()) continue;
        roots_by_core[root.core].push_back(key);
    }
    Fanins task_fanins;
    for (const auto &pool : records.pools) {
        const auto core = pool.core;
        const auto counter_bytes = SimCounterBindings::bytes(pool.counter_count);
        const bool order_reuse = round_cores.count(core);
        std::set<uint32_t> first_writes, last_reads;
        std::vector<HeapBuffer> buffers;
        const auto &keys = roots_by_core[core];
        buffers.reserve(keys.size());
        uint64_t raw = 0;
        for (const auto key : keys) {
            auto &root = roots.at(key);
            auto &buf = buffers.emplace_back();
            buf.vsize = root.bytes;
            place_virtual(buf, raw);
            // The write may begin as soon as its Block starts. When every
            // part has a Ready reader, their finishes cover the end of the
            // write even if the producer continues computing. Earlier rounds
            // already require consumption of every part in track_delivery.
            const bool covered = root.mode == DepMode::DATA_DRIVEN &&
                                 std::all_of(root.deliveries.begin(), root.deliveries.end(), [](const auto &part) {
                                     return part.last_consumer != UINT32_MAX;
                                 });
            for (const auto &use : root.users) {
                const auto &ids = order.blocks[use.task];
                use.for_blocks(ids.size(), [&](uint32_t b) {
                    if (use.write && tasks[use.task].block_cores[b] != core) root.landing = true;
                    buf.users.push_back(covered && use.write && !use.read ? ids[b] - 1 : ids[b]);
                });
            }
            std::sort(buf.users.begin(), buf.users.end());
            root.first = buf.users.front();
            root.last = buf.users.back();
            if (order_reuse && root.mode == DepMode::AUTO) {
                const auto &first = root.users.front();
                const auto &last = root.users.back();
                if (first.write && order.blocks[first.task].front() == root.first) first_writes.insert(first.task);
                if (last.read && !last.write && order.blocks[last.task].front() == root.last)
                    last_reads.insert(last.task);
            }
        }
        if (buffers.empty()) continue;
        const auto capacity = pool.bytes - counter_bytes;
        const auto fanins = project_accesses(buffers, order.fanins);
        uint64_t peak = UINT64_MAX;
        auto pack = [&](std::vector<HeapBuffer> &candidate, const Fanins &graph, HeapPlacementStrategy strategy) {
            uint64_t bytes = 0;
            require(
                simpler::hbg::pack_graph_heap(
                    candidate, graph, std::vector<uint8_t>(graph.size()), bytes,
                    simpler::hbg::kDefaultHeapPlannerMaxConflictChecks, true, strategy
                ),
                "invalid WSE lifetime graph"
            );
            if (bytes >= peak) return;
            peak = bytes;
            for (size_t i = 0; i < keys.size(); ++i)
                roots.at(keys[i]).offset = candidate[i].new_offset;
        };
        pack(buffers, fanins, HeapPlacementStrategy::CONFLICT_SEARCH);
        // Whole-Task completion orders every Block in the successor. Its layout
        // stays valid on any calendar. A partial search can miss that layout.
        if (keys.size() > simpler::hbg::kHeapConflictSearchWidth) {
            if (task_fanins.empty())
                for (const auto &task : tasks)
                    task_fanins.emplace_back(task.waits.begin(), task.waits.end());
            auto whole = buffers;
            for (size_t i = 0; i < keys.size(); ++i) {
                auto &buf = whole[i];
                buf.users.clear();
                for (const auto &use : roots.at(keys[i]).users)
                    buf.users.push_back(use.task);
            }
            const auto projected = project_accesses(whole, task_fanins);
            pack(whole, projected, HeapPlacementStrategy::GREEDY);
        }
        if (peak > capacity && order_by_first_use(buffers))
            pack(buffers, fanins, HeapPlacementStrategy::CONFLICT_SEARCH);
        if (peak > capacity && !retry && order_core(records, tasks, core)) continue;
        // During a round retry, a delayed final read can release an AUTO
        // slot before the adjacent first write. Only swap independent rows.
        if (!last_reads.empty() && !first_writes.empty()) {
            for (auto i = calendar.indices[core] + 1; i < calendar.indices[core + 1]; ++i) {
                const auto write = calendar.rows[i - 1].task;
                const auto read = calendar.rows[i].task;
                if (read >= write || !last_reads.count(read) || !first_writes.count(write) || first_writes.count(read))
                    continue;
                if (tasks[read].uses_group || tasks[write].uses_group || order.blocks[read].size() != 1 ||
                    order.blocks[write].size() != 1)
                    continue;
                records.local_order.emplace_back(read, write);
            }
        }
        if (peak > capacity) {
            std::string live;
            for (auto key : keys) {
                const auto &root = roots.at(key);
                live += " id=" + std::to_string((key - logical_base) / PACKED_OUTPUT_ALIGN) +
                        " bytes=" + std::to_string(root.bytes) + " tasks=" + std::to_string(root.users.front().task) +
                        ".." + std::to_string(root.users.back().task);
            }
            const auto bound = payload_lower_bound(buffers);
            throw std::length_error(
                "WSE SRAM exhausted Core " + std::to_string(core) + " available=" + std::to_string(capacity) +
                " peak=" + std::to_string(peak) + " alignment=" + std::to_string(PACKED_OUTPUT_ALIGN) +
                " lower_bound=" + std::to_string(bound) +
                (bound > capacity ? " reason=capacity" : " reason=no-fitting-layout") + live
            );
        }
        for (size_t i = 0; i < keys.size(); ++i) {
            auto &root = roots.at(keys[i]);
            auto &buf = buffers[i];
            root.address = pool.base + root.offset;
            records.storage.push_back(
                {uint32_t((keys[i] - logical_base) / PACKED_OUTPUT_ALIGN), core, root.address, root.bytes, root.offset,
                 buf.aligned_size, peak, root.users.front().task, root.users.back().task, uint32_t(root.first),
                 uint32_t(root.last), root.version, root.landing}
            );
        }
    }
    if (!retry && !records.local_order.empty()) return false;
    if (!conflict.empty()) throw std::invalid_argument(conflict);
    auto bind_view = [&](View &v) {
        auto it = roots.find(v.buffer.addr);
        if (it != roots.end()) {
            require(it->second.address, "unresolved WSE logical SRAM reference");
            v.buffer.addr = it->second.address;
        }
    };
    for (auto &[id, launch] : records.ordinary) {
        auto &payload = sm.tasks.storage_at(id).payload;
        for (int i = 0; i < payload.tensor_count; ++i)
            bind_view(payload.tensor_data()[i]);
        for (auto &block : launch.blocks)
            for (auto &v : block.tensors)
                bind_view(v);
    }
    roots.clear();
    return true;
}
}  // namespace wse
