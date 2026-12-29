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
#include "release_order.h"
#include <algorithm>
#include <array>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include "host_build_graph/host/heap_planner.h"
#include "submission.h"
#include "sram_access.h"
#include "hardware_defaults.h"
#include "sim_counter_bindings.h"

namespace wse {
namespace {
using View = simpler::hbg::Tensor;
constexpr uint64_t logical_base = HEAP_VIRTUAL_BASE + MAX_HEAP_CAPACITY;

void require(bool condition, const char *reason) {
    if (!condition) throw std::invalid_argument(reason);
}

// The common packer computes completion ancestry. For a sparse Core, project
// the DAG onto the tasks using its roots. A bit represents the last local
// user along a path, including paths crossing other Cores. The packer takes
// the transitive closure of these edges and keeps the original user order.
bool pack_core_heap(
    std::vector<simpler::hbg::HeapBuffer> &buffers, const std::vector<std::vector<int32_t>> &fanins,
    const std::vector<uint8_t> &early, uint64_t &peak
) {
    std::vector<int32_t> users;
    for (const auto &buf : buffers)
        users.insert(users.end(), buf.users.begin(), buf.users.end());
    std::sort(users.begin(), users.end());
    users.erase(std::unique(users.begin(), users.end()), users.end());
    if (users.size() > std::numeric_limits<uint64_t>::digits || users.size() == fanins.size())
        return simpler::hbg::pack_graph_heap(buffers, fanins, early, peak);

    std::vector<std::vector<int32_t>> projected(users.size());
    std::vector<uint64_t> last(users.back() + 1);
    size_t next = 0;
    for (int32_t task = 0; task <= users.back(); ++task) {
        uint64_t mask = 0;
        for (auto pred : fanins[task])
            mask |= last[pred];
        if (task != users[next]) {
            last[task] = mask;
            continue;
        }
        for (; mask; mask &= mask - 1)
            projected[next].push_back(__builtin_ctzll(mask));
        last[task] = uint64_t{1} << next++;
    }
    for (auto &buf : buffers)
        for (auto &id : buf.users)
            id = static_cast<int32_t>(std::lower_bound(users.begin(), users.end(), id) - users.begin());
    const auto ok = simpler::hbg::pack_graph_heap(buffers, projected, std::vector<uint8_t>(users.size()), peak);
    for (auto &buf : buffers)
        for (auto &id : buf.users)
            id = users[id];
    return ok;
}

SramView span(const View &v) {
    SramView region;
    require(v.is_device_memory() && tensor_span(v, region.address, region.bytes), "invalid WSE SRAM view");
    return region;
}

uint64_t offset(const View &v) { return v.start_offset * get_element_size(v.dtype); }

uint64_t address(const View &v) { return v.buffer.addr + offset(v); }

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

SramView AutoSram::resolve(const View &v) const {
    const auto [start, bytes, owner] = span(v);
    const auto root = roots_.find(v.buffer.addr);
    if (root != roots_.end()) {
        require(v.buffer.size == root->second.bytes, "changed logical WSE SRAM extent");
        return {start, bytes, root->second.core};
    }
    require(
        v.buffer.addr < HEAP_VIRTUAL_BASE && v.buffer.size <= HEAP_VIRTUAL_BASE - v.buffer.addr, "unbound WSE SRAM root"
    );
    for (const auto &window : windows_) {
        if (window.device_id == device_ && start >= window.base && bytes <= window.bytes &&
            start - window.base <= window.bytes - bytes)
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
        const auto [base, bytes, core] = resolve(view);
        require(
            view.buffer.addr < HEAP_VIRTUAL_BASE && !(base % CHIP_ALIGN_SIZE) && !(bytes % alignof(uint32_t)),
            "WSE SRAM pool must be an aligned contiguous byte view"
        );
        require(core < DEFAULT_CORES, "missing WSE Core counter configuration");
        const auto capacity = static_cast<uint32_t>(DEFAULT_NOTIFY_COUNTERS[core]);
        require(
            pools_.emplace(core, Pool{base, bytes, {core, capacity, {}}}).second, "duplicate WSE SRAM pool for Core"
        );
    }
}

WseCounterRef AutoSram::CoreCounters::allocate() {
    if (generations.size() >= capacity)
        throw std::length_error(
            "WSE notification counters exhausted on Core " + std::to_string(core) +
            " capacity=" + std::to_string(capacity)
        );
    const auto id = static_cast<uint32_t>(generations.size());
    generations.push_back(0);
    return {core, id};
}

void AutoSram::CoreCounters::advance(WseCounterRef counter, uint32_t generation) {
    require(
        counter.core == core && counter.id < generations.size() && generations[counter.id] == generation,
        "stale WSE notification predecessor"
    );
    ++generations[counter.id];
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

std::pair<uint32_t, WseCommPlan>
AutoSram::communication(const CoreTaskArgs &args, const WseCommSpec &spec, const WseLaunchRecords &records) {
    require(
        !args.has_error() && args.tensor_count() == 2 && !args.scalar_count() && args.tag(0) == TensorArgType::INPUT &&
            args.tag(1) == TensorArgType::OUTPUT_EXISTING && args.launch_spec.block_num() == 1 &&
            !args.launch_spec.require_sync_start() && args.predicate().op == PredicateOp::NONE &&
            !args.allow_early_resolve() && spec.pe < WSE_PE_PER_CORE,
        "WSE communication requires one unconditional source and one destination view"
    );
    require(active(), "bind WSE SRAM pools before submitting communication");
    const auto &s = args.tensor(0).ref();
    const auto &d = args.tensor(1).ref();
    const auto [a, src_bytes, src] = resolve(s);
    const auto [b, dst_bytes, dst] = resolve(d);
    require(!s.manual_dep && !d.manual_dep, "WSE communication needs tracked operands");
    auto width = spec.row_bytes;
    if (!width) {
        require(
            spec.rows == 1 && s.is_contiguous && d.is_contiguous && src_bytes == dst_bytes,
            "implicit WSE copy requires equal contiguous views"
        );
        width = src_bytes;
    }
    require(spec.rows && spec.rows <= UINT32_MAX / width, "WSE communication byte count exceeds counter");
    auto pitch = [&](const View &view, uint64_t bytes, uint64_t step) {
        if (!step) step = width;
        require(
            step >= width && bytes >= width && spec.rows - 1 <= (bytes - width) / step,
            "invalid WSE DMA stride or extent"
        );
        if (!view.is_contiguous)
            require(
                view.ndims == 2 && view.strides[1] == 1 && spec.rows == view.shapes[0] &&
                    width == uint64_t(view.shapes[1]) * get_element_size(view.dtype) &&
                    step == uint64_t(view.strides[0]) * get_element_size(view.dtype),
                "WSE DMA geometry differs from strided view"
            );
        return step;
    };
    DmaTransfer t{0, 0, spec.rows, width, pitch(s, src_bytes, spec.src_pitch), pitch(d, dst_bytes, spec.dst_pitch), 0};
    const bool same_storage =
        s.buffer.addr == d.buffer.addr || (s.buffer.addr < HEAP_VIRTUAL_BASE && d.buffer.addr < HEAP_VIRTUAL_BASE);
    auto kind = WseCommKind::LOCAL_COPY;
    uint32_t target = 0, generation = 0, previous = UINT32_MAX;
    require(src != dst || !spec.previous_round.is_valid(), "local transfers have no notification round");
    if (src != dst) {
        kind = WseCommKind::WRITE_WITH_NOTIFY;
        require(pools_.count(dst), "missing WSE DMA destination counter pool");
        target = static_cast<uint32_t>(spec.rows * width);
        if (spec.previous_round.is_valid()) {
            require(spec.previous_round.is_global(), "WSE notification round belongs to another graph");
            previous = spec.previous_round.local_id();
            auto prior = records.ordinary.find(previous);
            require(
                prior != records.ordinary.end() && prior->second.comm.kind == WseCommKind::WRITE_WITH_NOTIFY,
                "missing WSE notification predecessor"
            );
            const auto &old = prior->second.comm;
            const auto &slot = prior->second.blocks.front().tensors[1];
            require(
                old.dst_core == dst && slot.buffer.addr == d.buffer.addr && offset(slot) == offset(d) &&
                    t.rows == old.transfer.rows && t.row_bytes == old.transfer.row_bytes &&
                    t.dst_stride_bytes == old.transfer.dst_stride_bytes,
                "WSE notification slot changed between rounds"
            );
            require(old.target <= UINT32_MAX - target, "WSE cumulative notification threshold overflow");
            target += old.target;
            generation = old.generation + 1;
        }
    } else if (same_storage) {
        if (a == b && (t.rows == 1 || t.src_stride_bytes == t.dst_stride_bytes) && s.version == d.version)
            kind = WseCommKind::ALIAS;
        else require(!local_copy_overlaps(a, b, t), "WSE local copy overlaps its source");
    }
    require(
        spec.method == WseCommMethod::AUTO ||
            (spec.method == WseCommMethod::LOCAL_COPY && kind == WseCommKind::LOCAL_COPY) ||
            (spec.method == WseCommMethod::WRITE_WITH_NOTIFY && kind == WseCommKind::WRITE_WITH_NOTIFY),
        "WSE communication method conflicts with placement"
    );
    return {src, {kind, dst, t, target, generation, previous}};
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
        require(it == parts.end() || it->begin >= op.end, "overlapping data-driven WSE outputs");
        require(records.notifications.size() < UINT32_MAX, "too many WSE Tensor notifications");
        const auto index = static_cast<uint32_t>(records.notifications.size());
        records.notifications.push_back(
            {task, static_cast<uint32_t>(op.block), slot, {root.core}, static_cast<uint32_t>(op.end - op.begin)}
        );
        parts.insert(it, Delivery{op.begin, op.end, index});
        return;
    }
    // Blocks are submitted in order. Repeated slots and strided runs within a Block share a wait.
    const auto block = static_cast<uint32_t>(op.block);
    for (auto cursor = op.begin; cursor < op.end; ++it) {
        require(it != parts.end() && it->begin <= cursor, "unwritten data-driven WSE Tensor range");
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
    const CoreTaskArgs &args, const WseCommPlan &comm, int32_t task, uint32_t block_id, bool sync_start,
    std::vector<TaskId> &deps, WseLaunchRecords &records
) {
    const bool transfer = comm.kind != WseCommKind::NONE;
    if (transfer && comm.generation) deps.push_back(TaskId::make_global(comm.previous));
    for (int32_t i = 0; i < args.tensor_count(); ++i) {
        const auto &v = args.tensor(i).ref();
        const auto dir = args.tag(i);
        // Alias publishes a new readiness point at the same address, including its control edges.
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
                        dir == TensorArgType::OUTPUT_EXISTING && !transfer && block_id != WseTensorWait::ALL_BLOCKS,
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
                    untracked_.push_back(op);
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
            const bool alias = comm.kind == WseCommKind::ALIAS;
            const bool initialized = !managed && external_input(start + pos, size, write && !alias);
            Access op{start + pos, start + pos + size, task, v.version, write, false, block_id};
            if (comm.kind == WseCommKind::WRITE_WITH_NOTIFY && write && !comm.generation) {
                // previous_round already verified the exact destination and pitch.
                auto &runs = landing_runs_[managed ? v.buffer.addr : 0];
                const auto next = runs.lower_bound(op.begin);
                require(
                    (next == runs.end() || next->first >= op.end) &&
                        (next == runs.begin() || std::prev(next)->second <= op.begin),
                    "overlapping WSE DMA landing slots"
                );
                runs.emplace_hint(next, op.begin, op.end);
            }
            if (managed && root->second.mode == DepMode::DATA_DRIVEN) {
                // Synchronized readers require the union before any member starts. Writers still own distinct outputs.
                if (!write && sync_start) op.block = WseTensorWait::ALL_BLOCKS;
                track_delivery(root->second, op, i, records);
                return;
            }
            access(managed ? v.buffer.addr : 0, op, dir != TensorArgType::OUTPUT_EXISTING || alias, initialized, deps);
        };
        if (transfer) {
            const auto &t = comm.transfer;
            auto pitch = i == 0 ? t.src_stride_bytes : t.dst_stride_bytes;
            if (pitch == t.row_bytes) emit(0, t.rows * t.row_bytes);
            else
                for (uint64_t row = 0; row < t.rows; ++row)
                    emit(row * pitch, t.row_bytes);
        } else ranges(v, emit);
    }
}

// Refine the partition once per reader. Outputs have the same final
// label exactly when every reader waits for both or neither.
void AutoSram::bind_counters(WseLaunchRecords &records, uint32_t tasks) {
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

    // Allocate once in submission order, after the last reader is known.
    // Explicit rounds alone can inherit a managed transfer's counter.
    std::map<std::pair<uint32_t, uint64_t>, uint32_t> group;
    uint32_t i = 0;
    for (uint32_t task = 0; task < tasks; ++task) {
        for (; i < outputs.size() && outputs[i].producer == task; ++i) {
            auto &out = outputs[i];
            auto &counters = pools_.at(out.counter.core).counters;
            out.leader = i;
            out.target = out.bytes;
            if (labels[i]) {
                auto [it, added] = group.emplace(std::make_pair(out.counter.core, labels[i]), i);
                auto &first = outputs[it->second];
                if (!added && out.bytes <= UINT32_MAX - first.target) {
                    first.target += out.bytes;
                    out.leader = it->second;
                    out.counter = first.counter;
                    continue;
                }
                it->second = i;
            }
            out.counter = counters.allocate();
        }
        const auto it = records.ordinary.find(task);
        if (it == records.ordinary.end()) continue;
        auto &comm = it->second.comm;
        if (comm.kind != WseCommKind::WRITE_WITH_NOTIFY) continue;
        auto &counters = pools_.at(comm.dst_core).counters;
        if (comm.generation) {
            const auto &old = records.ordinary.at(comm.previous).comm;
            counters.advance(old.counter(), old.generation);
            comm.counter_id = old.counter_id;
        } else comm.counter_id = counters.allocate().id;
    }
}

void AutoSram::handoff(uint64_t old, const Root &next, WseLaunchRecords &records) const {
    const auto storage = static_cast<uint32_t>((old - logical_base) / PACKED_OUTPUT_ALIGN);
    auto append = [&](const Use &use, bool wait) {
        if (use.block == WseTensorWait::ALL_BLOCKS) {
            const auto count = records.ordinary.at(use.task).blocks.size();
            for (uint32_t b = 0; b < count; ++b)
                records.releases.push_back({storage, use.task, b, wait});
        } else records.releases.push_back({storage, use.task, use.block, wait});
    };
    for (const auto &use : roots_.at(old).users)
        append(use, false);
    for (const auto &use : next.users)
        if (use.write) append(use, true);
}

// The Host unrolls the output ring. Only a local kernel output with
// exactly one managed send and no other readers can recycle on that send.
// Leave the ordinary layout intact if a separate ring cannot fit.
void AutoSram::plan_output_ring(
    const std::vector<uint64_t> &keys, WseLaunchRecords &records, uint64_t capacity, uint64_t &peak
) {
    std::vector<uint64_t> outputs;
    uint64_t prefix = 0, width = 0;
    for (auto key : keys) {
        const auto &root = roots_.at(key);
        const auto &first = root.users.front();
        const auto &last = root.users.back();
        const auto bytes = CHIP_ALIGN_UP(root.bytes, CHIP_ALIGN_SIZE);
        const auto &writer = records.ordinary.at(first.task);
        if (!root.landing && root.users.size() == 2 && first.write && !last.write &&
            writer.comm.kind == WseCommKind::NONE && writer.blocks.size() == 1 &&
            records.ordinary.at(last.task).comm.kind == WseCommKind::WRITE_WITH_NOTIFY) {
            outputs.push_back(key);
            width = std::max(width, bytes);
        } else prefix = std::max(prefix, root.offset + bytes);
    }
    if (outputs.size() < 2) return;
    const auto start = CHIP_ALIGN_UP(prefix, PACKED_OUTPUT_ALIGN);
    const auto limit = std::min(peak, capacity);
    if (start >= limit || width > limit - start) return;
    const auto stride = CHIP_ALIGN_UP(width, PACKED_OUTPUT_ALIGN);
    const auto slots = 1 + (limit - start - width) / stride;
    std::stable_sort(outputs.begin(), outputs.end(), [&](auto a, auto b) {
        return roots_.at(a).users.front().task < roots_.at(b).users.front().task;
    });

    // Keep enough positions to avoid a wrap before an earlier send can
    // even be submitted. Allow two outstanding sends when the pool permits.
    size_t head = 0, depth = 1;
    for (size_t i = 0; i < outputs.size(); ++i) {
        const auto first = roots_.at(outputs[i]).users.front().task;
        while (head < i && roots_.at(outputs[head]).users.back().task < first)
            ++head;
        depth = std::max(depth, i + 1 - head);
    }
    if (depth > slots) return;
    depth = std::max<size_t>(depth, std::min<uint64_t>(slots, DmaSlotsPerPe));
    peak = start + (depth - 1) * stride + width;
    for (size_t i = 0; i < outputs.size(); ++i) {
        auto &root = roots_.at(outputs[i]);
        root.ring_slot = i % depth;
        root.offset = start + root.ring_slot * stride;
        if (i < depth) continue;
        const auto old = outputs[i - depth];
        const auto send = roots_.at(old).users.back().task;
        records.ordinary.at(send).comm.reclaim_before = root.users.front().task;
        handoff(old, root, records);
    }
}

// Only a later Task may acquire a slot. Each generation keeps the whole
// slot until every Block using any of its views has retired.
void AutoSram::plan_releases(
    const std::vector<uint64_t> &keys, WseLaunchRecords &records, uint64_t capacity, uint64_t &peak
) {
    struct Slot {
        uint64_t offset, size, key;
    };
    std::vector<uint64_t> order = keys;
    std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) {
        return roots_.at(a).users.front().task < roots_.at(b).users.front().task;
    });
    std::multimap<uint32_t, Slot> live;
    std::multimap<uint64_t, Slot> available;
    uint64_t span = 0;
    for (const auto key : order) {
        auto &root = roots_.at(key);
        const auto first = root.users.front().task;
        while (!live.empty() && live.begin()->first < first) {
            auto slot = live.begin()->second;
            available.emplace(slot.size, slot);
            live.erase(live.begin());
        }
        const uint64_t size = CHIP_ALIGN_UP(root.bytes, CHIP_ALIGN_SIZE);
        auto it = root.landing ? available.end() : available.lower_bound(size);
        Slot slot{};
        if (it == available.end()) {
            // A later generation can also use the padding up to the next aligned start.
            const auto start = CHIP_ALIGN_UP(span, PACKED_OUTPUT_ALIGN);
            if (start > capacity || size > capacity - start) return;
            slot = {start, std::min<uint64_t>(CHIP_ALIGN_UP(size, PACKED_OUTPUT_ALIGN), capacity - start), key};
        } else {
            slot = it->second;
            available.erase(it);
            handoff(slot.key, root, records);
            slot.key = key;
        }
        span = std::max(span, slot.offset + size);
        root.offset = slot.offset;
        if (!root.landing) live.emplace(root.users.back().task, slot);
    }
    peak = span;
}

void AutoSram::finalize(OrchestratorState &orch, WseLaunchRecords &records, int32_t count) {
    std::vector<std::vector<int32_t>> fanins(count);
    std::vector<bool> seen_groups(records.groups.size());
    bool shared_group = false;
    for (int32_t i = 0; i < count; ++i) {
        auto &storage = orch.sm_header->tasks.storage_at(i);
        auto &payload = storage.payload;
        require(storage.slot.task_kind != TaskKind::GRAPH, "managed WSE SRAM cannot be captured or replayed");
        const auto launch = records.ordinary.find(i);
        require(
            !payload.tensor_count || launch != records.ordinary.end(), "untracked Tensor arguments in managed WSE graph"
        );
        if (launch != records.ordinary.end()) {
            for (auto group : launch->second.groups) {
                shared_group |= seen_groups[group];
                seen_groups[group] = true;
            }
        }
        if (payload.fanin_count) fanins[i].assign(payload.fanin_data(), payload.fanin_data() + payload.fanin_count);
        for (const auto pred : fanins[i])
            if (pred < 0 || pred >= i)
                throw std::invalid_argument(
                    "invalid WSE dependency from task " + std::to_string(pred) + " to task " + std::to_string(i)
                );
    }
    // Private kernel operands are legal, but they cannot hide reads or
    // writes of a range for which the scheduler owns the DMA lifetime.
    for (const auto &raw : untracked_) {
        for (const auto &op : history_[0]) {
            if (op.end <= raw.begin || op.begin >= raw.end ||
                records.ordinary.at(op.task).comm.kind == WseCommKind::NONE)
                continue;
            throw std::invalid_argument(
                "untracked operand in task " + std::to_string(raw.task) + " aliases DMA task " +
                std::to_string(op.task) + " at [" + std::to_string(std::max(raw.begin, op.begin)) + "," +
                std::to_string(std::min(raw.end, op.end)) + ")"
            );
        }
    }
    std::vector<int32_t> seen(count, -1);
    for (auto [before, after, begin, end] : order_checks_) {
        if (seen[before] == after) continue;
        std::vector<int32_t> pending{after};
        while (!pending.empty()) {
            const auto node = pending.back();
            pending.pop_back();
            for (const auto pred : fanins[node]) {
                if (seen[pred] != after) {
                    seen[pred] = after;
                    pending.push_back(pred);
                }
            }
        }
        if (seen[before] != after)
            throw std::invalid_argument(
                "unordered overlapping WSE accesses by tasks " + std::to_string(before) + " and " +
                std::to_string(after) + " at [" + std::to_string(begin) + "," + std::to_string(end) + ")"
            );
    }
    bind_counters(records, count);
    std::vector<uint8_t> early(count, 0);
    std::map<uint32_t, std::vector<uint64_t>> roots_by_core;
    for (auto &[key, root] : roots_) {
        if (root.users.empty()) continue;
        // The whole allocation owns its landing space for this launch, including
        // gaps between views. A remote kernel output can use DMA even in AUTO.
        root.landing = root.mode == DepMode::DATA_DRIVEN;
        for (const auto &use : root.users) {
            if (root.landing) break;
            if (!use.write) continue;
            const auto &blocks = records.ordinary.at(use.task).blocks;
            if (use.block == WseTensorWait::ALL_BLOCKS) {
                root.landing = std::any_of(blocks.begin(), blocks.end(), [&](const auto &b) {
                    return b.plan.core_id != root.core;
                });
            } else root.landing = blocks.at(use.block).plan.core_id != root.core;
        }
        roots_by_core[root.core].push_back(key);
    }
    // A transfer remains a user of both ranges through destination visibility.
    // WSEsim has finished reading the source by the time it publishes the last byte.
    for (const auto &[core, pool] : pools_) {
        const auto counter_count = static_cast<uint32_t>(pool.counters.generations.size());
        const auto counter_bytes = SimCounterBindings::bytes(counter_count);
        require(counter_bytes <= pool.bytes, "WSE DMA counter pool exhausted");
        records.pools.push_back({core, pool.base, pool.bytes, counter_count, pool.counters.capacity});
        std::vector<simpler::hbg::HeapBuffer> buffers;
        const auto &keys = roots_by_core[core];
        buffers.reserve(keys.size());
        uint64_t raw = 0;
        for (const auto key : keys) {
            const auto &root = roots_.at(key);
            auto &buf = buffers.emplace_back();
            buf.vaddr = raw;
            buf.vsize = root.bytes;
            buf.pinned = root.landing;
            for (const auto &use : root.users)
                if (buf.users.empty() || buf.users.back() != int32_t(use.task)) buf.users.push_back(use.task);
            raw += CHIP_ALIGN_UP(root.bytes, PACKED_OUTPUT_ALIGN);
        }
        if (buffers.empty()) continue;
        uint64_t peak = 0;
        if (buffers.size() == 1) {
            // Fanins were checked above. A single live root has no reuse decisions
            // and needs no whole-graph ancestor table for this Core.
            auto &only = buffers.front();
            only.new_offset = 0;
            only.aligned_size = CHIP_ALIGN_UP(only.vsize, CHIP_ALIGN_SIZE);
            peak = only.aligned_size;
        } else if (!pack_core_heap(buffers, fanins, early, peak)) {
            throw std::invalid_argument("invalid WSE lifetime graph");
        }
        for (size_t i = 0; i < keys.size(); ++i)
            roots_.at(keys[i]).offset = buffers[i].new_offset;
        // A ring wrap can order a barrier member after a send waiting for its peer.
        // Keep a fitting Task layout when a Group is bound by multiple Tasks.
        const auto capacity = pool.bytes - counter_bytes;
        if (!shared_group || peak > capacity) plan_output_ring(keys, records, capacity, peak);
        if (peak > capacity && !records.tensor_waits.empty()) plan_releases(keys, records, capacity, peak);
        if (peak > capacity) {
            std::string live;
            for (auto key : keys) {
                const auto &root = roots_.at(key);
                live += " id=" + std::to_string((key - logical_base) / PACKED_OUTPUT_ALIGN) +
                        " bytes=" + std::to_string(root.bytes) + " tasks=" + std::to_string(root.users.front().task) +
                        ".." + std::to_string(root.users.back().task);
            }
            throw std::length_error(
                "WSE SRAM exhausted Core " + std::to_string(core) +
                " available=" + std::to_string(pool.bytes - counter_bytes) + " peak=" + std::to_string(peak) +
                " alignment=" + std::to_string(PACKED_OUTPUT_ALIGN) + live
            );
        }
        for (size_t i = 0; i < keys.size(); ++i) {
            auto &root = roots_.at(keys[i]);
            auto &buf = buffers[i];
            root.address = pool.base + root.offset;
            records.storage.push_back(
                {uint32_t((keys[i] - logical_base) / PACKED_OUTPUT_ALIGN), core, root.address, root.bytes, root.offset,
                 buf.aligned_size, peak, root.users.front().task, root.users.back().task, root.version, root.landing,
                 root.ring_slot}
            );
        }
    }
    // DMA retirement protects every reused allocation, including handoffs
    // whose data and completion waits already establish the required order.
    for (const auto &use : records.releases) {
        if (use.wait) continue;
        auto &launch = records.ordinary.at(use.task);
        if (launch.comm.reclaim_before == UINT32_MAX) launch.blocks.at(use.block).plan.guard_dma = 1;
    }
    prune_releases(fanins, records.notifications, records.tensor_waits, records.releases);

    auto bind_view = [&](View &v) {
        auto it = roots_.find(v.buffer.addr);
        if (it != roots_.end()) {
            require(it->second.address, "unresolved WSE logical SRAM reference");
            v.buffer.addr = it->second.address;
        }
    };
    for (auto &[id, launch] : records.ordinary) {
        auto &payload = orch.sm_header->tasks.storage_at(id).payload;
        for (int i = 0; i < payload.tensor_count; ++i)
            bind_view(payload.tensor_data()[i]);
        for (auto &block : launch.blocks)
            for (auto &v : block.tensors)
                bind_view(v);
        if (launch.comm.kind != WseCommKind::NONE) {
            const auto &views = launch.blocks.front().tensors;
            auto &t = launch.comm.transfer;
            t.src = address(views[0]);
            t.dst = address(views[1]);
        }
    }
}
}  // namespace wse
