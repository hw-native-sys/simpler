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
#include "launch.h"
#include "calendar_sync.h"
#include "communication.h"
#include "wse/host/barrier.h"
#include <chrono>
#include "sram_layout.h"
#include <algorithm>
#include <map>
#include <functional>
#include <array>
#include <cstring>
#include <new>
#include <string>
#include "cpu_sim_context.h"
#include "host/raii_scope_guard.h"
#include "host_build_graph/submit_types.h"
#include "scheduler/scheduler_graph_binding.h"

#include <atomic>
#include <cstdio>
#include <time.h>
#include <condition_variable>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace {
class ImageBuilder {
public:
    explicit ImageBuilder(const wse::SramRegion *regions, uint32_t count) :
        regions_(regions, regions + count) {
        for (const auto &r : regions_)
            cursor_.push_back(r.reserve);
    }
    template <class T>
    uint64_t allocate(uint32_t core, uint64_t count, WseSectionKind kind) {
        const auto &r = regions_.at(core);
        if (count > SIZE_MAX / sizeof(T)) throw std::invalid_argument("WSE SRAM layout multiplication overflow");
        const uint64_t bytes = count * sizeof(T);
        if (!bytes) return 0;
        if (bytes > cursor_[core]) exhausted(core, bytes, kind);
        const auto offset = (cursor_[core] - bytes) & ~(uint64_t{alignof(T)} - 1);
        cursor_[core] = offset;
        sections.push_back({r.runtime_base + offset, bytes, core, kind});
        auto *objects = reinterpret_cast<T *>(r.runtime_base + offset);
        for (uint64_t i = 0; i < count; ++i)
            new (objects + i) T{};
        return r.runtime_base - r.base + offset;
    }
    template <class T>
    T *at(uint32_t core, uint64_t offset) {
        return reinterpret_cast<T *>(regions_[core].base + offset);
    }
    template <class T>
    T *objects(uint32_t core, uint64_t count, WseSectionKind kind) {
        return count ? at<T>(core, allocate<T>(core, count, kind)) : nullptr;
    }
    std::vector<WseMemorySection> sections;
    std::vector<uint64_t> usage() const {
        std::vector<uint64_t> result;
        result.reserve(regions_.size());
        for (size_t i = 0; i < regions_.size(); ++i)
            result.push_back(regions_[i].reserve - cursor_[i]);
        return result;
    }

private:
    [[noreturn]] void exhausted(uint32_t core, uint64_t required, WseSectionKind kind) const {
        throw std::runtime_error(
            "WSE Runtime SRAM capacity exhausted: core=" + std::to_string(core) + " section=" + wse_section_name(kind) +
            " required=" + std::to_string(required) + " available=" + std::to_string(cursor_[core]) +
            " reserve=" + std::to_string(regions_[core].reserve)
        );
    }
    std::vector<wse::SramRegion> regions_;
    std::vector<uint64_t> cursor_;
};

const std::byte *descriptor_region(
    const WseGraphDescriptor &descriptor, uint64_t offset, uint64_t count, uint64_t stride, uint64_t alignment
) {
    if (count == 0 && offset == 0) return nullptr;
    if (offset < sizeof(WseGraphDescriptor) || offset > descriptor.descriptor_bytes || offset % alignment ||
        count > (descriptor.descriptor_bytes - offset) / stride)
        throw std::invalid_argument("invalid WSE descriptor table");
    return reinterpret_cast<const std::byte *>(&descriptor) + offset;
}

template <class T>
const T *descriptor_table(const WseGraphDescriptor &descriptor, uint64_t offset, uint64_t count) {
    return reinterpret_cast<const T *>(descriptor_region(descriptor, offset, count, sizeof(T), alignof(T)));
}

// Temporary bind data only. No unbounded heap tables are used during dispatch.
struct ArrivalBinding {
    const WseCommPlan *remote = nullptr;
    wse::CommArrival *state = nullptr;
    uint64_t finish_tick = 0;
    uint32_t core = UINT32_MAX, bytes = 0, contributors = 0;
};
struct TaskCalendar {
    std::vector<uint32_t> row_by_block;
    std::vector<ArrivalBinding> arrivals;
    uint64_t first_tick = UINT64_MAX;
    uint64_t finish_tick = 0;
    uint32_t move_count = 0;
};

struct CounterUse {
    uint32_t task;
    const WseCommPlan *plan;
};

bool waits_for_round(
    const WseGraphDescriptor &d, const WseNodePlan &node, const WseBlockPlan &block, const WseCommPlan &move
) {
    const auto *waits = descriptor_table<uint32_t>(d, node.waits_offset, node.wait_count);
    for (uint32_t i = 0; i < node.wait_count; ++i)
        if (waits[i] == move.previous) return true;
    const auto contains = [&](const auto &owner) {
        const auto *refs = descriptor_table<WseWaitRef>(d, owner.wait_refs_offset, owner.wait_ref_count);
        for (uint32_t i = 0; i < owner.wait_ref_count; ++i)
            if (refs[i].task == move.previous &&
                (refs[i].arrival == UINT32_MAX || refs[i].arrival == move.previous_arrival))
                return true;
        return false;
    };
    return contains(node) || contains(block);
}

// A shared counter counts only remote payload bytes. Different conditions can
// use the same address only in distinct ordered rounds, including at sources
// whose other inputs would permit an early send.
void inspect_communication(
    const WseGraphDescriptor &d, const WseNodePlan &node, uint32_t ref, uint32_t cores,
    std::map<uint64_t, CounterUse> &counters, TaskCalendar &task
) {
    const auto *blocks = descriptor_table<WseBlockPlan>(d, node.block_plans_offset, node.blocks);
    uint64_t moves = 0;
    for (uint32_t b = 0; b < node.blocks; ++b) {
        const auto &block = blocks[b];
        if (block.thread_num != 1 || block.group_count || block.scalar_count || !block.move_count ||
            block.tensor_count != uint64_t{2} * block.move_count)
            throw std::invalid_argument("invalid WSE communication row");
        moves += block.move_count;
    }
    if (node.entry || node.has_predicate || node.group_count || !node.arrival_count || node.arrival_count > moves ||
        moves > UINT32_MAX || node.comm_index - 1 + moves > d.comm_count)
        throw std::invalid_argument("invalid WSE communication Task");
    task.move_count = moves;
    task.arrivals.resize(node.arrival_count);
    uint32_t index = 0;
    for (uint32_t b = 0; b < node.blocks; ++b) {
        const auto &block = blocks[b];
        for (uint32_t j = 0; j < block.move_count; ++j) {
            const auto &move = d.communication(node, index++);
            if (move.kind == WseCommKind::NONE || move.kind > WseCommKind::WRITE_WITH_NOTIFY ||
                move.dst_core >= cores || move.arrival >= node.arrival_count)
                throw std::invalid_argument("invalid WSE communication kind, Core or arrival");
            auto &arrival = task.arrivals[move.arrival];
            if (arrival.contributors && arrival.core != move.dst_core)
                throw std::invalid_argument("WSE communication arrival spans multiple destination Cores");
            ++arrival.contributors;
            arrival.core = move.dst_core;
            if (move.kind != WseCommKind::WRITE_WITH_NOTIFY) {
                if (move.target || move.generation || move.previous != UINT32_MAX)
                    throw std::invalid_argument("invalid WSE local notification round");
                continue;
            }
            if (!arrival.remote) arrival.remote = &move;
            const auto &first = *arrival.remote;
            const auto bytes = wse::write_notify_bytes(move.transfer);
            if (arrival.bytes > UINT32_MAX - bytes || move.transfer.notify_address != first.transfer.notify_address ||
                move.generation != first.generation || move.target != first.target || move.previous != first.previous ||
                move.previous_arrival != first.previous_arrival)
                throw std::invalid_argument("inconsistent WSE communication arrival or byte count overflow");
            arrival.bytes += bytes;
            if (move.generation && !waits_for_round(d, node, block, move))
                throw std::invalid_argument("unordered WSE notification rounds");
        }
    }
    for (const auto &arrival : task.arrivals) {
        if (!arrival.contributors) throw std::invalid_argument("empty WSE communication arrival");
        if (!arrival.remote) continue;
        const auto &move = *arrival.remote;
        const CounterUse current{ref, &move};
        auto [it, fresh] = counters.emplace(move.transfer.notify_address, current);
        if (fresh) {
            if (move.generation || move.previous != UINT32_MAX || move.target != arrival.bytes)
                throw std::invalid_argument("invalid WSE initial notification round");
        } else {
            const auto &last = *it->second.plan;
            if (it->second.task >= ref || move.previous != it->second.task || move.previous_arrival != last.arrival ||
                move.generation != uint64_t{last.generation} + 1 ||
                move.target != uint64_t{last.target} + arrival.bytes)
                throw std::invalid_argument("unordered WSE notification rounds");
            it->second = current;
        }
    }
}

// Validate descriptor Tensor pairs before projecting the Block into Core SRAM.
// Only the address pair, arrival link and transfer geometry survive admission.
struct CommBinder {
    wse::CommRanges ranges;
    uint32_t index = 0, next_segment = 0;

    template <class Validate>
    bool bind_moves(
        ImageBuilder &image, const WseGraphDescriptor &d, const WseNodePlan &node, const WseBlockPlan &block,
        TaskCalendar &task, uint32_t tick, wse::Work &work, const wse::SramRegion *storage, Validate validate_tensor
    ) {
        const uint32_t core = block.core_id;
        const auto *tensors = descriptor_table<Tensor>(d, block.tensors_offset, block.tensor_count);
        work.move_count = block.move_count;
        work.parameters_offset =
            image.allocate<wse::Communication>(core, block.move_count, WseSectionKind::COMMUNICATION);
        auto *out = image.at<wse::Communication>(core, work.parameters_offset);
        const auto *plans = &d.communication(node, index);
        const auto strided = std::any_of(plans, plans + block.move_count, [](const auto &move) {
            return move.transfer.rows > 1;
        });
        work.strides_offset =
            image.allocate<wse::CommStride>(core, strided ? block.move_count : 0, WseSectionKind::COMMUNICATION);
        const auto first_segment = next_segment;
        for (uint32_t i = 0; i < block.move_count; ++i) {
            const auto &move = plans[i];
            const auto &t = move.transfer;
            const auto *pair = tensors + i * 2;
            validate_tensor(pair[0]);
            validate_tensor(pair[1]);
            wse::validate_comm_row(move, core, storage, d.calendar_core_count, pair);
            if (task.move_count > 1) ranges.add_destination(move);
            auto &arrival = task.arrivals[move.arrival];
            arrival.finish_tick = std::max(arrival.finish_tick, uint64_t{tick} + 1);
            out[i] = {t.dst, t.src, arrival.state, static_cast<uint32_t>(t.row_bytes), next_segment};
            if (strided)
                image.at<wse::CommStride>(core, work.strides_offset)[i] = {
                    t.rows, t.src_stride_bytes, t.dst_stride_bytes
                };
            // The default WriteWithNotify segmenter emits exactly one descriptor per row.
            if (move.kind == WseCommKind::WRITE_WITH_NOTIFY) {
                if (t.rows > UINT32_MAX - next_segment)
                    throw std::invalid_argument("too many WSE communication segments");
                next_segment += static_cast<uint32_t>(t.rows);
            }
        }
        index += block.move_count;
        return next_segment != first_segment;
    }
};

// A logical Graph boundary has no Block placement of its own. Choose the closest
// explicitly placed neighbor in the dependency DAG (ties follow node ID). A
// component with no kernel has no device work or SRAM owner and settles at bind.
std::vector<uint32_t> task_owners(
    const WseGraphDescriptor &d, const WseNodePlan *plans, uint32_t count, uint32_t cores,
    std::vector<bool> &has_successor
) {
    std::vector<uint32_t> owners(count, UINT32_MAX), queue;
    std::vector<std::vector<uint32_t>> neighbors(count);
    for (uint32_t ref = 0; ref < count; ++ref) {
        const auto &plan = plans[ref];
        if (plan.host_done && (plan.wait_count || plan.wait_ref_count))
            throw std::invalid_argument("host-completed WSE task has waits");
        auto link = [&](uint32_t producer, uint32_t arrival) {
            if (producer >= ref || plans[producer].host_done ||
                (arrival != UINT32_MAX && arrival >= plans[producer].arrival_count))
                throw std::invalid_argument("invalid WSE calendar wait");
            if (arrival == UINT32_MAX) has_successor[producer] = true;
            if (wse::has_calendar_row(plan) && wse::has_calendar_row(plans[producer])) return;
            neighbors[ref].push_back(producer);
            neighbors[producer].push_back(ref);
        };
        auto link_refs = [&](const auto &owner) {
            const auto *refs = descriptor_table<WseWaitRef>(d, owner.wait_refs_offset, owner.wait_ref_count);
            for (uint32_t i = 0; i < owner.wait_ref_count; ++i)
                link(refs[i].task, refs[i].arrival);
        };
        const auto *waits = descriptor_table<uint32_t>(d, plan.waits_offset, plan.wait_count);
        for (uint32_t i = 0; i < plan.wait_count; ++i)
            link(waits[i], UINT32_MAX);
        link_refs(plan);
        if (wse::has_calendar_row(plan)) {
            const auto *blocks = descriptor_table<WseBlockPlan>(d, plan.block_plans_offset, plan.block_plan_count);
            if (blocks[0].core_id >= cores) throw std::invalid_argument("invalid WSE Block Core");
            owners[ref] = blocks[0].core_id;
            queue.push_back(ref);
            for (uint32_t b = 0; b < plan.block_plan_count; ++b) {
                if (!plan.comm_index && (blocks[b].move_count || blocks[b].wait_ref_count))
                    throw std::invalid_argument("WSE kernel Block cannot carry communication metadata");
                link_refs(blocks[b]);
            }
        }
    }
    for (size_t i = 0; i < queue.size(); ++i) {
        const uint32_t ref = queue[i];
        for (uint32_t neighbor : neighbors[ref]) {
            if (owners[neighbor] != UINT32_MAX) continue;
            owners[neighbor] = owners[ref];
            queue.push_back(neighbor);
        }
    }
    return owners;
}

struct RunAborted {};
}  // namespace

struct WseRun {
    // The simulator binds worker IDs to actual Core SRAM. All graph-sized
    // execution state lives in the Core calendars and the chip synchronization window.
    std::vector<wse::CoreControl *> core_controls;
    const uint64_t expected_tasks;
    const bool managed_sram;
    const uint32_t swimlane_level;
    const uint64_t application_base;  // Kernel ABI origin for the whole application Buffer.
    std::atomic<uint64_t> completed{0};
    uint64_t partial_arrivals = 0;
    uint32_t ready_pes = 0, retired_cores = 0;
    bool configured = false, go = false, stop = false;
    std::atomic<bool> failed{false};
    std::vector<WseEvent> host_events;
    // DMA callbacks must not append to a PE's trace while it is in a kernel.
    std::vector<WseEvent> receiver_events;
    std::mutex mutex;
    std::condition_variable changed, finished;
    std::atomic<uint64_t> sequence{0};
    std::vector<std::vector<WseEvent>> events;
    std::map<std::pair<uint64_t, uint32_t>, std::unique_ptr<wse::ReusableBarrier>> block_barriers;
    std::map<uint64_t, std::unique_ptr<wse::ReusableBarrier>> start_barriers;
    std::map<std::pair<uint64_t, uint32_t>, uint32_t> start_ranks;
    wse::GroupPort groups{};
    wse::BarrierTracePort trace{};
    void barrier_event(
        wse::BarrierKind kind, wse::BarrierEventPhase phase, uint32_t worker, uint64_t task, uint32_t block,
        uint64_t epoch, uint32_t rank, uint32_t count
    ) const noexcept {
        if (!trace.context) return;
        timespec now{};
        clock_gettime(CLOCK_MONOTONIC, &now);
        const wse::BarrierRecord event{
            uint64_t(now.tv_sec) * 1000000000ull + now.tv_nsec,
            task,
            epoch,
            0,
            block,
            worker / WSE_PE_PER_CORE,
            worker % WSE_PE_PER_CORE,
            0,
            rank,
            count,
            kind,
            phase
        };
        trace.record(trace.context, &event, nullptr);
    }
    const wse::MemoryWindow calendar_sync;
    const uint64_t calendar_offset;
    std::vector<std::vector<WseSyncRecord>> sync_records;
    std::vector<uint64_t> used;
    std::vector<WseMemorySection> sections;

    template <class Predicate>
    void wait(std::condition_variable &condition, std::unique_lock<std::mutex> &lock, Predicate ready) {
        condition.wait(lock, [&] {
            return failed || ready();
        });
        if (failed) throw RunAborted{};
    }

    void abort(const char *reason, uint32_t worker = UINT32_MAX) {
        {
            std::lock_guard lock(mutex);
            if (failed) return;
            failed = true;
        }
        changed.notify_all();
        finished.notify_all();
        for (auto &[_, barrier] : block_barriers)
            barrier->abort();
        for (auto &[_, barrier] : start_barriers)
            barrier->abort();
        if (groups.context) groups.abort(groups.context, reason);
        if (worker == UINT32_MAX) std::fprintf(stderr, "WSE run cancelled: %s\n", reason);
        else std::fprintf(stderr, "WSE PE %u failed: %s\n", worker, reason);
    }

    wse::CoreControl &local(uint32_t core) const { return *core_controls[core]; }
    uint64_t completed_tasks() const { return completed.load(); }
    void capture_sync(
        uint32_t worker, uint32_t task, uint32_t block, wse::SyncCondition condition, WseSyncRole role,
        WseSyncOperation operation, uint32_t previous, uint32_t value
    ) {
        if (swimlane_level < 2 ||
            (operation == WseSyncOperation::LOAD && value != condition.target && swimlane_level < 3))
            return;
        sync_records[worker].push_back(
            {sequence.fetch_add(1), event_time_ns(2),
             calendar_offset + (reinterpret_cast<uintptr_t>(condition.address) - calendar_sync.base), task, block,
             previous, value, condition.target, role, operation}
        );
    }

    bool observe(uint32_t worker, uint32_t task, uint32_t block, wse::SyncCondition condition, WseSyncRole role) {
        const uint32_t value = __atomic_load_n(condition.address, __ATOMIC_ACQUIRE);
        // Zero increments denotes the destination's local ready flag outside chip sync SRAM.
        if (condition.increments) capture_sync(worker, task, block, condition, role, WseSyncOperation::LOAD, 0, value);
        return value == condition.target;
    }

    bool publish(uint32_t worker, uint32_t task, uint32_t block, wse::SyncCondition condition, WseSyncRole role) {
        if (condition.increments == 1) {
            __atomic_store_n(condition.address, condition.target, __ATOMIC_RELEASE);
            capture_sync(
                worker, task, block, condition, role, WseSyncOperation::STORE, condition.target - 1, condition.target
            );
            return true;
        }
        const auto previous = __atomic_fetch_add(condition.address, uint32_t{1}, __ATOMIC_ACQ_REL);
        capture_sync(worker, task, block, condition, role, WseSyncOperation::ADD, previous, previous + 1);
        return previous + 1 == condition.target;
    }

    bool dependencies_ready(uint32_t worker, const wse::TaskRecord &task, uint32_t block) {
        for (uint32_t i = 0; i < task.predecessor_count; ++i)
            if (!observe(worker, task.ref, block, task.predecessors[i], WseSyncRole::PREDECESSOR)) return false;
        return true;
    }
    void complete_task(uint32_t worker, uint64_t ref, bool receiver = false) {
        const auto count = ++completed;
        record(worker, WseEventKind::TASK_DONE, ref, 0, count, event_time_ns(2), receiver);
        changed.notify_all();
        if (count == expected_tasks) finished.notify_all();
    }
    bool advance_controls(uint32_t worker) {
        auto &first = local(worker / WSE_PE_PER_CORE).first_control;
        bool pending = false;
        // Controls follow dependency order. A later publication cannot release a skipped exit,
        // but an independent entry behind that exit may already be ready.
        for (auto **link = &first; *link;) {
            auto &task = **link;
            if (dependencies_ready(worker, task, UINT32_MAX)) {
                if (task.completion.address)
                    publish(worker, task.ref, UINT32_MAX, task.completion, WseSyncRole::COMPLETION);
                *link = task.next_control;
                complete_task(worker, task.ref);
            } else {
                pending = true;
                link = &task.next_control;
            }
        }
        return pending;
    }
    // Both submission and visibility paths hold the scheduler lock. A condition
    // is published exactly once and never needs to reread a recycled counter.
    void publish_arrival(wse::CommArrival &arrival) {
        auto &join = *arrival.completion;
        record(
            arrival.core, WseEventKind::COMM_ARRIVED, arrival.task, arrival.id, arrival.bytes, event_time_ns(1), true
        );
        __atomic_store_n(&arrival.ready, 1u, __ATOMIC_RELEASE);
        if (--join.remaining == 0) {
            __atomic_store_n(&join.ready, 1u, __ATOMIC_RELEASE);
            complete_task(arrival.core, arrival.task, true);
        } else {
            ++partial_arrivals;
            changed.notify_all();
        }
    }

    // A PE accounts a local contribution after the copy/alias, and a remote
    // one after the entire descriptor sequence was accepted. Only the last
    // contributor arms the wait; bytes may already be visible at that point.
    void contribute(wse::CommArrival &arrival) {
        if (--arrival.remaining) return;
        const auto *counter = reinterpret_cast<const uint32_t *>(arrival.counter);
        if (!arrival.bytes || __atomic_load_n(counter, __ATOMIC_ACQUIRE) >= arrival.target) {
            publish_arrival(arrival);
        } else {
            auto &head = local(arrival.core).arrivals;
            arrival.next = head;
            head = &arrival;
        }
    }

    // Callbacks visit outstanding waits only, independent of the destination
    // Core's own calendar or of future rounds in this graph.
    void advance_arrivals(uint32_t core) {
        auto **link = &local(core).arrivals;
        while (*link) {
            auto &arrival = **link;
            const auto *counter = reinterpret_cast<const uint32_t *>(arrival.counter);
            if (__atomic_load_n(counter, __ATOMIC_ACQUIRE) < arrival.target) {
                link = &arrival.next;
                continue;
            }
            *link = arrival.next;
            publish_arrival(arrival);
        }
    }

    wse::Work *wait_for_work(uint32_t worker, std::unique_lock<std::mutex> &lock) {
        auto &core = local(worker / WSE_PE_PER_CORE);
        auto &calendar = core.calendars[worker % WSE_PE_PER_CORE];
        bool first_check = true;
        while (!failed) {
            const bool controls_pending = advance_controls(worker);
            if (calendar.head == calendar.size) {
                // A Core's control list only shrinks. Any local PE can advance a pending Graph boundary.
                if (controls_pending) {
                    changed.wait(lock);
                    continue;
                }
                wait(finished, lock, [&] {
                    return completed_tasks() == expected_tasks;
                });
                return nullptr;
            }
            const uint64_t read_begin = event_time_ns(first_check ? 2 : 3);
            auto &work = core.blocks[calendar.rows[calendar.head]];
            auto &task = *work.task;
            if (swimlane_level >= 3) record_phase(worker, WseEventKind::READ_ROW, work, read_begin);
            if (first_check && read_begin) record(worker, WseEventKind::ROW_BEGIN, task.ref, work.block, 0, read_begin);
            first_check = false;

            bool inputs_ready = true;
            if (task.predecessor_count) {
                const uint64_t check_begin = event_time_ns(3);
                const auto before_check = completed_tasks() + partial_arrivals;
                lock.unlock();
                inputs_ready = dependencies_ready(worker, task, work.block);
                lock.lock();
                if (failed) throw RunAborted{};
                record_phase(worker, WseEventKind::CHECK_PREDECESSORS, work, check_begin);
                // A task completing during the unlocked check has already notified
                // waiters. Recheck before sleeping on a potentially stale result.
                if (!inputs_ready && completed_tasks() + partial_arrivals != before_check) continue;
            }
            const auto start = start_barriers.find(task.ref);
            if (inputs_ready) {
                if (start != start_barriers.end()) {
                    const auto rank = start_ranks.at({task.ref, worker});
                    const uint64_t wait_begin = event_time_ns(3);
                    lock.unlock();
                    const bool last = start->second->sync(rank);
                    lock.lock();
                    if (failed) throw RunAborted{};
                    if (!last) record_phase(worker, WseEventKind::WAIT_GROUP_START, work, wait_begin);
                }
                if (swimlane_level >= 2) record(worker, WseEventKind::READY, task.ref, work.block, 0, event_time_ns(2));
                start_block(worker, work);
                return &work;
            }
            const uint64_t wait_begin = event_time_ns(3);
            // Ordinary stores to sync words have no scheduler notification.
            changed.wait_for(lock, std::chrono::milliseconds(1));
            record_phase(worker, WseEventKind::WAIT_PREDECESSORS, work, wait_begin);
        }
        throw RunAborted{};
    }

    void start_block(uint32_t worker, wse::Work &work) {
        auto &task = *work.task;
        if (!work.started) {
            work.started = true;
            work.execute = !task.has_predicate ||
                           DispatchPredicate{
                               task.predicate.addr, task.predicate.target, task.predicate.elem_size,
                               static_cast<PredicateOp>(task.predicate.op)
                           }
                               .pass();
            record(worker, WseEventKind::BLOCK_BEGIN, task.ref, work.block, work.thread_num);
            if (!work.execute) record(worker, WseEventKind::BLOCK_SKIPPED, task.ref, work.block, 0, event_time_ns(2));
        }
    }

    WseRun(
        const WseGraphDescriptor *d, uint32_t cores, const wse::SramRegion *storage, uint32_t region_count,
        const wse::SramAllocation *allocations, uint32_t allocation_count, const WseCalendarBinding &binding,
        uint32_t level, const wse::DmaPort *dma_ports, const wse::GlobalMemoryWindow *global_windows,
        size_t global_window_count, const wse::GroupPort *group_port, const wse::BarrierTracePort *trace_port
    ) :
        expected_tasks(d->expected_tasks),
        managed_sram(d->pool_count != 0),
        swimlane_level(level),
        application_base(storage->base),
        events(cores * WSE_PE_PER_CORE),
        calendar_sync{binding.memory.runtime_base, binding.memory.reserve},
        calendar_offset(binding.memory.capacity - binding.memory.reserve),
        sync_records(level >= 2 ? cores * WSE_PE_PER_CORE : 0) {
        if (group_port) groups = *group_port;
        if (trace_port) trace = *trace_port;
        auto bind_word = [&](uint32_t task, uint32_t block, uint32_t increments, WseSyncRole role) {
            const auto word = binding.assign(binding.context, task, block, increments, role);
            const auto offset = word.offset - calendar_offset;
            if (word.offset < calendar_offset || offset > calendar_sync.bytes ||
                sizeof(uint32_t) > calendar_sync.bytes - offset || offset % alignof(uint32_t) ||
                word.target != word.initial + increments)
                throw std::invalid_argument("WSE calendar word outside the calendar sync region");
            return wse::SyncCondition{
                reinterpret_cast<uint32_t *>(calendar_sync.base + offset), word.target, increments
            };
        };
        const SchedulerGraphAccess graph(d->graph);
        if (!scheduler_graph_view_valid(graph)) throw std::invalid_argument("invalid WSE graph");
        const auto count = graph.task_count;
        const auto *source_plans =
            descriptor_table<WseNodePlan>(*d, d->nodes_address - reinterpret_cast<uintptr_t>(d), count);
        if (d->calendar_core_count != cores) throw std::invalid_argument("WSE calendar Core count mismatch");
        const auto *indices = descriptor_table<uint32_t>(*d, d->calendar_indices_offset, cores + 1);
        const auto *rows = descriptor_table<wse::CalendarRow>(*d, d->calendar_rows_offset, d->calendar_row_count);
        if (indices[0] != 0 || indices[cores] != d->calendar_row_count)
            throw std::invalid_argument("invalid WSE calendar boundaries");
        const auto *pe_indices =
            descriptor_table<uint32_t>(*d, d->pe_calendar_indices_offset, cores * WSE_PE_PER_CORE + 1);
        const auto *pe_rows = descriptor_table<uint32_t>(*d, d->pe_calendar_rows_offset, d->pe_calendar_row_count);
        if (pe_indices[0] || pe_indices[cores * WSE_PE_PER_CORE] != d->pe_calendar_row_count ||
            !std::is_sorted(pe_indices, pe_indices + cores * WSE_PE_PER_CORE + 1))
            throw std::invalid_argument("invalid WSE PE calendar boundaries");
        std::map<uint64_t, CounterUse> counters;
        std::vector<TaskCalendar> calendar(count);
        descriptor_table<WseCommPlan>(*d, d->comm_offset, d->comm_count);
        uint64_t expected_comm = 0;
        uint64_t expected_rows = 0;
        for (uint32_t ref = 0; ref < count; ++ref) {
            const auto &plan = source_plans[ref];
            if (!plan.comm_index && plan.arrival_count)
                throw std::invalid_argument("non-communication WSE task cannot have arrivals");
            if (plan.sync_start > 1 ||
                (plan.sync_start && (!plan.entry || plan.blocks < 2 || plan.blocks > cores || plan.has_predicate)))
                throw std::invalid_argument("invalid WSE synchronous SPMD task");
            if (wse::has_calendar_row(plan)) {
                if (plan.host_done || !plan.blocks || plan.block_plan_count != plan.blocks)
                    throw std::invalid_argument("WSE requires a placement for every kernel Block");
                if (plan.comm_index) {
                    if (plan.comm_index != expected_comm + 1)
                        throw std::invalid_argument("invalid WSE communication index");
                    inspect_communication(*d, plan, ref, cores, counters, calendar[ref]);
                    expected_comm += calendar[ref].move_count;
                }
                expected_rows += plan.blocks;
            } else if (plan.block_plan_count || plan.block_plans_offset) {
                throw std::invalid_argument("WSE control nodes cannot carry Block placements");
            }
        }
        if (expected_comm != d->comm_count) throw std::invalid_argument("WSE communication count mismatch");
        if (expected_rows != d->calendar_row_count) throw std::invalid_argument("WSE calendar Block count mismatch");
        ImageBuilder image(storage, cores);
        std::vector<bool> has_successor(count);
        const auto owners = task_owners(*d, source_plans, count, cores, has_successor);
        std::vector<wse::SyncCondition> done(count);
        std::vector<wse::TaskRecord *> control_tails(cores);
        for (uint32_t core = 0; core < cores; ++core) {
            const uint32_t begin = indices[core], end = indices[core + 1];
            const auto *pe_ranges = pe_indices + core * WSE_PE_PER_CORE;
            std::array<uint32_t, WSE_PE_PER_CORE> cursor;
            std::copy_n(pe_ranges, WSE_PE_PER_CORE, cursor.begin());
            if (begin > end || end > d->calendar_row_count)
                throw std::invalid_argument("invalid WSE Core calendar range");
            auto *c = image.objects<wse::CoreControl>(core, 1, WseSectionKind::CORE_CONTROL);
            core_controls.push_back(c);
            c->base = storage[core].base;
            c->global = {
                application_base,
                reinterpret_cast<uint64_t>(&c->access) - application_base,
                {binding.memory.base, calendar_offset},
                dma_ports ? dma_ports[core] : wse::DmaPort{},
                groups
            };
            if (dma_ports)
                image.objects<wse::DmaDescriptor>(core, wse::DmaSlotsPerCore, WseSectionKind::DMA_DESCRIPTORS);
            c->blocks = image.objects<wse::Work>(core, end - begin, WseSectionKind::BLOCK_QUEUE);
            if (c->blocks) {
                c->access.region_count = region_count;
                c->access.cores_per_device = cores;
                auto *regions = image.objects<wse::SramRegion>(core, region_count, WseSectionKind::REGION_MAP);
                c->access.regions_offset = reinterpret_cast<uint64_t>(regions) - application_base;
                std::copy_n(storage, region_count, regions);
            }
            for (uint32_t i = begin; i < end; ++i) {
                const auto &row = rows[i];
                if (row.task >= count || (i > begin && row.tick <= rows[i - 1].tick))
                    throw std::invalid_argument("invalid WSE calendar task or Core order");
                const auto &plan = source_plans[row.task];
                if (!wse::has_calendar_row(plan) || plan.host_done || plan.blocks > INT16_MAX ||
                    row.block >= plan.blocks)
                    throw std::invalid_argument("invalid WSE calendar Block");
                const auto *blocks = descriptor_table<WseBlockPlan>(*d, plan.block_plans_offset, plan.block_plan_count);
                const auto &placement = blocks[row.block];
                if (!placement.thread_num || placement.thread_num > WSE_PE_PER_CORE || placement.core_id != core)
                    throw std::invalid_argument("invalid WSE calendar Block placement");
                uint32_t occupied = 0;
                for (uint32_t t = 0; t < placement.thread_num; ++t) {
                    const uint32_t pe = placement.thread_pes[t];
                    if (pe >= WSE_PE_PER_CORE || (occupied & (1u << pe)))
                        throw std::invalid_argument("WSE Block Threads must map to distinct local PEs");
                    occupied |= 1u << pe;
                    if (cursor[pe] == pe_ranges[pe + 1]) throw std::invalid_argument("missing WSE PE calendar row");
                    if (pe_rows[cursor[pe]++] != i)
                        throw std::invalid_argument("WSE PE calendar row disagrees with Block placement or order");
                }
                auto &task = calendar[row.task];
                if (task.row_by_block.empty()) task.row_by_block.resize(plan.blocks, UINT32_MAX);
                if (task.row_by_block[row.block] != UINT32_MAX)
                    throw std::invalid_argument("duplicate WSE calendar Block");
                task.row_by_block[row.block] = i;
                task.first_tick = std::min(task.first_tick, uint64_t{row.tick});
                task.finish_tick = std::max(task.finish_tick, uint64_t{row.tick} + 1);
            }
            if (!std::equal(cursor.begin(), cursor.end(), pe_ranges + 1))
                throw std::invalid_argument("extra WSE PE calendar row");
            for (uint32_t pe = 0; pe < WSE_PE_PER_CORE; ++pe) {
                auto &queue = c->calendars[pe];
                queue.size = pe_ranges[pe + 1] - pe_ranges[pe];
                queue.rows = image.objects<uint32_t>(core, queue.size, WseSectionKind::PE_CALENDAR);
                for (uint32_t i = 0; i < queue.size; ++i)
                    queue.rows[i] = pe_rows[pe_ranges[pe] + i] - begin;
            }
        }
        std::vector<wse::SramAllocation> used_allocations;
        auto publish_window = [&](const wse::SramAllocation &a) {
            if (std::none_of(used_allocations.begin(), used_allocations.end(), [&](const auto &old) {
                    return old.base == a.base;
                }))
                used_allocations.push_back(a);
        };
        const auto *definitions = descriptor_table<WseGroupPlan>(*d, d->groups_offset, d->group_count);
        std::vector<bool> published(d->group_count);
        auto validate_storage = [&](uint64_t address, uint64_t bytes) {
            if (bytes > UINT64_MAX - address) throw std::invalid_argument("WSE tensor address overflow");
            for (size_t i = 0; i < global_window_count; ++i) {
                const auto &window = global_windows[i].window;
                if (address < window.base) continue;
                const auto offset = address - window.base;
                if (offset < window.bytes && bytes <= window.bytes - offset) return;
            }
            bool is_sram = false;
            for (uint32_t i = 0; i < region_count; ++i) {
                const auto &r = storage[i];
                if (address < r.base + r.capacity - r.reserve && (address >= r.base || address + bytes > r.base))
                    is_sram = true;
            }
            if (!is_sram) throw std::invalid_argument("WSE tensor must reside in application SRAM or global memory");
            for (uint32_t i = 0; i < allocation_count; ++i) {
                const auto &a = allocations[i];
                if (address < a.base || address - a.base > a.bytes || bytes > a.bytes - (address - a.base)) continue;
                publish_window(a);
                return;
            }
            throw std::invalid_argument("WSE tensor names unallocated or private SRAM");
        };
        // The first PE on each receiver clears notification words before GO.
        // Validate the reserved tail separately from ordinary application SRAM.
        const auto *pools = descriptor_table<WsePoolPlan>(*d, d->pool_offset, d->pool_count);
        std::vector<const WsePoolPlan *> by_core(cores);
        for (uint64_t i = 0; i < d->pool_count; ++i) {
            const auto &pool = pools[i];
            if (pool.core >= cores || by_core[pool.core] || !pool.bytes || pool.base < storage[pool.core].base ||
                pool.base >= storage[pool.core].runtime_base ||
                pool.bytes > storage[pool.core].runtime_base - pool.base || pool.counter_bytes > pool.bytes ||
                pool.counter_bytes % sizeof(uint32_t) || (pool.base + pool.bytes) % alignof(uint32_t))
                throw std::invalid_argument("invalid WSE communication pool");
            by_core[pool.core] = &pool;
        }
        for (const auto &[address, use] : counters) {
            const auto *pool = by_core[use.plan->dst_core];
            if (!pool || address < pool->base + pool->bytes - pool->counter_bytes ||
                address >= pool->base + pool->bytes)
                throw std::invalid_argument("WSE notification counter outside receiver pool");
        }
        auto check_counter_alias = [&](uint64_t address, uint64_t bytes) {
            const auto it = counters.lower_bound(address & ~uint64_t{3});
            if (it != counters.end() && it->first < address + bytes)
                throw std::invalid_argument("WSE communication counter overlaps a Task operand");
        };
        auto validate_tensor = [&](const Tensor &tensor) {
            uint64_t address = 0, bytes = 0;
            if (!wse::tensor_span(tensor, address, bytes)) throw std::invalid_argument("invalid WSE Tensor span");
            validate_storage(tensor.buffer.addr, tensor.buffer.size);
            check_counter_alias(address, bytes);
        };
        uint64_t expected = 0;
        for (uint64_t ref = 0; ref < count; ++ref) {
            const auto &source = source_plans[ref];
            if (source.host_done) continue;
            ++expected;
            if (!source.blocks || source.blocks > INT16_MAX)
                throw std::invalid_argument("invalid WSE task block count");
            if (owners[ref] == UINT32_MAX) {
                // No path to a Block: every predecessor in this component has
                // already settled in descriptor order. There is no PE dispatch.
                host_events.push_back(
                    {sequence++, ref, ++completed, UINT32_MAX, UINT32_MAX, 0, WseEventKind::TASK_DONE, event_time_ns(2)}
                );
                continue;
            }
            // Resolve bound peer endpoints in this process. Local windows still come from tensor operands.
            const auto *group_indices = descriptor_table<uint32_t>(*d, source.groups_offset, source.group_count);
            for (uint32_t g = 0; g < source.group_count; ++g) {
                const auto index = group_indices[g];
                if (index >= d->group_count) throw std::invalid_argument("Invalid WSE group index");
                if (published[index]) continue;
                published[index] = true;
                const auto &def = definitions[index];
                const auto *members = descriptor_table<wse::GroupEndpoint>(*d, def.members_offset, def.member_count);
                for (uint32_t m = 0; m < def.member_count; ++m) {
                    const auto &member = members[m];
                    if (!allocation_count || member.device_id == allocations[0].device_id) continue;
                    for (uint32_t i = 0; i < allocation_count; ++i) {
                        const auto &a = allocations[i];
                        if (a.device_id == member.device_id && a.owner % cores == member.core_id) publish_window(a);
                    }
                }
            }
            const auto *placements =
                descriptor_table<WseBlockPlan>(*d, source.block_plans_offset, source.block_plan_count);
            const auto done_target =
                !source.entry ? 1u : (source.blocks == 1 ? placements[0].thread_num : source.blocks);
            auto &task_calendar = calendar[ref];
            if (source.comm_index) {
                wse::CommCompletion *join = nullptr;
                if (task_calendar.move_count == 1 && !task_calendar.arrivals.front().remote) {
                    // A single local copy or alias completes on the issuing PE.
                    // Preserve its ordinary calendar word and sync trace.
                    if (has_successor[ref])
                        done[ref] = bind_word(ref, UINT32_MAX, done_target, WseSyncRole::COMPLETION);
                } else {
                    join = image.objects<wse::CommCompletion>(owners[ref], 1, WseSectionKind::COMMUNICATION);
                    join->remaining = source.arrival_count;
                    done[ref] = {&join->ready, 1u, 0u};
                }
                for (uint32_t id = 0; id < source.arrival_count; ++id) {
                    auto &binding = task_calendar.arrivals[id];
                    auto *state = image.objects<wse::CommArrival>(binding.core, 1, WseSectionKind::COMMUNICATION);
                    binding.state = state;
                    state->completion = join;
                    state->task = ref;
                    state->id = id;
                    state->core = binding.core;
                    state->remaining = binding.contributors;
                    if (binding.remote) {
                        state->bytes = binding.bytes;
                        state->target = binding.remote->target;
                        state->counter = binding.remote->transfer.notify_address;
                        validate_storage(state->counter, sizeof(uint32_t));
                        if (!binding.remote->generation) {
                            auto &initial = local(binding.core).arrivals;
                            state->next = initial;
                            initial = state;
                        }
                    }
                }
            } else if (has_successor[ref] || done_target > 1)
                done[ref] = bind_word(ref, UINT32_MAX, done_target, WseSyncRole::COMPLETION);
            if (source.sync_start) {
                std::vector<std::pair<uint32_t, uint32_t>> members;
                for (uint32_t b = 0; b < source.blocks; ++b)
                    for (uint32_t p = 0; p < placements[b].thread_num; ++p) {
                        const uint32_t worker = placements[b].core_id * WSE_PE_PER_CORE + placements[b].thread_pes[p];
                        start_ranks.emplace(std::make_pair(ref, worker), members.size());
                        members.emplace_back(worker, b);
                    }
                auto barrier = std::make_unique<wse::ReusableBarrier>(members.size(), wse::BarrierUse::TASK_START);
                barrier->observer = [this, ref, members](uint32_t rank, uint64_t epoch, wse::BarrierPhase phase) {
                    std::lock_guard lock(mutex);
                    const auto [worker, block] = members.at(rank);
                    barrier_event(
                        wse::BarrierKind::START, static_cast<wse::BarrierEventPhase>(phase), worker, ref, block, epoch,
                        rank, members.size()
                    );
                    if (phase == wse::BarrierPhase::ARRIVE) {
                        record(worker, WseEventKind::INPUTS_READY, ref, block, 0, event_time_ns(2));
                        local(worker / WSE_PE_PER_CORE).calendars[worker % WSE_PE_PER_CORE].arrived = true;
                    } else if (phase == wse::BarrierPhase::READY) {
                        record(worker, WseEventKind::GROUP_START_READY, ref, block, members.size(), event_time_ns(2));
                    }
                };
                start_barriers.emplace(ref, std::move(barrier));
            }
            const SchedulerDispatchPredicate *predicate = nullptr;
            if (source.entry && scheduler_bind_graph_arguments(graph, ref) != SchedulerGraphBindingError::NONE)
                throw std::invalid_argument("invalid WSE graph argument binding");
            if (source.entry) {
                SchedulerTaskPayloadArguments args{};
                if (scheduler_parse_task_payload_arguments(graph, ref, &args) != SchedulerGraphResult::OK)
                    throw std::invalid_argument("invalid WSE task arguments");
                if (source.has_predicate) {
                    predicate = scheduler_node_predicate(graph, ref);
                    if (!predicate || !scheduler_dispatch_predicate_metadata_valid(
                                          predicate->addr, predicate->elem_size, predicate->op
                                      ))
                        throw std::invalid_argument("invalid WSE predicate");
                }
            }
            const auto *waits = descriptor_table<uint32_t>(*d, source.waits_offset, source.wait_count);
            uint64_t ready_tick = 0;
            for (uint32_t i = 0; i < source.wait_count; ++i)
                ready_tick = std::max(ready_tick, calendar[waits[i]].finish_tick);
            auto visit_refs = [&](const auto &owner, auto emit) {
                const auto *refs = descriptor_table<WseWaitRef>(*d, owner.wait_refs_offset, owner.wait_ref_count);
                for (uint32_t i = 0; i < owner.wait_ref_count; ++i) {
                    const auto [producer, id] = refs[i];
                    if (id == UINT32_MAX) {
                        emit(calendar[producer].finish_tick, done[producer]);
                    } else {
                        const auto &arrival = calendar[producer].arrivals[id];
                        emit(arrival.finish_tick, wse::SyncCondition{&arrival.state->ready, 1u, 0u});
                    }
                }
            };
            visit_refs(source, [&](uint64_t tick, auto) {
                ready_tick = std::max(ready_tick, tick);
            });
            auto make_local_task = [&](uint32_t core, const WseBlockPlan *block = nullptr, uint32_t tick = 0) {
                auto *task = image.objects<wse::TaskRecord>(core, 1, WseSectionKind::LOCAL_TASK);
                task->ref = ref;
                task->entry = source.entry;
                task->blocks = source.blocks;
                task->completion = done[ref];
                const uint64_t n =
                    uint64_t{source.wait_count} + source.wait_ref_count + (block ? block->wait_ref_count : 0);
                if (n > UINT32_MAX) throw std::invalid_argument("too many WSE calendar waits");
                task->predecessors = image.objects<wse::SyncCondition>(core, n, WseSectionKind::DEPENDENCIES);
                for (uint32_t i = 0; i < source.wait_count; ++i)
                    task->predecessors[task->predecessor_count++] = done[waits[i]];
                visit_refs(source, [&](uint64_t, auto condition) {
                    task->predecessors[task->predecessor_count++] = condition;
                });
                if (block)
                    visit_refs(*block, [&](uint64_t finish, auto condition) {
                        if (tick < finish) throw std::invalid_argument("premature WSE communication Block");
                        task->predecessors[task->predecessor_count++] = condition;
                    });
                if (predicate) {
                    task->has_predicate = true;
                    task->predicate = *predicate;
                    validate_storage(predicate->addr, predicate->elem_size);
                    check_counter_alias(predicate->addr, predicate->elem_size);
                }
                return task;
            };
            // Controls advance at their predecessors' join. Kernel rows must be
            // reachable in both the Core order and the whole-task wait order.
            if (!wse::has_calendar_row(source)) {
                const auto owner = owners[ref];
                auto *task = make_local_task(owner);
                auto *&tail = control_tails[owner];
                if (tail) tail->next_control = task;
                else local(owner).first_control = task;
                tail = task;
                task_calendar.finish_tick = ready_tick;
                continue;
            }
            if (task_calendar.row_by_block.size() != source.blocks || task_calendar.first_tick < ready_tick)
                throw std::invalid_argument("missing or premature WSE calendar task");
            // A Core's row ticks strictly increase. Equal ticks across all members therefore also require distinct
            // Cores.
            if (source.sync_start && task_calendar.finish_tick != task_calendar.first_tick + 1)
                throw std::invalid_argument("WSE sync-start Blocks require a common tick on distinct Cores");
            const auto *block_plans =
                descriptor_table<WseBlockPlan>(*d, source.block_plans_offset, source.block_plan_count);
            SchedulerNativeNode native_node{};
            const bool child = graph.native_header_offset && scheduler_native_node_checked(graph, ref, &native_node) &&
                               native_node.binding->kind == SchedulerNodeKind::CHILD_KERNEL;
            if (source.sync_start && child) throw std::invalid_argument("WSE sync-start requires an outer task list");
            std::vector<wse::TaskRecord *> local_tasks(cores);
            CommBinder communication;
            for (uint32_t b = 0; b < source.blocks; ++b) {
                const auto &placement = block_plans[b];
                const uint32_t core = placement.core_id;
                if (!source.comm_index &&
                    (placement.tensor_count > CORE_MAX_TENSOR_ARGS || placement.scalar_count > CORE_MAX_SCALAR_ARGS))
                    throw std::invalid_argument("invalid WSE Block argument count");
                const uint32_t row = task_calendar.row_by_block[b];
                if (core >= cores || row < indices[core] || row >= indices[core + 1])
                    throw std::invalid_argument("WSE calendar Block missing or assigned to the wrong Core");
                auto &work = local(core).blocks[row - indices[core]];
                if (source.comm_index || !local_tasks[core])
                    local_tasks[core] = make_local_task(core, &placement, rows[row].tick);
                work.task = local_tasks[core];
                work.block = b;
                work.thread_num = placement.thread_num;
                if (placement.group_count && (!groups.context || !groups.depart))
                    throw std::invalid_argument("WSE Group kernel requires a bound Group service");
                work.group_count = placement.group_count;
                for (uint32_t p = 0; p < placement.thread_num; ++p)
                    work.pe_rank[placement.thread_pes[p]] = p;
                if (source.comm_index) {
                    if (child) throw std::invalid_argument("WSE communication rows require a direct HBG");
                    const bool remote = communication.bind_moves(
                        image, *d, source, placement, task_calendar, rows[row].tick, work, storage, validate_tensor
                    );
                    auto &control = local(core);
                    if (remote && !control.managed_dma) {
                        const auto &port = control.global.dma;
                        if (!port.engine || !port.submit || !port.test || !port.wait_source || !port.has_tickets)
                            throw std::invalid_argument("WSE communication row has no DMA port");
                        control.managed_dma = image.objects<wse::ManagedDma>(core, 1, WseSectionKind::COMMUNICATION);
                        auto &managed = *control.managed_dma;
                        managed.raw = port;
                        managed.core = core;
                        managed.run = this;
                        control.global.dma = managed.kernel_port();
                    }
                    continue;
                }
                auto barrier = std::make_unique<wse::ReusableBarrier>(placement.thread_num);
                if (trace.context) {
                    const auto selected =
                        std::vector<uint32_t>(placement.thread_pes, placement.thread_pes + placement.thread_num);
                    barrier->observer = [this, ref, b, core,
                                         selected](uint32_t rank, uint64_t epoch, wse::BarrierPhase phase) {
                        barrier_event(
                            wse::BarrierKind::BLOCK, static_cast<wse::BarrierEventPhase>(phase),
                            core * WSE_PE_PER_CORE + selected.at(rank), ref, b, epoch, rank, selected.size()
                        );
                    };
                }
                block_barriers.emplace(std::make_pair(uint64_t(ref), b), std::move(barrier));

                if (source.blocks > 1 && work.thread_num > 1)
                    work.block_join = bind_word(ref, b, work.thread_num, WseSyncRole::BLOCK_JOIN);
                work.tensor_count = placement.tensor_count;
                work.scalar_count = placement.scalar_count;
                work.tensors_offset = image.allocate<Tensor>(core, work.tensor_count, WseSectionKind::TENSORS);
                const auto *tensor_bytes =
                    descriptor_region(*d, placement.tensors_offset, work.tensor_count, sizeof(Tensor), alignof(Tensor));
                for (uint32_t i = 0; i < work.tensor_count; ++i) {
                    auto &tensor = image.at<Tensor>(core, work.tensors_offset)[i];
                    std::memcpy(&tensor, tensor_bytes + i * sizeof(Tensor), sizeof(Tensor));
                    if (child) {
                        SchedulerTensorBinding bound{};
                        if (!scheduler_graph_relocate_tensor(tensor, native_node, &bound))
                            throw std::invalid_argument("invalid WSE Block Tensor Graph binding");
                        tensor.buffer.addr = bound.address;
                        tensor.buffer.size = bound.bytes;
                        tensor.start_offset = bound.origin;
                        tensor.address_space = bound.address_space;
                    }
                    validate_tensor(tensor);
                }
                work.parameters_offset = image.allocate<uint64_t>(core, work.scalar_count, WseSectionKind::SCALARS);
                const auto *values = reinterpret_cast<const uint64_t *>(descriptor_region(
                    *d, placement.scalars_offset, work.scalar_count, sizeof(uint64_t) + sizeof(int32_t),
                    alignof(uint64_t)
                ));
                for (uint32_t i = 0; i < work.scalar_count; ++i) {
                    uint64_t value = values[i];
                    if (child) {
                        const int32_t parameter = reinterpret_cast<const int32_t *>(values + work.scalar_count)[i];
                        if (parameter >= 0) {
                            if (static_cast<uint32_t>(parameter) >= native_node.instance->boundary_scalar_count)
                                throw std::invalid_argument("invalid WSE Block scalar Graph binding");
                            value = reinterpret_cast<const uint64_t *>(
                                native_node.instance->boundary_scalars_address
                            )[parameter];
                        }
                    }
                    image.at<uint64_t>(core, work.parameters_offset)[i] = value;
                }
            }
            if (task_calendar.move_count > 1) {
                for (uint32_t i = 0; i < task_calendar.move_count; ++i)
                    communication.ranges.check_source(d->communication(source, i).transfer);
            }
        }
        if (expected != d->expected_tasks) throw std::invalid_argument("WSE task count mismatch");
        for (uint32_t core = 0; core < cores; ++core) {
            if (!local(core).blocks) continue;
            // A kernel can resolve a peer buffer passed by scalar address. Keep
            // the existing kernel ABI's contiguous authorization table on each
            // executing Core; it scales with distinct buffers, not graph nodes.
            auto &access = local(core).access;
            access.allocation_count = used_allocations.size();
            if (!used_allocations.empty()) {
                auto *bindings =
                    image.objects<wse::SramAllocation>(core, used_allocations.size(), WseSectionKind::ALLOCATIONS);
                access.allocations_offset = reinterpret_cast<uint64_t>(bindings) - application_base;
                std::copy(used_allocations.begin(), used_allocations.end(), bindings);
            }
        }
        used = image.usage();
        sections = std::move(image.sections);
    }
    uint64_t event_time_ns(uint32_t level) const {
        if (swimlane_level < level) return 0;
        timespec t{};
        if (clock_gettime(CLOCK_MONOTONIC, &t) != 0) throw std::runtime_error("WSE monotonic clock unavailable");
        return static_cast<uint64_t>(t.tv_sec) * 1000000000ull + t.tv_nsec;
    }
    WseEvent &record(
        uint32_t owner, WseEventKind kind, uint64_t task = UINT64_MAX, uint32_t block = 0, uint64_t value = 0,
        uint64_t timestamp = 0, bool receiver = false
    ) {
        auto &stream = receiver ? receiver_events : events[owner];
        const auto core = receiver ? owner : owner / WSE_PE_PER_CORE;
        const auto pe = receiver ? UINT32_MAX : owner % WSE_PE_PER_CORE;
        stream.push_back({sequence.fetch_add(1), task, value, core, pe, block, kind, timestamp});
        return stream.back();
    }

    void record_phase(uint32_t worker, WseEventKind kind, const wse::Work &work, uint64_t begin) {
        if (begin) record(worker, kind, work.task->ref, work.block, event_time_ns(3) - begin, begin);
    }
};

bool wse::ManagedDma::reap(uint32_t pe) {
    bool pending = false;
    for (auto &slot : tickets[pe]) {
        if (!slot.event.id) continue;
        if (!raw.test(raw.engine, slot.event)) {
            pending = true;
            continue;
        }
        raw.wait_source(raw.engine, slot.event);
        run->record(
            core * PE_PER_CORE + pe, WseEventKind::COMM_RELEASED, slot.task, slot.segment, slot.event.id,
            run->event_time_ns(1)
        );
        slot.event = {};
    }
    return pending;
}

void wse::ManagedDma::issue(uint32_t pe, uint32_t task, const DmaTransfer &transfer, uint32_t index) {
    // A kernel cannot acquire this PE's slots until it has drained the
    // previous scheduler tickets. The two owners never share a live set.
    if (!reap(pe) && raw.has_tickets(raw.engine, pe))
        throw std::logic_error("consume kernel DMA tickets before a managed transfer on the same PE");
    for_each_write_notify_segment(transfer, [&](const DmaTransfer &segment) {
        while (!run->failed) {
            reap(pe);
            for (auto &slot : tickets[pe]) {
                if (slot.event.id) continue;
                if (run->failed) throw RunAborted{};
                slot = {raw.submit(raw.engine, pe, segment), task, index++};
                run->record(
                    core * PE_PER_CORE + pe, WseEventKind::COMM_SUBMITTED, task, slot.segment, slot.event.id,
                    run->event_time_ns(1)
                );
                return;
            }
        }
        throw RunAborted{};
    });
}

void wse::ManagedDma::drain(uint32_t pe) {
    if (pe >= PE_PER_CORE) throw std::invalid_argument("invalid WSE kernel DMA PE");
    // Poll only live tickets. A cancelled PE can leave while the engine
    // drains the accepted prefix during unbind, before SRAM is released.
    while (!run->failed)
        if (!reap(pe)) return;
    throw RunAborted{};
}

// A collective requires an idle PE and may use both slots. Hand over
// the entire set only at the first DMA operation or collective preflight.
// Compute without DMA does not wait for outstanding source tickets.
wse::DmaPort wse::ManagedDma::kernel_port() {
    return {
        this,
        [](void *self, uint32_t pe, const DmaTransfer &t) {
            auto &port = *static_cast<ManagedDma *>(self);
            port.drain(pe);
            return port.raw.submit(port.raw.engine, pe, t);
        },
        [](void *self, DmaEvent event) {
            const auto &port = static_cast<ManagedDma *>(self)->raw;
            return port.test(port.engine, event);
        },
        [](void *self, DmaEvent event) {
            const auto &port = static_cast<ManagedDma *>(self)->raw;
            port.wait_source(port.engine, event);
        },
        [](void *self, uint32_t pe) {
            auto &port = *static_cast<ManagedDma *>(self);
            port.drain(pe);
            return port.raw.has_tickets(port.raw.engine, pe);
        }
    };
}

extern "C" WseRun *wse_create_run_with_gm_windows_v3(
    const WseGraphDescriptor *d, uint32_t cores, const wse::SramRegion *regions, size_t region_count,
    uint32_t devices_per_gm_domain, const wse::SramAllocation *allocations, uint32_t allocation_count,
    const WseCalendarBinding *binding, uint32_t swimlane_level, char *error, size_t error_size,
    const wse::DmaPort *dma_ports, const wse::GlobalMemoryWindow *global_windows, size_t global_window_count,
    const wse::GroupPort *groups, const wse::BarrierTracePort *trace
) {
    try {
        if (!d || !cores || cores > wse::MAX_CORE_COUNT || cores > region_count || region_count > UINT32_MAX ||
            region_count > uint64_t{cores} * devices_per_gm_domain || region_count % cores || !regions)
            throw std::invalid_argument("invalid WSE SRAM run descriptor");
        if (d->descriptor_bytes < sizeof(*d) || d->nodes_address - reinterpret_cast<uintptr_t>(d) < sizeof(*d))
            throw std::invalid_argument("WSE descriptor lacks per-PE calendar header");
        if (global_window_count && !global_windows) throw std::invalid_argument("missing WSE GM window table");
        if (swimlane_level > 4) throw std::invalid_argument("invalid WSE swimlane level");
        if (!binding || !binding->assign) throw std::invalid_argument("missing WSE Host calendar binding");
        const auto &sync = binding->memory;
        if ((sync.capacity && !sync.base) || sync.reserve > sync.capacity || sync.base > UINT64_MAX - sync.capacity ||
            sync.runtime_base != sync.base + sync.capacity - sync.reserve || sync.runtime_base % alignof(uint32_t))
            throw std::invalid_argument("invalid WSE chip sync SRAM descriptor");
        return new WseRun(
            d, cores, regions, static_cast<uint32_t>(region_count), allocations, allocation_count, *binding,
            swimlane_level, dma_ports, global_windows, global_window_count, groups, trace
        );
    } catch (const std::exception &e) {
        if (error && error_size) std::snprintf(error, error_size, "%s", e.what());
        return nullptr;
    }
}
extern "C" const WseSyncRecord *wse_sync_records(const WseRun *run, uint32_t worker, uint64_t *count) {
    *count = 0;
    if (worker >= run->sync_records.size()) return nullptr;
    *count = run->sync_records[worker].size();
    return run->sync_records[worker].data();
}
extern "C" const WseMemorySection *wse_memory_sections(const WseRun *run, uint64_t *count) {
    *count = run->sections.size();
    return run->sections.data();
}
extern "C" uint64_t wse_runtime_used(const WseRun *run, uint32_t core) {
    return core < run->used.size() ? run->used[core] : 0;
}
extern "C" uint64_t wse_control_address(const WseRun *run, uint32_t core) {
    return core < run->core_controls.size() ? reinterpret_cast<uint64_t>(&run->local(core)) : 0;
}
extern "C" void wse_dma_visible(WseRun *run, uint32_t core) {
    try {
        std::lock_guard lock(run->mutex);
        if (!run->failed && core < run->core_controls.size()) run->advance_arrivals(core);
    } catch (const std::exception &e) {
        run->abort(e.what());
    }
}
extern "C" void wse_destroy_run(WseRun *run) { delete run; }
extern "C" void wse_cancel_run(WseRun *run) {
    if (run) run->abort("peer cancelled the grouped submission");
}
extern "C" uint64_t wse_completed_tasks(const WseRun *run) { return run->completed_tasks(); }
extern "C" const WseEvent *wse_run_events(const WseRun *run, uint32_t worker, uint64_t *count) {
    if (!run || !count) return nullptr;
    if (worker == WSE_RECEIVER_STREAM) {
        *count = run->receiver_events.size();
        return run->receiver_events.data();
    }
    if (worker != UINT32_MAX && worker >= run->events.size()) return nullptr;
    const auto &stream = worker == UINT32_MAX ? run->host_events : run->events[worker];
    *count = stream.size();
    return stream.data();
}

// This frame brackets one physical PE's kernel, including calls into linked libraries.
extern "C" __attribute__((visibility("default"), noinline)) void wse_invoke_pe_kernel(
    uint64_t owner, uint32_t core, uint32_t pe, uint32_t task, uint32_t block, uint64_t entry, int64_t *args
) {
    asm volatile("" : : "r"(owner), "r"(core), "r"(pe), "r"(task), "r"(block) : "memory");
    reinterpret_cast<void (*)(int64_t *)>(entry)(args);
    asm volatile("" : : : "memory");
}

// One completed local transfer is a PE operation outside any kernel.
// The memory collector observes this boundary instead of instrumenting libc.
extern "C" __attribute__((visibility("default"), noinline)) void
wse_copy_local_rows(uint32_t task, const wse::DmaTransfer &t) {
    asm volatile("" : : "r"(task) : "memory");
    for (uint64_t row = 0; row < t.rows; ++row)
        std::memcpy(
            reinterpret_cast<void *>(t.dst + row * t.dst_stride_bytes),
            reinterpret_cast<const void *>(t.src + row * t.src_stride_bytes), t.row_bytes
        );
    asm volatile("" : : : "memory");
}

static void execute_pe(WseRun *run) {
    const int32_t physical_worker = wse::current_worker_id();
    if (physical_worker < 0) throw std::runtime_error("WSE PE has no bound physical identity");
    const auto worker = static_cast<uint32_t>(physical_worker);
    const uint32_t core = worker / WSE_PE_PER_CORE;
    const uint32_t pe = worker % WSE_PE_PER_CORE;
    std::unique_lock lock(run->mutex);
    if (!run->configured) {
        clear_cpu_sim_shared_storage();
        run->record(worker, WseEventKind::CONFIG_READY, UINT64_MAX, 0, run->expected_tasks);
        run->configured = true;
    }
    auto &local = run->local(core);
    if (!local.initialized) {
        for (auto *arrival = local.arrivals; arrival; arrival = arrival->next)
            __atomic_store_n(reinterpret_cast<uint32_t *>(arrival->counter), 0u, __ATOMIC_RELAXED);
        // Before GO the list names first generations to reset. Afterwards
        // it contains only submitted conditions waiting for remote bytes.
        local.arrivals = nullptr;
        local.initialized = true;
        run->record(worker, WseEventKind::CORE_INIT, UINT64_MAX, 0, run->expected_tasks);
    }
    sim_context_set_cluster_id(core);
    sim_context_set_subblock_id(0);
    run->record(worker, WseEventKind::PE_READY);
    ++local.ready;
    if (++run->ready_pes == run->events.size()) {
        run->record(worker, WseEventKind::GO);
        run->go = true;
        run->changed.notify_all();
    }
    run->wait(run->changed, lock, [&] {
        return run->go;
    });
    auto &calendar = local.calendars[pe];
    while (true) {
        auto *current = run->wait_for_work(worker, lock);
        if (!current) break;
        auto &work = *current;
        lock.unlock();
        const auto &plan = *work.task;
        if (local.managed_dma) local.managed_dma->reap(pe);
        // Control nodes have no calendar row. Only transfer rows have no kernel entry.
        const auto *communication =
            plan.entry ? nullptr : reinterpret_cast<const wse::Communication *>(local.base + work.parameters_offset);
        if (communication) {
            const auto *strides = work.strides_offset ?
                                      reinterpret_cast<const wse::CommStride *>(local.base + work.strides_offset) :
                                      nullptr;
            for (uint32_t i = 0; i < work.move_count; ++i) {
                if (run->failed) throw RunAborted{};
                const auto &move = communication[i];
                auto &arrival = *move.arrival;
                const auto stride = strides ? strides[i] : wse::CommStride{1, move.row_bytes, move.row_bytes};
                const bool remote = arrival.core != core;
                const wse::DmaTransfer t{move.dst,
                                         move.src,
                                         stride.rows,
                                         move.row_bytes,
                                         stride.src,
                                         stride.dst,
                                         remote ? arrival.counter : 0};
                if (remote) local.managed_dma->issue(pe, plan.ref, t, move.first_segment);
                else if (t.dst != t.src) wse_copy_local_rows(plan.ref, t);
                // Publish independent conditions before trying to reserve a
                // ticket for the next move. The last move retires the Block.
                if (i + 1 < work.move_count) {
                    std::lock_guard guard(run->mutex);
                    if (run->failed) throw RunAborted{};
                    run->contribute(arrival);
                }
            }
        } else if (work.execute) {
            const uint64_t prepare_begin = run->event_time_ns(3);
            int64_t args[SPMD_GLOBAL_CONTEXT_INDEX + 1]{};
            int index = 0;
            const uint64_t core_base = local.base;
            for (uint32_t i = 0; i < work.tensor_count; ++i)
                args[index++] =
                    reinterpret_cast<int64_t>(reinterpret_cast<Tensor *>(core_base + work.tensors_offset) + i);
            for (uint32_t i = 0; i < work.scalar_count; ++i)
                args[index++] = reinterpret_cast<const uint64_t *>(core_base + work.parameters_offset)[i];
            LocalContext context{};
            context.run_failed = &run->failed;
            context.block_idx = work.block;
            context.block_num = plan.blocks;
            context.thread_num = work.thread_num;
            context.group_count = work.group_count;
            context.task_ref = plan.ref;
            auto &barrier = *run->block_barriers.at({plan.ref, work.block});
            const uint32_t ordinal = work.pe_rank[pe];
            context.block_group = {&barrier, ordinal, work.thread_num, [](void *p, uint32_t rank) {
                                       static_cast<wse::ReusableBarrier *>(p)->sync(rank);
                                   }};

            args[SPMD_LOCAL_CONTEXT_INDEX] = reinterpret_cast<int64_t>(&context);
            args[SPMD_GLOBAL_CONTEXT_INDEX] = reinterpret_cast<int64_t>(&local.global);
            run->record_phase(worker, WseEventKind::PREPARE_ARGUMENTS, work, prepare_begin);
            auto &begin = run->record(worker, WseEventKind::THREAD_BEGIN, plan.ref, work.block, pe);
            begin.monotonic_ns = run->event_time_ns(1);
            run->barrier_event(
                wse::BarrierKind::KERNEL, wse::BarrierEventPhase::BEGIN, worker, plan.ref, work.block, 0, ordinal,
                work.thread_num
            );
            wse_invoke_pe_kernel(run->application_base, core, pe, plan.ref, work.block, plan.entry, args);
            run->barrier_event(
                wse::BarrierKind::KERNEL, wse::BarrierEventPhase::END, worker, plan.ref, work.block, 0, ordinal,
                work.thread_num
            );
            run->record(worker, WseEventKind::THREAD_END, plan.ref, work.block, pe, run->event_time_ns(1));
            if (work.thread_num > 1) barrier.depart(ordinal);
            if (work.group_count) run->groups.depart(run->groups.context, plan.ref, core, pe);
        }
        lock.lock();
        const uint64_t retire_begin = run->event_time_ns(3);
        if (run->failed) throw RunAborted{};
        auto *last_arrival = communication ? communication[work.move_count - 1].arrival : nullptr;
        if (last_arrival && last_arrival->completion) {
            run->record(worker, WseEventKind::BLOCK_END, plan.ref, work.block);
            run->contribute(*last_arrival);
        } else {
            if (last_arrival) __atomic_store_n(&last_arrival->ready, 1u, __ATOMIC_RELEASE);
            const bool single = plan.blocks == 1;
            const auto join = single ? plan.completion : work.block_join;
            const auto role = single ? WseSyncRole::COMPLETION : WseSyncRole::BLOCK_JOIN;
            if (!join.address || run->publish(worker, plan.ref, work.block, join, role)) {
                work.joined = true;
                run->record(worker, WseEventKind::BLOCK_END, plan.ref, work.block);
                if (single || run->publish(worker, plan.ref, work.block, plan.completion, WseSyncRole::COMPLETION))
                    run->complete_task(worker, plan.ref);
                else if (run->managed_sram && work.thread_num > 1) run->changed.notify_all();
            } else if (run->managed_sram) {
                // A managed Block retains all of its lanes until its writes are visible.
                run->wait(run->changed, lock, [&] {
                    return work.joined;
                });
            }
        }
        ++calendar.head;
        calendar.arrived = false;
        run->record_phase(worker, WseEventKind::RETIRE_ROW, work, retire_begin);
        if (run->swimlane_level >= 2)
            run->record(worker, WseEventKind::ROW_RETIRED, plan.ref, work.block, 0, run->event_time_ns(2));
    }
    if (local.managed_dma) {
        lock.unlock();
        local.managed_dma->drain(pe);
        lock.lock();
        if (run->failed) throw RunAborted{};
    }
    if (!run->stop) {
        run->record(worker, WseEventKind::STOP);
        run->stop = true;
    }
    run->record(worker, WseEventKind::QUIESCENT);
    if (++local.quiet == WSE_PE_PER_CORE) {
        local.retired = true;
        run->record(worker, WseEventKind::CORE_RETIRED);
        if (++run->retired_cores == run->core_controls.size()) {
            run->record(worker, WseEventKind::RUN_DONE, UINT64_MAX, 0, run->completed_tasks());
        }
    }
}

extern "C" int wse_execute_pe(WseRun *run, uint32_t worker) {
    if (!run || worker >= run->events.size()) return -1;
    try {
        void *previous = sim_context_get_invocation_context();
        auto *encoded = reinterpret_cast<void *>(static_cast<uintptr_t>(worker) + 1);
        if (sim_context_bind_invocation_context(encoded) != 0)
            throw std::runtime_error("WSE physical PE identity binding failed");
        auto restore = RAIIScopeGuard([previous] {
            if (sim_context_bind_invocation_context(previous) != 0) std::terminate();
        });
        execute_pe(run);
        return 0;
    } catch (const RunAborted &) {
        // The failing PE already published the error and woke the run.
    } catch (const std::exception &error) {
        run->abort(error.what(), worker);
    } catch (...) {
        run->abort("unknown exception", worker);
    }
    return -1;
}
