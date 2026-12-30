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
#include "sim_counter_bindings.h"
#include "wse/collective_group.h"
#include "wse/dma_counter.h"
#include "calendar_sync.h"
#include "communication.h"
#include "intrinsic.h"
#include "wse/host/barrier.h"
#include "wse/pe_identity.h"
#include <chrono>
#include "sram_layout.h"
#include <algorithm>
#include <array>
#include <map>
#include <functional>
#include <cstring>
#include <memory>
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

struct TaskCalendar {
    std::vector<uint32_t> row_by_block;
    uint32_t last_row{};
    uint32_t local_source{UINT32_MAX};
    bool multi_core{}, reclaim_output{}, needs_word{};
    uint64_t first_tick = UINT64_MAX;
    uint64_t finish_tick = 0;
};

// Admission scratch. For a collective, the last contributing row determines
// the earliest legal reader tick, independent of Move order within a row.
struct OutputBinding {
    uint64_t bytes{};
    uint32_t moves{}, tick{};
    wse::CollectiveOutput *output{};
};

// Validate every logical dependency before eliding redundant checks.
// A shared list is ready at the earliest reader, not at its last sibling.
std::vector<std::vector<uint32_t>> ready_checks(
    const WseGraphDescriptor &d, const WseNodePlan *plans, const std::vector<TaskCalendar> &calendar,
    const wse::CalendarRow *rows, const uint32_t *indices, const WseTensorNotify *outputs,
    const std::vector<OutputBinding> &bindings
) {
    if (!d.tensor_wait_count) return {};
    const auto *waits = descriptor_table<WseTensorWait>(d, d.tensor_waits_offset, d.tensor_wait_count);
    for (uint64_t i = 0; i < d.tensor_wait_count; ++i) {
        const auto &w = waits[i];
        if (!w.within(d.notify_count) || w.consumer >= calendar.size())
            throw std::invalid_argument("invalid WSE Tensor arrival wait");
        const auto &task = calendar[w.consumer];
        const auto &plan = plans[w.consumer];
        const bool shared = w.block == WseTensorWait::ALL_BLOCKS;
        if (task.row_by_block.empty() || (!shared && (plan.sync_start || w.block >= plan.blocks)))
            throw std::invalid_argument("invalid WSE Block Tensor arrival wait");
        if (i && (w.consumer < waits[i - 1].consumer ||
                  (w.consumer == waits[i - 1].consumer &&
                   (w.block < waits[i - 1].block || (shared && waits[i - 1].block != w.block)))))
            throw std::invalid_argument("unordered or mixed WSE Tensor waits");
        const auto reader = shared || plan.group_count ? task.first_tick : rows[task.row_by_block[w.block]].tick;
        for (uint32_t j = 0; j < w.count; ++j) {
            const auto index = w.notify_index + j;
            const auto &writer = outputs[index];
            const auto tick = writer.collective() ? bindings[index].tick :
                                                    rows[calendar[writer.producer].row_by_block[writer.block]].tick;
            if (writer.producer >= w.consumer || tick >= reader)
                throw std::invalid_argument("premature WSE calendar Block Tensor read");
        }
    }
    // Walk each Core in execution order. Only its first consumer of a
    // one-shot counter checks the arrival, irrespective of Block IDs.
    std::vector<std::vector<uint32_t>> result(d.calendar_row_count);
    std::vector<uint32_t> seen(d.notify_count, UINT32_MAX);
    for (uint32_t core = 0; core < d.calendar_core_count; ++core) {
        for (uint32_t i = indices[core]; i < indices[core + 1]; ++i) {
            WseTensorWait::for_row(waits, d.tensor_wait_count, rows[i], [&](uint32_t index) {
                const auto id = outputs[index].leader;
                if (!plans[rows[i].task].sync_start && outputs[id].counter.core != core)
                    throw std::invalid_argument("WSE Tensor wait must use a local counter");
                if (seen[id] != core) result[i].push_back(id);
                seen[id] = core;
            });
        }
    }
    return result;
}

// A logical Graph boundary has no Block placement of its own. Choose the closest
// explicitly placed neighbor in the dependency DAG (ties follow node ID). A
// component with no kernel has no device work or SRAM owner and settles at bind.
std::vector<uint32_t> task_owners(
    const WseGraphDescriptor &d, const WseNodePlan *plans, uint32_t count, uint32_t cores,
    std::vector<TaskCalendar> &calendar
) {
    std::vector<uint32_t> owners(count, UINT32_MAX), queue;
    std::vector<std::vector<uint32_t>> neighbors(count);
    for (uint32_t ref = 0; ref < count; ++ref) {
        const auto &plan = plans[ref];
        if (plan.host_done && plan.wait_count) throw std::invalid_argument("host-completed WSE task has waits");
        if (wse::has_calendar_row(plan)) {
            const auto *blocks = descriptor_table<WseBlockPlan>(d, plan.block_plans_offset, plan.block_plan_count);
            if (blocks[0].core_id >= cores) throw std::invalid_argument("invalid WSE Block Core");
            owners[ref] = blocks[0].core_id;
            calendar[ref].local_source = d.serial_source_core(plan);
            calendar[ref].multi_core = plan.entry && calendar[ref].local_source == UINT32_MAX;
            queue.push_back(ref);
        }
        const auto *waits = descriptor_table<uint32_t>(d, plan.waits_offset, plan.wait_count);
        for (uint32_t i = 0; i < plan.wait_count; ++i) {
            const uint32_t producer = waits[i];
            if (producer >= ref || plans[producer].host_done) throw std::invalid_argument("invalid WSE calendar wait");
            // Keep the logical fanin for scheduling even when row order covers it.
            auto &source = calendar[producer];
            const auto &comm = d.communication(plans[producer]);
            const auto local = comm.single_push() ? comm.dst_core : source.local_source;
            if (!wse::has_calendar_row(plan) || calendar[ref].multi_core || (plan.comm_index && plan.blocks > 1) ||
                local != owners[ref])
                source.needs_word = true;
            if (wse::has_calendar_row(plan) && wse::has_calendar_row(plans[producer])) continue;
            neighbors[ref].push_back(producer);
            neighbors[producer].push_back(ref);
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

uint32_t work_participants(const wse::Work &work) {
    return work.task->mode == WseKernelMode::SINGLE_THREAD ? 1u : work.thread_num;
}

struct RunAborted {};

struct CoreDispatch {
    std::mutex mutex;
    std::condition_variable work_ready;
    std::condition_variable block_done;
    uint64_t generation = 0;
    wse::Work *current_work = nullptr;
    uint32_t active_mask = 0;
    std::array<uint32_t, CORE_MAX_TENSOR_ARGS> issued_bytes{};
    uint32_t remaining = 0;
    uint32_t reported_mask = 0;
    bool stopping = false;
    bool executor_quiet = false;
};
}  // namespace

struct WseRun {
    // Graph-sized execution state lives in the Core calendars and the chip synchronization window.
    // Mutexes and worker handshake fields stay on the host and are never copied into SRAM.
    std::vector<wse::CoreControl *> core_controls;
    std::vector<std::unique_ptr<CoreDispatch>> dispatch;
    void *observer_context{};
    decltype(WseCalendarBinding::observe) observe_event{};
    const uint32_t core_count;
    const uint64_t expected_tasks;
    const uint32_t swimlane_level;
    const uint64_t application_base;  // Kernel ABI origin for the whole application Buffer.
    // Task totals are diagnostic. The end-of-run rendezvous counts Cores.
    uint64_t completed = 0;
    // No chip sync word for distributed leaves. In a capture only the
    // simulator tracks exact Task exit. Otherwise the Core join counts them.
    uint32_t deferred = 0;
    mutable std::vector<uint32_t> leaf_blocks;
    uint32_t ready_threads = 0, drained_cores = 0, retired_cores = 0;
    uint64_t ready_conditions = 0;
    bool configured = false, go = false, stop = false;
    std::atomic<bool> failed{false};
    std::vector<WseEvent> host_events;
    // DMA callbacks must not append to a PE's trace while it is in a kernel.
    std::vector<WseEvent> receiver_events;
    mutable std::mutex mutex;
    std::condition_variable changed, finished;
    std::atomic<uint64_t> sequence{0};
    std::vector<std::vector<WseEvent>> events;
    std::map<std::pair<uint64_t, uint32_t>, std::unique_ptr<wse::ReusableBarrier>> block_barriers;
    std::map<uint64_t, std::unique_ptr<wse::ReusableBarrier>> start_barriers;
    std::map<std::pair<uint64_t, uint32_t>, uint32_t> start_ranks;
    wse::GroupPort groups{};
    wse::SaPort sa{};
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

    uint32_t pe_streams() const { return core_count * WSE_PE_PER_CORE; }
    uint32_t executor_stream(uint32_t core) const { return pe_streams() + core; }
    CoreDispatch &core_dispatch(uint32_t core) const { return *dispatch[core]; }

    template <class Predicate>
    void wait(std::condition_variable &condition, std::unique_lock<std::mutex> &lock, Predicate ready) {
        condition.wait(lock, [&] {
            return failed || ready();
        });
        if (failed) throw RunAborted{};
    }

    void wake_core_waiters() {
        for (auto &slot : dispatch) {
            std::lock_guard lock(slot->mutex);
            slot->stopping = true;
            slot->work_ready.notify_all();
            slot->block_done.notify_all();
        }
    }

    void abort(const char *reason, uint32_t worker = UINT32_MAX) {
        {
            std::lock_guard lock(mutex);
            if (failed) return;
            failed = true;
        }
        changed.notify_all();
        finished.notify_all();
        wake_core_waiters();
        for (auto &[_, barrier] : block_barriers)
            barrier->abort();
        for (auto &[_, barrier] : start_barriers)
            barrier->abort();
        if (sa.context) sa.abort(sa.context);
        if (groups.context) groups.abort(groups.context, reason);
        if (worker == UINT32_MAX) std::fprintf(stderr, "WSE run cancelled: %s\n", reason);
        else if (worker >= pe_streams())
            std::fprintf(stderr, "WSE Core %u failed: %s\n", worker - pe_streams(), reason);
        else std::fprintf(stderr, "WSE PE %u failed: %s\n", worker, reason);
    }

    wse::CoreControl &local(uint32_t core) const { return *core_controls[core]; }
    wse::NotifySlot &subscription(WseCounterRef counter) const { return local(counter.core).subscriptions[counter.id]; }
    wse::Invocation invocation(uint32_t core, int32_t pe) const {
        const auto &access = local(core).access;
        const auto *regions = reinterpret_cast<const wse::SramRegion *>(application_base + access.regions_offset);
        wse::Invocation ctx{static_cast<int32_t>(core), pe, regions, access.region_count};
        for (uint32_t i = 0; i < ctx.count; ++i) {
            ctx.first = std::min(ctx.first, regions[i].base);
            ctx.end = std::max(ctx.end, regions[i].runtime_base);
        }
        return ctx;
    }

    uint64_t completed_tasks() const { return completed; }
    void capture_sync(
        uint32_t stream, uint32_t task, uint32_t block, wse::SyncCondition condition, WseSyncRole role,
        WseSyncOperation operation, uint32_t previous, uint32_t value
    ) {
        if (swimlane_level < 2 ||
            (operation == WseSyncOperation::LOAD && value != condition.target && swimlane_level < 3))
            return;
        sync_records[stream].push_back(
            {sequence.fetch_add(1), event_time_ns(2),
             calendar_offset + (reinterpret_cast<uintptr_t>(condition.address) - calendar_sync.base), task, block,
             previous, value, condition.target, role, operation}
        );
    }

    bool observe(uint32_t stream, uint32_t task, uint32_t block, wse::SyncCondition condition, WseSyncRole role) {
        const uint32_t value = __atomic_load_n(condition.address, __ATOMIC_ACQUIRE);
        // A later notification round satisfies earlier waits. Chip sync words can wrap.
        if (!condition.increments) return value >= condition.target;
        capture_sync(stream, task, block, condition, role, WseSyncOperation::LOAD, 0, value);
        return value == condition.target;
    }

    // The final contributor publishes the target after recording TASK_DONE.
    bool contribute(uint32_t stream, uint32_t task, uint32_t block, wse::SyncCondition condition) {
        if (!condition.address) return true;
        if (condition.increments == 1) return true;
        // Retirement is serialized under the Run lock. Unsigned distance handles a wrapping target.
        const uint32_t previous = __atomic_load_n(condition.address, __ATOMIC_ACQUIRE);
        const uint32_t remaining = condition.target - previous;
        if (!remaining || remaining > condition.increments)
            throw std::runtime_error("WSE completion word outside its bound range");
        if (remaining == 1) return true;
        __atomic_fetch_add(condition.address, 1u, __ATOMIC_RELEASE);
        capture_sync(
            stream, task, block, condition, WseSyncRole::COMPLETION, WseSyncOperation::ADD, previous, previous + 1
        );
        return false;
    }

    void publish_target(uint32_t stream, uint32_t task, uint32_t block, wse::SyncCondition condition) {
        if (!condition.address) return;
        const uint32_t previous = condition.target - 1;
        if (condition.increments == 1) __atomic_store_n(condition.address, condition.target, __ATOMIC_RELEASE);
        else __atomic_fetch_add(condition.address, 1u, __ATOMIC_RELEASE);
        capture_sync(
            stream, task, block, condition, WseSyncRole::COMPLETION,
            condition.increments == 1 ? WseSyncOperation::STORE : WseSyncOperation::ADD, previous, condition.target
        );
    }

    bool dependencies_ready(uint32_t stream, const wse::TaskRecord &task, const wse::Work *work = nullptr) {
        const uint32_t block = work ? work->block : UINT32_MAX;
        for (uint32_t i = 0; i < task.predecessor_count; ++i)
            if (!observe(stream, task.ref, block, task.predecessors[i], WseSyncRole::PREDECESSOR)) return false;
        if (work) {
            for (uint32_t i = 0; i < work->wait_count; ++i)
                if (!observe(stream, task.ref, block, work->conditions[i], WseSyncRole::PREDECESSOR)) return false;
        }
        return true;
    }
    // Protected by the scheduler lock. A tensor may become readable before its producer exits.
    uint64_t progress() const { return completed_tasks() + ready_conditions; }
    void wait_for_progress(std::unique_lock<std::mutex> &lock) {
        // A sync word can change without a notification on this Run's condition.
        // Only executors with pending dependencies need a bounded recheck.
        const auto before = progress();
        changed.wait_for(lock, std::chrono::milliseconds(1), [&] {
            return failed || progress() != before;
        });
    }
    void complete_task(uint32_t core, const wse::TaskRecord &task, const wse::Work *last = nullptr) {
        const auto stream = executor_stream(core);
        const auto count = ++completed;
        auto &event = record(
            stream, core, UINT32_MAX, WseEventKind::TASK_DONE, task.ref, last ? last->block : 0, count, event_time_ns(2)
        );
        if (last) stamp_work(event, *last, UINT32_MAX, local(core).head + 1);
        if (task.completion.address) publish_target(stream, task.ref, last ? last->block : UINT32_MAX, task.completion);
        // A local leaf cannot unblock a successor. Rowless controls may
        // have been advanced on behalf of a sleeping Core.
        if (task.completion.address || !last) changed.notify_all();
    }
    void finish_chain(std::unique_lock<std::mutex> &lock) {
        if (++drained_cores == core_count) {
            completed += deferred;
            deferred = 0;
            if (completed != expected_tasks) throw std::runtime_error("WSE incomplete Task retirement at Core drain");
            finished.notify_all();
            return;
        }
        wait(finished, lock, [&] {
            return drained_cores == core_count;
        });
    }
    bool advance_controls(uint32_t core, uint32_t owner) {
        const uint32_t stream = executor_stream(core);
        auto &first = local(owner).first_control;
        bool pending = false;
        // Controls follow dependency order. A later publication cannot release a skipped exit,
        // but an independent entry behind that exit may already be ready.
        for (auto **link = &first; *link;) {
            auto &task = **link;
            if (dependencies_ready(stream, task)) {
                *link = task.next_control;
                complete_task(core, task);
            } else {
                pending = true;
                link = &task.next_control;
            }
        }
        return pending;
    }
    // The Run lock serializes local delivery, DMA callbacks and Task completion.
    void publish_delivery(uint32_t core, const wse::Communication &move, uint32_t bytes) {
        const auto &task = *move.task;
        const auto *output = move.output;
        record(
            WSE_RECEIVER_STREAM, core, UINT32_MAX, WseEventKind::COMM_ARRIVED, task.ref, output ? output->index : 0,
            bytes, event_time_ns(1)
        );
        if (output && --*output->remaining_outputs) {
            ++ready_conditions;
            return;
        }
        const auto count = ++completed;
        record(WSE_RECEIVER_STREAM, core, UINT32_MAX, WseEventKind::TASK_DONE, task.ref, 0, count, event_time_ns(2));
        publish_target(executor_stream(core) + core_count, task.ref, 0, task.completion);
    }

    // DMA can finish before the last Move is issued or after its row retires.
    // Check the receiver on both transitions and publish each threshold once.
    void publish_arrival(uint32_t core, uint32_t id) {
        auto &home = local(core);
        auto &slot = home.subscriptions[id];
        const auto previous = __atomic_load_n(&slot.ready, __ATOMIC_RELAXED);
        if (previous == slot.target) return;
        const auto *word = reinterpret_cast<const uint32_t *>(home.counter_base) + id;
        if (__atomic_load_n(word, __ATOMIC_ACQUIRE) < slot.target) return;
        --home.pending_arrivals;
        if (slot.sender) publish_delivery(core, *slot.sender, slot.target - previous);
        else ++ready_conditions;
        __atomic_store_n(&slot.ready, slot.target, __ATOMIC_RELEASE);
        changed.notify_all();
    }

    void arm_delivery(const wse::Communication &move) {
        const auto &plan = move.plan;
        const auto core = plan.dst_core;
        auto *output = move.output;
        if (output && !output->bytes) {
            publish_delivery(core, move, 0);
            __atomic_store_n(&output->local_ready, 1u, __ATOMIC_RELEASE);
            changed.notify_all();
            return;
        }
        // The final contribution may be a local copy to a mixed output.
        const auto id = output ? output->counter_id : plan.counter_id;
        auto &slot = local(core).subscriptions[id];
        slot.sender = &move;
        slot.target = output ? output->bytes : plan.target;
        publish_arrival(core, id);
    }

    void stamp_work(WseEvent &event, const wse::Work &work, uint32_t rank, uint64_t generation) {
        event.mode = work.task->mode;
        event.tick = work.tick;
        event.participants = work_participants(work);
        event.rank = rank;
        event.generation = generation;
        if (observe_event) observe_event(observer_context, event);
    }

    void begin_block(uint32_t stream, uint32_t core, wse::Work &work, uint64_t generation) {
        if (work.started) return;
        work.started = true;
        const auto pe = stream < pe_streams() ? stream % WSE_PE_PER_CORE : UINT32_MAX;
        auto &event = record(
            stream, core, pe, WseEventKind::BLOCK_BEGIN, work.task->ref, work.block, work_participants(work),
            event_time_ns(2)
        );
        stamp_work(event, work, pe == UINT32_MAX ? UINT32_MAX : work.pe_rank[pe], generation);
        if (!work.execute) {
            auto &skipped = record(
                stream, core, UINT32_MAX, WseEventKind::BLOCK_SKIPPED, work.task->ref, work.block, 0, event_time_ns(2)
            );
            stamp_work(skipped, work, UINT32_MAX, generation);
        }
    }

    void evaluate_block(wse::Work &work) {
        auto &task = *work.task;
        work.started = false;
        work.execute = !task.has_predicate ||
                       DispatchPredicate{
                           task.predicate.addr, task.predicate.target, task.predicate.elem_size,
                           static_cast<PredicateOp>(task.predicate.op)
                       }
                           .pass();
    }

    const wse::Communication *communication(uint32_t core, const wse::Work &work) const {
        // Rowless controls never dispatch. Only transfer rows have no kernel entry.
        if (work.task->entry) return nullptr;
        return reinterpret_cast<const wse::Communication *>(local(core).base + work.parameters_offset);
    }

    void retire_block(uint32_t core, wse::Work &work, uint64_t generation) {
        auto &task = *work.task;
        const uint32_t stream = executor_stream(core);
        const uint64_t retire_begin = event_time_ns(3);
        // Only this Task's later rows on this Core can consume its Core-local subscriptions.
        if (sa.context && task.entry && work.tick == task.last_tick) sa.depart(sa.context, task.ref, core);
        if (work.has_notify) {
            // Check the producer's byte contract after every participant has returned,
            // before publishing Block or Task completion.
            const auto base = local(core).base;
            const auto *table = reinterpret_cast<const uint64_t *>(base + work.parameters_offset) + work.scalar_count;
            const auto *tensors = reinterpret_cast<const Tensor *>(base + work.tensors_offset);
            for (uint32_t i = 0; i < work.tensor_count; ++i) {
                if (!table[i]) continue;
                const auto bytes = core_dispatch(core).issued_bytes[i];
                const auto expected = tensors[i].nbytes();
                if (bytes != expected)
                    throw std::runtime_error(
                        "WSE output notification mismatch: task=" + std::to_string(task.ref) +
                        " block=" + std::to_string(work.block) + " slot=" + std::to_string(i) +
                        " expected=" + std::to_string(expected) + " actual=" + std::to_string(bytes)
                    );
            }
        }
        auto &ended =
            record(stream, core, UINT32_MAX, WseEventKind::BLOCK_END, task.ref, work.block, 0, event_time_ns(2));
        stamp_work(ended, work, UINT32_MAX, generation);
        if (const auto *moves = communication(core, work); moves && (moves->output || moves->plan.single_push())) {
            // Every Block holds its last contribution until retirement. Thus the
            // Task cannot complete while any of its rows is still running.
            const auto &last = moves[work.tensor_count / 2 - 1];
            if (!last.output || last.output->finish_move()) arm_delivery(last);
        } else if (work.retirement == wse::Retirement::TRACE) {
            if (--leaf_blocks[task.ref] == 0) complete_task(core, task, &work);
        } else if (work.retirement == wse::Retirement::COMPLETE &&
                   contribute(stream, task.ref, work.block, task.completion)) {
            complete_task(core, task, &work);
        }
        record_phase(stream, core, UINT32_MAX, WseEventKind::RETIRE_ROW, work, retire_begin, generation);
        if (swimlane_level >= 2) {
            auto &retired =
                record(stream, core, UINT32_MAX, WseEventKind::ROW_RETIRED, task.ref, work.block, 0, event_time_ns(2));
            stamp_work(retired, work, UINT32_MAX, generation);
        }
        ++local(core).head;
    }

    void fill_kernel_args(uint32_t core, const wse::Work &work, int64_t *args, LocalContext &context) {
        auto &home = local(core);
        int index = 0;
        const uint64_t core_base = home.base;
        for (uint32_t i = 0; i < work.tensor_count; ++i)
            args[index++] = reinterpret_cast<int64_t>(reinterpret_cast<Tensor *>(core_base + work.tensors_offset) + i);
        for (uint32_t i = 0; i < work.scalar_count; ++i)
            args[index++] = reinterpret_cast<const uint64_t *>(core_base + work.parameters_offset)[i];
        context.run_failed = &failed;
        context.output_mask = work.output_mask;
        if (work.has_notify) {
            context.issued_bytes = core_dispatch(core).issued_bytes.data();
            context.notify_context = this;
            context.store_complete = [](void *state, uint32_t receiver, uint64_t counter, uint32_t bytes) {
                // DMA accounts for its own chunks. A synchronous store contributes once, on success.
                wse::detail::add_counter_bytes(reinterpret_cast<uint32_t *>(counter), bytes);
                wse_notify_visible(static_cast<WseRun *>(state), receiver, counter);
            };
            context.output_counters =
                reinterpret_cast<const uint64_t *>(core_base + work.parameters_offset) + work.scalar_count;
        }
        context.block_idx = static_cast<int32_t>(work.block);
        context.block_num = static_cast<int32_t>(work.task->blocks);
        context.thread_num = static_cast<int32_t>(work_participants(work));
        context.group_count = work.group_count;
        context.task_ref = work.task->ref;
        context.core_id = static_cast<int32_t>(core);
        context.kernel_error = 0;
        args[SPMD_LOCAL_CONTEXT_INDEX] = reinterpret_cast<int64_t>(&context);
        args[SPMD_GLOBAL_CONTEXT_INDEX] = reinterpret_cast<int64_t>(&home.global);
    }

    void check_kernel_status(const LocalContext &context) {
        if (failed) throw RunAborted{};
        if (context.kernel_error)
            throw std::runtime_error("WSE kernel reported error " + std::to_string(context.kernel_error));
    }

    WseRun(
        const WseGraphDescriptor *d, uint32_t cores, const wse::SramRegion *storage, uint32_t region_count,
        const wse::SramAllocation *allocations, uint32_t allocation_count, const WseCalendarBinding &binding,
        uint32_t level, const wse::DmaPort *dma_ports, const wse::GlobalMemoryWindow *global_windows,
        size_t global_window_count, const wse::GroupPort *group_port, const wse::BarrierTracePort *trace_port,
        const wse::SaPort *sa_port
    ) :
        core_count(cores),
        expected_tasks(d->expected_tasks),
        swimlane_level(level),
        application_base(storage->base),
        events(cores * WSE_PE_PER_CORE + cores),
        calendar_sync{binding.memory.runtime_base, binding.memory.reserve},
        calendar_offset(binding.memory.capacity - binding.memory.reserve),
        // A receiver callback may run concurrently with its Core's executor.
        sync_records(level >= 2 ? cores * WSE_PE_PER_CORE + 2 * cores : 0) {
        dispatch.reserve(cores);
        observer_context = binding.observer_context;
        observe_event = binding.observe;
        for (uint32_t core = 0; core < cores; ++core)
            dispatch.push_back(std::make_unique<CoreDispatch>());
        if (sa_port) {
            if (!sa_port->context || !sa_port->init || !sa_port->publish || !sa_port->subscribe || !sa_port->wait ||
                !sa_port->depart || !sa_port->abort)
                throw std::invalid_argument("incomplete WSE SA port");
            sa = *sa_port;
        }
        if (group_port) groups = *group_port;
        if (trace_port) trace = *trace_port;
        auto bind_completion = [&](uint32_t task, uint32_t increments) {
            const auto word = binding.assign(binding.context, task, UINT32_MAX, increments, WseSyncRole::COMPLETION);
            if (word.offset < calendar_offset || word.offset - calendar_offset >= calendar_sync.bytes ||
                word.offset % sizeof(uint32_t) || word.target != word.initial + increments)
                throw std::invalid_argument("WSE calendar word outside the calendar sync region");
            return wse::SyncCondition{
                reinterpret_cast<uint32_t *>(calendar_sync.base + (word.offset - calendar_offset)), word.target,
                increments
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
        if (!indices || indices[0] != 0 || indices[cores] != d->calendar_row_count ||
            !std::is_sorted(indices, indices + cores + 1))
            throw std::invalid_argument("invalid WSE calendar boundaries");
        const auto *pools = descriptor_table<WsePoolPlan>(*d, d->pool_offset, d->pool_count);
        const wse::SimCounterBindings counters(pools, d->pool_count, cores);
        std::vector<std::vector<uint32_t>> counter_owners(cores);
        // Physical ranges protect the simulated words from ordinary tensor accesses.
        std::map<uint64_t, uint64_t> counter_ranges;
        for (uint64_t i = 0; i < d->pool_count; ++i) {
            const auto &pool = pools[i];
            const auto &region = storage[pool.core];
            if (pool.base < region.base || pool.base + pool.bytes > region.runtime_base)
                throw std::invalid_argument("WSE counter pool outside destination Core");
            if (!pool.counter_count) continue;
            counter_owners[pool.core].assign(pool.counter_count, UINT32_MAX);
            counter_ranges.emplace(pool.base + pool.bytes, counters.address({pool.core, 0}));
        }
        const auto *moves = descriptor_table<WseCommPlan>(*d, d->comm_offset, d->comm_count);
        const auto *notifications = descriptor_table<WseTensorNotify>(*d, d->notify_offset, d->notify_count);
        std::vector<OutputBinding> bindings;
        uint64_t expected_comm = 0;
        uint64_t expected_rows = 0;
        for (uint32_t ref = 0; ref < count; ++ref) {
            const auto &plan = source_plans[ref];
            if (const auto *error =
                    wse::kernel_mode_error(plan.mode, plan.sync_start, plan.group_count || plan.groups_offset))
                throw std::invalid_argument(std::string(error) + " for task " + std::to_string(ref));
            if (plan.sync_start > 1 ||
                (plan.sync_start && (!plan.entry || plan.blocks < 2 || plan.blocks > cores || plan.has_predicate)))
                throw std::invalid_argument("invalid WSE synchronous SPMD task");
            if (plan.mode == WseKernelMode::SINGLE_THREAD && !plan.entry)
                throw std::invalid_argument("invalid WSE SINGLE_THREAD task " + std::to_string(ref));
            if (plan.comm_index) {
                if (plan.comm_index != expected_comm + 1 || plan.entry || !plan.blocks ||
                    plan.blocks != plan.block_plan_count || plan.has_predicate || plan.group_count)
                    throw std::invalid_argument("invalid WSE communication Task");
                const auto *placements = descriptor_table<WseBlockPlan>(*d, plan.block_plans_offset, plan.blocks);
                const auto first = expected_comm;
                for (uint32_t b = 0; b < plan.blocks; ++b) {
                    const auto tensors = placements[b].tensor_count;
                    if (!tensors || tensors % 2 || tensors / 2 > d->comm_count - expected_comm)
                        throw std::invalid_argument("invalid WSE communication Move count");
                    expected_comm += tensors / 2;
                }
                for (auto i = first; i < expected_comm; ++i) {
                    const auto &move = moves[i];
                    if (move.kind == WseCommKind::NONE || move.kind > WseCommKind::WRITE_WITH_NOTIFY)
                        throw std::invalid_argument("invalid WSE communication kind");
                    if (!move.grouped()) {
                        if (expected_comm != first + 1) throw std::invalid_argument("missing WSE communication output");
                        continue;
                    }
                    if (move.notify_index >= d->notify_count || move.generation || move.reclaim_before != UINT32_MAX)
                        throw std::invalid_argument("invalid WSE communication output");
                    const auto &n = notifications[move.notify_index];
                    if (!n.collective() || n.producer != ref || n.counter.core != move.dst_core)
                        throw std::invalid_argument("WSE communication output owner mismatch");
                    if (bindings.empty()) bindings.resize(d->notify_count);
                    auto &binding = bindings[move.notify_index];
                    ++binding.moves;
                    if (move.kind == WseCommKind::WRITE_WITH_NOTIFY) {
                        if (move.counter_id != n.counter.id || move.target != n.bytes)
                            throw std::invalid_argument("WSE communication counter mismatch");
                        binding.bytes += wse::write_notify_bytes(counters.bind(move).transfer);
                    }
                }
            }
            const auto comm = counters.bind(d->communication(plan));
            if (comm.single_push()) {
                const auto bytes = wse::write_notify_bytes(comm.transfer);
                auto &owner = counter_owners[comm.dst_core][comm.counter_id];
                const bool fresh = owner == UINT32_MAX;
                if (!dma_ports || fresh != (comm.generation == 0) || (fresh && comm.target != bytes))
                    throw std::invalid_argument("invalid WSE communication Core, DMA port or counter");
                if (!fresh) {
                    const auto &last = d->communication(source_plans[owner]);
                    const auto *waits = descriptor_table<uint32_t>(*d, plan.waits_offset, plan.wait_count);
                    if (!last.single_push() || owner != comm.previous || comm.generation != last.generation + 1 ||
                        last.target > UINT32_MAX - bytes || comm.target != last.target + bytes || !plan.wait_count ||
                        std::find(waits, waits + plan.wait_count, owner) == waits + plan.wait_count)
                        throw std::invalid_argument("unordered WSE notification rounds");
                }
                owner = ref;
            }
            if (wse::has_calendar_row(plan)) {
                if (plan.host_done || !plan.blocks || plan.block_plan_count != plan.blocks)
                    throw std::invalid_argument("WSE requires a placement for every kernel Block");
                expected_rows += plan.blocks;
            } else if (plan.block_plan_count || plan.block_plans_offset) {
                throw std::invalid_argument("WSE control nodes cannot carry Block placements");
            }
        }
        if (expected_comm != d->comm_count) throw std::invalid_argument("WSE communication count mismatch");
        if (expected_rows != d->calendar_row_count) throw std::invalid_argument("WSE calendar Block count mismatch");
        ImageBuilder image(storage, cores);
        std::vector<TaskCalendar> calendar(count);
        const auto owners = task_owners(*d, source_plans, count, cores, calendar);
        std::vector<wse::SyncCondition> done(count);
        std::vector<wse::TaskRecord *> control_tails(cores);
        for (uint32_t core = 0; core < cores; ++core) {
            const uint32_t begin = indices[core], end = indices[core + 1];
            if (begin > end || end > d->calendar_row_count)
                throw std::invalid_argument("invalid WSE Core calendar range");
            auto *c = image.objects<wse::CoreControl>(core, 1, WseSectionKind::CORE_CONTROL);
            core_controls.push_back(c);
            c->counter_count = counter_owners[core].size();
            if (c->counter_count) {
                c->counter_base = counters.address({core, 0});
                c->subscriptions =
                    image.objects<wse::NotifySlot>(core, c->counter_count, WseSectionKind::COMMUNICATION);
            }
            c->base = storage[core].base;
            c->head = 0;
            c->size = end - begin;
            c->global = {
                application_base,
                reinterpret_cast<uint64_t>(&c->access) - application_base,
                {binding.memory.base, calendar_offset},
                dma_ports ? dma_ports[core] : wse::DmaPort{},
                groups,
                sa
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
                const auto row_location = [&] {
                    return " task=" + std::to_string(row.task) + " block=" + std::to_string(row.block) +
                           " core=" + std::to_string(core) + " tick=" + std::to_string(row.tick);
                };
                if (row.task >= count || row.tick == UINT32_MAX || (i > begin && row.tick <= rows[i - 1].tick))
                    throw std::invalid_argument("invalid WSE calendar row" + row_location());
                const auto &plan = source_plans[row.task];
                if (!wse::has_calendar_row(plan) || plan.host_done || plan.blocks > INT16_MAX ||
                    row.block >= plan.blocks)
                    throw std::invalid_argument("invalid WSE calendar Block" + row_location());
                const auto *blocks = descriptor_table<WseBlockPlan>(*d, plan.block_plans_offset, plan.block_plan_count);
                const auto &placement = blocks[row.block];
                if (plan.comm_index && (placement.thread_num != 1 || placement.group_count || placement.scalar_count))
                    throw std::invalid_argument("invalid WSE communication row");
                if (placement.core_id != core || placement.group_count != plan.group_count ||
                    !wse::valid_block_placement(placement, plan.mode))
                    throw std::invalid_argument(
                        "invalid WSE calendar Block placement" + row_location() +
                        " mode=" + wse_kernel_mode_name(plan.mode)
                    );
                auto &task = calendar[row.task];
                const auto &comm = d->communication(plan);
                if (comm.reclaim_before != UINT32_MAX) {
                    const auto next = comm.reclaim_before;
                    if (comm.kind != WseCommKind::WRITE_WITH_NOTIFY || next <= row.task || next >= count ||
                        !source_plans[next].entry || source_plans[next].blocks != 1 || owners[next] != core ||
                        !calendar[next].row_by_block.empty())
                        throw std::invalid_argument("invalid WSE output ring writer");
                    calendar[next].reclaim_output = true;
                }
                if (task.row_by_block.empty()) task.row_by_block.resize(plan.blocks, UINT32_MAX);
                if (task.row_by_block[row.block] != UINT32_MAX)
                    throw std::invalid_argument("duplicate WSE calendar Block" + row_location());
                task.row_by_block[row.block] = i;
                task.last_row = i;
                task.first_tick = std::min(task.first_tick, uint64_t{row.tick});
                task.finish_tick = std::max(task.finish_tick, uint64_t{row.tick} + 1);
            }
        }
        std::vector<wse::SramAllocation> used_allocations;
        auto publish_window = [&](const wse::SramAllocation &a) {
            if (std::none_of(used_allocations.begin(), used_allocations.end(), [&](const auto &old) {
                    return old.base == a.base;
                }))
                used_allocations.push_back(a);
        };
        auto publish_peer = [&](uint32_t device, uint32_t core) {
            bool found = false;
            for (uint32_t i = 0; i < allocation_count; ++i) {
                const auto &a = allocations[i];
                if (a.device_id != device || a.owner % cores != core) continue;
                publish_window(a);
                found = true;
            }
            return found;
        };
        const auto *peers =
            descriptor_table<wse::CollectiveMember>(*d, d->collective_peers_offset, d->collective_peer_count);
        for (uint64_t m = 0; m < d->collective_peer_count; ++m) {
            if (!publish_peer(peers[m].device_id, peers[m].core_id))
                throw std::invalid_argument("Missing remote collective SRAM window");
        }
        const auto *definitions = descriptor_table<WseGroupPlan>(*d, d->groups_offset, d->group_count);
        std::vector<bool> published(d->group_count);
        auto validate_allocation = [&](uint64_t address, uint64_t bytes, uint32_t owner = UINT32_MAX) {
            for (uint32_t i = 0; i < allocation_count; ++i) {
                const auto &a = allocations[i];
                if (owner != UINT32_MAX && owner != a.owner) continue;
                if (address < a.base || address - a.base > a.bytes || bytes > a.bytes - (address - a.base)) continue;
                publish_window(a);
                return;
            }
            throw std::invalid_argument("WSE tensor names unallocated or private SRAM");
        };
        auto validate_storage = [&](uint64_t address, uint64_t bytes, uint32_t reader = UINT32_MAX) {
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
                if (address < r.base + r.capacity - r.reserve && (address >= r.base || address + bytes > r.base)) {
                    if (reader != UINT32_MAX && reader != i)
                        throw std::invalid_argument("WSE predicate cannot read remote SRAM");
                    is_sram = true;
                }
            }
            if (!is_sram) throw std::invalid_argument("WSE tensor must reside in application SRAM or global memory");
            validate_allocation(address, bytes);
        };
        // Core initialization clears the full issued range, including gaps between active IDs.
        for (uint64_t i = 0; i < d->pool_count; ++i) {
            const auto &home = local(pools[i].core);
            if (home.counter_count)
                validate_allocation(
                    home.counter_base, wse::SimCounterBindings::bytes(home.counter_count), pools[i].core
                );
        }
        if (!bindings.empty()) {
            for (uint32_t ref = 0; ref < count; ++ref) {
                const auto &plan = source_plans[ref];
                if (!d->communication(plan).grouped()) continue;
                const auto *blocks = descriptor_table<WseBlockPlan>(*d, plan.block_plans_offset, plan.blocks);
                uint32_t offset = 0;
                for (uint32_t b = 0; b < plan.blocks; ++b) {
                    const auto tick = rows[calendar[ref].row_by_block[b]].tick;
                    for (uint32_t j = 0; j < blocks[b].tensor_count / 2; ++j) {
                        auto &last = bindings[d->communication(plan, offset++).notify_index].tick;
                        last = std::max(last, tick);
                    }
                }
            }
        }
        for (uint64_t i = 0; i < d->notify_count; ++i) {
            const auto &n = notifications[i];
            if (n.collective()) {
                if (n.producer >= count || n.counter.core >= cores || n.leader != i || n.target != n.bytes ||
                    bindings.empty() || !bindings[i].moves || bindings[i].bytes != n.bytes)
                    throw std::invalid_argument("invalid WSE communication contributions");
                if (n.bytes) {
                    counters.address(n.counter);
                    auto &owner = counter_owners[n.counter.core][n.counter.id];
                    if (!dma_ports || owner != UINT32_MAX)
                        throw std::invalid_argument("invalid WSE communication output counter");
                    owner = n.producer;
                    ++local(n.counter.core).pending_arrivals;
                } else if (n.counter.id != UINT32_MAX) {
                    throw std::invalid_argument("unexpected local WSE notification counter");
                }
                continue;
            }
            counters.address(n.counter);  // Validate the logical ID before indexing its subscription.
            auto &owner = counter_owners[n.counter.core][n.counter.id];
            auto &slot = subscription(n.counter);
            if (!d->pool_count || !dma_ports || !n.bytes || n.producer >= count || !source_plans[n.producer].entry ||
                n.block >= source_plans[n.producer].blocks || n.leader > i)
                throw std::invalid_argument("invalid WSE Tensor notification");
            if (n.leader == i) {
                if (owner != UINT32_MAX || n.target < n.bytes)
                    throw std::invalid_argument("invalid WSE Tensor counter");
                owner = n.producer;
                ++local(n.counter.core).pending_arrivals;
            } else {
                const auto &leader = notifications[n.leader];
                if (leader.collective() || leader.leader != n.leader || &subscription(leader.counter) != &slot ||
                    n.bytes > leader.target - slot.target)
                    throw std::invalid_argument("invalid shared WSE Tensor counter");
            }
            slot.target += n.bytes;
        }
        for (uint64_t i = 0; i < d->notify_count; ++i)
            if (const auto &n = notifications[i];
                !n.collective() && n.leader == i && subscription(n.counter).target != n.target)
                throw std::invalid_argument("invalid WSE Tensor threshold");
        const auto checks = ready_checks(*d, source_plans, calendar, rows, indices, notifications, bindings);
        const std::vector<uint32_t> no_checks;
        uint64_t next_output = 0;
        auto check_counter_alias = [&](uint64_t address, uint64_t bytes) {
            const auto it = counter_ranges.upper_bound(address);
            if (it != counter_ranges.end() && it->second < address + bytes)
                throw std::invalid_argument("WSE communication counter overlaps a Task operand");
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
                    publish_peer(member.device_id, member.core_id);
                }
            }
            const auto &comm = d->communication(source);
            uint32_t move_offset = 0;
            if (comm.grouped()) {
                auto *remaining = image.objects<uint32_t>(owners[ref], 1, WseSectionKind::COMMUNICATION);
                while (next_output < d->notify_count && notifications[next_output].producer == ref) {
                    const auto &n = notifications[next_output];
                    if (!n.collective() || n.slot != *remaining)
                        throw std::invalid_argument("invalid WSE communication output order");
                    auto &out = bindings[next_output++];
                    out.output = image.objects<wse::CollectiveOutput>(n.counter.core, 1, WseSectionKind::COMMUNICATION);
                    *out.output = {remaining, n.slot, out.moves, n.counter.id, n.bytes, 0};
                    ++*remaining;
                }
                if (!*remaining) throw std::invalid_argument("missing WSE communication output");
            } else if (comm.single_push()) {
                ++local(comm.dst_core).pending_arrivals;
            }
            if (calendar[ref].needs_word || source.sync_start || source.group_count) {
                const auto target = calendar[ref].multi_core ? source.blocks : 1u;
                done[ref] = bind_completion(ref, target);
            }
            const auto *placements =
                descriptor_table<WseBlockPlan>(*d, source.block_plans_offset, source.block_plan_count);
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
                    if (phase == wse::BarrierPhase::RELEASE) return;
                    const auto core = worker / WSE_PE_PER_CORE, pe = worker % WSE_PE_PER_CORE;
                    const auto &home = local(core);
                    const auto &work = home.blocks[home.head];
                    const bool arrived = phase == wse::BarrierPhase::ARRIVE;
                    auto &event = record(
                        worker, core, pe, arrived ? WseEventKind::INPUTS_READY : WseEventKind::GROUP_START_READY, ref,
                        block, arrived ? 0 : members.size(), event_time_ns(2)
                    );
                    stamp_work(event, work, work.pe_rank[pe], home.head + 1);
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
            auto make_local_task = [&](uint32_t core) {
                auto *task = image.objects<wse::TaskRecord>(core, 1, WseSectionKind::LOCAL_TASK);
                task->ref = ref;
                task->entry = source.entry;
                task->blocks = source.blocks;
                task->mode = source.mode;
                task->completion = done[ref];
                const auto need_wait = [&](uint32_t pred) {
                    return !wse::has_calendar_row(source) || calendar[pred].local_source != core;
                };
                task->predecessor_count = std::count_if(waits, waits + source.wait_count, need_wait);
                task->predecessors =
                    image.objects<wse::SyncCondition>(core, task->predecessor_count, WseSectionKind::DEPENDENCIES);
                auto *next = task->predecessors;
                for (uint32_t i = 0; i < source.wait_count; ++i) {
                    const auto pred = waits[i];
                    if (!need_wait(pred)) continue;
                    const auto &send = d->communication(source_plans[pred]);
                    if (send.single_push() && send.dst_core == core)
                        *next++ = {&local(core).subscriptions[send.counter_id].ready, send.target, 0u};
                    else *next++ = done[pred];
                }
                if (predicate) {
                    task->has_predicate = true;
                    task->predicate = *predicate;
                    validate_storage(predicate->addr, predicate->elem_size, core);
                    check_counter_alias(predicate->addr, predicate->elem_size);
                }
                return task;
            };
            // Controls advance at their predecessors' join. Kernel rows must be
            // reachable in both the Core order and the whole-task wait order.
            auto &task_calendar = calendar[ref];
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
            auto retirement = wse::Retirement::COMPLETE;
            if (task_calendar.multi_core && !done[ref].address) {
                if (leaf_blocks.empty()) leaf_blocks.resize(count);
                if (binding.defer_leaves && !binding.observe && !level) {
                    retirement = wse::Retirement::DEFER;
                    ++deferred;
                } else {
                    retirement = wse::Retirement::TRACE;
                    leaf_blocks[ref] = source.blocks;
                }
            }
            std::vector<wse::TaskRecord *> local_tasks(cores);
            std::vector<const wse::Work *> first_work(cores);
            for (uint32_t b = 0; b < source.blocks; ++b) {
                const auto &placement = block_plans[b];
                const uint32_t core = placement.core_id;
                if ((!source.comm_index && placement.tensor_count > CORE_MAX_TENSOR_ARGS) ||
                    placement.scalar_count > CORE_MAX_SCALAR_ARGS)
                    throw std::invalid_argument("invalid WSE Block argument count");
                const uint32_t row = task_calendar.row_by_block[b];
                if (core >= cores || row < indices[core] || row >= indices[core + 1])
                    throw std::invalid_argument("WSE calendar Block missing or assigned to the wrong Core");
                auto &work = local(core).blocks[row - indices[core]];
                if (!local_tasks[core]) local_tasks[core] = make_local_task(core);
                work.task = local_tasks[core];
                work.block = b;
                work.retirement =
                    task_calendar.multi_core || row == task_calendar.last_row ? retirement : wse::Retirement::NONE;
                work.reclaim_output = task_calendar.reclaim_output;
                const auto &ids = checks.empty() ? no_checks : checks[row];
                if (binding.ready_checks) binding.ready_checks[row] = ids.size();
                if (!ids.empty()) {
                    work.wait_count = ids.size();
                    auto *next = image.objects<wse::SyncCondition>(core, ids.size(), WseSectionKind::DEPENDENCIES);
                    work.conditions = next;
                    for (auto id : ids) {
                        const auto &n = notifications[id];
                        if (n.collective() && !n.bytes) *next++ = {&bindings[id].output->local_ready, 1u, 0u};
                        else *next++ = {&subscription(n.counter).ready, n.target, 0u};
                    }
                }
                work.tick = rows[row].tick;
                work.task->last_tick = std::max(work.task->last_tick, work.tick);
                work.thread_num = placement.thread_num;
                if (placement.group_count && (!groups.context || !groups.depart))
                    throw std::invalid_argument("WSE Group kernel requires a bound Group service");
                work.group_count = placement.group_count;
                if (source.mode == WseKernelMode::MULTI_THREAD) {
                    std::fill_n(work.pe_rank, WSE_PE_PER_CORE, wse::Work::INACTIVE_PE);
                    for (uint32_t p = 0; p < placement.thread_num; ++p)
                        work.pe_rank[placement.thread_pes[p]] = p;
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
                }
                work.tensor_count = placement.tensor_count;
                work.scalar_count = placement.scalar_count;
                work.output_mask = placement.output_mask;
                if (!source.comm_index && (uint64_t(work.output_mask) >> work.tensor_count))
                    throw std::invalid_argument("invalid WSE output mask");
                const auto first_output = next_output;
                while (next_output < d->notify_count && notifications[next_output].producer == ref &&
                       notifications[next_output].block == b)
                    ++next_output;
                work.has_notify = next_output != first_output;
                // A broadcast argument list needs only one relocated copy per Task and Core.
                // Notification counters are Block-specific even when arguments are shared.
                if (const auto *first = first_work[core]) {
                    const auto &original = block_plans[first->block];
                    if (!source.comm_index && !work.has_notify && !first->has_notify &&
                        placement.tensors_offset == original.tensors_offset &&
                        placement.scalars_offset == original.scalars_offset &&
                        work.tensor_count == first->tensor_count && work.scalar_count == first->scalar_count) {
                        work.tensors_offset = first->tensors_offset;
                        work.parameters_offset = first->parameters_offset;
                        continue;
                    }
                } else {
                    first_work[core] = &work;
                }
                // Transfer rows keep the bound Moves, not a second copy of every endpoint.
                if (!source.comm_index)
                    work.tensors_offset = image.allocate<Tensor>(core, work.tensor_count, WseSectionKind::TENSORS);
                const auto *tensor_bytes =
                    descriptor_region(*d, placement.tensors_offset, work.tensor_count, sizeof(Tensor), alignof(Tensor));
                for (uint32_t i = 0; i < work.tensor_count; ++i) {
                    Tensor endpoint{};
                    auto &tensor = source.comm_index ? endpoint : image.at<Tensor>(core, work.tensors_offset)[i];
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
                    uint64_t address = 0, bytes = 0;
                    if (!wse::tensor_span(tensor, address, bytes))
                        throw std::invalid_argument("invalid WSE Tensor span");
                    validate_storage(tensor.buffer.addr, tensor.buffer.size);
                    check_counter_alias(address, bytes);
                }
                if (source.comm_index) {
                    if (child) throw std::invalid_argument("WSE communication rows require a direct HBG");
                    const auto count_moves = work.tensor_count / 2;
                    work.parameters_offset =
                        image.allocate<wse::Communication>(core, count_moves, WseSectionKind::COMMUNICATION);
                    auto *bound = image.at<wse::Communication>(core, work.parameters_offset);
                    bool remote = false;
                    for (uint32_t i = 0; i < count_moves; ++i) {
                        const auto move = counters.bind(d->communication(source, move_offset++));
                        Tensor endpoints[2];
                        std::memcpy(endpoints, tensor_bytes + 2 * i * sizeof(Tensor), sizeof(endpoints));
                        wse::validate_comm_row(move, core, storage, cores, endpoints);
                        auto *output = move.grouped() ? bindings[move.notify_index].output : nullptr;
                        if (move.grouped() && !output) throw std::invalid_argument("missing WSE output binding");
                        bound[i] = {move, work.task, output};
                        remote |= move.kind == WseCommKind::WRITE_WITH_NOTIFY;
                    }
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
                const auto slots = work.scalar_count + (work.has_notify ? work.tensor_count : 0);
                work.parameters_offset = image.allocate<uint64_t>(core, slots, WseSectionKind::SCALARS);
                if (work.has_notify) {
                    auto *table = image.at<uint64_t>(core, work.parameters_offset) + work.scalar_count;
                    for (auto i = first_output; i < next_output; ++i) {
                        const auto &n = notifications[i];
                        if (child || source.has_predicate || n.slot >= work.tensor_count ||
                            !(work.output_mask & (uint32_t{1} << n.slot)) || table[n.slot])
                            throw std::invalid_argument("invalid WSE notification output slot");
                        const auto &output = image.at<Tensor>(core, work.tensors_offset)[n.slot];
                        const auto &region = storage[n.counter.core];
                        uint64_t address = 0, bytes = 0;
                        if (!output.is_contiguous || !wse::tensor_span(output, address, bytes) || bytes != n.bytes ||
                            address < region.base || address >= region.runtime_base ||
                            bytes > region.runtime_base - address)
                            throw std::invalid_argument("invalid WSE notification output extent");
                        table[n.slot] = counters.address(n.counter);
                    }
                }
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
        }
        if (next_output != d->notify_count) throw std::invalid_argument("unbound WSE Tensor notification");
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
        uint32_t stream, uint32_t core, uint32_t pe, WseEventKind kind, uint64_t task = UINT64_MAX, uint32_t block = 0,
        uint64_t value = 0, uint64_t timestamp = 0
    ) {
        WseEvent event{};
        event.sequence = sequence.fetch_add(1);
        event.task = task;
        event.value = value;
        event.core = core;
        event.pe = pe;
        event.block = block;
        event.kind = kind;
        event.monotonic_ns = timestamp;
        event.receiver = stream == WSE_RECEIVER_STREAM;
        auto &records = event.receiver ? receiver_events : events[stream];
        records.push_back(event);
        return records.back();
    }

    void record_phase(
        uint32_t stream, uint32_t core, uint32_t pe, WseEventKind kind, const wse::Work &work, uint64_t begin,
        uint64_t generation = 0
    ) {
        if (!begin) return;
        auto &event = record(stream, core, pe, kind, work.task->ref, work.block, event_time_ns(3) - begin, begin);
        stamp_work(event, work, pe == UINT32_MAX ? UINT32_MAX : work.pe_rank[pe], generation);
    }

    void arrive_ready(uint32_t stream, uint32_t core, uint32_t pe, WseEventKind ready_kind) {
        if (!configured) {
            clear_cpu_sim_shared_storage();
            record(stream, core, pe, WseEventKind::CONFIG_READY, UINT64_MAX, 0, expected_tasks);
            configured = true;
        }
        auto &home = local(core);
        if (!home.initialized) {
            auto *counters = reinterpret_cast<uint32_t *>(home.counter_base);
            for (uint32_t id = 0; id < home.counter_count; ++id)
                __atomic_store_n(counters + id, 0u, __ATOMIC_RELAXED);
            home.initialized = true;
            record(stream, core, pe, WseEventKind::CORE_INIT, UINT64_MAX, 0, expected_tasks);
        }
        record(stream, core, pe, ready_kind, UINT64_MAX, 0, 0, event_time_ns(2));
        ++home.ready;
        if (++ready_threads == events.size()) {
            record(stream, core, pe, WseEventKind::GO);
            go = true;
            changed.notify_all();
        }
    }

    void retire_core_if_quiet(uint32_t core, uint32_t stream, uint32_t pe) {
        auto &home = local(core);
        auto &slot = core_dispatch(core);
        if (home.quiet == WSE_PE_PER_CORE && slot.executor_quiet && !home.retired) {
            home.retired = true;
            record(stream, core, pe, WseEventKind::CORE_RETIRED);
            if (++retired_cores == core_controls.size())
                record(stream, core, pe, WseEventKind::RUN_DONE, UINT64_MAX, 0, completed_tasks());
        }
    }
};

bool wse::ManagedDma::reap(uint32_t pe, uint32_t task) {
    bool pending = false;
    for (auto &slot : tickets[pe]) {
        if (!slot.event.id || (task != UINT32_MAX && slot.task != task)) continue;
        if (!raw.test(raw.engine, slot.event)) {
            pending = true;
            continue;
        }
        raw.wait_source(raw.engine, slot.event);
        run->record(
               core * PE_PER_CORE + pe, core, pe, WseEventKind::COMM_RELEASED, slot.task, slot.segment, slot.event.id,
               run->event_time_ns(1)
        )
            .transfer = slot.transfer;
        slot.event = {};
    }
    return pending;
}

bool wse::ManagedDma::has_kernel_tickets(uint32_t pe) {
    // Kernel submission drains managed tickets before acquiring a slot.
    // Any pending managed ticket therefore excludes kernel ownership.
    return !reap(pe) && raw.has_tickets(raw.engine, pe);
}

// Between rows the Core owns all PE slots. Only wait for sends that
// still read the slot about to be overwritten.
void wse::ManagedDma::reclaim_output(uint32_t writer) {
    for (uint32_t pe = 0; pe < PE_PER_CORE; ++pe)
        for (const auto &slot : tickets[pe])
            if (slot.event.id && slot.reclaim_before == writer) drain(pe, slot.task);
}

void wse::ManagedDma::issue(uint32_t pe, uint32_t task, const WseCommPlan &plan, WseMoveRef ref) {
    if (has_kernel_tickets(pe))
        throw std::logic_error("consume kernel DMA tickets before a managed transfer on the same PE");
    uint32_t index = 0;
    for_each_write_notify_segment(plan.transfer, [&](const DmaTransfer &segment) {
        while (!run->failed) {
            reap(pe);
            for (auto &slot : tickets[pe]) {
                if (slot.event.id) continue;
                if (run->failed) throw RunAborted{};
                slot = {raw.submit(raw.engine, pe, segment), task, index++, plan.reclaim_before, ref};
                run->record(
                       core * PE_PER_CORE + pe, core, pe, WseEventKind::COMM_SUBMITTED, task, slot.segment,
                       slot.event.id, run->event_time_ns(1)
                )
                    .transfer = slot.transfer;
                return;
            }
        }
        throw RunAborted{};
    });
}

void wse::ManagedDma::drain(uint32_t pe, uint32_t task) {
    if (pe >= PE_PER_CORE) throw std::invalid_argument("invalid WSE kernel DMA PE");
    // Poll only live tickets. A cancelled PE can leave while the engine
    // drains the accepted prefix during unbind, before SRAM is released.
    while (!run->failed)
        if (!reap(pe, task)) return;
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
            check_dma_pe(port.core, pe);
            check_sram_reads();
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
            check_dma_pe(port.core, pe);
            port.drain(pe);
            return port.raw.has_tickets(port.raw.engine, pe);
        }
    };
}

extern "C" WseRun *wse_create_run_with_gm_windows(
    const WseGraphDescriptor *d, uint32_t cores, const wse::SramRegion *regions, size_t region_count,
    uint32_t devices_per_gm_domain, const wse::SramAllocation *allocations, uint32_t allocation_count,
    const WseCalendarBinding *binding, uint32_t swimlane_level, char *error, size_t error_size,
    const wse::DmaPort *dma_ports, const wse::GlobalMemoryWindow *global_windows, size_t global_window_count,
    const wse::GroupPort *groups, const wse::BarrierTracePort *trace, const wse::SaPort *sa
) {
    try {
        if (!d || !cores || cores > wse::MAX_CORE_COUNT || cores > region_count || region_count > UINT32_MAX ||
            region_count > uint64_t{cores} * devices_per_gm_domain || region_count % cores || !regions)
            throw std::invalid_argument("invalid WSE SRAM run descriptor");
        if (d->descriptor_bytes < sizeof(*d) || d->nodes_address - reinterpret_cast<uintptr_t>(d) < sizeof(*d))
            throw std::invalid_argument("WSE descriptor lacks Core calendar header");
        if (global_window_count && !global_windows) throw std::invalid_argument("missing WSE GM window table");
        if (allocation_count && !allocations) throw std::invalid_argument("missing WSE SRAM allocation table");
        if (swimlane_level > 4) throw std::invalid_argument("invalid WSE swimlane level");
        if (!binding || !binding->assign) throw std::invalid_argument("missing WSE Host calendar binding");
        const auto &sync = binding->memory;
        if ((sync.capacity && !sync.base) || sync.reserve > sync.capacity || sync.base > UINT64_MAX - sync.capacity ||
            sync.runtime_base != sync.base + sync.capacity - sync.reserve || sync.runtime_base % alignof(uint32_t))
            throw std::invalid_argument("invalid WSE chip sync SRAM descriptor");
        return new WseRun(
            d, cores, regions, static_cast<uint32_t>(region_count), allocations, allocation_count, *binding,
            swimlane_level, dma_ports, global_windows, global_window_count, groups, trace, sa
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
extern "C" void wse_notify_visible(WseRun *run, uint32_t core, uint64_t notify_address) {
    try {
        if (core >= run->core_count) return;
        auto &home = run->local(core);
        // Private kernel DMA counters share the engine but have no HBG subscription.
        if (notify_address < home.counter_base) return;
        const auto offset = notify_address - home.counter_base;
        const auto id = offset / sizeof(uint32_t);
        if (id >= home.counter_count || offset % sizeof(uint32_t)) return;
        std::lock_guard lock(run->mutex);
        if (run->failed) return;
        run->publish_arrival(core, id);
    } catch (const std::exception &e) {
        run->abort(e.what());
    }
}
extern "C" void wse_destroy_run(WseRun *run) { delete run; }
extern "C" void wse_cancel_run(WseRun *run) {
    if (run) run->abort("peer cancelled the grouped submission");
}
extern "C" uint64_t wse_completed_tasks(const WseRun *run) {
    std::lock_guard lock(run->mutex);
    if (!run->deferred) return run->completed_tasks();
    // A live status query can derive unfinished leaves from the remaining
    // row suffixes without a shared counter on each Block's hot path.
    auto &seen = run->leaf_blocks;
    std::fill(seen.begin(), seen.end(), 0);
    auto total = run->completed_tasks() + run->deferred;
    for (const auto *core : run->core_controls)
        for (uint32_t i = core->head; i < core->size; ++i) {
            const auto &work = core->blocks[i];
            if (work.retirement == wse::Retirement::DEFER && !seen[work.task->ref]++) --total;
        }
    return total;
}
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

// This frame brackets one kernel invocation on a PE or Core executor, including calls into linked libraries.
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
wse_copy_local_rows(uint32_t task, const wse::DmaTransfer &t, uint32_t block, uint32_t move) {
    asm volatile("" : : "r"(task), "r"(block), "r"(move) : "memory");
    for (uint64_t row = 0; row < t.rows; ++row)
        std::memcpy(
            reinterpret_cast<void *>(t.dst + row * t.dst_stride_bytes),
            reinterpret_cast<const void *>(t.src + row * t.src_stride_bytes), t.row_bytes
        );
    asm volatile("" : : : "memory");
}

static void execute_pe_worker(WseRun *run, uint32_t worker) {
    const int32_t physical_worker = wse::current_worker_id();
    if (physical_worker < 0) throw std::runtime_error("WSE PE has no bound physical identity");
    if (static_cast<uint32_t>(physical_worker) != worker)
        throw std::runtime_error("WSE PE identity does not match the launched worker");
    const uint32_t core = worker / WSE_PE_PER_CORE;
    const uint32_t pe = worker % WSE_PE_PER_CORE;
    {
        std::unique_lock lock(run->mutex);
        run->arrive_ready(worker, core, pe, WseEventKind::PE_READY);
        sim_context_set_cluster_id(core);
        sim_context_set_subblock_id(0);
        run->wait(run->changed, lock, [&] {
            return run->go;
        });
    }
    auto &slot = run->core_dispatch(core);
    uint64_t seen_generation = 0;
    while (true) {
        wse::Work *work = nullptr;
        uint32_t rank = UINT32_MAX;
        uint64_t generation = 0;
        {
            std::unique_lock lock(slot.mutex);
            slot.work_ready.wait(lock, [&] {
                return run->failed || slot.stopping || slot.generation != seen_generation;
            });
            if (run->failed) throw RunAborted{};
            if (slot.stopping) break;
            seen_generation = slot.generation;
            generation = slot.generation;
            if (!(slot.active_mask & (1u << pe))) continue;
            work = slot.current_work;
            if (!work) throw std::runtime_error("WSE PE received an empty dispatch");
            rank = work->pe_rank[pe];
        }
        auto &plan = *work->task;
        const auto start = run->start_barriers.find(plan.ref);
        if (start != run->start_barriers.end()) {
            const auto start_rank = run->start_ranks.at({plan.ref, worker});
            const uint64_t wait_begin = run->event_time_ns(3);
            const bool last = start->second->sync(start_rank);
            if (run->failed) throw RunAborted{};
            if (!last)
                run->record_phase(worker, core, pe, WseEventKind::WAIT_GROUP_START, *work, wait_begin, generation);
        }
        {
            std::lock_guard lock(slot.mutex);
            if (run->failed) throw RunAborted{};
            if (start != run->start_barriers.end() && run->swimlane_level >= 2) {
                auto &ready =
                    run->record(worker, core, pe, WseEventKind::READY, plan.ref, work->block, 0, run->event_time_ns(2));
                run->stamp_work(ready, *work, rank, generation);
            }
            run->begin_block(worker, core, *work, generation);
        }
        auto &local = run->local(core);
        if (local.managed_dma) local.managed_dma->reap(pe);
        if (const auto *moves = run->communication(core, *work)) {
            const auto count = work->tensor_count / 2;
            for (uint32_t i = 0; i < count; ++i) {
                if (run->failed) throw RunAborted{};
                const auto &move = moves[i];
                const auto &comm = move.plan;
                if (comm.kind == WseCommKind::WRITE_WITH_NOTIFY) {
                    local.managed_dma->issue(
                        pe, plan.ref, comm, {work->block, i, move.output ? move.output->index : 0, comm.target}
                    );
                } else if (comm.kind == WseCommKind::LOCAL_COPY) {
                    wse_copy_local_rows(plan.ref, comm.transfer, work->block, i);
                }
                // An unrelated later Move can stall on a full DMA queue.
                if (i + 1 < count && move.output->finish_move()) {
                    std::lock_guard lock(run->mutex);
                    if (run->failed) throw RunAborted{};
                    run->arm_delivery(move);
                }
            }
        } else if (work->execute) {
            const uint64_t prepare_begin = run->event_time_ns(3);
            int64_t args[SPMD_GLOBAL_CONTEXT_INDEX + 1]{};
            LocalContext context{};
            run->fill_kernel_args(core, *work, args, context);
            auto &barrier = *run->block_barriers.at({plan.ref, work->block});
            context.block_group = {&barrier, rank, work->thread_num, [](void *p, uint32_t member) {
                                       static_cast<wse::ReusableBarrier *>(p)->sync(member);
                                   }};
            run->record_phase(worker, core, pe, WseEventKind::PREPARE_ARGUMENTS, *work, prepare_begin, generation);
            auto &begin = run->record(
                worker, core, pe, WseEventKind::THREAD_BEGIN, plan.ref, work->block, pe, run->event_time_ns(1)
            );
            run->stamp_work(begin, *work, rank, generation);
            run->barrier_event(
                wse::BarrierKind::KERNEL, wse::BarrierEventPhase::BEGIN, worker, plan.ref, work->block, 0, rank,
                work->thread_num
            );
            wse_invoke_pe_kernel(run->application_base, core, pe, plan.ref, work->block, plan.entry, args);
            run->barrier_event(
                wse::BarrierKind::KERNEL, wse::BarrierEventPhase::END, worker, plan.ref, work->block, 0, rank,
                work->thread_num
            );
            auto &ended = run->record(
                worker, core, pe, WseEventKind::THREAD_END, plan.ref, work->block, pe, run->event_time_ns(1)
            );
            run->stamp_work(ended, *work, rank, generation);
            run->check_kernel_status(context);
            const auto &dma = local.global.dma;
            // Direct port submissions also own tickets. Inspect the PE without
            // draining an unrelated managed send on a compute-only row.
            if (dma.engine) {
                const bool outstanding = local.managed_dma ? local.managed_dma->has_kernel_tickets(pe) :
                                                             (!dma.has_tickets || dma.has_tickets(dma.engine, pe));
                if (outstanding) throw std::runtime_error("WSE kernel must consume its DMA tickets before returning");
            }
            if (work->thread_num > 1) barrier.depart(rank);
            if (work->group_count) run->groups.depart(run->groups.context, plan.ref, core, pe);
        }
        {
            std::lock_guard lock(slot.mutex);
            if (run->failed) throw RunAborted{};
            if (slot.generation != generation || slot.current_work != work)
                throw std::runtime_error("WSE PE reported a stale Block generation");
            if (!(slot.active_mask & (1u << pe)) || (slot.reported_mask & (1u << pe)))
                throw std::runtime_error("WSE PE reported a duplicate or inactive Block exit");
            slot.reported_mask |= 1u << pe;
            if (!slot.remaining) throw std::runtime_error("WSE PE exit underflow");
            --slot.remaining;
            auto &returned = run->record(
                worker, core, pe, WseEventKind::WORKER_RETURN, plan.ref, work->block, pe, run->event_time_ns(2)
            );
            run->stamp_work(returned, *work, rank, generation);
            if (!slot.remaining) slot.block_done.notify_one();
        }
    }
    if (auto *dma = run->local(core).managed_dma) dma->drain(pe);
    std::unique_lock lock(run->mutex);
    if (run->failed) throw RunAborted{};
    if (!run->stop) {
        run->record(worker, core, pe, WseEventKind::STOP);
        run->stop = true;
    }
    run->record(worker, core, pe, WseEventKind::QUIESCENT);
    ++run->local(core).quiet;
    run->retire_core_if_quiet(core, worker, pe);
}

static void dispatch_multi_thread(WseRun *run, uint32_t core, wse::Work &work) {
    auto &slot = run->core_dispatch(core);
    auto &plan = *work.task;
    const uint32_t stream = run->executor_stream(core);
    {
        std::unique_lock lock(slot.mutex);
        if (run->failed || slot.stopping) throw RunAborted{};
        if (slot.remaining || slot.current_work)
            throw std::runtime_error("WSE Core dispatched a Block before the previous round retired");
        slot.active_mask = 0;
        slot.reported_mask = 0;
        for (uint32_t pe = 0; pe < WSE_PE_PER_CORE; ++pe) {
            if (work.pe_rank[pe] != wse::Work::INACTIVE_PE) slot.active_mask |= 1u << pe;
        }
        slot.current_work = &work;
        slot.remaining = work.thread_num;
        slot.generation = run->local(core).head + 1;
        auto &event = run->record(
            stream, core, UINT32_MAX, WseEventKind::DISPATCH, plan.ref, work.block, work.thread_num,
            run->event_time_ns(2)
        );
        run->stamp_work(event, work, UINT32_MAX, slot.generation);
        slot.work_ready.notify_all();
        const uint64_t wait_begin = run->event_time_ns(2);
        slot.block_done.wait(lock, [&] {
            return run->failed || slot.stopping || slot.remaining == 0;
        });
        if (wait_begin && !run->failed) {
            auto &waited = run->record(
                stream, core, UINT32_MAX, WseEventKind::CORE_WAIT, plan.ref, work.block,
                run->event_time_ns(2) - wait_begin, wait_begin
            );
            run->stamp_work(waited, work, UINT32_MAX, slot.generation);
        }
        if (run->failed) throw RunAborted{};
        if (slot.remaining) throw std::runtime_error("WSE Core resumed before every participant returned");
        slot.current_work = nullptr;
        slot.active_mask = 0;
    }
}

static void execute_single_thread(WseRun *run, uint32_t core, wse::Work &work, uint64_t generation) {
    auto &plan = *work.task;
    const uint32_t stream = run->executor_stream(core);
    if (run->failed) throw RunAborted{};
    auto &dispatch =
        run->record(stream, core, UINT32_MAX, WseEventKind::DISPATCH, plan.ref, work.block, 1, run->event_time_ns(2));
    run->stamp_work(dispatch, work, UINT32_MAX, generation);
    run->begin_block(stream, core, work, generation);
    const uint64_t prepare_begin = run->event_time_ns(3);
    int64_t args[SPMD_GLOBAL_CONTEXT_INDEX + 1]{};
    LocalContext context{};
    run->fill_kernel_args(core, work, args, context);
    run->record_phase(stream, core, UINT32_MAX, WseEventKind::PREPARE_ARGUMENTS, work, prepare_begin, generation);
    auto &begin = run->record(
        stream, core, UINT32_MAX, WseEventKind::CORE_KERNEL_BEGIN, plan.ref, work.block, 0, run->event_time_ns(1)
    );
    run->stamp_work(begin, work, UINT32_MAX, generation);
    wse_invoke_pe_kernel(run->application_base, core, UINT32_MAX, plan.ref, work.block, plan.entry, args);
    auto &ended = run->record(
        stream, core, UINT32_MAX, WseEventKind::CORE_KERNEL_END, plan.ref, work.block, 0, run->event_time_ns(1)
    );
    run->stamp_work(ended, work, UINT32_MAX, generation);
    run->check_kernel_status(context);
}

static void execute_core_loop(WseRun *run, uint32_t core) {
    const uint32_t stream = run->executor_stream(core);
    const uint64_t startup_begin = run->event_time_ns(1);
    {
        std::unique_lock lock(run->mutex);
        run->arrive_ready(stream, core, UINT32_MAX, WseEventKind::CORE_READY);
        sim_context_set_cluster_id(core);
        sim_context_set_subblock_id(0);
        run->wait(run->changed, lock, [&] {
            return run->go;
        });
        if (startup_begin)
            run->record(
                stream, core, UINT32_MAX, WseEventKind::CORE_STARTUP, UINT64_MAX, 0,
                run->event_time_ns(1) - startup_begin, startup_begin
            );
    }
    const uint64_t wall_begin = run->event_time_ns(1);
    auto &home = run->local(core);
    uint32_t last_read = UINT32_MAX;
    while (true) {
        std::unique_lock lock(run->mutex);
        if (run->failed) throw RunAborted{};
        const bool controls_pending = run->advance_controls(core, core);
        if (home.head == home.size) {
            // Even a Core with no executable rows can own incoming DMA.
            if (controls_pending || home.pending_arrivals) {
                run->wait_for_progress(lock);
                continue;
            }
            run->finish_chain(lock);
            break;
        }
        auto &work = home.blocks[home.head];
        auto &task = *work.task;
        const uint64_t generation = home.head + 1;
        const uint64_t read_begin = run->event_time_ns(2);
        if (run->swimlane_level >= 3)
            run->record_phase(stream, core, UINT32_MAX, WseEventKind::READ_ROW, work, read_begin, generation);
        if (read_begin && last_read != home.head) {
            last_read = home.head;
            auto &row =
                run->record(stream, core, UINT32_MAX, WseEventKind::ROW_BEGIN, task.ref, work.block, 0, read_begin);
            run->stamp_work(row, work, UINT32_MAX, generation);
        }
        bool inputs_ready = true;
        if (task.predecessor_count || work.wait_count) {
            const uint64_t check_begin = run->event_time_ns(3);
            const auto before_check = run->progress();
            lock.unlock();
            inputs_ready = run->dependencies_ready(stream, task, &work);
            lock.lock();
            if (run->failed) throw RunAborted{};
            run->record_phase(
                stream, core, UINT32_MAX, WseEventKind::CHECK_PREDECESSORS, work, check_begin, generation
            );
            if (!inputs_ready && run->progress() != before_check) continue;
        }
        if (!inputs_ready) {
            // An owner may itself be inside a Group waiting for this Core. Controls
            // have no physical execution affinity; help under the same retirement lock.
            const auto before = run->completed_tasks();
            for (uint32_t owner = 0; owner < run->core_count; ++owner)
                if (owner != core && run->local(owner).first_control) run->advance_controls(core, owner);
            if (before != run->completed_tasks()) continue;
            const uint64_t wait_begin = run->event_time_ns(3);
            run->wait_for_progress(lock);
            run->record_phase(stream, core, UINT32_MAX, WseEventKind::WAIT_PREDECESSORS, work, wait_begin, generation);
            continue;
        }
        if (run->swimlane_level >= 2 && !run->start_barriers.count(task.ref)) {
            auto &ready = run->record(
                stream, core, UINT32_MAX, WseEventKind::READY, task.ref, work.block, 0, run->event_time_ns(2)
            );
            run->stamp_work(ready, work, UINT32_MAX, generation);
        }
        run->evaluate_block(work);
        if (work.has_notify) std::fill_n(run->core_dispatch(core).issued_bytes.begin(), work.tensor_count, 0u);
        lock.unlock();
        if (work.reclaim_output) home.managed_dma->reclaim_output(task.ref);
        if (!work.execute) {
            run->begin_block(stream, core, work, generation);
        } else if (task.mode == WseKernelMode::MULTI_THREAD) {
            dispatch_multi_thread(run, core, work);
        } else if (task.mode == WseKernelMode::SINGLE_THREAD) {
            execute_single_thread(run, core, work, generation);
        } else {
            throw std::runtime_error("invalid WSE kernel mode at dispatch");
        }
        lock.lock();
        if (run->failed) throw RunAborted{};
        run->retire_block(core, work, generation);
    }
    {
        auto &slot = run->core_dispatch(core);
        std::lock_guard core_lock(slot.mutex);
        slot.stopping = true;
        slot.work_ready.notify_all();
        slot.block_done.notify_all();
    }
    if (wall_begin) {
        run->record(
            stream, core, UINT32_MAX, WseEventKind::CORE_WALL, UINT64_MAX, 0, run->event_time_ns(1) - wall_begin,
            wall_begin
        );
    }
    std::unique_lock lock(run->mutex);
    if (!run->stop) {
        run->record(stream, core, UINT32_MAX, WseEventKind::STOP);
        run->stop = true;
    }
    run->record(stream, core, UINT32_MAX, WseEventKind::QUIESCENT);
    run->core_dispatch(core).executor_quiet = true;
    run->retire_core_if_quiet(core, stream, UINT32_MAX);
}

extern "C" int wse_execute_pe(WseRun *run, uint32_t worker) {
    if (!run || worker >= run->pe_streams()) return -1;
    try {
        void *previous = sim_context_get_invocation_context();
        auto context = run->invocation(worker / WSE_PE_PER_CORE, worker % WSE_PE_PER_CORE);
        if (sim_context_bind_invocation_context(&context) != 0)
            throw std::runtime_error("WSE physical PE identity binding failed");
        auto restore = RAIIScopeGuard([previous] {
            if (sim_context_bind_invocation_context(previous) != 0) std::terminate();
        });
        execute_pe_worker(run, worker);
        return 0;
    } catch (const RunAborted &) {
        // The failing thread already published the error and woke the run.
    } catch (const std::exception &error) {
        run->abort(error.what(), worker);
    } catch (...) {
        run->abort("unknown exception", worker);
    }
    {
        auto &slot = run->core_dispatch(worker / WSE_PE_PER_CORE);
        std::lock_guard lock(slot.mutex);
        slot.stopping = true;
        slot.work_ready.notify_all();
        slot.block_done.notify_all();
    }
    return -1;
}

extern "C" int wse_execute_core(WseRun *run, uint32_t core) {
    if (!run || core >= run->core_count) return -1;
    const uint32_t stream = run->executor_stream(core);
    try {
        void *previous = sim_context_get_invocation_context();
        auto context = run->invocation(core, -1);
        if (sim_context_bind_invocation_context(&context) != 0)
            throw std::runtime_error("WSE Core identity binding failed");
        auto restore = RAIIScopeGuard([previous] {
            if (sim_context_bind_invocation_context(previous) != 0) std::terminate();
        });
        execute_core_loop(run, core);
        return 0;
    } catch (const RunAborted &) {
        // The failing thread already published the error and woke the run.
    } catch (const std::exception &error) {
        run->abort(error.what(), stream);
    } catch (...) {
        run->abort("unknown exception", stream);
    }
    {
        auto &slot = run->core_dispatch(core);
        std::lock_guard core_lock(slot.mutex);
        slot.stopping = true;
        slot.work_ready.notify_all();
        slot.block_done.notify_all();
    }
    return -1;
}
