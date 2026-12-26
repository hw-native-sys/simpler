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

/**
 * tensormap_and_ringbuffer scheduler interface
 *
 * The Scheduler is responsible for:
 * 1. Maintaining per-resource-shape ready queues
 * 2. Tracking task state (PENDING -> COMPLETED -> CONSUMED)
 * 3. Managing fanin/fanout refcounts for dependency resolution
 * 4. Advancing last_task_alive for heap reclamation
 * 5. Two-stage mixed-task completion (subtask done bits → mixed-task complete)
 *
 * The Scheduler runs on Device AI_CPU and processes:
 * - Task state transitions based on fanin_refcount
 * - Buffer lifecycle based on fanout_refcount
 * - Ring pointer advancement for flow control
 *
 * Based on: docs/RUNTIME_LOGIC.md
 */

#pragma once

#include <atomic>
#include <cstddef>
#include "common/core_type.h"
#include "common/memory_barrier.h"
#include "tensormap_and_ringbuffer/core_publication.h"
#include "common/tagged_ptr.h"
#include "common/lane_demand_counter.h"
#include "utils/device_arena.h"
#include "aicpu/platform_regs.h"  // get_reg_ptr / RegId for the early-dispatch doorbell
#include "async_wait.h"
#include "ring_buffer.h"
#include "runtime_types.h"
#include "shared_memory.h"

#include "aicpu/device_time.h"  // get_sys_cnt_aicpu (weak; used by early-dispatch doorbell timing too)
#if SIMPLER_SCHED_PROFILING
#define SCHED_CYCLE_START() uint64_t _st0 = get_sys_cnt_aicpu(), _st1
#define SCHED_CYCLE_LAP(acc)        \
    do {                            \
        _st1 = get_sys_cnt_aicpu(); \
        acc += (_st1 - _st0);       \
        _st0 = _st1;                \
    } while (0)
#endif

// =============================================================================
// Ready Queue (Lock-free bounded MPMC — Vyukov design)
// =============================================================================

/**
 * Per-slot entry: sequence counter for ABA safety + task payload
 */
using CapturedReadySlot = TaggedPtr<ChipTaskSlotState, LaneMask, SUBTASK_SLOT_COUNT>;
static_assert(sizeof(CapturedReadySlot) == 8 && alignof(CapturedReadySlot) == 8);
static_assert(std::is_trivially_default_constructible_v<CapturedReadySlot>);
static_assert(CHIP_READY_QUEUE_SIZE <= LaneDemandCounter::kMaxCount);
static_assert(CHIP_EARLY_DISPATCH_QUEUE_SIZE <= LaneDemandCounter::kMaxCount);

struct ChipReadyQueueSlot {
    std::atomic<int64_t> sequence;
    CapturedReadySlot slot_value;
    TaskId task_id_snapshot;
};

/**
 * Lock-free bounded MPMC queue (Dmitry Vyukov design)
 *
 * Key properties:
 * - enqueue_pos and dequeue_pos on separate cache lines (no false sharing)
 * - Per-slot sequence counter prevents ABA problem
 * - Empty queue pop returns immediately (single atomic load, no lock)
 * - CAS contention is split: producers only touch enqueue_pos,
 *   consumers only touch dequeue_pos
 */
struct alignas(64) ChipReadyQueue {
private:
    friend struct SchedulerState;
    enum class PayloadKind : uint8_t { Plain, Mix, AnyShape };

public:
    ChipReadyQueueSlot *slots;
    uint64_t capacity;
    uint64_t mask;  // capacity - 1
    LaneDemandCounter mixed_lanes;
    char _pad0[64 - 32];  // Pad to own cache line

    std::atomic<uint64_t> enqueue_pos;
    char _pad1[64 - sizeof(std::atomic<uint64_t>)];  // Own cache line

    std::atomic<uint64_t> dequeue_pos;
    char _pad2[64 - sizeof(std::atomic<uint64_t>)];  // Own cache line

    uint64_t size() {
        uint64_t e = enqueue_pos.load(std::memory_order_relaxed);
        uint64_t d = dequeue_pos.load(std::memory_order_relaxed);
        return (e >= d) ? (e - d) : 0;
    }

    // The prior execution has no remaining producers or consumers. An abort
    // can leave ready tasks and a completed task can still have a speculative
    // entry. Return those cells without following pointers into reused slots.
    void reset_for_reuse() {
        const uint64_t end = enqueue_pos.load(std::memory_order_relaxed);
        const uint64_t begin = dequeue_pos.load(std::memory_order_relaxed);
        if (begin == end) return;
        for (uint64_t i = begin; i != end; ++i) {
            slots[i & mask].sequence.store(static_cast<int64_t>(i + capacity), std::memory_order_relaxed);
        }
        dequeue_pos.store(end, std::memory_order_relaxed);
        mixed_lanes.reset();
    }

    bool push(ChipTaskSlotState *slot) { return push_tagged(slot, TaskId::invalid()); }
    bool push_tagged(ChipTaskSlotState *slot, TaskId id) {
        return push_value<PayloadKind::Plain>(CapturedReadySlot(slot, LaneMask::none()), id);
    }
    bool push_mix(ChipTaskSlotState *slot, TaskId id = TaskId::invalid()) { return push_mix(capture_mix(slot), id); }
    bool push_mix(CapturedReadySlot slot, TaskId id = TaskId::invalid()) {
        return push_value<PayloadKind::Mix>(slot, id);
    }
    bool push_sync_start(ChipTaskSlotState *slot, TaskId id) { return push_sync_start(capture_mix(slot), id); }
    bool push_sync_start(CapturedReadySlot slot, TaskId id) { return push_value<PayloadKind::AnyShape>(slot, id); }
    bool push_plain_batch(const CapturedReadySlot *items, const TaskId *ids, int count) {
        return push_values<PayloadKind::Plain>(items, ids, count);
    }
    bool push_mix_batch(const CapturedReadySlot *items, const TaskId *ids, int count) {
        return push_values<PayloadKind::Mix>(items, ids, count);
    }
    ChipTaskSlotState *pop() { return pop_tagged(nullptr); }
    ChipTaskSlotState *pop_tagged(TaskId *id) { return pop_value<PayloadKind::Plain>(id).ptr(); }
    CapturedReadySlot pop_sync_start(TaskId *id) { return pop_value<PayloadKind::AnyShape>(id); }
    int pop_batch(ChipTaskSlotState **out, int count) { return pop_batch_tagged(out, nullptr, count); }
    int pop_batch_tagged(ChipTaskSlotState **out, TaskId *ids, int count) {
        return pop_values<PayloadKind::Plain>(out, ids, count);
    }
    LaneMask mix_demand() const { return mixed_lanes.reserved(); }

    bool push_shaped(ChipTaskSlotState *slot, ResourceShape shape, TaskId id = TaskId::invalid()) {
        return shape == ResourceShape::MIX ? push_mix(slot, id) : push_tagged(slot, id);
    }
    bool push_shaped(CapturedReadySlot slot, ResourceShape shape, TaskId id = TaskId::invalid()) {
        return shape == ResourceShape::MIX ? push_mix(slot, id) : push_value<PayloadKind::Plain>(slot, id);
    }
    bool push_shaped_batch(const CapturedReadySlot *items, const TaskId *ids, int count, ResourceShape shape) {
        return shape == ResourceShape::MIX ? push_mix_batch(items, ids, count) : push_plain_batch(items, ids, count);
    }
    template <typename Output>
    int pop_shaped_batch(Output *out, TaskId *ids, int count, ResourceShape shape) {
        return shape == ResourceShape::MIX ? pop_values<PayloadKind::Mix>(out, ids, count) :
                                             pop_values<PayloadKind::Plain>(out, ids, count);
    }

#if SIMPLER_ORCH_PROFILING || SIMPLER_SCHED_PROFILING
    bool push_shaped(ChipTaskSlotState *slot, ResourceShape shape, uint64_t &atomics, uint64_t &wait) {
        return shape == ResourceShape::MIX ? push_mix(slot, TaskId::invalid(), atomics, wait) :
                                             push(slot, atomics, wait);
    }
#endif
#if SIMPLER_SCHED_PROFILING
    template <typename Output>
    int pop_shaped_batch(Output *out, TaskId *ids, int count, ResourceShape shape, uint64_t &atomics, uint64_t &wait) {
        return shape == ResourceShape::MIX ? pop_values<PayloadKind::Mix>(out, ids, count, atomics, wait) :
                                             pop_values<PayloadKind::Plain>(out, ids, count, atomics, wait);
    }
#endif
#if SIMPLER_ORCH_PROFILING || SIMPLER_SCHED_PROFILING
    bool push(ChipTaskSlotState *slot, uint64_t &atomics, uint64_t &wait) {
        return push_value<PayloadKind::Plain>(
            CapturedReadySlot(slot, LaneMask::none()), TaskId::invalid(), atomics, wait
        );
    }
    bool push_mix(ChipTaskSlotState *slot, TaskId id, uint64_t &atomics, uint64_t &wait) {
        return push_value<PayloadKind::Mix>(capture_mix(slot), id, atomics, wait);
    }
#endif
#if SIMPLER_SCHED_PROFILING
    ChipTaskSlotState *pop(uint64_t &atomics, uint64_t &wait) {
        return pop_value<PayloadKind::Plain>(nullptr, atomics, wait).ptr();
    }
#endif

private:
    static void assign_output(ChipTaskSlotState *&out, CapturedReadySlot value) { out = value.ptr(); }
    static void assign_output(CapturedReadySlot &out, CapturedReadySlot value) { out = value; }

    static CapturedReadySlot capture_mix(ChipTaskSlotState *slot) {
        const LaneMask lanes = slot->active_mask;
        debug_assert(lanes.is_valid());
        return {slot, lanes.is_mix() ? lanes : LaneMask::none()};
    }

    template <PayloadKind Kind>
    bool add_lane_demand(CapturedReadySlot slot) {
        if constexpr (Kind == PayloadKind::Plain) return false;
        else {
            if constexpr (Kind == PayloadKind::Mix) debug_assert(slot.tag().is_mix());
            if (slot.tag().is_empty()) return false;
            mixed_lanes.add(slot.tag());
            return true;
        }
    }
    template <PayloadKind Kind>
    bool remove_lane_demand(CapturedReadySlot slot) {
        if constexpr (Kind == PayloadKind::Plain) return false;
        else {
            if constexpr (Kind == PayloadKind::Mix) debug_assert(slot.tag().is_mix());
            if (slot.tag().is_empty()) return false;
            mixed_lanes.sub(slot.tag());
            return true;
        }
    }

    template <PayloadKind Kind>
    bool push_value(CapturedReadySlot value, TaskId task_id_snapshot, std::atomic<uint32_t> *registration = nullptr) {
        uint64_t pos;
        ChipReadyQueueSlot *slot;
        while (true) {
            pos = enqueue_pos.load(std::memory_order_relaxed);
            slot = &slots[pos & mask];
            int64_t seq = slot->sequence.load(std::memory_order_acquire);
            int64_t diff = seq - static_cast<int64_t>(pos);
            if (diff == 0) {
                if (enqueue_pos.compare_exchange_weak(
                        pos, pos + 1, std::memory_order_relaxed, std::memory_order_relaxed
                    )) {
                    break;
                }
            } else if (diff < 0) {
                return false;  // Queue full
            }
        }

        slot->slot_value = value;
        slot->task_id_snapshot = task_id_snapshot;
        add_lane_demand<Kind>(value);
        if (registration != nullptr) registration->fetch_add(1, std::memory_order_relaxed);
        slot->sequence.store(static_cast<int64_t>(pos + 1), std::memory_order_release);
        return true;
    }

    template <PayloadKind Kind>
    bool push_values(const CapturedReadySlot *items, const TaskId *task_id_snapshots, int count) {
        if (count == 0) return true;
        if (static_cast<uint64_t>(count) > capacity) return false;

        uint64_t pos;
        while (true) {
            pos = enqueue_pos.load(std::memory_order_relaxed);
            bool ready = true;
            for (int i = 0; i < count; i++) {
                ChipReadyQueueSlot *slot = &slots[(pos + i) & mask];
                int64_t seq = slot->sequence.load(std::memory_order_acquire);
                int64_t diff = seq - static_cast<int64_t>(pos + i);
                if (diff < 0) {
                    return false;  // Queue full
                }
                if (diff > 0) {
                    ready = false;
                    break;
                }
            }
            if (!ready) {
                continue;
            }
            if (enqueue_pos.compare_exchange_weak(
                    pos, pos + count, std::memory_order_relaxed, std::memory_order_relaxed
                )) {
                break;
            }
        }

        if constexpr (Kind != PayloadKind::Plain) {
            LaneDemandCounter::Batch demand;
            bool has_demand = false;
            for (int i = 0; i < count; ++i) {
                if constexpr (Kind == PayloadKind::Mix) debug_assert(items[i].tag().is_mix());
                demand.add(items[i].tag());
                has_demand |= !items[i].tag().is_empty();
            }
            if (has_demand) mixed_lanes.add(demand);
        }
        for (int i = 0; i < count; i++) {
            ChipReadyQueueSlot *slot = &slots[(pos + i) & mask];
            slot->slot_value = items[i];
            slot->task_id_snapshot = task_id_snapshots == nullptr ? TaskId::invalid() : task_id_snapshots[i];
            slot->sequence.store(static_cast<int64_t>(pos + i + 1), std::memory_order_release);
        }
        return true;
    }

#if SIMPLER_ORCH_PROFILING || SIMPLER_SCHED_PROFILING
    template <PayloadKind Kind>
    bool push_value(
        CapturedReadySlot value, TaskId task_id_snapshot, uint64_t &atomic_count, uint64_t &wait_cycle,
        std::atomic<uint32_t> *registration = nullptr
    ) {
        uint64_t pos;
        ChipReadyQueueSlot *slot;
        uint64_t t0 = get_sys_cnt_aicpu();
        bool contended = false;
        uint32_t atomic_ops = 0;
        while (true) {
            pos = enqueue_pos.load(std::memory_order_relaxed);
            slot = &slots[pos & mask];
            int64_t seq = slot->sequence.load(std::memory_order_acquire);
            int64_t diff = seq - static_cast<int64_t>(pos);
            atomic_ops += 2;  // enqueue_pos.load + sequence.load
            if (diff == 0) {
                if (enqueue_pos.compare_exchange_weak(
                        pos, pos + 1, std::memory_order_relaxed, std::memory_order_relaxed
                    )) {
                    atomic_ops++;  // successful CAS
                    break;
                }
                contended = true;
                atomic_ops++;  // failed CAS
            } else if (diff < 0) {
                return false;  // Queue full
            } else {
                contended = true;  // diff > 0: slot not yet released, spin
            }
        }
        atomic_ops++;  // final sequence.store
        atomic_count += atomic_ops;
        if (contended) {
            wait_cycle += (get_sys_cnt_aicpu() - t0);
        }

        slot->slot_value = value;
        slot->task_id_snapshot = task_id_snapshot;
        atomic_count += add_lane_demand<Kind>(value);
        if (registration != nullptr) {
            registration->fetch_add(1, std::memory_order_relaxed);
            atomic_count++;
        }
        slot->sequence.store(static_cast<int64_t>(pos + 1), std::memory_order_release);
        return true;
    }
#endif

    template <PayloadKind Kind>
    CapturedReadySlot pop_value(TaskId *task_id_snapshot) {
        // Fast-path: skip slot load when queue is clearly empty
        uint64_t d = dequeue_pos.load(std::memory_order_relaxed);
        uint64_t e = enqueue_pos.load(std::memory_order_relaxed);
        if (d >= e) {
            return {};
        }

        uint64_t pos;
        ChipReadyQueueSlot *slot;
        while (true) {
            pos = dequeue_pos.load(std::memory_order_relaxed);
            slot = &slots[pos & mask];
            int64_t seq = slot->sequence.load(std::memory_order_acquire);
            int64_t diff = seq - static_cast<int64_t>(pos + 1);
            if (diff == 0) {
                if (dequeue_pos.compare_exchange_weak(
                        pos, pos + 1, std::memory_order_relaxed, std::memory_order_relaxed
                    ))
                    break;
            } else if (diff < 0) {
                return {};  // Queue empty
            }
        }

        CapturedReadySlot result = slot->slot_value;
        if (task_id_snapshot != nullptr) *task_id_snapshot = slot->task_id_snapshot;
        remove_lane_demand<Kind>(result);
        slot->sequence.store(static_cast<int64_t>(pos + mask + 1), std::memory_order_release);
        return result;
    }

#if SIMPLER_SCHED_PROFILING
    template <PayloadKind Kind>
    CapturedReadySlot pop_value(TaskId *task_id_snapshot, uint64_t &atomic_count, uint64_t &wait_cycle) {
        // Fast-path: skip slot load when queue is clearly empty
        uint64_t d = dequeue_pos.load(std::memory_order_relaxed);
        uint64_t e = enqueue_pos.load(std::memory_order_relaxed);
        atomic_count += 2;  // dequeue_pos.load + enqueue_pos.load
        if (d >= e) {
            return {};
        }

        uint64_t pos;
        ChipReadyQueueSlot *slot;
        uint64_t t0 = get_sys_cnt_aicpu();
        bool contended = false;
        uint32_t atomic_ops = 0;
        while (true) {
            pos = dequeue_pos.load(std::memory_order_relaxed);
            slot = &slots[pos & mask];
            int64_t seq = slot->sequence.load(std::memory_order_acquire);
            int64_t diff = seq - static_cast<int64_t>(pos + 1);
            atomic_ops += 2;  // dequeue_pos.load + sequence.load
            if (diff == 0) {
                if (dequeue_pos.compare_exchange_weak(
                        pos, pos + 1, std::memory_order_relaxed, std::memory_order_relaxed
                    )) {
                    atomic_ops++;  // successful CAS
                    break;
                }
                contended = true;
                atomic_ops++;  // failed CAS
            } else if (diff < 0) {
                atomic_count += atomic_ops;
                return {};  // Queue empty
            } else {
                contended = true;
            }
        }
        atomic_ops++;  // final sequence.store
        atomic_count += atomic_ops;
        if (contended) {
            wait_cycle += (get_sys_cnt_aicpu() - t0);
        }

        CapturedReadySlot result = slot->slot_value;
        if (task_id_snapshot != nullptr) *task_id_snapshot = slot->task_id_snapshot;
        atomic_count += remove_lane_demand<Kind>(result);
        slot->sequence.store(static_cast<int64_t>(pos + mask + 1), std::memory_order_release);
        return result;
    }
#endif

    template <PayloadKind Kind, typename Output>
    int pop_values(
        Output *out, TaskId *task_id_snapshots, int max_count, const std::atomic<uint32_t> *full_sync = nullptr
    ) {
        uint64_t pos;
        int count;
        while (true) {
            pos = dequeue_pos.load(std::memory_order_relaxed);
            count = 0;
            while (count < max_count) {
                ChipReadyQueueSlot *slot = &slots[(pos + count) & mask];
                int64_t seq = slot->sequence.load(std::memory_order_acquire);
                int64_t diff = seq - static_cast<int64_t>(pos + count + 1);
                if (diff == 0) {
                    count++;
                    continue;
                }
                if (diff < 0) {
                    break;
                }
                count = -1;
                break;
            }
            if (count == 0) return 0;
            if (count < 0) continue;
            // The last acquired cell can carry a sibling published after the full MIX registration.
            if (full_sync != nullptr && full_sync->load(std::memory_order_relaxed) != 0) return 0;
            if (dequeue_pos.compare_exchange_weak(
                    pos, pos + count, std::memory_order_relaxed, std::memory_order_relaxed
                )) {
                break;
            }
        }

        LaneDemandCounter::Batch demand;
        bool has_demand = false;
        for (int i = 0; i < count; i++) {
            ChipReadyQueueSlot *slot = &slots[(pos + i) & mask];
            const CapturedReadySlot value = slot->slot_value;
            assign_output(out[i], value);
            if (task_id_snapshots != nullptr) task_id_snapshots[i] = slot->task_id_snapshot;
            if constexpr (Kind != PayloadKind::Plain) {
                if constexpr (Kind == PayloadKind::Mix) debug_assert(value.tag().is_mix());
                demand.add(value.tag());
                has_demand |= !value.tag().is_empty();
            } else {
                slot->sequence.store(static_cast<int64_t>(pos + i + mask + 1), std::memory_order_release);
            }
        }
        // Claimed cells remain unavailable to producers until every original tag/TaskId
        // is captured and the whole batch demand is subtracted. Plain has no demand.
        if constexpr (Kind != PayloadKind::Plain) {
            if (has_demand) {
                mixed_lanes.sub(demand);
            }
            for (int i = 0; i < count; ++i) {
                slots[(pos + i) & mask].sequence.store(
                    static_cast<int64_t>(pos + i + mask + 1), std::memory_order_release
                );
            }
        }
        return count;
    }

#if SIMPLER_SCHED_PROFILING
    template <PayloadKind Kind, typename Output>
    int pop_values(
        Output *out, TaskId *task_id_snapshots, int max_count, uint64_t &atomic_count, uint64_t &wait_cycle,
        const std::atomic<uint32_t> *full_sync = nullptr
    ) {
        uint64_t pos;
        int count;
        uint64_t t0 = get_sys_cnt_aicpu();
        bool contended = false;
        uint32_t atomic_ops = 0;
        while (true) {
            pos = dequeue_pos.load(std::memory_order_relaxed);
            atomic_ops++;  // dequeue_pos.load
            count = 0;
            while (count < max_count) {
                ChipReadyQueueSlot *slot = &slots[(pos + count) & mask];
                int64_t seq = slot->sequence.load(std::memory_order_acquire);
                int64_t diff = seq - static_cast<int64_t>(pos + count + 1);
                atomic_ops++;  // sequence.load
                if (diff == 0) {
                    count++;
                    continue;
                }
                if (diff < 0) {
                    break;
                }
                contended = true;
                count = -1;
                break;
            }
            if (count == 0) {
                atomic_count += atomic_ops;
                return 0;
            }
            if (count < 0) {
                continue;
            }
            if (full_sync != nullptr) {
                atomic_ops++;
                if (full_sync->load(std::memory_order_relaxed) != 0) {
                    atomic_count += atomic_ops;
                    return 0;
                }
            }
            if (dequeue_pos.compare_exchange_weak(
                    pos, pos + count, std::memory_order_relaxed, std::memory_order_relaxed
                )) {
                atomic_ops++;  // successful CAS
                break;
            }
            contended = true;
            atomic_ops++;  // failed CAS
        }

        LaneDemandCounter::Batch demand;
        bool has_demand = false;
        for (int i = 0; i < count; i++) {
            ChipReadyQueueSlot *slot = &slots[(pos + i) & mask];
            const CapturedReadySlot value = slot->slot_value;
            assign_output(out[i], value);
            if (task_id_snapshots != nullptr) task_id_snapshots[i] = slot->task_id_snapshot;
            if constexpr (Kind != PayloadKind::Plain) {
                if constexpr (Kind == PayloadKind::Mix) debug_assert(value.tag().is_mix());
                demand.add(value.tag());
                has_demand |= !value.tag().is_empty();
            } else {
                slot->sequence.store(static_cast<int64_t>(pos + i + mask + 1), std::memory_order_release);
                atomic_ops++;  // sequence.store
            }
        }
        // Claimed cells remain unavailable to producers until every original tag/TaskId
        // is captured and the whole batch demand is subtracted. Plain has no demand.
        if constexpr (Kind != PayloadKind::Plain) {
            if (has_demand) {
                mixed_lanes.sub(demand);
                atomic_ops++;  // one aggregate demand RMW
            }
            for (int i = 0; i < count; ++i) {
                slots[(pos + i) & mask].sequence.store(
                    static_cast<int64_t>(pos + i + mask + 1), std::memory_order_release
                );
                atomic_ops++;  // sequence.store
            }
        }
        atomic_count += atomic_ops;
        if (contended) {
            wait_cycle += (get_sys_cnt_aicpu() - t0);
        }
        return count;
    }
#endif
};
static_assert(sizeof(ChipReadyQueueSlot) == 24);
static_assert(sizeof(ChipReadyQueue) == 192 && alignof(ChipReadyQueue) == 64);
static_assert(offsetof(ChipReadyQueue, enqueue_pos) == 64 && offsetof(ChipReadyQueue, dequeue_pos) == 128);

// Cold-path ready queue operations (defined in scheduler.cpp). Declared
// as non-member so ChipReadyQueue stays a POD-like struct with cache-line
// alignment. Storage is owned by the caller-supplied arena.
//   reserve_layout: declare the slots[] region on the arena (must precede commit)
//   init_data_from_layout: initialize sequence counters and queue metadata
//   wire_arena_pointers: bind slots pointer from arena.region_ptr(off)
size_t ready_queue_reserve_layout(DeviceArena &arena, uint64_t capacity);
// Writes everything *except* the arena-internal `slots` pointer field
// (sequences/positions on the slot array, capacity, mask). Uses
// arena.region_ptr(slots_off) only to address the slot array for writes;
// does NOT store the pointer in `queue->slots`. Call
// `ready_queue_wire_arena_pointers` afterwards to set the field itself.
bool ready_queue_init_data_from_layout(
    ChipReadyQueue *queue, DeviceArenaView arena, size_t slots_off, uint64_t capacity
);
// Stores queue->slots = arena.region_ptr(slots_off). Idempotent.
void ready_queue_wire_arena_pointers(ChipReadyQueue *queue, DeviceArenaView arena, size_t slots_off);

/**
 * Statistics returned by mixed-task completion processing
 */
struct CompletionStats {
    int32_t fanout_edges;       // Number of fanout edges traversed (notify consumers)
    int32_t tasks_enqueued;     // Number of consumers that became READY
    int32_t fanin_edges;        // Number of fanin edges traversed (release producers)
    bool mixed_task_completed;  // True only when this callback completed a mixed task
};

/**
 * Layout descriptor produced by SchedulerState::reserve_layout(). Holds
 * the arena offsets of every sub-region the scheduler needs plus the
 * capacities used at layout time (init_data_from_layout reuses them).
 */
struct SchedulerLayout {
    size_t off_ready_queue_slots[NUM_RESOURCE_SHAPES];
    size_t off_ready_sync_queue_slots[NUM_RESOURCE_SHAPES];
    size_t off_dummy_ready_queue_slots;
    size_t off_early_dispatch_queue_slots[NUM_RESOURCE_SHAPES];
    size_t off_early_sync_start_queue_slots;
    size_t off_dep_pool_entries[CHIP_MAX_RING_DEPTH];
    uint64_t ready_queue_capacity;
    int32_t dep_pool_capacities[CHIP_MAX_RING_DEPTH];
};

/**
 * Scheduler state structure
 *
 * Contains dynamic state updated during task execution.
 * Separated from shared memory for cache efficiency.
 * Hot-path methods are defined inline (implicitly inline as member functions).
 */
struct SchedulerState {
    // Shared memory access
    SharedMemoryHeader *sm_header;
    int32_t cluster_count{0};
    // Each full-width ready MIX owns one count from first enqueue through publication, including requeues.
    std::atomic<uint32_t> ready_full_mix_count{0};

    // Per-ring state
    struct alignas(64) RingSchedState {
        // --- Cache Line 0: ring pointer (read-only) + hot path (read-write) ---
        SharedMemoryRingHeader *ring;
        int32_t last_task_alive;
        std::atomic<int32_t> advance_lock;  // multi-thread CAS

        // --- Cache Line 1+: Orch-side wiring dep_pool ---
        alignas(64) DepListPool dep_pool;
#if SIMPLER_DFX
        // Published only for scope_stats; orchestrator must not read dep_pool's non-atomic counters directly.
        alignas(64) std::atomic<int32_t> dep_pool_snapshot_tail;
        std::atomic<int32_t> dep_pool_snapshot_top;
#endif

        // Bind the SM ring header by offset. SchedulerState::init_data_from_layout
        // initializes the dependency pool separately with dep_pool.init().
        bool init_data_from_layout(void *sm_dev_base, int32_t ring_id);
        void reset_for_reuse();

        void sync_to_sm() { ring->fc.last_task_alive.store(last_task_alive, std::memory_order_release); }

#if SIMPLER_DFX
        void publish_dep_pool_snapshot() {
            dep_pool_snapshot_tail.store(dep_pool.tail, std::memory_order_release);
            dep_pool_snapshot_top.store(dep_pool.top, std::memory_order_release);
        }

        void read_dep_pool_snapshot(int32_t &tail, int32_t &top) const {
            top = dep_pool_snapshot_top.load(std::memory_order_acquire);
            tail = dep_pool_snapshot_tail.load(std::memory_order_acquire);
            if (tail > top) tail = top;
        }
#endif

        void advance_ring_pointers() {
            int32_t current_task_index = ring->fc.current_task_index.load(std::memory_order_acquire);

            while (last_task_alive < current_task_index) {
                ChipTaskSlotState &slot_state = ring->get_slot_state_by_task_id(last_task_alive);
                if (slot_state.task_state.load(std::memory_order_acquire) != CHIP_TASK_CONSUMED) {
                    break;
                }
                last_task_alive++;
            }

            sync_to_sm();
        }
    } ring_sched_states[CHIP_MAX_RING_DEPTH];

    alignas(64) std::atomic<uint32_t> advance_pending_mask;

    // Ready queues remain global (scheduling is ring-agnostic)
    ChipReadyQueue ready_queues[NUM_RESOURCE_SHAPES];

    // Each scan visits these sync_start queues before the regular queues.
    // Between full-width sync groups, the exclusive publisher can hand off
    // one wave directly from the ordinary MIX queue.
    ChipReadyQueue ready_sync_queues[NUM_RESOURCE_SHAPES];

    // Dependency-only tasks (active_mask is empty, shape == DUMMY). Drained by
    // the dispatch loop and completed inline -- never goes to AICore.
    ChipReadyQueue dummy_ready_queue;

    alignas(64) AsyncWaitList async_wait_list;

    // Statistics (cold path, isolated from hot-path fields)
#if SIMPLER_SCHED_PROFILING
    alignas(64) std::atomic<int64_t> tasks_completed;
    std::atomic<int64_t> tasks_consumed;
#endif
    // =========================================================================
    // Inline hot-path methods
    // =========================================================================

    bool full_width_mix(const ChipTaskSlotState &slot) const {
        return slot.active_mask.is_full() && slot.logical_block_num == cluster_count;
    }

    template <typename... Stats>
    void enqueue_ready_sync(ChipTaskSlotState &slot, ResourceShape shape, Stats &...stats) {
        auto &queue = ready_sync_queues[static_cast<int32_t>(shape)];
        if (full_width_mix(slot)) {
            queue.push_value<ChipReadyQueue::PayloadKind::Mix>(
                ChipReadyQueue::capture_mix(&slot), TaskId::invalid(), stats..., &ready_full_mix_count
            );
        } else {
            queue.push_shaped(&slot, shape, stats...);
        }
    }
    // The exclusive publisher may offer a turn to ordinary MIX only if another full group remains.
    bool finish_ready_sync(const ChipTaskSlotState &slot) {
        if (!full_width_mix(slot)) return false;
        const auto previous = ready_full_mix_count.fetch_sub(1, std::memory_order_relaxed);
        always_assert(previous != 0);
        return previous > 1;
    }

    // Route a ready slot to the right global queue. Dep-only tasks — DUMMY-shaped
    // (empty active_mask) or a task whose dispatch predicate fails — live in
    // dummy_ready_queue and are retired inline; a ready sync_start cohort goes to
    // the per-shape ready_sync_queues[] (drained as Tier-0); everything else to
    // ready_queues[].
    void push_ready_routed(ChipTaskSlotState *slot_state) {
        ResourceShape shape = slot_state->active_mask.to_shape();
        if (shape == ResourceShape::DUMMY ||
            (slot_state->task_attrs.has_predicate() && !slot_state->payload->predicate.pass())) {
            dummy_ready_queue.push(slot_state);
        } else if (slot_state->task_attrs.requires_sync_start()) {
            enqueue_ready_sync(*slot_state, shape);
        } else {
            ready_queues[static_cast<int32_t>(shape)].push_shaped(slot_state, shape);
        }
    }

    static uint32_t ring_advance_pending_bit(int32_t ring_id) {
        static_assert(CHIP_MAX_RING_DEPTH <= 32, "advance_pending_mask uses one uint32_t bit per ring");
        return 1u << static_cast<uint32_t>(ring_id);
    }

    // A failed consumed-head advance is a deferred reclaim publication request.
    // The mask keeps one coalesced request per ring. Later successful advances
    // may cover it before the scheduler no-progress path drains the final
    // missed edge.
    void mark_ring_advance_pending(int32_t ring_id) {
        advance_pending_mask.fetch_or(ring_advance_pending_bit(ring_id), std::memory_order_release);
    }

    bool drain_pending_ring_advances() {
        uint32_t pending = advance_pending_mask.load(std::memory_order_acquire);
        if (pending == 0) return false;

        bool advanced = false;
        for (int32_t ring_id = 0; ring_id < CHIP_MAX_RING_DEPTH; ring_id++) {
            uint32_t bit = ring_advance_pending_bit(ring_id);
            if ((pending & bit) == 0) continue;

            auto &ring_sched = ring_sched_states[ring_id];
            int32_t expected_lock = 0;
            if (!ring_sched.advance_lock.compare_exchange_strong(
                    expected_lock, 1, std::memory_order_acquire, std::memory_order_relaxed
                )) {
                continue;
            }

            advance_pending_mask.fetch_and(~bit, std::memory_order_acq_rel);
            int32_t before = ring_sched.last_task_alive;
            ring_sched.advance_ring_pointers();
            advanced = advanced || ring_sched.last_task_alive != before;
            ring_sched.advance_lock.store(0, std::memory_order_release);
        }
        return advanced;
    }

    bool try_claim_ready_once(ChipTaskSlotState &slot_state) {
        uint8_t flags = slot_state.lifecycle_flags.load(std::memory_order_acquire);
        for (;;) {
            if ((flags & READY_CLAIMED) != 0) return false;
            uint8_t desired_flags = flags | READY_CLAIMED;
            if (slot_state.lifecycle_flags.compare_exchange_weak(
                    flags, desired_flags, std::memory_order_acq_rel, std::memory_order_acquire
                )) {
                return true;
            }
        }
    }

    void check_and_handle_consumed(ChipTaskSlotState &slot_state) {
        // Read fanout_refcount/fanout_count and flip COMPLETED->CONSUMED under
        // fanout_lock. The orchestrator claims producers (fanout_count++) under the
        // same lock, so the consume decision is serialized against a concurrent
        // claim: either the ++ lands first (count then exceeds refcount, so we do
        // not consume and the producer stays pinned until released) or the consume
        // lands first (the orchestrator then observes CONSUMED and skips the
        // claim). Without this lock a claim racing the consume desyncs the slot's
        // refcount and wedges in-order reclaim.
        bool became_consumed = false;
        slot_state.lock_fanout();
        const int32_t ring_id = slot_state.ring_id;
        if (slot_state.fanout_refcount.load(std::memory_order_acquire) == slot_state.fanout_count) {
            became_consumed = slot_state.try_consume_locked();
        }
        slot_state.unlock_fanout();
        if (!became_consumed) return;

#if SIMPLER_SCHED_PROFILING
        tasks_consumed.fetch_add(1, std::memory_order_relaxed);
#endif

        int32_t expected_lock = 0;
        if (ring_sched_states[ring_id].advance_lock.compare_exchange_strong(
                expected_lock, 1, std::memory_order_acquire, std::memory_order_relaxed
            )) {
            ring_sched_states[ring_id].advance_ring_pointers();
            ring_sched_states[ring_id].advance_lock.store(0, std::memory_order_release);
        } else {
            mark_ring_advance_pending(ring_id);
        }
    }

#if SIMPLER_ORCH_PROFILING || SIMPLER_SCHED_PROFILING
    void check_and_handle_consumed(ChipTaskSlotState &slot_state, uint64_t &atomic_count) {
        // See the non-profiling overload for why the read + COMPLETED->CONSUMED
        // flip is serialized against the orchestrator's claim under fanout_lock.
        bool became_consumed = false;
        slot_state.lock_fanout();
        const int32_t ring_id = slot_state.ring_id;
        atomic_count += 1;  // lock CAS
        uint32_t fc = slot_state.fanout_count;
        uint32_t rc = slot_state.fanout_refcount.load(std::memory_order_acquire);
        atomic_count += 1;  // fanout_refcount.load (fanout_count is a plain read under lock)
        if (rc == fc) {
            became_consumed = slot_state.try_consume_locked();
            atomic_count += became_consumed ? 2 : 1;  // state load and optional store
        }
        slot_state.unlock_fanout();
        atomic_count += 1;  // unlock store
        if (!became_consumed) return;

#if SIMPLER_SCHED_PROFILING
        tasks_consumed.fetch_add(1, std::memory_order_relaxed);
#endif

        int32_t expected_lock = 0;
        if (ring_sched_states[ring_id].advance_lock.compare_exchange_strong(
                expected_lock, 1, std::memory_order_acquire, std::memory_order_relaxed
            )) {
            ring_sched_states[ring_id].advance_ring_pointers();
            ring_sched_states[ring_id].advance_lock.store(0, std::memory_order_release);
            atomic_count += 2;  // try-lock CAS + unlock store
        } else {
            mark_ring_advance_pending(ring_id);
            atomic_count += 2;  // failed try-lock CAS + pending mark
        }
    }
#endif

    void release_producer(ChipTaskSlotState &slot_state) {
        slot_state.fanout_refcount.fetch_add(1, std::memory_order_acq_rel);
        check_and_handle_consumed(slot_state);
    }

    // Scope-end release: sets bit31 (FANOUT_SCOPE_BIT) instead of bumping a
    // consumer ref. Called exactly once per task from on_scope_end.
    void release_producer_scope(ChipTaskSlotState &slot_state) {
        slot_state.fanout_refcount.fetch_add(FANOUT_SCOPE_BIT, std::memory_order_acq_rel);
        check_and_handle_consumed(slot_state);
    }

#if SIMPLER_ORCH_PROFILING || SIMPLER_SCHED_PROFILING
    void release_producer(ChipTaskSlotState &slot_state, uint64_t &atomic_count) {
        slot_state.fanout_refcount.fetch_add(1, std::memory_order_acq_rel);
        atomic_count += 1;  // fanout_refcount.fetch_add
        check_and_handle_consumed(slot_state, atomic_count);
    }

    void release_producer_scope(ChipTaskSlotState &slot_state, uint64_t &atomic_count) {
        slot_state.fanout_refcount.fetch_add(FANOUT_SCOPE_BIT, std::memory_order_acq_rel);
        atomic_count += 1;  // fanout_refcount.fetch_add
        check_and_handle_consumed(slot_state, atomic_count);
    }
#endif

    // Early-dispatch release. If the now-ready task was pre-staged
    // (gated on a core), ring its DATA_MAIN_BASE high-32 doorbell RIGHT HERE in
    // the completion path — the moment its last producer's FIN satisfies fanin —
    // instead of routing it through the ready queue and waiting for the dispatch
    // pass to pop it. Returns true if the task is fully handled (caller must NOT
    // push to the ready queue). Returns false when the caller must route C
    // normally: either it was never pre-staged, OR it is a SPMD consumer only
    // PARTIALLY pre-staged — the gated blocks are released by the doorbells rung
    // here, and the remaining (next_block_idx .. logical_block_num) blocks
    // dispatch normally off the ready queue. NONE -> DISPATCHED uses a CAS.
    // For ordinary staged tasks the slot lock orders STAGING -> DISPATCHED
    // against block claims. Doorbell bits are claimed separately after unlock.

    // Per-core early-dispatch doorbell table. Hook 1 records each gated core's
    // (reg_addr, dispatch token) here at stage time; the completion-path release
    // reads it back for the cores set in the consumer's staged_core_mask. One
    // global table indexed by core_id (not per-task): gated cores in flight are
    // bounded by the chip's core count (no two-level pre-dispatch), so this is the
    // natural capacity and removes the old per-task 3-doorbell cap.
    struct EarlyDispatchDoorbell {
        uint64_t addr{0};
        uint32_t token{0};
    };
    EarlyDispatchDoorbell early_dispatch_doorbell_table[EARLY_DISPATCH_CORE_MASK_WORDS * 64]{};

    // Cross-thread early-dispatch work queues, one ChipReadyQueue MPMC instance per
    // resource shape (AIC/AIV/MIX) — arena-backed, reserved and wired by
    // SchedulerState::init_data_from_layout alongside the per-shape ready queues, and
    // indexed the same way. A candidate is pushed to the queue for its own shape
    // (active_mask.to_shape()) so the drain can pop per shape and size the pop to that
    // shape's free cores, exactly as normal dispatch pops ready_queues[shape].
    //
    // A consumer's SPMD blocks span cores owned by several AICPU threads, but only a
    // thread RUNNING the consumer's producer discovers it (via the producer's
    // fanout). When that producer is thread-local (e.g. a 16-block AIV op filling one
    // thread's cores), the other threads never see the consumer and its blocks on
    // their cores can't pre-stage. The first claimer pushes the partially-staged
    // consumer here; every idle thread's early_dispatch pass pops one, stages a range
    // onto ITS OWN cores (range-claim via next_block_idx), and re-pushes if blocks
    // remain — exactly mirroring how a partially-dispatched SPMD task is re-pushed to
    // the ready queue (scheduler_dispatch: pop -> claim -> re-push). A stale/released
    // entry fails the STAGING check on pop and is dropped. Overflow at any push is
    // safe and costs only the pre-staging: the producer release routes on
    // next_block_idx rather than on the claim state, so it rings whatever is already
    // staged and sends the rest to ready_queues. An initial push that overflows also
    // rolls STAGING back to NONE, since nothing is staged yet and a task with no
    // claim should not read as speculatively claimed.
    ChipReadyQueue early_dispatch_queues[NUM_RESOURCE_SHAPES];

    // sync_start early-dispatch candidates park here instead of early_dispatch_queues[]:
    // they need an atomic all-or-nothing owner stage, not early_dispatch_shape's
    // per-thread partial range-claim. Shape-agnostic (the rendezvous counts cores,
    // not blocks), so a single queue serves all shapes. The owner stages locally
    // when its tracker fits and falls back to the global drain otherwise.
    //
    // Deliberately single, vs the normal source's per-shape ready_sync_queues[]: a READY
    // sync cohort (producer done) can dispatch inline when it fits, so it reuses the
    // per-shape dispatch_shape. An EARLY sync cohort always carries a non-zero
    // src_payload gate; it stages directly when one owner tracker can hold the whole
    // cohort and falls back to the global drain otherwise. The shape-agnostic
    // rendezvous makes one queue sufficient.
    ChipReadyQueue early_sync_start_queue;

    // Bound before the orchestrator can submit work. Retirement can already have closed a core during handshake.
    simpler::tmr::CorePublication *core_publications{nullptr};

    inline bool ring_one_doorbell(int core_id, uint64_t reg_addr, uint32_t token) {
        if (core_publications == nullptr) return false;
        return core_publications->publish_doorbell(core_id, [&] {
            volatile uint64_t *dmb =
                reinterpret_cast<volatile uint64_t *>(get_reg_ptr(reg_addr, RegId::DATA_MAIN_BASE));
            uint64_t tk = static_cast<uint64_t>(token);
            *dmb = (tk << 32) | tk;  // 64-bit STR: high=low=token releases the gated AICore
        });
    }

    // The caller holds fanout_lock, also held by the allocator on wrap. The
    // allocator acquires the new reclaim watermark before resetting the slot.
    // An old snapshot must fail that check before touching re-bound pointers.
    bool is_current_early_candidate(const ChipTaskSlotState &slot, TaskId snapshot) const {
        const auto &ring = sm_header->rings[snapshot.ring()];
        return ring.fc.last_task_alive.load(std::memory_order_acquire) <= snapshot.local_id() &&
               slot.task->task_id == snapshot &&
               slot.payload->early_dispatch_state.load(std::memory_order_acquire) == EARLY_DISPATCH_STAGING;
    }

    // A successful claim pins the generation through the blocks awaiting
    // publication. A valid candidate with no local capacity may be requeued.
    bool try_claim_early_range(
        ChipTaskSlotState &slot, TaskId snapshot, int32_t capacity, int32_t &start, int32_t &claimed
    ) {
        slot.lock_fanout();
        const bool current = is_current_early_candidate(slot, snapshot);
        claimed = current ? slot.claim_block_range(slot.logical_block_num, capacity, start) : 0;
        slot.unlock_fanout();
        return current;
    }

    bool try_claim_queued_early_sync(ChipTaskSlotState &slot, TaskId snapshot) {
        slot.lock_fanout();
        const bool owned = is_current_early_candidate(slot, snapshot) && slot.task_attrs.requires_sync_start() &&
                           try_claim_early_sync_drain(*slot.payload);
        slot.unlock_fanout();
        return owned;
    }

    inline bool ring_staged_doorbell_bits(int word, uint64_t bits) {
        while (bits != 0) {
            int core_id = word * 64 + __builtin_ctzll(bits);
            bits &= bits - 1;
            const auto &doorbell = early_dispatch_doorbell_table[core_id];
            if (!ring_one_doorbell(core_id, doorbell.addr, doorbell.token)) return false;
        }
        return true;
    }

    static inline uint64_t claim_all_staged_doorbell_bits(std::atomic<uint64_t> &mask) {
        return mask.exchange(0, std::memory_order_seq_cst);
    }

    static inline uint64_t claim_late_staged_doorbell_bits(std::atomic<uint64_t> &mask, uint64_t candidates) {
        return mask.fetch_and(~candidates, std::memory_order_seq_cst) & candidates;
    }

    static inline bool should_gate_early_dispatch(bool force_gate, uint8_t early_dispatch_state) {
        return force_gate || early_dispatch_state == EARLY_DISPATCH_STAGING;
    }

    inline bool ring_claimed_local_doorbell(uint64_t claimed_word, int core_id, uint64_t reg_addr, uint32_t token) {
        if ((claimed_word & (1ULL << (core_id & 63))) == 0) return false;
        return ring_one_doorbell(core_id, reg_addr, token);
    }

    static inline bool try_claim_early_dispatch_launch(TaskPayload &payload) {
        uint8_t expected = EARLY_DISPATCH_LAUNCH_NONE;
        return payload.early_dispatch_launch_state.compare_exchange_strong(
            expected, EARLY_DISPATCH_LAUNCH_RINGING, std::memory_order_seq_cst, std::memory_order_seq_cst
        );
    }

    inline void record_published_blocks(ChipTaskSlotState &slot_state, int32_t count) {
        if (count <= 0 || !slot_state.task_attrs.allow_early_resolve()) return;
        slot_state.payload->published_block_count.fetch_add(static_cast<int16_t>(count), std::memory_order_seq_cst);
    }

    // Ring one sync_start cohort from its stable staged_core_mask. The caller owns
    // the NONE->RINGING launch latch and invokes this exactly once after local or
    // global staging completes, while the corresponding per-core table entries are live.
    inline bool ring_all_staged_doorbells(ChipTaskSlotState &slot_state) {
        for (int w = 0; w < EARLY_DISPATCH_CORE_MASK_WORDS; w++) {
            uint64_t bits = slot_state.payload->staged_core_mask[w].load(std::memory_order_seq_cst);
            if (!ring_staged_doorbell_bits(w, bits)) return false;
        }
        return true;
    }

    static inline bool try_claim_early_sync_drain(TaskPayload &payload) {
        uint8_t expected = EARLY_SYNC_DRAIN_NONE;
        return payload.early_sync_drain_state.compare_exchange_strong(
            expected, EARLY_SYNC_DRAIN_OWNER, std::memory_order_seq_cst, std::memory_order_seq_cst
        );
    }

    static inline bool owns_early_sync_drain(const TaskPayload &payload) {
        return (payload.early_sync_drain_state.load(std::memory_order_acquire) & EARLY_SYNC_DRAIN_OWNER) != 0;
    }

    static inline void mark_early_sync_drain_armed(TaskPayload &payload) {
        payload.early_sync_drain_state.fetch_or(EARLY_SYNC_DRAIN_ARMED, std::memory_order_seq_cst);
    }

    static inline bool publish_ready_to_early_sync_drain(TaskPayload &payload) {
        uint8_t previous = payload.early_sync_drain_state.fetch_or(EARLY_SYNC_DRAIN_READY, std::memory_order_seq_cst);
        return (previous & EARLY_SYNC_DRAIN_OWNER) != 0;
    }

    inline void cancel_early_sync_drain(ChipTaskSlotState &slot_state, CapturedReadySlot captured, TaskId task_id) {
        uint8_t previous =
            slot_state.payload->early_sync_drain_state.exchange(EARLY_SYNC_DRAIN_NONE, std::memory_order_seq_cst);
        if ((previous & EARLY_SYNC_DRAIN_OWNER) == 0) return;
        if ((previous & EARLY_SYNC_DRAIN_READY) != 0) {
            push_ready_routed(&slot_state);
            return;
        }
        if (slot_state.payload->early_dispatch_state.load(std::memory_order_seq_cst) == EARLY_DISPATCH_STAGING) {
            early_sync_start_queue.push_sync_start(captured, task_id);
        }
    }

    static inline void finish_early_sync_drain(TaskPayload &payload) {
        uint8_t state = payload.early_sync_drain_state.load(std::memory_order_seq_cst);
        while ((state & EARLY_SYNC_DRAIN_OWNER) != 0 && (state & EARLY_SYNC_DRAIN_COMPLETE) == 0) {
            uint8_t desired = state | EARLY_SYNC_DRAIN_COMPLETE;
            if (payload.early_sync_drain_state.compare_exchange_weak(
                    state, desired, std::memory_order_seq_cst, std::memory_order_seq_cst
                )) {
                return;
            }
        }
    }
    // sync_start rendezvous: a sync_start consumer's gated cores launch as an atomic
    // cohort, so their doorbells are held until BOTH halves hold — every gated core
    // occupies a running slot (running_slot_count == popcount(staged_core_mask)) AND the
    // producer released (early_dispatch_state == DISPATCHED). Counting CORES (not blocks) makes
    // this shape-agnostic: an AIC/AIV block is one core, a MIX block is a cluster whose
    // cores promote pending->running independently. Called from both halves (the producer
    // release and each pending->running promotion); whichever observes the second half
    // wins the launch latch and rings exactly once. Returns true only to that winner,
    // which may then expose the cohort to its fanout.
    inline bool try_launch_sync_start_cohort(ChipTaskSlotState &slot_state) {
        // running_slot_count is the publication seed: every staged_core_mask OR
        // happens-before its final store. Read the seed first, then the mask, so
        // observing the final count cannot be paired with a partially published
        // mask when producer release races staging.
        int32_t running_cores = slot_state.payload->running_slot_count.load(std::memory_order_seq_cst);
        int32_t staged_cores = 0;
        for (int w = 0; w < EARLY_DISPATCH_CORE_MASK_WORDS; w++)
            staged_cores +=
                __builtin_popcountll(slot_state.payload->staged_core_mask[w].load(std::memory_order_seq_cst));
        if (staged_cores == 0) return false;
        if (running_cores != staged_cores) return false;
        if (slot_state.payload->early_dispatch_state.load(std::memory_order_seq_cst) != EARLY_DISPATCH_DISPATCHED)
            return false;
        if (!try_claim_early_dispatch_launch(*slot_state.payload)) return false;
        if (!ring_all_staged_doorbells(slot_state)) return false;
        wmb();
        slot_state.payload->early_dispatch_launch_state.store(
            EARLY_DISPATCH_LAUNCH_COMPLETE, std::memory_order_release
        );
        return true;
    }

    inline bool retry_sync_start_rendezvous_after_staging(ChipTaskSlotState &slot_state) {
        if (!try_launch_sync_start_cohort(slot_state)) return false;
        propagate_dispatch_fanin(slot_state);
        return true;
    }

    // Attempt to claim and enqueue a consumer after every direct producer becomes
    // launch-visible. Both propagation and wiring can complete dispatch_fanin.
    inline void try_enqueue_early_dispatch_candidate(ChipTaskSlotState &consumer) {
        // Predicated tasks resolve at the ready point, never early-dispatch. The
        // wiring caller has no separate predicate filter, so the gate lives here.
        if (consumer.task_attrs.has_predicate()) return;
        ResourceShape shape = consumer.active_mask.to_shape();
        if (shape != ResourceShape::AIC && shape != ResourceShape::AIV && shape != ResourceShape::MIX) {
            return;
        }

        uint8_t expected = EARLY_DISPATCH_NONE;
        if (!consumer.payload->early_dispatch_state.compare_exchange_strong(
                expected, EARLY_DISPATCH_STAGING, std::memory_order_seq_cst, std::memory_order_seq_cst
            )) {
            return;
        }

        const TaskId task_id = consumer.task->task_id;
        // A sync-start cohort uses one shape-agnostic queue so one owner can
        // choose an all-or-nothing local stage or the global-drain fallback.
        bool queued = consumer.task_attrs.requires_sync_start() ?
                          early_sync_start_queue.push_sync_start(&consumer, task_id) :
                          early_dispatch_queues[static_cast<int32_t>(shape)].push_shaped(&consumer, shape, task_id);
        if (!queued) {
            // The candidate was never published to an early-dispatch drain, so
            // drop the speculative claim and let readiness take the ordinary
            // queue path. A concurrent producer release may already have moved
            // STAGING to DISPATCHED; that path then owns the transition.
            expected = EARLY_DISPATCH_STAGING;
            consumer.payload->early_dispatch_state.compare_exchange_strong(
                expected, EARLY_DISPATCH_NONE, std::memory_order_seq_cst, std::memory_order_seq_cst
            );
        }
    }

    // Event-driven candidate detection (the dual of fanin_refcount/ready). Called after a
    // FLAGGED producer `p` publishes blocks (normal dispatch, early-dispatch release, or
    // sync_start staging), but no-ops until every logical block is launch-visible. Only then
    // does it walk p's fanout and bump each consumer's
    // dispatch_fanin. A consumer whose dispatch_fanin reaches early_dispatch_target() (= every
    // producer is flagged-and-fully-dispatched, or was already complete when the consumer was
    // wired) is an early-dispatch candidate: CAS NONE->STAGING (exactly-once) and push to
    // early_dispatch_queues[shape] (or early_sync_start_queue for a require_sync_start cohort)
    // for its owner to pre-stage. The full-publication gate is load-bearing: a consumer that
    // pre-occupies cores off a producer whose later blocks are not yet launch-visible would gate the
    // very cores those blocks need, starving the producer so it never completes and the
    // rendezvous never rings — a resource deadlock. published_block_count advances after
    // every placement path publishes its claimed range. Once-guarded per producer.
    // Only codegen-flagged producers propagate: a task's successors early-dispatch off its
    // DIRECT producers' marks, never an inherited chain.
    void propagate_dispatch_fanin(ChipTaskSlotState &p) {
        if (!p.task_attrs.allow_early_resolve()) return;  // only codegen-flagged (direct) producers propagate
        if (p.payload->published_block_count.load(std::memory_order_seq_cst) < p.logical_block_num) return;
        if (p.payload->early_dispatch_state.load(std::memory_order_acquire) == EARLY_DISPATCH_STAGING) return;
        uint8_t launch_state = p.payload->early_dispatch_launch_state.load(std::memory_order_acquire);
        if (launch_state == EARLY_DISPATCH_LAUNCH_RINGING) return;
        if (p.task_attrs.requires_sync_start()) {
            bool was_pre_staged = false;
            for (int w = 0; w < EARLY_DISPATCH_CORE_MASK_WORDS; w++) {
                was_pre_staged |= p.payload->staged_core_mask[w].load(std::memory_order_acquire) != 0;
            }
            if (was_pre_staged && launch_state != EARLY_DISPATCH_LAUNCH_COMPLETE) return;
        }
        // The once-claim and fanout snapshot share fanout_lock with wiring, so a
        // set marker tells wiring that its new edge is outside this snapshot.
        // The unlocked precheck avoids fanout-lock traffic after propagation.
        if (p.has_dispatch_propagated()) return;
        p.lock_fanout();
        if (!p.try_mark_dispatch_propagated()) {
            p.unlock_fanout();
            return;
        }
        // Nodes reachable from the captured head are immutable; wiring serializes
        // later prepends under fanout_lock and seeds them separately.
        DepListEntry *edge = p.fanout_head;
        p.unlock_fanout();
        for (; edge != nullptr; edge = edge->next) {
            ChipTaskSlotState *c = edge->slot_state;
            if (c->task_attrs.has_predicate()) continue;  // predicated consumers never early-dispatch
            // Compare to early_dispatch_target(), NOT fanin_count or
            // fanin_actual_count: fanin_count = fanin_wait_count + 1 (a
            // self/wiring +1 that ready_fanin gets but dispatch_fanin does not),
            // and fanin_actual_count also counts RETAIN-only and
            // reduction-dropped edges, which never link onto fanout_head and so
            // never bump dispatch_fanin. dispatch_fanin starts at the
            // wiring-time flagged-pre-completed seed and is bumped here by
            // flagged producers; reaching the target means every WAIT producer
            // is flagged-and-fully-published or was pre-completed. An unflagged
            // producer leaves the seed short and never bumps -- whether it is
            // still a WAIT producer or was reduced away and left its unit in
            // early_dispatch_blocked -- so this stays unreachable for that
            // consumer either way.
            int32_t nf = c->payload->dispatch_fanin.fetch_add(1, std::memory_order_acq_rel) + 1;
            if (nf != c->payload->early_dispatch_target()) continue;
            try_enqueue_early_dispatch_candidate(*c);
        }
    }

    // Collects consumers released via the early-dispatch-doorbell path during a
    // single on_task_complete fanout walk, so their dispatch_fanin
    // propagation runs AFTER the walk — never between two siblings' doorbells.
    struct EarlyDispatchReleaseSink {
        static constexpr int CAP = 32;
        ChipTaskSlotState *items[CAP];
        int n = 0;
        inline bool push(ChipTaskSlotState *s) {
            if (n >= CAP) return false;
            items[n++] = s;
            return true;
        }
    };

    inline bool try_early_dispatch_release(ChipTaskSlotState &slot_state, EarlyDispatchReleaseSink *sink = nullptr) {
        // A predicated task is evaluated at the ready point, never early-dispatched.
        if (slot_state.task_attrs.has_predicate()) return false;
        // Never staged => CAS NONE->DISPATCHED wins => dispatch normally.
        uint8_t expect = EARLY_DISPATCH_NONE;
        if (slot_state.payload->early_dispatch_state.compare_exchange_strong(
                expect, EARLY_DISPATCH_DISPATCHED, std::memory_order_seq_cst, std::memory_order_seq_cst
            )) {
            return false;
        }
        // route_ready_once admits one caller, but keep the helper defensive: a
        // duplicate that observes or loses an in-progress launch must never
        // route the same partial task a second time.
        if (expect != EARLY_DISPATCH_STAGING) return true;
        bool sync_start = slot_state.task_attrs.requires_sync_start();
        if (!sync_start && !try_claim_early_dispatch_launch(*slot_state.payload)) return true;
        // A partial range transfers to the ready queue only after all
        // speculative claims have stopped. Sync cohorts use their owner latch.
        if (!sync_start) slot_state.lock_fanout();
        expect = EARLY_DISPATCH_STAGING;
        slot_state.payload->early_dispatch_state.compare_exchange_strong(
            expect, EARLY_DISPATCH_DISPATCHED, std::memory_order_seq_cst, std::memory_order_seq_cst
        );
        if (!sync_start) slot_state.unlock_fanout();
        // Producer released: ring the gated cores. A non-sync_start consumer launches
        // each block the instant its doorbell fires. A sync_start consumer instead holds
        // for the rendezvous — every gated core must occupy a running slot first — so the
        // flip to DISPATCHED above is only the producer-released half; try_launch_sync_start_cohort
        // rings now iff running_slot_count already reached popcount(staged_core_mask) (all
        // gated cores took idle running slots), else the last pending->running promotion rings.
        bool launched = true;
        if (sync_start) {
            launched = try_launch_sync_start_cohort(slot_state);
        } else {
            // Destructively claim every published bit. A stager racing this pass
            // can claim only bits that land after the exchange, so each gated core
            // has exactly one doorbell writer.
            for (int w = 0; w < EARLY_DISPATCH_CORE_MASK_WORDS; w++) {
                uint64_t owned = claim_all_staged_doorbell_bits(slot_state.payload->staged_core_mask[w]);
                // Retirement rejected a claimed doorbell. Do not mark launch
                // complete, propagate dispatch, or fall back to the ready queue.
                if (!ring_staged_doorbell_bits(w, owned)) return true;
            }
            wmb();
            slot_state.payload->early_dispatch_launch_state.store(
                EARLY_DISPATCH_LAUNCH_COMPLETE, std::memory_order_seq_cst
            );
        }
        // This pre-staged consumer was just released by its doorbell — it starts
        // running NOW, so propagate dispatch_fanin to ITS consumers (only if it is
        // itself codegen-flagged; the gate inside no-ops otherwise). Defer it via the
        // sink so it runs after the whole fanout walk: doing it inline here would
        // delay the doorbells of later consumers in the same producer's fanout.
        // Fallback to inline if no sink / sink full.
        if (launched) {
            if (sink == nullptr || !sink->push(&slot_state)) {
                propagate_dispatch_fanin(slot_state);
            }
        }
        // No explicit removal from the cross-thread queue: a still-queued entry for
        // this consumer is now DISPATCHED and is dropped when a peer pops it.
        // Fully pre-staged => skip the ready queue. Partially staged SPMD consumer =>
        // fall through so the caller pushes C; dispatch resumes from next_block_idx.
        return slot_state.next_block_idx.load(std::memory_order_seq_cst) >= slot_state.logical_block_num;
    }

    bool route_ready_once(ChipTaskSlotState &slot_state, EarlyDispatchReleaseSink *sink = nullptr) {
        if (!try_claim_ready_once(slot_state)) return false;

        // Early-dispatch: pre-staged tasks are released by doorbell
        // here, skipping the ready-queue round-trip entirely.
        bool early_handled = try_early_dispatch_release(slot_state, sink);
        if (slot_state.task_attrs.requires_sync_start()) {
            bool drain_owned = publish_ready_to_early_sync_drain(*slot_state.payload);
            if (early_handled || drain_owned) return true;
        } else if (early_handled) {
            return true;
        }

        ResourceShape shape = slot_state.active_mask.to_shape();
        if (shape == ResourceShape::DUMMY ||
            (slot_state.task_attrs.has_predicate() && !slot_state.payload->predicate.pass())) {
            dummy_ready_queue.push(&slot_state);
        } else if (slot_state.task_attrs.requires_sync_start()) {
            enqueue_ready_sync(slot_state, shape);
        } else {
            ready_queues[static_cast<int32_t>(shape)].push_shaped(&slot_state, shape);
        }
        return true;
    }

#if SIMPLER_ORCH_PROFILING || SIMPLER_SCHED_PROFILING
    bool route_ready_once(
        ChipTaskSlotState &slot_state, uint64_t &atomic_count, uint64_t &push_wait,
        EarlyDispatchReleaseSink *sink = nullptr
    ) {
        uint8_t flags = slot_state.lifecycle_flags.load(std::memory_order_acquire);
        atomic_count += 1;  // lifecycle_flags load
        for (;;) {
            if ((flags & READY_CLAIMED) != 0) return false;
            uint8_t desired_flags = flags | READY_CLAIMED;
            if (slot_state.lifecycle_flags.compare_exchange_weak(
                    flags, desired_flags, std::memory_order_acq_rel, std::memory_order_acquire
                )) {
                atomic_count += 1;  // lifecycle_flags CAS
                break;
            }
            atomic_count += 1;  // failed lifecycle_flags CAS
        }

        // Early-dispatch: pre-staged tasks are released by doorbell
        // here, skipping the ready-queue round-trip entirely.
        bool early_handled = try_early_dispatch_release(slot_state, sink);
        if (slot_state.task_attrs.requires_sync_start()) {
            bool drain_owned = publish_ready_to_early_sync_drain(*slot_state.payload);
            if (early_handled || drain_owned) return true;
        } else if (early_handled) {
            return true;
        }

        ResourceShape shape = slot_state.active_mask.to_shape();
        if (shape == ResourceShape::DUMMY ||
            (slot_state.task_attrs.has_predicate() && !slot_state.payload->predicate.pass())) {
            dummy_ready_queue.push(&slot_state, atomic_count, push_wait);
        } else if (slot_state.task_attrs.requires_sync_start()) {
            enqueue_ready_sync(slot_state, shape, atomic_count, push_wait);
        } else {
            ready_queues[static_cast<int32_t>(shape)].push_shaped(&slot_state, shape, atomic_count, push_wait);
        }
        return true;
    }
#endif

    bool release_fanin_and_check_ready(ChipTaskSlotState &slot_state, EarlyDispatchReleaseSink *sink = nullptr) {
        // Atomically increment fanin_refcount and check if all producers are done
        // ACQ_REL on fanin_refcount already synchronizes with the orchestrator's
        // init release, making fanin_count visible — plain load suffices.
        int32_t new_refcount = slot_state.fanin_refcount.fetch_add(1, std::memory_order_acq_rel) + 1;

        if (new_refcount == slot_state.fanin_count) {
            return route_ready_once(slot_state, sink);
        }
        return false;
    }

#if SIMPLER_ORCH_PROFILING || SIMPLER_SCHED_PROFILING
    bool release_fanin_and_check_ready(
        ChipTaskSlotState &slot_state, uint64_t &atomic_count, uint64_t &push_wait,
        EarlyDispatchReleaseSink *sink = nullptr
    ) {
        int32_t new_refcount = slot_state.fanin_refcount.fetch_add(1, std::memory_order_acq_rel) + 1;
        atomic_count += 1;  // fanin_refcount.fetch_add

        if (new_refcount == slot_state.fanin_count) {
            return route_ready_once(slot_state, atomic_count, push_wait, sink);
        }
        return false;
    }
#endif

    template <typename Output>
    int get_ready_tasks_batch(ChipReadyQueue *queues, ResourceShape shape, Output *out, int max_count) {
        if (shape == ResourceShape::MIX && queues == ready_queues) {
            return queues[static_cast<int32_t>(shape)].pop_values<ChipReadyQueue::PayloadKind::Mix>(
                out, nullptr, max_count, &ready_full_mix_count
            );
        }
        return queues[static_cast<int32_t>(shape)].pop_shaped_batch(out, nullptr, max_count, shape);
    }

#if SIMPLER_SCHED_PROFILING
    template <typename Output>
    int get_ready_tasks_batch(
        ChipReadyQueue *queues, ResourceShape shape, Output *out, int max_count, uint64_t &atomic_count,
        uint64_t &wait_cycle
    ) {
        if (shape == ResourceShape::MIX && queues == ready_queues) {
            return queues[static_cast<int32_t>(shape)].pop_values<ChipReadyQueue::PayloadKind::Mix>(
                out, nullptr, max_count, atomic_count, wait_cycle, &ready_full_mix_count
            );
        }
        return queues[static_cast<int32_t>(shape)].pop_shaped_batch(
            out, nullptr, max_count, shape, atomic_count, wait_cycle
        );
    }
#endif

    void on_scope_end(ChipTaskSlotState **task_slot_states, int32_t count) {
#if SIMPLER_ORCH_PROFILING
        extern uint64_t g_orch_scope_end_atomic_count;
        if (count > 0) __builtin_prefetch(task_slot_states[0], 1, 0);
        for (int32_t i = 0; i < count; i++) {
            if (i + 1 < count) __builtin_prefetch(task_slot_states[i + 1], 1, 0);
            release_producer_scope(*task_slot_states[i], g_orch_scope_end_atomic_count);
        }
#else
        if (count > 0) __builtin_prefetch(task_slot_states[0], 1, 0);
        for (int32_t i = 0; i < count; i++) {
            if (i + 1 < count) __builtin_prefetch(task_slot_states[i + 1], 1, 0);
            release_producer_scope(*task_slot_states[i]);
        }
#endif
    }

    /**
     * Subtask completion: atomic counter model.
     * Called when a single subtask (AIC, AIV0, or AIV1) finishes on any block.
     * Atomically increments completed_subtasks and checks whether all subtasks
     * across all blocks are done.
     *
     * @return true if this was the last subtask, completing the entire task.
     */
    bool on_subtask_complete(ChipTaskSlotState &slot_state) {
        int16_t prev = slot_state.completed_subtasks.fetch_add(1, std::memory_order_acq_rel);
        return (prev + 1) == slot_state.total_required_subtasks;
    }

    /**
     * Two-stage completion: second stage.
     * Called exactly once when all subtasks of a task are done (i.e.,
     * on_subtask_complete returned true). Walks the consumer (fanout) list,
     * decrements each consumer's fanin, pushes newly-ready ones, and rings
     * doorbells for early-dispatch hits.
     *
     * Non-PROFILING returns the consumer-walk count (= edges traversed). The
     * Resolve swimlane bar reads it to label the bar with how many successors
     * actually got resolved. PROFILING returns the richer CompletionStats
     * whose `fanout_edges` carries the same number.
     */
#if SIMPLER_SCHED_PROFILING
    CompletionStats
#else
    uint32_t
#endif
    on_task_complete(
        ChipTaskSlotState &slot_state
#if SIMPLER_SCHED_PROFILING
        ,
        int thread_idx
#endif
    ) {
#if SIMPLER_SCHED_PROFILING
        CompletionStats stats = {0, 0, 0, true};
#else
        uint32_t consumer_walk_count = 0;
#endif
#if SIMPLER_SCHED_PROFILING
        extern uint64_t g_sched_lock_cycle[], g_sched_fanout_cycle[];
        extern uint64_t g_sched_lock_atomic_count[], g_sched_lock_wait_cycle[];
        extern uint64_t g_sched_fanout_atomic_count[], g_sched_push_wait_cycle[];
        uint64_t lock_atomics = 0, lock_wait = 0;
        SCHED_CYCLE_START();
#endif

#if SIMPLER_SCHED_PROFILING
        slot_state.lock_fanout(lock_atomics, lock_wait);
#else
        slot_state.lock_fanout();
#endif
        slot_state.mark_completed();
        DepListEntry *current = slot_state.fanout_head;  // Protected by fanout_lock
        slot_state.unlock_fanout();

#if SIMPLER_SCHED_PROFILING
        lock_atomics += 2;  // task_state.store + unlock.store
        g_sched_lock_atomic_count[thread_idx] += lock_atomics;
        g_sched_lock_wait_cycle[thread_idx] += lock_wait;
        SCHED_CYCLE_LAP(g_sched_lock_cycle[thread_idx]);
#endif

        // Fanout: notify consumers. A pre-staged consumer that becomes ready has
        // its doorbell rung INLINE (db = nullptr) the moment its node is reached,
        // not batched to after the whole walk — so a flagged consumer near the
        // front of the list starts immediately and overlaps the remaining
        // release_fanin work for the other consumers, instead of waiting for the
        // full O(fanout-degree) walk (~5us for a 50-consumer producer).
        //
        // Safe on silicon: the producer's slot is already COMPLETED here — every
        // SPMD block has FIN'd AND dcci-flushed its output to HBM before
        // on_task_complete runs — so a released consumer never reads stale
        // producer output. (Batching used to align the released wave, but pushed
        // every doorbell to the end of the walk, defeating the whole point of
        // early-dispatch: minimal producer-end -> consumer-start.)
#if SIMPLER_SCHED_PROFILING
        uint64_t fanout_atomics = 0, push_wait = 0;
#endif
        // Doorbells for released pre-staged consumers fire INLINE in the walk
        // below; their dispatch_fanin propagation is collected here and replayed
        // after the walk, so no consumer's doorbell waits on a sibling's propagate.
        EarlyDispatchReleaseSink rel_sink;
        while (current != nullptr) {
            ChipTaskSlotState &consumer_slot = *current->slot_state;
#if SIMPLER_SCHED_PROFILING
            stats.fanout_edges++;
            if (release_fanin_and_check_ready(consumer_slot, fanout_atomics, push_wait, &rel_sink)) {
                stats.tasks_enqueued++;
            }
#else
            consumer_walk_count++;
            release_fanin_and_check_ready(consumer_slot, &rel_sink);
#endif
            current = current->next;
        }
        for (int i = 0; i < rel_sink.n; i++) {
            propagate_dispatch_fanin(*rel_sink.items[i]);
        }

#if SIMPLER_SCHED_PROFILING
        g_sched_fanout_atomic_count[thread_idx] += fanout_atomics;
        g_sched_push_wait_cycle[thread_idx] += push_wait;
        SCHED_CYCLE_LAP(g_sched_fanout_cycle[thread_idx]);
        return stats;
#else
        return consumer_walk_count;
#endif
    }

    /**
     * Cold path: release producers (fanin traversal) + check self for CONSUMED.
     * Returns the number of retained (DEP_RETAIN) producers actually released —
     * ordering-only edges dropped their pin at wiring and are skipped here.
     */

#if SIMPLER_SCHED_PROFILING
    int32_t on_task_release(ChipTaskSlotState &slot_state, int32_t thread_idx) {
        SCHED_CYCLE_START();
        extern uint64_t g_sched_fanin_cycle[], g_sched_fanin_atomic_count[];
        extern uint64_t g_sched_self_atomic_count[];
        extern uint64_t g_sched_self_consumed_cycle[];
        extern uint64_t g_sched_complete_count[];
        uint64_t fanin_atomics = 0;
#else
    int32_t on_task_release(ChipTaskSlotState &slot_state) {
#endif
        TaskPayload *payload = slot_state.payload;
        int32_t released = 0;
        // Only DEP_RETAIN edges still hold a fanout pin at completion: an
        // ordering-only edge released its submit->wire pin at wiring, so releasing
        // it again here would over-count fanout_refcount against fanout_count and
        // break the rc == fc consume invariant.
        for_each_fanin_slot_state(*payload, [&](ChipTaskSlotState *producer_slot_state, DepFlags flags) {
            if (!dep_has_retain(flags)) {
                return;
            }
            released++;
#if SIMPLER_SCHED_PROFILING
            release_producer(*producer_slot_state, fanin_atomics);
#else
            release_producer(*producer_slot_state);
#endif
        });
#if SIMPLER_SCHED_PROFILING
        g_sched_fanin_atomic_count[thread_idx] += fanin_atomics;
        SCHED_CYCLE_LAP(g_sched_fanin_cycle[thread_idx]);
#endif

        // Self consumed check
#if SIMPLER_SCHED_PROFILING
        uint64_t self_atomics = 0;
        check_and_handle_consumed(slot_state, self_atomics);
        g_sched_self_atomic_count[thread_idx] += self_atomics;
        SCHED_CYCLE_LAP(g_sched_self_consumed_cycle[thread_idx]);
        g_sched_complete_count[thread_idx]++;
#else
        check_and_handle_consumed(slot_state);
#endif
        return released;
    }

    // === Cold-path API (defined in scheduler.cpp) ===

    // Phase 1: declare every sub-region (ready_queue slots, dummy queue slots,
    // per-ring dep_pool entries) on the supplied arena.
    // Capacities are baked into the returned layout; init_data_from_layout uses
    // the same values.
    static SchedulerLayout reserve_layout(DeviceArena &arena, int32_t dep_pool_capacity = CHIP_DEP_LIST_POOL_SIZE);
    static SchedulerLayout reserve_layout(DeviceArena &arena, const int32_t dep_pool_capacities[CHIP_MAX_RING_DEPTH]);

    // Record the SM header addresses before the first SM reset.
    bool init_data_from_layout(const SchedulerLayout &layout, DeviceArenaView arena, void *sm_dev_base);
    void reset_for_reuse();

    // Bind each queue to its slot array in this arena.
    void wire_arena_pointers(const SchedulerLayout &layout, DeviceArenaView arena);

    void print_stats();
    void print_queues();
};

// try_inline_complete_locked: short-circuit NotDeferred completions seen during
// drain so they don't grow entries[]. Defined here (not in async_wait.h)
// because SchedulerState's on_task_complete signature is only known
// after its full definition above.
//
// When the deferred_release_slot_states[] buffer is full, drain it via
// on_task_release before appending — mirrors the same overflow-drain idiom
// that scheduler_completion.cpp's inline NotDeferred path uses, so high task
// rates don't surface as ASYNC_WAIT_OVERFLOW errors.
inline bool
AsyncWaitList::try_inline_complete_locked(AsyncWaitList::DrainCompletionSink &sink, ChipTaskSlotState &slot_state) {
    // Return value (CompletionStats / consumer-walk count) discarded:
    // async-wait drain path has no Resolve swimlane bar attached.
#if SIMPLER_SCHED_PROFILING
    (void)sink.sched->on_task_complete(slot_state, sink.thread_idx);
#else
    (void)sink.sched->on_task_complete(slot_state);
#endif
    if (*sink.deferred_release_count >= sink.deferred_release_capacity) {
        while (*sink.deferred_release_count > 0) {
#if SIMPLER_SCHED_PROFILING
            (void)sink.sched->on_task_release(
                *sink.deferred_release_slot_states[--(*sink.deferred_release_count)], sink.thread_idx
            );
#else
            sink.sched->on_task_release(*sink.deferred_release_slot_states[--(*sink.deferred_release_count)]);
#endif
        }
    }
    sink.deferred_release_slot_states[(*sink.deferred_release_count)++] = &slot_state;
    sink.inline_completed++;
    return true;
}

template <bool Profiling>
inline AsyncPollResult AsyncWaitList::poll_and_complete(
    AICoreCompletionMailbox *aicore_mailbox, SchedulerState *sched, ChipTaskSlotState **deferred_release_slot_states,
    int32_t &deferred_release_count, int32_t deferred_release_capacity
#if SIMPLER_SCHED_PROFILING
    ,
    int thread_idx
#endif
) {
    AsyncPollResult result;
    if (!try_lock()) return result;

    AsyncWaitList::DrainCompletionSink sink{};
    sink.sched = sched;
    sink.deferred_release_slot_states = deferred_release_slot_states;
    sink.deferred_release_count = &deferred_release_count;
    sink.deferred_release_capacity = deferred_release_capacity;
#if SIMPLER_SCHED_PROFILING
    sink.thread_idx = thread_idx;
#endif

    int32_t drain_err = SIMPLER_ERROR_NONE;
    drain_aicore_completion_mailbox_locked(aicore_mailbox, sink, drain_err);
    if (drain_err != SIMPLER_ERROR_NONE) {
        result.error_code = drain_err;
        unlock();
        return result;
    }
    result.completed += sink.inline_completed;

    int32_t entry_count = count.load(std::memory_order_relaxed);
    for (int32_t i = entry_count - 1; i >= 0; --i) {
        AsyncWaitEntry &entry = entries[i];
        uintptr_t last_invalidated_counter_line = static_cast<uintptr_t>(-1);
        for (int32_t c = 0; c < entry.condition_count; c++) {
            CompletionCondition &cond = entry.conditions[c];
            if (cond.satisfied) continue;
            if (cond.completion_type == COMPLETION_TYPE_COUNTER && cond.counter_addr != nullptr) {
                uintptr_t counter_line = mailbox_cache_line(cond.counter_addr);
                if (counter_line != last_invalidated_counter_line) {
                    cache_invalidate_range(reinterpret_cast<const void *>(counter_line), sizeof(uint32_t));
                    last_invalidated_counter_line = counter_line;
                }
            }
            CompletionPollResult poll = cond.test();
            if (poll.state == CompletionPollState::FAILED) {
                result.error_code = poll.error_code;
                result.failed_slot_state = entry.slot_state;
                unlock();
                return result;
            }
            if (poll.state == CompletionPollState::READY) {
                cond.satisfied = true;
                cond.retire();
                entry.waiting_completion_count--;
            }
        }

        if (entry.normal_done && entry.waiting_completion_count <= 0) {
            // Return value (CompletionStats / consumer-walk count) discarded:
            // deferred-completion drain has no Resolve swimlane bar attached.
#if SIMPLER_SCHED_PROFILING
            (void)sched->on_task_complete(*entry.slot_state, thread_idx);
#else
            (void)sched->on_task_complete(*entry.slot_state);
#endif
            // Drain deferred_release in place when the buffer fills — same
            // overflow-drain idiom used by complete_slot_task's inline path
            // and by try_inline_complete_locked. Without this, large bursts
            // of completable wait_list entries in a single poll surfaced as
            // ASYNC_WAIT_OVERFLOW under the MPSC model.
            if (deferred_release_count >= deferred_release_capacity) {
                while (deferred_release_count > 0) {
#if SIMPLER_SCHED_PROFILING
                    (void)sched->on_task_release(*deferred_release_slot_states[--deferred_release_count], thread_idx);
#else
                    sched->on_task_release(*deferred_release_slot_states[--deferred_release_count]);
#endif
                }
            }
            deferred_release_slot_states[deferred_release_count++] = entry.slot_state;
            result.completed++;

            --entry_count;
            if (i != entry_count) entries[i] = entries[entry_count];
            count.store(entry_count, std::memory_order_relaxed);
        }
    }

    unlock();
    return result;
}

// =============================================================================
// Scheduler Profiling Data
// =============================================================================

#if SIMPLER_SCHED_PROFILING
struct SchedProfilingData {
    // Sub-phase cycle breakdown within on_task_complete
    uint64_t lock_cycle;           // lock_fanout + state store + unlock
    uint64_t fanout_cycle;         // fanout traversal
    uint64_t fanin_cycle;          // fanin traversal
    uint64_t self_consumed_cycle;  // self check_and_handle_consumed

    // Wait times
    uint64_t lock_wait_cycle;  // spin-wait in fanout_lock
    uint64_t push_wait_cycle;  // CAS contention in push()
    uint64_t pop_wait_cycle;   // CAS contention in pop()

    // Atomic counts per sub-phase
    uint64_t lock_atomic_count;
    uint64_t fanout_atomic_count;
    uint64_t fanin_atomic_count;
    uint64_t self_atomic_count;
    uint64_t pop_atomic_count;

    int64_t complete_count;
};

/**
 * Get and reset scheduler profiling data for a specific thread.
 * Returns accumulated profiling data and resets counters.
 */
SchedProfilingData scheduler_get_profiling(int thread_idx);
#endif
