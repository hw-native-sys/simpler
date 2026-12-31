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
 * @file args_dump_aicpu.h
 * @brief AICPU args dump collection interface
 *
 * Provides args dump management for AICPU side.
 * Handles dump shared-memory base propagation plus buffer initialization,
 * tensor data copying to arenas, metadata recording, and flushing.
 */

#pragma once

#include <stdint.h>

#ifndef __cplusplus
#include <stdbool.h>
#endif

#ifdef __cplusplus
#include <cinttypes>

#include "common/lane_mask.h"
#endif

#include "common/memory_barrier.h"
#include "common/args_dump.h"
#include "data_type.h"

#ifdef __cplusplus
#include "callable.h"
#include "common/unified_log.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Set the args dump shared-memory base address.
 * Called by the platform layer before AICPU execution starts.
 *
 * @param dump_data_base Device pointer (as uint64_t) to dump shared memory
 */
void set_platform_dump_base(uint64_t dump_data_base);

/**
 * Get the args dump shared-memory base address.
 *
 * @return Device pointer (as uint64_t) to dump shared memory
 */
uint64_t get_platform_dump_base();

/**
 * Set whether args dump is enabled for this execution.
 * Called by the platform layer before AICPU execution starts.
 *
 * @param enable true to enable args dump, false to disable
 */
void set_dump_args_enabled(bool enable);

/**
 * Get whether args dump is enabled for this execution.
 *
 * @return true if args dump is enabled
 */
bool is_dump_args_enabled();
bool is_dump_args_selective_mode();
bool should_load_dump_args_task_masks();
// The per-task tables below are keyed by the task's identity, not by a number a
// caller composed: the key is opaque to this module, and only the hash that spreads
// it over the table's slots looks at its bits.
void set_dump_args_task_mask(TaskId task_id, ArgsDumpArgMask mask, ArgsDumpArgMask flags);
void get_dump_args_task_masks(TaskId task_id, ArgsDumpArgMask *mask, ArgsDumpArgMask *flags);
void set_dump_args_task_scalar_dtypes(TaskId task_id, uint32_t scalar_count, const uint8_t *scalar_dtypes);
bool get_dump_args_task_scalar_dtypes(TaskId task_id, uint32_t *scalar_count, uint8_t *scalar_dtypes);

#ifdef __cplusplus
}
#endif

#ifdef __cplusplus
bool get_dump_arg_role_from_direction(ArgDirection dir, ArgsDumpRole *role);
int32_t count_callable_tensor_args(const CoreCallable &callable);
bool should_dump_arg_at_stage(ArgsDumpRole role, ArgsDumpStage stage);
inline bool dump_args_task_selected(DumpArgsLevel level, ArgsDumpArgMask arg_mask) {
    return level == DumpArgsLevel::FULL || level == DumpArgsLevel::HYBRID ||
           (level == DumpArgsLevel::PARTIAL && arg_mask != ARGS_DUMP_ARG_MASK_NONE);
}
bool should_dump_task(ArgsDumpArgMask arg_mask);
bool should_dump_arg(ArgsDumpArgMask arg_mask, int32_t arg_index);
bool has_dump_arg_flag(ArgsDumpArgMask arg_mask, int32_t arg_index);
bool try_log_dump_args_layout_mismatch();
int dump_arg_record(int thread_idx, const ArgsDumpInfo &info);

enum class DumpArgBeginResult { Ready, WouldBlock, Refused };
enum class DumpArgCopyResult { InProgress, Complete, Invalid };
enum class DumpArgFlushResult { Complete, WouldBlock, Invalid };

// AICPU-local ownership; the address remains stable until commit or abandon.
struct DumpArgReservation {
    ArgsDumpInfo info{};
    uint64_t arena_offset{0};
    uint64_t rollback_offset{0};
    uint64_t copy_bytes{0};
    uint64_t copied{0};
    uint64_t element_bytes{0};
    int32_t lane{-1};
    bool contiguous{false};
    bool truncated{false};

    bool open() const { return lane >= 0; }
    uint64_t copied_bytes() const { return copied; }
    uint64_t payload_bytes() const { return copy_bytes; }
};

// A lane owns at most one reservation. WouldBlock leaves refusal counters unchanged.
DumpArgBeginResult dump_arg_try_begin(int thread_idx, const ArgsDumpInfo &info, DumpArgReservation *reservation);
// Positive byte budgets may split elements; zero is Invalid without progress.
DumpArgCopyResult dump_arg_copy_chunk(DumpArgReservation *reservation, uint64_t max_bytes);
// Only a complete reservation publishes metadata; abandon rolls back and counts one refusal.
bool dump_arg_commit(DumpArgReservation *reservation);
bool dump_arg_abandon(DumpArgReservation *reservation);
bool dump_arg_has_open_record(int thread_idx);
// Publishes committed records without waiting for queue space or a replacement buffer.
DumpArgFlushResult dump_args_try_flush(int thread_idx);

// Takes the three records it reads rather than a slot state to reach them from.
// The two runtimes hold that relation differently — a ring slot names its records by
// pointer, host_build_graph's storage by layout — and neither is this dump's concern,
// so a caller passes what it already has in hand. The types differ per runtime too,
// hence the deduced parameters.
template <int MaxSubtaskSlots, typename TaskDescriptorT, typename TaskPayloadT, typename SignatureSource, typename Sink>
inline void for_each_dump_arg_for_task(
    int32_t thread_idx, const TaskDescriptorT &descriptor, const TaskPayloadT &pl, LaneMask active_mask,
    ArgsDumpStage stage, SignatureSource signature_source, Sink sink,
    const ArgsDumpTaskMetadata *task_metadata = nullptr, uint32_t first = 0
) {
    // The record's func_ids[] must hold every active subtask's id. MaxSubtaskSlots
    // is SUBTASK_SLOT_COUNT at every call site, so this ties the record array
    // size (platform layer) to the runtime subtask cap and catches any drift.
    static_assert(MaxSubtaskSlots <= ARGS_DUMP_MAX_FUNC_IDS, "ARGS_DUMP_MAX_FUNC_IDS must cover MaxSubtaskSlots");
    ArgsDumpArgMask dump_arg_mask = ARGS_DUMP_ARG_MASK_NONE;
    ArgsDumpArgMask dump_arg_flags = ARGS_DUMP_ARG_MASK_NONE;
    constexpr bool calendar = std::is_same_v<SignatureSource, ArgsDumpBoundTask>;
    const auto *selection = &dump_arg_mask;
    const auto *ambiguity = &dump_arg_flags;
    if constexpr (calendar) {
        // Host selection covers every word. A resumed request only visits its suffix.
        selection = signature_source.source.selection;
        ambiguity = signature_source.source.ambiguity;
    } else {
        if (task_metadata != nullptr) {
            dump_arg_mask = task_metadata->dump_arg_mask;
            dump_arg_flags = task_metadata->dump_arg_flags;
        } else if (should_load_dump_args_task_masks()) {
            get_dump_args_task_masks(descriptor.task_id, &dump_arg_mask, &dump_arg_flags);
        }
        if (!should_dump_task(dump_arg_mask)) return;
    }
    // Gather the task's active-subtask set. The widest active subtask's (completed)
    // signature drives direction + positional slot mapping; active_fids is the
    // task's mix membership, stamped on every record so a mix is recoverable as
    // the func set on each slot (no per-subtask duplication of the geometry).
    int32_t active_fids[ARGS_DUMP_MAX_FUNC_IDS] = {};
    int32_t active_count = 0;
    // Host-bound dumps already carry the widest signature. Other schedulers
    // still supply an object lookup for their active roles.
    constexpr bool bound = calendar || std::is_same_v<SignatureSource, ArgsDumpSignature>;
    using Signature = std::conditional_t<bound, SignatureSource, CoreCallable>;
    const Signature *sig_src = nullptr;
    if constexpr (bound) sig_src = &signature_source;

    for (int raw_subtask_id = 0; raw_subtask_id < MaxSubtaskSlots; raw_subtask_id++) {
        if (!active_mask.has(static_cast<SubtaskSlot>(raw_subtask_id))) {
            continue;
        }
        if constexpr (!bound) {
            const uint64_t address = signature_source(descriptor.kernel_id[raw_subtask_id]);
            if (address == 0) return;
            const auto *candidate = reinterpret_cast<const CoreCallable *>(address);
            if (sig_src == nullptr || candidate->sig_count() > sig_src->sig_count()) sig_src = candidate;
        }
        if (active_count < ARGS_DUMP_MAX_FUNC_IDS) {
            active_fids[active_count++] = descriptor.kernel_id[raw_subtask_id];
        }
    }
    if (sig_src == nullptr || active_count == 0) {
        return;  // no active subtask
    }

    // Reject negative too: tensor_count is signed and would wrap when cast below.
    if (pl.tensor_count < 0 || pl.scalar_count < 0 || sig_src->sig_count() < 0) return;
    const uint32_t tensors = static_cast<uint32_t>(pl.tensor_count);
    const uint32_t scalars = static_cast<uint32_t>(pl.scalar_count);
    if constexpr (calendar) {
        if (!selection || !ambiguity || !signature_source.directions ||
            signature_source.source.mask_words != args_dump_mask_words(tensors + scalars) ||
            signature_source.source.scalar_count != scalars || (scalars && !signature_source.source.scalar_dtypes))
            return;
    } else {
        if (tensors > CORE_MAX_TENSOR_ARGS || scalars > CORE_MAX_SCALAR_ARGS ||
            sig_src->sig_count() > CORE_MAX_TENSOR_ARGS)
            return;
    }

    rmb();

    // Dump each payload tensor ONCE, driven by the widest active subtask's
    // (completed) signature: signature entry i maps to payload slot i positionally.
    // Every record carries the task's full active-subtask set in func_ids — the
    // slot's geometry is no longer duplicated per subtask; a mix is recoverable as
    // the func set on each slot.
    int32_t covered_count = 0;
    const auto &sig = *sig_src;

    for (uint32_t slot = first; slot < tensors && slot < static_cast<uint32_t>(sig.sig_count()); ++slot) {
        ArgDirection dir = sig.sig(slot);
        if (dir == ArgDirection::SCALAR) continue;
        ++covered_count;
        ArgsDumpRole role;
        if (!get_dump_arg_role_from_direction(dir, &role) || !should_dump_arg_at_stage(role, stage) ||
            !should_dump_arg(selection[slot / 64], slot % 64)) {
            continue;
        }
        const auto &t = [&]() -> const auto & {
            if constexpr (calendar) return pl.observe_tensor(slot);
            else return pl.tensor_data()[slot];
        }();
        ArgsDumpInfo info = {};
        info.buffer_addr = t.buffer.addr;
        info.dtype = static_cast<uint8_t>(t.dtype);
        info.ndims = static_cast<uint8_t>(t.ndims);
        info.start_offset = t.start_offset;
        for (uint32_t d = 0; d < t.ndims && d < PLATFORM_DUMP_MAX_DIMS; d++) {
            info.shapes[d] = t.shapes[d];
            info.strides[d] = t.strides[d];
        }
        info.task_id = descriptor.task_id;
        info.arg_index = slot;
        info.role = role;
        info.stage = stage;
        info.kind = static_cast<uint8_t>(ArgsDumpKind::TENSOR);
        info.capture_payload = has_dump_arg_flag(selection[slot / 64], slot % 64);
        info.func_count = active_count;
        for (int32_t i = 0; i < active_count; i++) {
            info.func_ids[i] = active_fids[i];
        }
        if (!sink(info)) return;
    }

    if (first == 0 && covered_count != pl.tensor_count && try_log_dump_args_layout_mismatch()) {
        // Soft: some payload tensor slots are not covered by the signature (a
        // narrower-than-signature payload, or a signature shorter than the
        // payload), so they are not dumped.
        LOG_WARN(
            "Thread %d: task 0x%" PRIx64
            ": signature covers %d tensor slots but payload has %d; the rest are not dumped.",
            thread_idx, TaskId::to_uint64(descriptor.task_id), covered_count, pl.tensor_count
        );
    }

    // Scalars are stored once in the task payload; dump them once with the task's
    // full active-subtask set (same func_ids as the tensor records).
    if (stage == ArgsDumpStage::BEFORE_DISPATCH && pl.scalar_count > 0) {
        uint8_t loaded_dtypes[CORE_MAX_SCALAR_ARGS];
        uint32_t dtype_scalar_count = scalars;
        const uint8_t *scalar_dtypes = nullptr;
        if constexpr (calendar) {
            scalar_dtypes = signature_source.source.scalar_dtypes;
        } else if (task_metadata != nullptr) {
            scalar_dtypes = task_metadata->scalar_dtypes;
        } else {
            if (get_dump_args_task_scalar_dtypes(descriptor.task_id, &dtype_scalar_count, loaded_dtypes))
                scalar_dtypes = loaded_dtypes;
        }
        for (uint32_t scalar_index = first > tensors ? first - tensors : 0; scalar_index < scalars; ++scalar_index) {
            const uint32_t scalar_arg_index = tensors + scalar_index;
            if (!should_dump_arg(selection[scalar_arg_index / 64], scalar_arg_index % 64)) {
                continue;
            }
            ArgsDumpInfo info = {};
            info.task_id = descriptor.task_id;
            info.role = ArgsDumpRole::INPUT;
            info.stage = stage;
            info.dtype = (scalar_dtypes && scalar_index < dtype_scalar_count) ? scalar_dtypes[scalar_index] :
                                                                                static_cast<uint8_t>(DataType::UINT64);
            info.ndims = 0;
            info.arg_index = static_cast<uint32_t>(scalar_arg_index);
            info.kind = static_cast<uint8_t>(ArgsDumpKind::SCALAR);
            info.func_count = active_count;
            for (int32_t i = 0; i < active_count; i++) {
                info.func_ids[i] = active_fids[i];
            }
            if constexpr (calendar) info.scalar_value = pl.observe_scalar(scalar_index);
            else info.scalar_value = pl.scalar_data()[scalar_index];
            if (has_dump_arg_flag(ambiguity[scalar_arg_index / 64], scalar_arg_index % 64)) {
                info.flags = ARGS_DUMP_RECORD_FLAG_ARG_INDEX_AMBIGUOUS;
            }
            if (!sink(info)) return;
        }
    }
}

template <int MaxSubtaskSlots, typename TaskDescriptorT, typename TaskPayloadT, typename SignatureSource>
inline bool next_dump_arg_for_task(
    int32_t thread_idx, const TaskDescriptorT &descriptor, const TaskPayloadT &payload, LaneMask active_mask,
    ArgsDumpStage stage, SignatureSource signature_source, uint32_t *cursor, ArgsDumpInfo *out,
    const ArgsDumpTaskMetadata *task_metadata = nullptr
) {
    if (cursor == nullptr || out == nullptr) return false;
    bool found = false;
    for_each_dump_arg_for_task<MaxSubtaskSlots>(
        thread_idx, descriptor, payload, active_mask, stage, signature_source,
        [&](const ArgsDumpInfo &info) {
            *out = info;
            *cursor = info.arg_index + 1;
            found = true;
            return false;
        },
        task_metadata, *cursor
    );
    return found;
}

template <int MaxSubtaskSlots, typename TaskDescriptorT, typename TaskPayloadT, typename SignatureSource>
inline void dump_args_for_task(
    int32_t thread_idx, const TaskDescriptorT &descriptor, const TaskPayloadT &payload, LaneMask active_mask,
    ArgsDumpStage stage, SignatureSource signature_source, const ArgsDumpTaskMetadata *task_metadata = nullptr
) {
    for_each_dump_arg_for_task<MaxSubtaskSlots>(
        thread_idx, descriptor, payload, active_mask, stage, signature_source,
        [&](const ArgsDumpInfo &info) {
            (void)dump_arg_record(thread_idx, info);
            return true;
        },
        task_metadata
    );
}

// Dump the OUTPUT tensors of tasks still RUNNING on the caller's cores for the
// scheduler-hang / timeout path. These tasks never reached completion, so their
// AFTER_COMPLETION output was never captured; reading the current GM contents
// shows how far each stuck kernel got and how much output it wrote.
//
// Best-effort: only AICore writes already drained to GM are visible (the stuck
// core issued no pipe_barrier, so writes still in its cache are not), and a read
// may be torn if the core is mid-write. Records go into thread_idx's dump buffer
// and ride out on its dump_args_flush.
//
// The runtime supplies its own core/slot accessors so this stays platform-side
// and reusable across runtimes:
//   get_running_slot(index) -> SlotState* for the task at this owner-local index, or
//                              nullptr if idle. A cluster's cores share one
//                              SlotState pointer; pointer identity is used to
//                              emit each running task exactly once.
//   dump_one(slot)          -> dumps that task, by calling dump_args_for_task with
//                              the records the caller's own slot representation
//                              reaches. Keeping the extraction there is what lets
//                              the two runtimes hold that relation differently.
template <typename GetRunningSlotFn, typename DumpOneFn>
inline void dump_running_task_outputs(int32_t owned_cores, GetRunningSlotFn get_running_slot, DumpOneFn dump_one) {
    for (int32_t index = 0; index < owned_cores; index++) {
        auto *running = get_running_slot(index);
        if (running == nullptr) {
            continue;
        }
        // Emit only the first occurrence of each slot in the caller's tracker.
        bool already_dumped = false;
        for (int32_t prev = 0; prev < index; prev++) {
            if (get_running_slot(prev) == running) {
                already_dumped = true;
                break;
            }
        }
        if (already_dumped) {
            continue;
        }
        dump_one(*running);
    }
}

template <typename TensorInfoT>
inline void dump_args_for_task(
    int32_t thread_idx, TaskId task_id, int32_t task_arg_count, const CoreCallable &callable,
    const TensorInfoT *tensor_info, int32_t tensor_info_count, const uint64_t *buffer_addrs, int32_t buffer_count,
    ArgsDumpStage stage
) {
    int32_t sig_count = callable.sig_count();
    if (task_arg_count < sig_count) {
        static bool logged_task_signature_mismatch = false;
        if (!logged_task_signature_mismatch) {
            logged_task_signature_mismatch = true;
            LOG_WARN(
                "Thread %d: args dump skipped for task 0x%" PRIx64
                ": task args (%d) smaller than callable signature (%d)",
                thread_idx, TaskId::to_uint64(task_id), task_arg_count, sig_count
            );
        }
        return;
    }

    int32_t tensor_arg_count = count_callable_tensor_args(callable);
    if (tensor_info == nullptr || tensor_info_count != tensor_arg_count) {
        if (tensor_arg_count == 0) {
            return;
        }
        if (try_log_dump_args_layout_mismatch()) {
            LOG_WARN(
                "Thread %d: args dump skipped for task 0x%" PRIx64
                ": callable tensor args (%d) do not match registered tensor info (%d)",
                thread_idx, TaskId::to_uint64(task_id), tensor_arg_count, tensor_info_count
            );
        }
        return;
    }

    if (buffer_addrs == nullptr || buffer_count != tensor_arg_count) {
        static bool logged_task_tensor_addr_mismatch = false;
        if (!logged_task_tensor_addr_mismatch) {
            logged_task_tensor_addr_mismatch = true;
            LOG_WARN(
                "Thread %d: args dump skipped for task 0x%" PRIx64
                ": reconstructed tensor buffers (%d) do not match callable tensor args (%d)",
                thread_idx, TaskId::to_uint64(task_id), buffer_count, tensor_arg_count
            );
        }
        return;
    }

    rmb();

    ArgsDumpArgMask dump_arg_mask = ARGS_DUMP_ARG_MASK_NONE;
    if (should_load_dump_args_task_masks()) {
        get_dump_args_task_masks(task_id, &dump_arg_mask, nullptr);
    }
    int32_t tensor_arg_index = 0;
    for (int32_t sig_idx = 0; sig_idx < sig_count; sig_idx++) {
        ArgDirection dir = callable.sig(sig_idx);
        if (dir == ArgDirection::SCALAR) {
            continue;
        }

        ArgsDumpRole role;
        if (!get_dump_arg_role_from_direction(dir, &role) || !should_dump_arg_at_stage(role, stage)) {
            tensor_arg_index++;
            continue;
        }

        const auto &t = tensor_info[tensor_arg_index];
        ArgsDumpInfo info = {};
        info.task_id = task_id;
        info.func_count = 1;    // host_build_graph overload does not thread func_id
        info.func_ids[0] = -1;  // -> unknown
        info.role = role;
        info.stage = stage;
        info.dtype = static_cast<uint8_t>(t.dtype);
        info.ndims = t.ndims;
        info.arg_index = static_cast<uint32_t>(sig_idx);
        info.buffer_addr = buffer_addrs[tensor_arg_index];
        info.capture_payload = has_dump_arg_flag(dump_arg_mask, sig_idx);
        // TensorInfo (host_build_graph) still carries (raw_shapes, offsets)
        // implicitly describing a row-major-aligned sub-region. Translate to
        // (start_offset, strides[]) on the fly:
        //   strides[d] = prod(raw_shapes[d+1..])
        //   start_offset = Σ offsets[d] · strides[d]
        uint64_t s = 1;
        uint64_t start = 0;
        for (int32_t d = static_cast<int32_t>(t.ndims) - 1; d >= 0 && d < PLATFORM_DUMP_MAX_DIMS; --d) {
            info.shapes[d] = t.shapes[d];
            info.strides[d] = static_cast<int32_t>(s);
            start += static_cast<uint64_t>(t.offsets[d]) * s;
            s *= t.raw_shapes[d];
        }
        info.start_offset = start;
        dump_arg_record(thread_idx, info);
        tensor_arg_index++;
    }
}

/**
 * Initialize args dump.
 *
 * Sets up per-thread DumpBufferState pointers and pops initial
 * metadata buffers from each thread's free_queue.
 *
 * @param num_dump_threads Number of scheduling threads that will dump args
 * @param level This invocation's selection from the published Runtime descriptor
 */
void dump_args_init(int num_dump_threads, DumpArgsLevel level);

/**
 * Record a single dumped arg.
 *
 * Copies tensor data from GM to the thread's arena, appends a
 * ArgsDumpRecord to the current metadata buffer. Switches
 * buffers when full via the SPSC free_queue.
 *
 * When metadata buffers are temporarily exhausted, old dump metadata may be
 * overwritten so execution can continue without losing the active buffer.
 *
 * @param thread_idx Scheduling thread index
 * @param info ChipTensor metadata and identification
 * @return 0 on success or intentional drop, -1 only when dump state is unavailable
 */
int dump_arg_record(int thread_idx, const ArgsDumpInfo &info);

/**
 * Flush remaining args dump data for a thread.
 *
 * Marks non-empty metadata buffers as ready and enqueues them
 * for host collection.
 *
 * @param thread_idx Thread index
 */
void dump_args_flush(int thread_idx);

/**
 * Name this run's terminal bank — the address of its first producer entry,
 * resolved by the host from the identity that reserved it.
 *
 * One producer per AICPU thread, so the bank holds `PLATFORM_MAX_AICPU_THREADS`
 * entries and a producer adds only its own thread index. A zero address is the
 * default path: nothing is published and the host reads what it reads today.
 *
 * C linkage because the sim runner reaches it by `dlsym` into the AICPU SO,
 * the same way it reaches the other per-run diagnostic bases.
 */
extern "C" void set_platform_dump_args_run_terminal(uint64_t bank);

/**
 * Settle one producer thread's accounting for this run into its terminal
 * entry, after every path that can still change one of its counters.
 *
 * The payload cursors are deliberately absent from it: `published_payload_count`
 * and `completed_payload_count` are lifetime cursors that arena reuse depends
 * on, so this run's payload share is counted separately rather than derived by
 * differencing them.
 *
 * @param thread_idx Thread index
 */
void dump_args_close_run(int thread_idx);

#endif
