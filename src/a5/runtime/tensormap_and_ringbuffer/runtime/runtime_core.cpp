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
 * Runtime core implementation
 *
 * Implements the unified runtime API that combines orchestrator and scheduler.
 *
 * Based on: docs/RUNTIME_LOGIC.md
 */

#include "runtime_core.h"

#include "common/endpoint_failure_identity.h"
#include "aicpu/worker_chip_orch_endpoint.h"

static_assert(static_cast<uint32_t>(WorkerChipEndpointErrorKind::NONE) == 0);
static_assert(static_cast<uint32_t>(WorkerChipEndpointErrorKind::BAD_DESCRIPTOR) == 1);
static_assert(static_cast<uint32_t>(WorkerChipEndpointErrorKind::OUT_OF_BOUNDS) == 2);
static_assert(static_cast<uint32_t>(WorkerChipEndpointErrorKind::SIGNAL_TIMEOUT) == 3);
static_assert(static_cast<uint32_t>(WorkerChipEndpointErrorKind::SIGNAL_PROTOCOL) == 4);
static_assert(static_cast<uint32_t>(WorkerChipEndpointErrorKind::LOCAL_OPERATION) == 5);
static_assert(static_cast<uint32_t>(WorkerChipEndpointOp::INIT) == 1);
static_assert(static_cast<uint32_t>(WorkerChipEndpointOp::COUNTER_ADDR) == 2);
static_assert(static_cast<uint32_t>(WorkerChipEndpointOp::PAYLOAD_READ) == 3);
static_assert(static_cast<uint32_t>(WorkerChipEndpointOp::PAYLOAD_WRITE) == 4);
static_assert(static_cast<uint32_t>(WorkerChipEndpointOp::SIGNAL_NOTIFY) == 5);
static_assert(static_cast<uint32_t>(WorkerChipEndpointOp::SIGNAL_TEST) == 6);
static_assert(static_cast<uint32_t>(WorkerChipEndpointOp::SIGNAL_WAIT) == 7);

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>

#include "aicpu/device_time.h"
#include "common/platform_config.h"  // PLATFORM_PROF_SYS_CNT_FREQ (data-wait deadline)
#include "common/unified_log.h"
#include "spin_hint.h"  // PLATFORM_TENSOR_DATA_WAIT_TIMEOUT_MS (platform-variant data-wait budget)
#include "tensormap_and_ringbuffer/task_id.h"
#if SIMPLER_DFX
#include "aicpu/scope_stats_collector_aicpu.h"
#endif

// Weak fallback for HOST .so builds (never called, but satisfies linker).
// The AICPU build links the strong symbol from platform/.../device_time.cpp.
// Hidden visibility prevents HOST .so from polluting global symbol table.
__attribute__((weak, visibility("hidden"))) uint64_t get_sys_cnt_aicpu() { return 0; }

static constexpr uint64_t TENSOR_DATA_TIMEOUT_CYCLES =
    static_cast<uint64_t>(PLATFORM_TENSOR_DATA_WAIT_TIMEOUT_MS) * (PLATFORM_PROF_SYS_CNT_FREQ / 1000);

// =============================================================================
// Orchestration Ops Table (function-pointer dispatch for orchestration .so)
// =============================================================================

static TaskOutputTensors
submit_task_impl(RuntimeContext *rt, const MixedKernels &mixed_kernels, const CoreTaskArgs &args) {
    return rt->orchestrator.submit_task(mixed_kernels, args);
}

static TaskOutputTensors alloc_tensors_impl(RuntimeContext *rt, const CoreTaskArgs &args) {
    return rt->orchestrator.alloc_tensors(args);
}

static TaskOutputTensors submit_dummy_task_impl(RuntimeContext *rt, const CoreTaskArgs &args) {
    return rt->orchestrator.submit_dummy_task(args);
}

void rt_scope_begin(RuntimeContext *rt) {
    ScopeMode mode = rt->pending_scope_mode;
    rt->pending_scope_mode = ScopeMode::AUTO;
    rt->orchestrator.begin_scope(mode);
}

void rt_scope_end(RuntimeContext *rt) { rt->orchestrator.end_scope(); }

void rt_orchestration_done(RuntimeContext *rt) { rt->orchestrator.mark_done(); }

static bool is_fatal_impl(RuntimeContext *rt) { return rt->orchestrator.fatal; }

void rt_report_fatal(RuntimeContext *rt, int32_t error_code, const char *func, const char *fmt, ...) {
    va_list args;
    va_start(args, fmt);
    if (fmt == nullptr || fmt[0] == '\0') {
        rt->orchestrator.report_fatal(error_code, func, nullptr);
    } else {
        char message[1024];
        vsnprintf(message, sizeof(message), fmt, args);
        rt->orchestrator.report_fatal(error_code, func, "%s", message);
    }
    va_end(args);
}

// Wait for all producers of this tensor to be safe for data access.
// Checks owner metadata (lifecycle anchor) and OverlapMap (modifier writers),
// then every task the caller declared in `deps`.
// For reads: wait until each producer COMPLETED (done writing).
// For writes: also wait until retained consumers done reading
//   (consumer low bits of fanout_refcount >= consumer count, excluding the
//    bit31 scope reference).
// Uses cycle-based timeout (checked every 1024 spins).
// Returns false on timeout or invalid declared dependency (sets orch.fatal).
MAYBE_UNINITIALIZED_BEGIN
static bool wait_for_tensor_ready(
    RuntimeContext *rt, const simpler::tmr::Tensor &tensor, bool wait_for_consumers, const TaskId *deps,
    uint32_t dep_count, const char *caller
) {
    TaskId owner = tensor.owner_task_id;
    OrchestratorState &orch = rt->orchestrator;

    // A declared dependency names a task that already exists in this run, so
    // check the whole list before any wait: an invalid entry must be reported
    // without blocking on the valid ones.
    if (dep_count > 0 && deps == nullptr) {
        orch.report_fatal(SIMPLER_ERROR_INVALID_ARGS, caller, "deps is null with dep_count=%u", dep_count);
        return false;
    }
    for (uint32_t i = 0; i < dep_count; i++) {
        TaskId dep = deps[i];
        if (!dep.is_valid() || dep.ring() >= CHIP_MAX_RING_DEPTH || dep.local_id() < 0) {
            orch.report_fatal(
                SIMPLER_ERROR_INVALID_ARGS, caller, "deps[%u]=0x%llx is not a valid task id", i,
                (unsigned long long)TaskId::to_uint64(dep)
            );
            return false;
        }
        int32_t task_head = orch.rings[dep.ring()].task_allocator.task_head();
        if (dep.local_id() >= task_head) {
            orch.report_fatal(
                SIMPLER_ERROR_INVALID_ARGS, caller,
                "deps[%u] names task (ring=%u, local=%d), but only %d tasks were submitted on that ring", i,
                static_cast<unsigned>(dep.ring()), dep.local_id(), task_head
            );
            return false;
        }
    }

    // Segmented wait: collect up to kSegmentCap producer slots, then flush by
    // spinning on each. When the segment fills, we wait for the accumulated
    // batch before continuing to gather more. Dedup is per-segment only; a
    // producer that appears in two segments is waited on twice, which is
    // idempotent (task_state is monotonic) and only adds one atomic load on
    // the second encounter.
    constexpr int kSegmentCap = 64;
    const ChipTaskSlotState *seg[kSegmentCap];
    int seg_count = 0;
    bool failed = false;

    auto wait_one_producer = [&](const ChipTaskSlotState &slot, int64_t declared_dep_index = -1) {
        uint8_t ring_id = slot.ring_id;
        int32_t local_id = slot.task->task_id.local_id();
        uint64_t t0 = get_sys_cnt_aicpu();
        int32_t spin_count = 0;
        while (slot.task_state.load(std::memory_order_acquire) < CHIP_TASK_COMPLETED) {
            SPIN_WAIT_HINT();
            if ((++spin_count & 1023) == 0) {
                // A fatal latched elsewhere breaks this wait; cold path only.
                if (orch.sm_header->orch_error_code.load(std::memory_order_acquire) != SIMPLER_ERROR_NONE) {
                    failed = true;
                    return;
                }
                if (get_sys_cnt_aicpu() - t0 > TENSOR_DATA_TIMEOUT_CYCLES) {
                    // Carry the owning task and the state actually observed:
                    // report_fatal's line may be the only record a caller sees,
                    // and ring/local alone do not say which wait failed.
                    orch.report_fatal(
                        SIMPLER_ERROR_TENSOR_WAIT_TIMEOUT, caller,
                        "Timeout (%llu cycles): producer (ring=%d, local=%d) not completed "
                        "[owner_task=0x%llx declared_dep_index=%lld waited_task=0x%llx task_state=%d]",
                        (unsigned long long)TENSOR_DATA_TIMEOUT_CYCLES, ring_id, local_id,
                        (unsigned long long)TaskId::to_uint64(owner), (long long)declared_dep_index,
                        (unsigned long long)TaskId::to_uint64(slot.task->task_id),
                        (int)slot.task_state.load(std::memory_order_relaxed)
                    );
                    failed = true;
                    return;
                }
            }
        }
    };

    auto wait_one_consumers = [&](const ChipTaskSlotState &slot, int64_t declared_dep_index = -1) {
        uint8_t ring_id = slot.ring_id;
        int32_t local_id = slot.task->task_id.local_id();
        uint64_t t0 = get_sys_cnt_aicpu();
        int32_t spin_count = 0;
        while ((slot.fanout_refcount.load(std::memory_order_acquire) & ~FANOUT_SCOPE_BIT) <
               (slot.fanout_count & ~FANOUT_SCOPE_BIT)) {
            SPIN_WAIT_HINT();
            if ((++spin_count & 1023) == 0) {
                // A fatal latched elsewhere breaks this wait; cold path only.
                if (orch.sm_header->orch_error_code.load(std::memory_order_acquire) != SIMPLER_ERROR_NONE) {
                    failed = true;
                    return;
                }
                if (get_sys_cnt_aicpu() - t0 > TENSOR_DATA_TIMEOUT_CYCLES) {
                    // Re-read both sides with the same ordering the loop
                    // condition used, so the reported fanout is the one the
                    // timeout was actually judged on.
                    uint32_t refcount = slot.fanout_refcount.load(std::memory_order_acquire) & ~FANOUT_SCOPE_BIT;
                    uint32_t needed = slot.fanout_count & ~FANOUT_SCOPE_BIT;
                    orch.report_fatal(
                        SIMPLER_ERROR_TENSOR_WAIT_TIMEOUT, caller,
                        "Timeout (%llu cycles): consumers of producer (ring=%d, local=%d) not done "
                        "[owner_task=0x%llx declared_dep_index=%lld waited_task=0x%llx fanout=%u/%u]",
                        (unsigned long long)TENSOR_DATA_TIMEOUT_CYCLES, ring_id, local_id,
                        (unsigned long long)TaskId::to_uint64(owner), (long long)declared_dep_index,
                        (unsigned long long)TaskId::to_uint64(slot.task->task_id), refcount, needed
                    );
                    failed = true;
                    return;
                }
            }
        }
    };

    auto flush_segment = [&]() {
        for (int i = 0; i < seg_count; i++) {
            wait_one_producer(*seg[i]);
            if (failed) return;
            if (!wait_for_consumers) continue;
            wait_one_consumers(*seg[i]);
            if (failed) return;
        }
        seg_count = 0;
    };

    auto try_push = [&](const ChipTaskSlotState &s) {
        for (int j = 0; j < seg_count; j++) {
            if (seg[j] == &s) return;  // per-segment dedup
        }
        if (seg_count == kSegmentCap) {
            flush_segment();
            if (failed) return;
        }
        seg[seg_count++] = &s;
    };

    auto do_wait = [&]() {
        // Step A: creator retention — read owner directly from tensor metadata
        if (owner.is_valid()) {
            auto &s = orch.sm_header->rings[owner.ring()].get_slot_state_by_task_id(owner.local_id());
            try_push(s);
            if (failed) return;
        }

        // Step B: modifier writer lookup (OverlapMap), direct callback
        orch.tensor_map.lookup(tensor, [&](ChipTensorMapEntry &entry, OverlapStatus) -> bool {
            TaskId pid = entry.producer_task_id;
            auto &s = orch.sm_header->rings[pid.ring()].get_slot_state_by_task_id(pid.local_id());
            try_push(s);
            return !failed;
        });
        if (failed) return;
        flush_segment();
    };

    do_wait();
    if (failed) return false;

    // A declared task whose slot no longer carries it has been consumed and
    // rebound to a newer submission; consumption implies completion, so there
    // is nothing left to wait for.
    for (uint32_t i = 0; i < dep_count; i++) {
        TaskId dep = deps[i];
        SharedMemoryRingHeader &ring = orch.sm_header->rings[dep.ring()];
        int32_t local_id = dep.local_id();
        if (ring.fc.last_task_alive.load(std::memory_order_acquire) > local_id) continue;
        ChipTaskSlotState &slot = ring.get_slot_state_by_task_id(local_id);
        if (slot.task == nullptr || slot.task->task_id.local_id() != local_id) continue;
        wait_one_producer(slot, i);
        if (failed) return false;
        if (!wait_for_consumers) continue;
        wait_one_consumers(slot, i);
        if (failed) return false;
    }

    return true;
}
MAYBE_UNINITIALIZED_END

uint64_t get_tensor_data(
    RuntimeContext *rt, const simpler::tmr::Tensor &tensor, uint32_t ndims, const uint32_t indices[],
    const simpler::tmr::TaskId *deps, uint32_t dep_count
) {
    if (tensor.address_space != AddressSpace::DEVICE) {
        rt->orchestrator.report_fatal(
            SIMPLER_ERROR_INVALID_ARGS, __FUNCTION__, "device orchestration cannot access HOST tensors"
        );
        return 0;
    }
    if (tensor.buffer.addr == 0) {
        unified_log_error(
            __FUNCTION__, "get_tensor_data: buffer not allocated (addr=0). "
                          "Use the simpler::tmr::Tensor returned by add_output(TensorCreateInfo) after submit returns."
        );
        return 0;
    }

    if (!wait_for_tensor_ready(rt, tensor, false, deps, dep_count, __FUNCTION__)) {
        return 0;
    }

    uint64_t flat_offset = tensor.compute_flat_offset(indices, ndims);
    uint64_t elem_size = get_element_size(tensor.dtype);
    const void *ptr = reinterpret_cast<const void *>(tensor.buffer.addr + flat_offset * elem_size);
    uint64_t result = 0;
    memcpy(&result, ptr, elem_size);
    return result;
}

void set_tensor_data(
    RuntimeContext *rt, const simpler::tmr::Tensor &tensor, uint32_t ndims, const uint32_t indices[], uint64_t value,
    const simpler::tmr::TaskId *deps, uint32_t dep_count
) {
    if (tensor.address_space != AddressSpace::DEVICE) {
        rt->orchestrator.report_fatal(
            SIMPLER_ERROR_INVALID_ARGS, __FUNCTION__, "device orchestration cannot access HOST tensors"
        );
        return;
    }
    if (tensor.buffer.addr == 0) {
        unified_log_error(
            __FUNCTION__, "set_tensor_data: buffer not allocated (addr=0). "
                          "Use the simpler::tmr::Tensor returned by add_output(TensorCreateInfo) after submit returns."
        );
        return;
    }

    // Wait for producer + retained consumers before writing (WAW + WAR safety)
    if (!wait_for_tensor_ready(rt, tensor, true, deps, dep_count, __FUNCTION__)) {
        return;
    }

    uint64_t flat_offset = tensor.compute_flat_offset(indices, ndims);
    uint64_t elem_size = get_element_size(tensor.dtype);
    void *ptr = reinterpret_cast<void *>(tensor.buffer.addr + flat_offset * elem_size);
    memcpy(ptr, &value, elem_size);
}

// Ops-table entry that hands the call-site captured by ScopeGuard to the
// [ScopeStats] collector. The slot is always present in the struct to keep
// the layout stable; at SIMPLER_DFX=0 we fill nullptr so the orchestration
// .so's null-check skips it.
#if SIMPLER_DFX
static void scope_set_site_impl(const char *file, int line) { scope_stats_set_pending_site(file, line); }
#endif

static int32_t available_cluster_count_impl(RuntimeContext *rt) { return rt->orchestrator.total_cluster_count; }
static int32_t available_aiv_count_impl(RuntimeContext *rt) { return rt->orchestrator.total_aiv_count; }

static void
report_endpoint_identity_impl(RuntimeContext * /*rt*/, uint64_t provider_resource_id, uint32_t kind, uint32_t op) {
    endpoint_failure_identity_report(provider_resource_id, kind, op);
}

static const RuntimeOps s_runtime_ops = {
    .submit_task = submit_task_impl,
    .scope_begin = rt_scope_begin,
    .scope_end = rt_scope_end,
    .orchestration_done = rt_orchestration_done,
    .is_fatal = is_fatal_impl,
    .report_fatal = rt_report_fatal,
    .log_error = unified_log_error,
    .log_warn = unified_log_warn,
    .log_timing = unified_log_timing,
    .log_info = unified_log_info,
    .log_debug = unified_log_debug,
    .get_tensor_data = get_tensor_data,
    .set_tensor_data = set_tensor_data,
    .alloc_tensors = alloc_tensors_impl,
    .submit_dummy_task = submit_dummy_task_impl,
    .available_cluster_count = available_cluster_count_impl,
    .available_aiv_count = available_aiv_count_impl,
#if SIMPLER_DFX
    .scope_set_site = scope_set_site_impl,
#else
    .scope_set_site = nullptr,
#endif
    .report_endpoint_identity = report_endpoint_identity_impl,
};

// =============================================================================
// Runtime Lifecycle (AICPU-only fixup)
// =============================================================================
//
// Each invocation starts with an empty failure slot before the reporting callback becomes visible.
void runtime_bind_execution(RuntimeContext *rt, int32_t aic_count, int32_t aiv_count) {
    endpoint_failure_identity_reset();
    rt->ops = &s_runtime_ops;
    rt->orchestrator.total_cluster_count = aic_count;
    rt->orchestrator.total_aiv_count = aiv_count;
}
