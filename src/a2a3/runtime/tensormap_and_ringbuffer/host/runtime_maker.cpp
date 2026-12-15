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
 * tensormap_and_ringbuffer runtime maker (device orchestration).
 *
 * Supports device orchestration where an AICPU thread runs the orchestrator.
 *
 * bind_callable_to_runtime_impl:
 *   - Gives host-memory tensor arguments slices of the pipeline slot's retained
 *     temporary buffer and records one lease each with its transfer directions.
 *     Moves no tensor bytes
 *   - Copies orchestration SO to device memory
 *   - Sets up runtime state for device orchestration
 *
 * copy_in_run_inputs_impl:
 *   - Copies IN/INOUT tensors H2D into the buffers their leases name (pure
 *     OUTPUT tensors are skipped), and rejects an input with no usable
 *     endpoint rather than passing over it
 *
 * copy_back_run_outputs_impl:
 *   - Reads the device-side status of a failed run that reached a stream
 *   - Copies OUTPUT/INOUT tensors back from device to host (read-only inputs
 *     are skipped). Releases nothing
 *
 * release_run_bindings_impl:
 *   - Releases the run's leases. The slices are no-ops: the retained buffer
 *     outlives the run and is freed once at Worker finalization.
 */

#include <stddef.h>
#include <stdint.h>
#include <sys/time.h>

#include <cerrno>
#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <type_traits>

#include "../common/runtime_status.h"
#include "../runtime/runtime_core.h"
#include "../runtime/shared_memory.h"
#include "../runtime/runtime.h"
#include "../../../../common/runtime_status/error_log.h"
#include "../../../../common/task_interface/call_config.h"
#include "../../../../common/worker/runtime_c_api.h"
#include "callable.h"
#include "common/platform_config.h"
#include "common/strace.h"
#include "common/unified_log.h"
#include "runtime_status/kernel_validation_log.h"
#include "tensormap_and_ringbuffer/cancelled_run_result.h"
#include "host/platform_compile_info.h"
#include "host/kernel_pipeline_contract.h"
#include "worker/pipeline_contract.h"
#include "host/raii_scope_guard.h"
#include "common/host_api.h"
#include "utils/device_arena.h"
#include "utils/retained_temp_bump.h"
#include "utils/temp_buffer_plan.h"
#include "utils/program_tensor_args.h"
#include "utils/tensor_lease_copy_in.h"
#include "utils/tensor_lease_release.h"
#include "prepare_callable_common.h"

// This file returns both kinds of negative status — a latched device code
// negated, and PTO_RUNTIME_ERR_* for a host-side failure — so a caller can
// attribute one to a mechanism only while the two bands stay disjoint. The
// second conjunct is the structural half and holds for any latched code; the
// first is a spot check on the highest one this runtime defines, so a new
// four-digit latched code needs the ceiling raised here as well.
static_assert(
    SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED <= PTO_RUNTIME_LATCHED_CODE_MAX &&
        PTO_RUNTIME_ERR_BASE < -PTO_RUNTIME_LATCHED_CODE_MAX,
    "host-side C API codes must stay below the negation of every latched device code"
);

extern "C" const PipelineContract *get_pipeline_contract(void) {
    // Runs deliver separate arguments. AICPU stream ordering lets them
    // share the worker's heap, shared memory and runtime arena.
    static const PipelineContract contract = {
        PTO_PIPELINE_CONTRACT_ABI_VERSION,
        6,
        UINT32_MAX,
        {
            {PTO_PIPELINE_TASK_ARGS, PTO_PIPELINE_DELIVERED, 0},
            {PTO_PIPELINE_GM_HEAP, PTO_PIPELINE_SCRATCH, 0},
            {PTO_PIPELINE_GM_SM, PTO_PIPELINE_SCRATCH, 0},
            {PTO_PIPELINE_RUNTIME_IMAGE, PTO_PIPELINE_SCRATCH, 0},
            {PTO_PIPELINE_AICPU_STREAM, PTO_PIPELINE_EXEC_HANDLE, 0},
            {PTO_PIPELINE_AICORE_STREAM, PTO_PIPELINE_EXEC_HANDLE, 0},
        },
    };
    return &contract;
}

extern "C" int concurrent_native_prepare_supported_impl(void) { return PTO_NATIVE_PREPARE_CONCURRENT; }

extern "C" int peer_cancel_supported_impl(void) { return 1; }

/**
 * One run's native submission may be ordered behind another's on this platform.
 *
 * The three pooled regions above are one instance each, so a successor's AICPU
 * op must not begin before its predecessor's has returned: that op resets the
 * arena, orchestrates and dispatches until every task completes, retires the
 * cores, and releases this invocation's bindings.
 *
 * Only a predecessor with a whole-operator boundary can be joined. Its AICPU
 * stream waits for its own AICore completion after the AICPU payload and
 * before recording that boundary. The payload must launch before this wait
 * so it can complete the handshake with the AICore workers.
 *
 * The successor's AICPU stream (the caller stream when supplied) waits on
 * that boundary and records proof of wait consumption. It then records the
 * entry fork event that the successor's AICore stream waits on. Both kernels
 * are ordered after the predecessor even when the caller streams differ.
 */
extern "C" int joined_native_launch_supported_impl(void) { return 1; }

extern "C" int joined_diagnostic_launch_supported_impl(void) {
    // The device runs in stream order. The host may collect both recordings
    // concurrently because each owns a separate terminal bank.
    return 1;
}

extern "C" int args_dump_capture_supported_impl(void) {
    // An AICPU scheduler thread hands each task to its core and reaps its
    // completion, so `dump_args_for_task` runs at both of a task's own
    // boundaries (scheduler_dispatch.cpp, scheduler_completion.cpp, and the
    // cold path's inline dispatch).
    return 1;
}

static_assert(RUNTIME_ENV_RING_COUNT == CHIP_MAX_RING_DEPTH, "RuntimeEnv ring count must match the runtime ring depth");

// Helper: return current time in milliseconds
static int64_t _now_ms() {
    struct timeval tv;
    gettimeofday(&tv, nullptr);
    return static_cast<int64_t>(tv.tv_sec) * 1000 + tv.tv_usec / 1000;
}

static bool is_power_of_2_u64(uint64_t value) { return value != 0 && (value & (value - 1)) == 0; }

template <typename T>
static std::string format_ring_array(const T (&values)[CHIP_MAX_RING_DEPTH]) {
    std::string out = "[";
    for (int r = 0; r < CHIP_MAX_RING_DEPTH; ++r) {
        if (r != 0) {
            out += ", ";
        }
        out += std::to_string(values[r]);
    }
    out += "]";
    return out;
}

// Bind can receive packed arrays. Copy each entry without assuming alignment.
// Null arrays and zero entries select the compiled defaults.
static uint64_t read_ring_override(const uint64_t *base, int idx) {
    if (base == nullptr) {
        return 0;
    }
    uint64_t value;
    std::memcpy(&value, base + idx, sizeof(value));
    return value;
}

// Worker capacities are already expanded to one entry per ring.
static bool resolve_ring_config(
    const uint64_t *ring_task_window, const uint64_t *ring_heap, const uint64_t *ring_dep_pool,
    uint64_t eff_task_window_sizes[CHIP_MAX_RING_DEPTH], uint64_t eff_heap_sizes[CHIP_MAX_RING_DEPTH],
    int32_t eff_dep_pool_capacities[CHIP_MAX_RING_DEPTH]
) {
    uint64_t dep_pool_values[CHIP_MAX_RING_DEPTH];
    for (int r = 0; r < CHIP_MAX_RING_DEPTH; r++) {
        eff_task_window_sizes[r] = CHIP_TASK_WINDOW_SIZE;
        eff_heap_sizes[r] = CHIP_HEAP_SIZE;
        dep_pool_values[r] = CHIP_DEP_LIST_POOL_SIZE;
    }

    for (int r = 0; r < CHIP_MAX_RING_DEPTH; r++) {
        const uint64_t task_window_override = read_ring_override(ring_task_window, r);
        const uint64_t heap_override = read_ring_override(ring_heap, r);
        const uint64_t dep_pool_override = read_ring_override(ring_dep_pool, r);
        if (task_window_override != 0) {
            eff_task_window_sizes[r] = task_window_override;
        }
        if (heap_override != 0) {
            eff_heap_sizes[r] = heap_override;
        }
        if (dep_pool_override != 0) {
            dep_pool_values[r] = dep_pool_override;
        }

        if (eff_task_window_sizes[r] < 4 || eff_task_window_sizes[r] > static_cast<uint64_t>(INT32_MAX) ||
            !is_power_of_2_u64(eff_task_window_sizes[r])) {
            LOG_ERROR(
                "ring_task_window[%d]=%" PRIu64 " must be a power of 2 in [4, INT32_MAX]", r, eff_task_window_sizes[r]
            );
            return false;
        }
        if (eff_heap_sizes[r] < 1024) {
            LOG_ERROR("ring_heap[%d]=%" PRIu64 " must be >= 1024", r, eff_heap_sizes[r]);
            return false;
        }
        if (dep_pool_values[r] < 4 || dep_pool_values[r] > static_cast<uint64_t>(INT32_MAX)) {
            LOG_ERROR("ring_dep_pool[%d]=%" PRIu64 " must be in [4, INT32_MAX]", r, dep_pool_values[r]);
            return false;
        }
        eff_dep_pool_capacities[r] = static_cast<int32_t>(dep_pool_values[r]);
    }

    return true;
}

/**
 * This run's own error tail, published by its device side into storage the run
 * owns, or 0 when the run published none.
 *
 * Preferred over the shared header because it cannot have been overwritten: the
 * device copied it before its kernel returned, hence before the fence that
 * releases a successor to reset the header. `host_header` receives the tail at
 * its own offset, leaving the rest zeroed, so every field the log lines below
 * read resolves the same way as on the header path.
 */
static int32_t read_published_run_status(const HostApi *api, SharedMemoryHeader *host_header) {
    if (api == nullptr || host_header == nullptr) return 0;
    size_t bytes = 0;
    const void *snapshot = api->run_result(&bytes);
    using Cancelled = TmrCancelledRunResult<SHARED_MEMORY_ERROR_TAIL_BYTES>;
    static_assert(std::is_trivially_copyable_v<KernelErrorDetail> && std::is_standard_layout_v<KernelErrorDetail>);
    static_assert(
        std::is_trivially_copyable_v<kernel_validation::Failure> &&
        std::is_standard_layout_v<kernel_validation::Failure>
    );
    static_assert(std::is_trivially_copyable_v<KernelErrorCleanup> && std::is_standard_layout_v<KernelErrorCleanup>);
    static_assert(std::is_trivially_copyable_v<Cancelled> && std::is_standard_layout_v<Cancelled>);
    if (snapshot == nullptr || (bytes != SHARED_MEMORY_ERROR_TAIL_BYTES && bytes != sizeof(Cancelled))) return 0;
    memcpy(
        reinterpret_cast<uint8_t *>(host_header) + SHARED_MEMORY_ERROR_TAIL_OFFSET, snapshot,
        SHARED_MEMORY_ERROR_TAIL_BYTES
    );
    if (bytes == sizeof(Cancelled)) {
        KernelErrorCleanup cleanup;
        memcpy(
            &cleanup, reinterpret_cast<const uint8_t *>(snapshot) + offsetof(Cancelled, retirement), sizeof(cleanup)
        );
        // The platform validated the whole snapshot before returning its payload.
        LOG_ERROR(
            "Run retirement: core_error=%d async_error=%d cores=%u/%u drained=%u complete=%u "
            "source=%u core=%d task=0x%llx",
            cleanup.core_error, cleanup.async_error, cleanup.released_cores, cleanup.expected_cores,
            cleanup.drained_conditions, cleanup.complete, cleanup.source, cleanup.core,
            static_cast<unsigned long long>(cleanup.task_token)
        );
    }
    int32_t orch_error_code = host_header->orch_error_code.load(std::memory_order_relaxed);
    int32_t sched_error_code = host_header->sched_error_code.load(std::memory_order_relaxed);
    if (orch_error_code == SIMPLER_ERROR_EXPLICIT_ORCH_FATAL) {
        api->record_orch_error(host_header->orch_error_detail);
    }
    return runtime_status_from_error_codes(orch_error_code, sched_error_code);
}

static void release_run_tensor_leases(Runtime *runtime, const HostApi *api) {
    const TensorLeaseReleaseCounts counts = release_tensor_leases(runtime->tensor_leases_, api);
    LOG_DEBUG(
        "Released tensor leases: freed=%d buffer_noop=%d external_noop=%d", counts.freed, counts.buffer_noop,
        counts.external_noop
    );
}

/**
 * Stage the per-callable resources (kernel binaries + orchestration SO) into
 * CallableArtifacts for subsequent per-run binding. Nothing here depends on
 * per-run argument values, so registration runs once per callable_id.
 *
 * @param callable  ChipCallable carrying the orch SO + child kernel binaries
 * @param api       Context-bound platform operations used during registration
 * @param out       Callable-owned artifacts retained across runs
 * @return 0 on success, -1 on failure
 */
extern "C" int register_callable_impl(const ChipCallable *callable, const HostApi *api, CallableArtifacts *out) {
    if (callable == nullptr) {
        LOG_ERROR("Callable pointer is null");
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    if (api == nullptr || out == nullptr) {
        LOG_ERROR("HostApi or out is null");
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    *out = CallableArtifacts{};
    out->signature.assign(callable->signature_, callable->signature_ + callable->sig_count());

    LOG_INFO("Registering %d kernel(s) in register_callable_impl", callable->child_count());
    if (upload_and_collect_child_addrs(
            callable, api, &out->kernel_addrs, &out->chip_buffer_dev, &out->chip_buffer_hash, &out->aicore_image_hash
        ) != 0) {
        LOG_ERROR("Failed to upload ChipCallable buffer");
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    for (const ChildKernelAddr &c : out->kernel_addrs) {
        if (c.func_id < 0 || c.func_id >= CHIP_MAX_FUNC_ID) {
            LOG_ERROR("func_id=%d is out of range [0, %d)", c.func_id, CHIP_MAX_FUNC_ID);
            return PTO_RUNTIME_ERR_INTERNAL;
        }
    }

    const uint8_t *orch_so_binary = static_cast<const uint8_t *>(callable->binary_data());
    size_t orch_so_size = callable->binary_size();

    if (orch_so_binary == nullptr || orch_so_size == 0) {
        LOG_ERROR("Orchestration SO binary is required for device orchestration");
        return PTO_RUNTIME_ERR_INTERNAL;
    }

    out->orch_so_data = orch_so_binary;
    out->orch_so_size = orch_so_size;
    out->func_name = callable->func_name();
    out->config_name = callable->config_name();
    LOG_INFO("Orchestration SO: %zu bytes uploaded (host-only)", orch_so_size);
    return 0;
}

extern "C" int
prepared_run_config_compatible_impl(const HostApi *api, const uint64_t *, const uint64_t *, const uint64_t *) {
    // The worker fixes ring capacities. Binding a successor leaves an
    // initialized arena untouched until its ordered device entry.
    return api != nullptr;
}

struct WorkerArenaLayout {
    uint64_t total_heap;
    uint64_t sm_size;
    RuntimeArenaLayout runtime;
};

static bool resolve_arena_layout(
    const uint64_t *ring_task_window, const uint64_t *ring_heap, const uint64_t *ring_dep_pool, WorkerArenaLayout *out
) {
    ArenaSizingKey sizing;
    if (!resolve_ring_config(
            ring_task_window, ring_heap, ring_dep_pool, sizing.task_window_sizes, sizing.heap_sizes,
            sizing.dep_pool_capacities
        )) {
        return false;
    }
    const std::string task_window_log = format_ring_array(sizing.task_window_sizes);
    const std::string heap_log = format_ring_array(sizing.heap_sizes);
    const std::string dep_pool_log = format_ring_array(sizing.dep_pool_capacities);
    LOG_INFO(
        "Ring buffer sizes: task_window=%s heap=%s dep_pool=%s", task_window_log.c_str(), heap_log.c_str(),
        dep_pool_log.c_str()
    );

    out->total_heap = 0;
    for (int r = 0; r < CHIP_MAX_RING_DEPTH; r++) {
        if (sizing.heap_sizes[r] > std::numeric_limits<uint64_t>::max() - out->total_heap) {
            LOG_ERROR("Total ring heap size overflows uint64_t");
            return false;
        }
        out->total_heap += sizing.heap_sizes[r];
    }
    out->sm_size = SharedMemoryHandle::calculate_size_per_ring(sizing.task_window_sizes);

    uint64_t total_window = 0;
    for (int r = 0; r < CHIP_MAX_RING_DEPTH; r++) {
        total_window += sizing.task_window_sizes[r];
    }
    // OrchestratorLayout stores the sum in int32_t and asserts before narrowing.
    if (total_window > static_cast<uint64_t>(INT32_MAX)) {
        LOG_ERROR("Total task window %" PRIu64 " exceeds the int32 layout bound", total_window);
        return false;
    }

    // A region's committed span is forward-aligned to the arena's base alignment,
    // so a size within that much of SIZE_MAX cannot be committed.
    // Layout has a fixed number of regions; window/dep counts are int32-bounded.
    // Their reserve-only size arithmetic requires the platform's 64-bit size_t.
    static_assert(sizeof(size_t) == sizeof(uint64_t));
    constexpr size_t max_usable = std::numeric_limits<size_t>::max() - (DeviceArena::kDefaultBaseAlign - 1);
    if (out->total_heap > max_usable || out->sm_size > max_usable) {
        LOG_ERROR("Heap or shared-memory size leaves no room for base alignment");
        return false;
    }

    DeviceArena sizing_arena;
    out->runtime =
        runtime_reserve_layout(sizing_arena, sizing.task_window_sizes, sizing.heap_sizes, sizing.dep_pool_capacities);
    if (out->runtime.offsets.arena_size > max_usable) {
        LOG_ERROR("Runtime arena size leaves no room for base alignment");
        return false;
    }
    return true;
}

static bool resolve_worker_arena_layout(const RuntimeEnv *runtime_env, WorkerArenaLayout *layout) {
    return runtime_env != nullptr &&
           resolve_arena_layout(
               runtime_env->ring_task_window, runtime_env->ring_heap, runtime_env->ring_dep_pool, layout
           );
}

extern "C" int validate_program_runtime_env_impl(const RuntimeEnv *runtime_env) {
    WorkerArenaLayout layout;
    return resolve_worker_arena_layout(runtime_env, &layout) ? 0 : PTO_RUNTIME_ERR_INVALID_ARGUMENT;
}

extern "C" int build_kernel_pipeline_contract_impl(const RuntimeEnv *runtime_env, PipelineContract *out) {
    if (out == nullptr) return PTO_RUNTIME_ERR_INTERNAL;
    WorkerArenaLayout layout;
    if (!resolve_worker_arena_layout(runtime_env, &layout)) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;

    // TASK_ARGS covers this runtime's current per-run host argument storage and
    // nothing else. A full device publication needs more than this — banked
    // launch state and device KernelArgs, handshake and domain control, a
    // graph's stable update slot with its versions and staging, and resident
    // profiling metadata — each of which is accounted for where it is
    // established. These six entries are not a complete capacity manifest.
    const PipelineContract candidate = {
        PTO_PIPELINE_CONTRACT_ABI_VERSION,
        6,
        get_pipeline_contract()->pipeline_depth,
        {
            {PTO_PIPELINE_TASK_ARGS, PTO_PIPELINE_DELIVERED, sizeof(ChipStorageTaskArgs)},
            {PTO_PIPELINE_GM_HEAP, PTO_PIPELINE_SCRATCH, layout.total_heap},
            {PTO_PIPELINE_GM_SM, PTO_PIPELINE_SCRATCH, layout.sm_size},
            {PTO_PIPELINE_RUNTIME_IMAGE, PTO_PIPELINE_SCRATCH, layout.runtime.offsets.arena_size},
            {PTO_PIPELINE_AICPU_STREAM, PTO_PIPELINE_EXEC_HANDLE, 0},
            {PTO_PIPELINE_AICORE_STREAM, PTO_PIPELINE_EXEC_HANDLE, 0},
        }
    };
    if (!is_valid_tmr_kernel_pipeline_contract(&candidate)) return PTO_RUNTIME_ERR_INTERNAL;
    *out = candidate;
    return 0;
}

// per-run: the only signature-aware step. Copy the orch args, replacing each
// host tensor pointer with one sliced from the retained temporary buffer, and
// record the host/device pair plus its transfer directions. When `bump` is
// non-null, ordinary non-child tensors are sliced from the runner's retained
// temporary buffer (released as a no-op — the buffer is reused across runs);
// otherwise each is device_malloc'd and freed when the run's bindings are
// released. On failure the partially sliced device_args / tensor_leases_ stay
// owned by the caller's Runtime.
//
// No tensor bytes move here: copy_in_run_inputs_impl copies them, which the
// current adapter calls after this bind returns.
static bool copy_in_device_args(
    Runtime *runtime, const HostApi *api, const ChipStorageTaskArgs *orch_args, const ArgDirection *signature,
    int sig_count, RetainedTempBump *bump, ChipStorageTaskArgs *out
) {
    int tensor_count = orch_args->tensor_count();
    int scalar_count = orch_args->scalar_count();

    int64_t t_args_start = _now_ms();
    STRACE_A("chip.run.bind.args", "");
    for (int i = 0; i < tensor_count; i++) {
        ChipTensor t = orch_args->tensor(i);

        if (t.is_device_memory()) {
            LOG_DEBUG("  ChipTensor %d: child memory, pass-through (0x%" PRIx64 ")", i, t.buffer.addr);
            out->add_tensor(t);
            continue;
        }

        t.address_space = AddressSpace::DEVICE;
        t.transfer = TensorTransfer::NONE;
        void *host_ptr = reinterpret_cast<void *>(static_cast<uintptr_t>(t.buffer.addr));
        size_t size = static_cast<size_t>(t.nbytes());
        if (size == 0) {
            t.buffer.addr = 0;
            out->add_tensor(t);
            continue;
        }

        void *dev_ptr = nullptr;
        TensorReleaseKind release_kind = TensorReleaseKind::Free;
        if (bump != nullptr) {
            dev_ptr = bump->acquire(size);
            release_kind = TensorReleaseKind::BufferNoop;
            if (dev_ptr == nullptr) {
                LOG_ERROR(
                    "Retained temp buffer slice miss for tensor %d: bytes=%zu offset=%zu capacity=%zu", i, size,
                    bump->next_offset(), bump->capacity()
                );
                return false;
            }
        } else {
            dev_ptr = api->device_malloc(size);
        }
        if (dev_ptr == nullptr) {
            LOG_ERROR("Failed to allocate device memory for tensor %d", i);
            return false;
        }

        // Pure write-only OUTPUT buffers are never read by the kernel and hold
        // no meaningful host content, so they need no copy-in — the
        // kernel defines what it writes and any unwritten bytes are undefined.
        // IN / INOUT (read-before-write) are copied in H2D. The copy itself is
        // its own step (copy_in_run_inputs_impl): this settles which buffer each
        // tensor gets, not what is in it.
        bool is_pure_output = (signature != nullptr && i < sig_count && signature[i] == ArgDirection::OUT);
        bool needs_copy_in = !is_pure_output;
        // Read-only INPUT tensors are never written by the kernel, so there is
        // no point copying them back D2H at the end. Index the signature
        // by the orch tensor index `i` (device-space tensors are skipped above
        // but do not consume a separate signature slot — scalars follow the
        // tensor entries). Anything not provably IN keeps the safe default of
        // copying back.
        bool needs_copy_back = !(signature != nullptr && i < sig_count && signature[i] == ArgDirection::IN);
        runtime->tensor_leases_.push_back({host_ptr, dev_ptr, size, needs_copy_in, needs_copy_back, release_kind});
        LOG_DEBUG("  ChipTensor %d: %zu bytes at %p", i, size, dev_ptr);

        t.buffer.addr = reinterpret_cast<uint64_t>(dev_ptr);
        out->add_tensor(t);
    }
    for (int i = 0; i < scalar_count; i++) {
        out->add_scalar(orch_args->scalar(i));
    }
    int64_t t_args_end = _now_ms();
    LOG_INFO("TIMING: args_slice = %" PRId64 "ms", t_args_end - t_args_start);
    return true;
}

static void apply_orch_sched_env_flags(Runtime *runtime) {
    const char *serial_env = std::getenv("SIMPLER_TMR_SERIAL_ORCH_SCHED_ENABLE");
    runtime->dev.serial_orch_sched =
        serial_env && (serial_env[0] == '1' || serial_env[0] == 't' || serial_env[0] == 'T');
    LOG_INFO(
        "Serial orchestrator-to-scheduler start gate: %s", runtime->dev.serial_orch_sched ? "enabled" : "disabled"
    );
}

static simpler::dfx::scope_stats_runs::Capacities scope_stats_capacities(const RuntimeArenaLayout &layout) {
    static_assert(CHIP_MAX_RING_DEPTH == SCOPE_STATS_MAX_RING_DEPTH);
    simpler::dfx::scope_stats_runs::Capacities caps;
    for (int r = 0; r < CHIP_MAX_RING_DEPTH; r++) {
        caps.task_window[r] = static_cast<int32_t>(layout.sizing.task_window_sizes[r]);
        caps.heap[r] = layout.sizing.heap_sizes[r];
        caps.dep_pool[r] = layout.sizing.dep_pool_capacities[r];
    }
    caps.tensormap = layout.offsets.orch.tensor_map.pool_size;
    return caps;
}

static int bind_runtime_arena(Runtime *runtime, const HostApi *api, const WorkerArenaLayout &layout) {
    STRACE("chip.run.bind.prebuilt");
    int64_t t_setup_start = _now_ms();
    if (const int rc = api->setup_static_arena(layout.total_heap, layout.sm_size, layout.runtime.offsets.arena_size);
        rc != 0) {
        return rc;
    }
    int64_t t_setup_end = _now_ms();

    int64_t t_heap_start = _now_ms();
    void *const gm_heap = api->acquire_pooled_gm_heap();
    int64_t t_heap_end = _now_ms();
    if (gm_heap == nullptr) {
        LOG_ERROR("Failed to acquire pooled GM heap");
        return PTO_RUNTIME_ERR_INTERNAL;
    }

    int64_t t_sm_start = _now_ms();
    void *const gm_sm = api->acquire_pooled_gm_sm();
    int64_t t_sm_end = _now_ms();
    if (gm_sm == nullptr) {
        LOG_ERROR("Failed to acquire pooled shared memory");
        return PTO_RUNTIME_ERR_INTERNAL;
    }

    void *const runtime_arena_dev = api->acquire_pooled_runtime_arena();
    if (runtime_arena_dev == nullptr) {
        LOG_ERROR("Failed to acquire pooled runtime arena");
        return PTO_RUNTIME_ERR_INTERNAL;
    }

    LOG_INFO("TIMING: static_arena_setup = %" PRId64 "ms", t_setup_end - t_setup_start);
    LOG_INFO("TIMING: gm_heap_acquire = %" PRId64 "ms", t_heap_end - t_heap_start);
    LOG_INFO("TIMING: shared_mem_acquire = %" PRId64 "ms", t_sm_end - t_sm_start);

    const RuntimeInstanceArgs args{
        reinterpret_cast<uint64_t>(runtime_arena_dev), reinterpret_cast<uint64_t>(gm_sm),
        reinterpret_cast<uint64_t>(gm_heap), layout.runtime
    };
    if (const int rc = api->initialize_runtime_arena(&args, sizeof(args)); rc != 0) return rc;

    if (runtime) {
        runtime->set_gm_sm_ptr(gm_sm);
        runtime->set_prebuilt_arena(runtime_arena_dev, layout.runtime.offsets.off_runtime);
        runtime->scope_stats_capacity_.values = scope_stats_capacities(layout.runtime);
    }
    return 0;
}

extern "C" int runtime_initialize_worker(const HostApi *api, const RuntimeEnv *env) {
    WorkerArenaLayout layout;
    if (!resolve_worker_arena_layout(env, &layout)) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    return bind_runtime_arena(nullptr, api, layout);
}

// The simulator shares the runtime implementation with the device.
extern "C" int runtime_create_sim_instance(const void *args, size_t bytes) {
    if (!args || bytes != sizeof(RuntimeInstanceArgs)) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    return runtime_create_instance(*static_cast<const RuntimeInstanceArgs *>(args));
}

/**
 * This runtime resolves a kernel entry from the CoreCallable object the
 * dispatch path is handed, so its registration blocks carry the object table
 * alone and no resolved-entry view is built for them.
 */
extern "C" bool runtime_uses_callable_entry_table_impl() { return false; }

extern "C" int bind_callable_to_runtime_impl(
    Runtime *runtime, const HostApi *api, const ChipStorageTaskArgs *orch_args, void *host_orch_func_ptr,
    const ArgDirection *signature, int sig_count, const uint64_t *ring_task_window, const uint64_t *ring_heap,
    const uint64_t *ring_dep_pool
) {
    if (runtime == nullptr) {
        LOG_ERROR("Runtime pointer is null");
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    runtime->scope_stats_capacity_ = {};
    if (api == nullptr) {
        LOG_ERROR("HostApi pointer is null");
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    if (orch_args == nullptr) {
        LOG_ERROR("orch_args pointer is null");
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    const int transfer_status = validate_program_tensor_transfers(orch_args, false, signature, sig_count);
    if (transfer_status != 0) return transfer_status;
    // trb runs orchestration on the device — there is no host-side orch
    // function pointer to invoke. The c_api signature accepts one for
    // symmetry with hbg; assert the trb-side invariant here.
    if (host_orch_func_ptr != nullptr) {
        LOG_ERROR("bind_callable_to_runtime_impl: trb does not accept a host_orch_func_ptr");
        return PTO_RUNTIME_ERR_INTERNAL;
    }

    int tensor_count = orch_args->tensor_count();
    int scalar_count = orch_args->scalar_count();
    LOG_INFO("RT2 bind: %d tensors + %d scalars, device orchestration mode", tensor_count, scalar_count);
    runtime->tensor_leases_.clear();

    int64_t t_total_start = _now_ms();

    WorkerArenaLayout layout;
    if (!resolve_arena_layout(ring_task_window, ring_heap, ring_dep_pool, &layout)) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }

    // The retained temporary buffer is always used on the trb path — it is an
    // internal allocation optimization, not user-facing config. Every host
    // runtime provides the uniform HostApiOps table. The buffer itself lives on
    // the runner across runs; here we grow it to this run's packed size and
    // bump-slice from it.
    RetainedTempBump bump;
    const size_t required_temp_bytes = packed_temp_bytes(orch_args);
    if (const int rc = bump.begin_status(api, required_temp_bytes); rc != 0) {
        return rc;
    }

    auto bind_cleanup = RAIIScopeGuard([&]() {
        runtime->scope_stats_capacity_ = {};
        release_run_tensor_leases(runtime, api);
    });

    ChipStorageTaskArgs device_args;
    if (!copy_in_device_args(runtime, api, orch_args, signature, sig_count, &bump, &device_args)) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }

    apply_orch_sched_env_flags(runtime);

    int64_t t_prebuilt_start = _now_ms();
    if (const int rc = bind_runtime_arena(runtime, api, layout); rc != 0) return rc;
    runtime->set_orch_args(device_args);
    int64_t t_prebuilt_end = _now_ms();

    LOG_INFO("Device orchestration ready: %d tensors + %d scalars", tensor_count, scalar_count);

    int64_t t_total_end = _now_ms();
    LOG_INFO("TIMING: prebuilt_runtime_arena = %" PRId64 "ms", t_prebuilt_end - t_prebuilt_start);
    LOG_INFO("TIMING: total_bind = %" PRId64 "ms", t_total_end - t_total_start);

    bind_cleanup.dismiss();
    return 0;
}

// Instance construction completes before any execution can be submitted.
extern "C" int publish_run_image_impl(Runtime * /*runtime*/, const HostApi * /*api*/) { return 0; }

/**
 * Stage one run's inputs into the device buffers its leases already name.
 *
 * Separate from the bind so that a run's input bytes are its own: the bind
 * settles which device buffer each caller tensor gets, and this settles what is
 * in it. An input-bearing lease with no usable endpoint fails here rather than
 * being passed over, which would launch the run against whatever its device
 * buffer already held.
 */
extern "C" int copy_in_run_inputs_impl(const Runtime *runtime, const HostApi *api) {
    if (runtime == nullptr || api == nullptr) {
        LOG_ERROR("copy_in_run_inputs_impl: null runtime or HostApi");
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    const int rc = copy_in_tensor_leases(runtime->tensor_leases_, api);
    if (rc != 0) {
        LOG_ERROR("Failed to stage this run's input tensors: %d", rc);
    }
    return rc;
}

/**
 * Release the tensor bindings the bind recorded.
 *
 * Its own entry rather than the tail of the copy-back, so that reading a run's
 * results and retiring the device memory behind them are separately orderable.
 */
extern "C" int release_run_bindings_impl(Runtime *runtime, const HostApi *api) {
    if (runtime == nullptr || api == nullptr) {
        LOG_ERROR("release_run_bindings_impl: null runtime or HostApi");
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    release_run_tensor_leases(runtime, api);
    return 0;
}

/**
 * Inspect one run's results.
 *
 * This function:
 * 1. Reads the device-side runtime status when the run failed on the device
 * 2. Copies written tensors from device back to host
 *
 * It releases nothing; `release_run_bindings_impl` ends the bindings it reads.
 *
 * @param runtime       Pointer to Runtime
 * @param execution_rc  Device-runner drain status after successful enqueue,
 *                      or enqueue status on failure
 * @param launched      Nonzero when this run reached a stream, and its
 *                      device-side status is therefore readable
 * @return 0 on success, -1 on failure
 */
extern "C" int copy_back_run_outputs_impl(const Runtime *runtime, const HostApi *api, int execution_rc, int launched) {
    if (runtime == nullptr && execution_rc == 0) {
        LOG_ERROR("Runtime pointer is null");
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    if (api == nullptr) {
        LOG_ERROR("HostApi pointer is null");
        return PTO_RUNTIME_ERR_INTERNAL;
    }

    int rc = 0;

    LOG_INFO("=== Copying Results Back to Host ===");

    // Copy all recorded tensors from device back to host
    const TensorLease *tensor_leases = runtime != nullptr ? runtime->tensor_leases_.data() : nullptr;
    int tensor_lease_count = runtime != nullptr ? static_cast<int>(runtime->tensor_leases_.size()) : 0;

    LOG_INFO("ChipTensor leases to process: %d", tensor_lease_count);

    bool skip_tensor_copy_back = execution_rc != 0;
    int32_t runtime_status = 0;
    SharedMemoryHeader host_header;
    memset(&host_header, 0, sizeof(host_header));

    // This run's own published record, and only that. It is device state, so it
    // is readable only for a run that reached a stream: a run that failed before
    // launch published nothing and its shared memory belongs to whoever ran
    // there last.
    //
    // The shared memory header is not read. It is one instance across runs, so a
    // launched successor resets and refills it as soon as this run's boundary
    // releases it — and that boundary is the same fence that lets this host call
    // proceed, so there is no window here in which the header is still this
    // run's. Both platforms serving this runtime — onboard and sim — hand each
    // pipeline slot its own epoch-stamped result region instead, and the device
    // side publishes into it before its kernel returns, hence before that
    // fence. A run that published none keeps the execution error its caller
    // already holds, which is a status without the device-side detail rather
    // than a success.
    if (execution_rc != 0 && launched != 0) {
        runtime_status = read_published_run_status(api, &host_header);
        if (runtime_status == 0) {
            LOG_WARN(
                "this run published no terminal record; its execution status stands and the device-side detail is "
                "in the device log"
            );
        }
    }
    if (runtime_status != 0) {
        int32_t orch_error_code = host_header.orch_error_code.load(std::memory_order_relaxed);
        int32_t sched_error_code = host_header.sched_error_code.load(std::memory_order_relaxed);
        LOG_RUNTIME_FAILURE(orch_error_code, sched_error_code, runtime_status);
        if (host_header.kernel_failure.code == orch_error_code || host_header.kernel_failure.code == sched_error_code)
            log_kernel_validation(host_header.kernel_failure);
        // A scheduler no-progress timeout (code 100) carries a device-classified
        // sub-reason + locators so the failure line is self-diagnosing without a
        // device-log dive. The full stall snapshot stays in the device log / plog.
        if (sched_error_code == SIMPLER_ERROR_SCHEDULER_TIMEOUT) {
            int32_t detail = host_header.sched_stall_detail.load(std::memory_order_acquire);
            LOG_ERROR(
                "scheduler timeout sub_class=%s (detail=%d) completed=%d/%d running=%d ready=%d waiting=%d "
                "async_wait=%d "
                "orch_done=%d stuck_task_id=0x%" PRIx64 " stuck_core=%d",
                stall_detail_name(detail), detail, host_header.sched_stall_completed.load(std::memory_order_relaxed),
                host_header.sched_stall_total.load(std::memory_order_relaxed),
                host_header.sched_stall_cnt_running.load(std::memory_order_relaxed),
                host_header.sched_stall_cnt_ready.load(std::memory_order_relaxed),
                host_header.sched_stall_cnt_waiting.load(std::memory_order_relaxed),
                host_header.sched_stall_cnt_async_wait.load(std::memory_order_relaxed),
                host_header.sched_stall_orch_done.load(std::memory_order_relaxed),
                TaskId::to_uint64(host_header.sched_stall_task_id.load(std::memory_order_relaxed)),
                host_header.sched_stall_core.load(std::memory_order_relaxed)
            );
        }
    }

    if (skip_tensor_copy_back) {
        LOG_WARN("Skipping tensor copy-back because execution failed");
    } else {
        for (int i = 0; i < tensor_lease_count; i++) {
            const TensorLease &lease = tensor_leases[i];

            // Skip if device pointer is null
            if (lease.dev_ptr == nullptr) {
                LOG_WARN("ChipTensor %d has null device pointer, skipping", i);
                continue;
            }

            // If host pointer is null, this is a device-only allocation (no copy-back)
            if (lease.host_ptr == nullptr) {
                LOG_DEBUG("ChipTensor %d: device-only allocation (no copy-back)", i);
                continue;
            }

            // Read-only INPUT tensors were uploaded H2D but the kernel never
            // wrote them — copying them back (potentially ~GB) is pure waste.
            // They are still released through release_kind below.
            if (!lease.needs_copy_back) {
                LOG_DEBUG("ChipTensor %d: read-only input, skipping copy-back", i);
                continue;
            }

            int copy_rc = api->copy_from_device(lease.host_ptr, lease.dev_ptr, lease.size);
            if (copy_rc != 0) {
                LOG_ERROR("Failed to copy tensor %d from device: %d", i, copy_rc);
                rc = copy_rc;
            } else {
                LOG_DEBUG("ChipTensor %d: %zu bytes copied to host", i, lease.size);
            }
        }
    }

    LOG_INFO("=== Result Copy-Back Complete ===");

    return rc;
}

// Extra AICPU entry symbols this runtime exports beyond the base
// {simpler_aicpu_exec, simpler_aicpu_init}. TMARB resolves orchestration on the
// device and constructs its own instances. The common AICPU loader
// queries this so it carries no runtime-specific symbol knowledge.
extern "C" const char *const *runtime_extra_aicpu_symbols(size_t *count) {
    static const char *const kExtra[] = {"simpler_aicpu_init_instance", "simpler_aicpu_register_callable"};
    if (count != nullptr) {
        *count = sizeof(kExtra) / sizeof(kExtra[0]);
    }
    return kExtra;
}
