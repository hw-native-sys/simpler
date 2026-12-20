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
 *     temporary buffer. The original and bound arguments share indices.
 *   - Copies orchestration SO to device memory
 *   - Sets up runtime state for device orchestration
 *
 * copy_in_run_inputs_impl:
 *   - Copies IN/INOUT tensors H2D into the bound buffers (pure
 *     OUTPUT tensors are skipped), and rejects an input with no usable
 *     endpoint rather than passing over it
 *
 * copy_back_run_outputs_impl:
 *   - Reads the device-side status of a failed run that reached a stream
 *   - Copies OUTPUT/INOUT tensors back from device to host (read-only inputs
 *     are skipped). Releases nothing
 *
 * release_run_bindings_impl:
 *   - Ends the borrow of the accepted arguments. The platform owns the staging block.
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
#include "tensormap_and_ringbuffer/host/worker_layout.h"
#include "host/raii_scope_guard.h"
#include "common/host_api.h"
#include "utils/device_arena.h"
#include "utils/retained_temp_bump.h"
#include "utils/temp_buffer_plan.h"
#include "utils/program_tensor_args.h"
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

// Helper: return current time in milliseconds
static int64_t _now_ms() {
    struct timeval tv;
    gettimeofday(&tv, nullptr);
    return static_cast<int64_t>(tv.tv_sec) * 1000 + tv.tv_usec / 1000;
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
    return runtime_status_from_error_codes(orch_error_code, sched_error_code);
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

extern "C" int prepared_run_config_compatible_impl(const HostApi *api) {
    // The worker fixes ring capacities. Binding a successor leaves an
    // initialized arena untouched until its ordered device entry.
    return api != nullptr;
}

// Device tensors pass through. Each nonempty host tensor borrows a slice
// from the slot's retained buffer, including outputs that skip copy-in.
// copy_in_run_inputs_impl transfers the input bytes after binding succeeds.
static bool bind_device_args(const ChipStorageTaskArgs *orch_args, RetainedTempBump &bump, ChipStorageTaskArgs *out) {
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
        size_t size = static_cast<size_t>(t.nbytes());
        if (size == 0) {
            t.buffer.addr = 0;
            out->add_tensor(t);
            continue;
        }

        void *dev_ptr = bump.acquire(size);
        if (dev_ptr == nullptr) {
            LOG_ERROR(
                "Retained temp buffer slice miss for tensor %d: bytes=%zu offset=%zu capacity=%zu", i, size,
                bump.next_offset(), bump.capacity()
            );
            return false;
        }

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

static int bind_runtime_arena(Runtime *runtime, const HostApi *api, const WorkerLayout &layout) {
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
        runtime->scope_stats_capacity_.values = layout.scope_stats;
    }
    return 0;
}

extern "C" int runtime_initialize_worker(const HostApi *api, const WorkerLayout *layout) {
    if (api == nullptr || layout == nullptr) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    return bind_runtime_arena(nullptr, api, *layout);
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
    const ArgDirection *signature, int sig_count, const WorkerLayout *layout
) {
    if (runtime == nullptr) {
        LOG_ERROR("Runtime pointer is null");
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    runtime->scope_stats_capacity_ = {};
    if (layout == nullptr) return PTO_RUNTIME_ERR_INVALID_STATE;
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
    runtime->clear_host_args();

    int64_t t_total_start = _now_ms();

    RetainedTempBump bump;
    const size_t required_temp_bytes = packed_temp_bytes(orch_args);
    if (const int rc = bump.begin_status(api, required_temp_bytes); rc != 0) {
        return rc;
    }

    auto bind_cleanup = RAIIScopeGuard([&]() {
        runtime->scope_stats_capacity_ = {};
    });

    ChipStorageTaskArgs device_args;
    if (!bind_device_args(orch_args, bump, &device_args)) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }

    apply_orch_sched_env_flags(runtime);

    int64_t t_prebuilt_start = _now_ms();
    if (const int rc = bind_runtime_arena(runtime, api, *layout); rc != 0) return rc;
    runtime->set_orch_args(device_args);
    if (required_temp_bytes != 0) runtime->bind_host_args(*orch_args, signature, sig_count);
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

// TMR stages the run's input bytes after binding their addresses.
extern "C" int copy_in_run_inputs_impl(const Runtime *runtime, const HostApi *api) {
    if (runtime == nullptr || api == nullptr) {
        LOG_ERROR("copy_in_run_inputs_impl: null runtime or HostApi");
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    const int rc = copy_in_host_inputs(*runtime, *api);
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
    runtime->clear_host_args();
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
        rc = copy_back_host_outputs(*runtime, *api);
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
