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
#include <vector>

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
    // Orchestration runs on the device, so this run's own content is confined to
    // its task args. The three pooled regions are built and uploaded once per
    // callable sizing and then served from the prebuilt-arena cache
    // (build_and_cache_prebuilt_arena runs only on a miss), so a run reuses the
    // instance the previous run left behind.
    //
    // One shared scratch serves any number of runs because the AICPU stream is a
    // FIFO and that order is transitive: a run ordered behind the run ahead of
    // it is ordered behind everything that run was ordered behind. So
    // `pipeline_depth` declares no limit either — what bounds concurrency here
    // is the per-run task-args region, and a context gets one of those per set
    // it was granted.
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
 * cores, and destroys the runtime context, all across its own span.
 *
 * a2a3 submits every run on one persistent AICPU + AICore stream pair, and the
 * two streams carry different halves of the ordering:
 *
 *   - The successor's AICore work waits on an *event*: its stream takes
 *     `aclrtStreamWaitEvent` on the predecessor's whole-operator boundary, and
 *     records a proof event immediately behind that wait so the predecessor can
 *     retire its own boundary without awaiting this run's kernels.
 *   - The successor's AICPU op is ordered by the *queue*: a stream is a FIFO,
 *     and the predecessor's AICPU payload, its own-AICore-boundary wait, its
 *     whole-operator marker and its boundary record all sit ahead of it. So the
 *     arena reset cannot be dispatched until the predecessor's own AICore kernel
 *     has ended, which is what the single shared instance needs.
 *
 * That second half is sound only behind a boundary covering both of the
 * predecessor's kernels, and only such a boundary is offered: the own-AICore
 * wait is queued *after* the AICPU payload — the AICPU kernel spins in the
 * handshake until the AICore workers publish, so holding its launch behind its
 * own AICore kernel's end would deadlock the pair — and a predecessor that
 * published no whole-operator boundary is refused as a join target.
 *
 * The bind cannot rewrite those regions beside a live run either:
 * `prepared_run_config_compatible_impl` below answers yes only on a
 * prebuilt-arena-cache hit, where the bind writes no device byte, and the only
 * code that builds or uploads the arena image runs on a miss, which the
 * platform refuses while a predecessor holds the bank.
 */
extern "C" int joined_native_launch_supported_impl(void) { return 1; }

extern "C" int joined_diagnostic_launch_supported_impl(void) {
    // The five device owners can hold two runs open on this runtime. Every
    // producer stamps the run epoch its AICPU op was launched with onto the
    // buffer it publishes, and settles that run's own accounting into the
    // terminal bank its pipeline slot reserves, so the host tells the two
    // apart by identity rather than by arrival order.
    //
    // The ordering above is what makes that sufficient here: a successor's
    // AICPU op cannot begin before its predecessor's has returned, so the two
    // runs' device producers never record at the same instant. Only their host
    // collection overlaps.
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

// The ring sizes were once settable process-wide through PTO2_RING_TASK_WINDOW /
// PTO2_RING_HEAP / PTO2_RING_DEP_POOL. They are per task now, through
// CallConfig.runtime_env, and nothing reads those names. Exporting one is
// therefore a silent misconfiguration -- the run takes the compile-time default
// and the requested sizing appears nowhere -- so it is reported once per bind.
static void warn_on_retired_ring_env() {
    static constexpr const char *kRetired[] = {"PTO2_RING_TASK_WINDOW", "PTO2_RING_HEAP", "PTO2_RING_DEP_POOL"};
    for (const char *name : kRetired) {
        if (std::getenv(name) != nullptr) {
            LOG_WARN("%s is no longer read; size the rings per task via CallConfig.runtime_env", name);
        }
    }
}

// ring_task_window / ring_heap / ring_dep_pool point into the #pragma pack(1)
// RuntimeEnv wire struct (call_config.h), so their uint64_t entries are only
// byte-aligned — runtime_env sits at offset 28 in CallConfig (after 7 int32_t),
// i.e. 4-byte but not 8-byte aligned. Reading them as `base[idx]` is an
// unaligned 8-byte load: UB, and fatal under UBSan (-fsanitize=alignment). Copy
// the bytes out instead. A null base means "no per-task overrides" -> 0 (unset).
static uint64_t read_ring_override(const uint64_t *base, int idx) {
    if (base == nullptr) {
        return 0;
    }
    uint64_t value;
    std::memcpy(&value, base + idx, sizeof(value));
    return value;
}

// Each of ring_task_window / ring_heap / ring_dep_pool is a per-ring array of
// CHIP_MAX_RING_DEPTH entries (0 = unset). A per-ring entry wins over the
// compile-time default, and there is nothing between them: sizing is per task.
// A "size all rings the same" request arrives already broadcast to every entry
// by the caller.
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

    warn_on_retired_ring_env();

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
        if (cleanup.run_epoch == api->run_epoch()) {
            LOG_ERROR(
                "Run retirement: epoch=%llu core_error=%d async_error=%d cores=%u/%u drained=%u complete=%u "
                "source=%u core=%d task=0x%llx",
                static_cast<unsigned long long>(cleanup.run_epoch), cleanup.core_error, cleanup.async_error,
                cleanup.released_cores, cleanup.expected_cores, cleanup.drained_conditions, cleanup.complete,
                cleanup.source, cleanup.core, static_cast<unsigned long long>(cleanup.task_token)
            );
        }
    }
    int32_t orch_error_code = host_header->orch_error_code.load(std::memory_order_relaxed);
    int32_t sched_error_code = host_header->sched_error_code.load(std::memory_order_relaxed);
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

// Effective ring sizing for one (callable_id, config): the input half of the
// arena description. Resolved once per config from per-task overrides + env +
// compile-time defaults; depends on nothing that varies per run.
struct ArenaSizingConfig {
    uint64_t task_window_sizes[CHIP_MAX_RING_DEPTH];
    uint64_t heap_sizes[CHIP_MAX_RING_DEPTH];
    int32_t dep_pool_capacities[CHIP_MAX_RING_DEPTH];
};

// The three device regions one bind commits, in bytes. Derived from ring
// sizing alone, so a config resolves to the same three numbers whichever entry
// asks: the program path hands them to setup_static_arena, kernel-mode init
// declares them as its resource requirements.
struct ArenaStaticSizes {
    uint64_t total_heap;
    uint64_t sm_size;
    uint64_t runtime_image_size;
};

// Device pointers to the per-Worker static pools that DeviceRunner keeps alive
// across runs (freed in DeviceRunner::finalize(), never in tensor_leases_).
struct StaticArenaPtrs {
    void *gm_heap;
    void *gm_sm;
    void *runtime_arena_dev;
};

struct PrebuiltRuntimeArenaCacheProbe {
    uint64_t hash{0};
    std::vector<uint8_t> serialized_key{};
};

static void hash_mix_u64(uint64_t *hash, uint64_t value) {
    constexpr uint64_t kFnvPrime = 1099511628211ULL;
    for (int i = 0; i < 8; i++) {
        *hash ^= (value >> (i * 8)) & 0xff;
        *hash *= kFnvPrime;
    }
}

static void append_cache_key_u64(std::vector<uint8_t> *out, uint64_t value) {
    for (int i = 0; i < 8; i++) {
        out->push_back(static_cast<uint8_t>((value >> (i * 8)) & 0xff));
    }
}

static PrebuiltRuntimeArenaCacheProbe make_prebuilt_runtime_arena_cache_probe(const ArenaSizingConfig &sizing) {
    PrebuiltRuntimeArenaCacheProbe probe;
    uint64_t hash = 1469598103934665603ULL;
    probe.serialized_key.reserve(CHIP_MAX_RING_DEPTH * 3 * sizeof(uint64_t));
    for (int r = 0; r < CHIP_MAX_RING_DEPTH; r++) {
        hash_mix_u64(&hash, sizing.task_window_sizes[r]);
        append_cache_key_u64(&probe.serialized_key, sizing.task_window_sizes[r]);
        hash_mix_u64(&hash, sizing.heap_sizes[r]);
        append_cache_key_u64(&probe.serialized_key, sizing.heap_sizes[r]);
        hash_mix_u64(&hash, static_cast<uint32_t>(sizing.dep_pool_capacities[r]));
        append_cache_key_u64(&probe.serialized_key, static_cast<uint32_t>(sizing.dep_pool_capacities[r]));
    }
    probe.hash = hash;
    return probe;
}

static bool resolve_arena_sizing(
    const uint64_t *ring_task_window, const uint64_t *ring_heap, const uint64_t *ring_dep_pool, ArenaSizingConfig *out
);

extern "C" int prepared_run_config_compatible_impl(
    const HostApi *api, const uint64_t *ring_task_window, const uint64_t *ring_heap, const uint64_t *ring_dep_pool
) {
    if (api == nullptr) return PTO_RUNTIME_ERR_INTERNAL;

    ArenaSizingConfig sizing;
    if (!resolve_arena_sizing(ring_task_window, ring_heap, ring_dep_pool, &sizing)) return PTO_RUNTIME_ERR_INTERNAL;

    PrebuiltRuntimeArenaCacheProbe probe = make_prebuilt_runtime_arena_cache_probe(sizing);
    void *gm_heap = nullptr;
    void *gm_sm = nullptr;
    void *runtime_arena = nullptr;
    size_t runtime_offset = 0;
    const void *image = nullptr;
    size_t image_size = 0;
    return api->lookup_prebuilt_runtime_arena_cache(
               probe.hash, probe.serialized_key.data(), probe.serialized_key.size(), &gm_heap, &gm_sm, &runtime_arena,
               &runtime_offset, &image, &image_size
           ) ?
               1 :
               0;
}

// per-(cid,config): resolve the cache-key sizing knobs. Pure host parsing over
// per-task overrides and compile-time defaults. Derived
// allocation sizes are computed only on cache miss.
static bool resolve_arena_sizing(
    const uint64_t *ring_task_window, const uint64_t *ring_heap, const uint64_t *ring_dep_pool, ArenaSizingConfig *out
) {
    if (!resolve_ring_config(
            ring_task_window, ring_heap, ring_dep_pool, out->task_window_sizes, out->heap_sizes,
            out->dep_pool_capacities
        )) {
        return false;
    }
    const std::string task_window_log = format_ring_array(out->task_window_sizes);
    const std::string heap_log = format_ring_array(out->heap_sizes);
    const std::string dep_pool_log = format_ring_array(out->dep_pool_capacities);
    LOG_INFO(
        "Ring buffer sizes: task_window=%s heap=%s dep_pool=%s", task_window_log.c_str(), heap_log.c_str(),
        dep_pool_log.c_str()
    );

    return true;
}

static bool derive_arena_static_sizes(const ArenaSizingConfig &sizing, ArenaStaticSizes *out) {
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

    DeviceArena sizing_arena;  // discarded; only its computed arena_size is read
    const RuntimeArenaLayout layout =
        runtime_reserve_layout(sizing_arena, sizing.task_window_sizes, sizing.heap_sizes, sizing.dep_pool_capacities);
    if (layout.offsets.arena_size > max_usable) {
        LOG_ERROR("Runtime image size leaves no room for base alignment");
        return false;
    }
    out->runtime_image_size = layout.offsets.arena_size;
    return true;
}

extern "C" int build_kernel_pipeline_contract_impl(const CallConfig *config, PipelineContract *out) {
    if (out == nullptr) return PTO_RUNTIME_ERR_INTERNAL;
    if (config == nullptr) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;

    // The same two steps the program bind path runs, so both entries accept the
    // same configs and request the same three sizes.
    ArenaSizingConfig sizing;
    if (!resolve_arena_sizing(
            config->runtime_env.ring_task_window, config->runtime_env.ring_heap, config->runtime_env.ring_dep_pool,
            &sizing
        )) {
        return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    }
    ArenaStaticSizes sizes;
    if (!derive_arena_static_sizes(sizing, &sizes)) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;

    // TASK_ARGS covers this runtime's current per-run host argument storage and
    // nothing else. A full device publication needs more than this — banked
    // launch state and device KernelArgs, handshake and domain control, a
    // graph's stable update slot with its versions and staging, and resident
    // profiling metadata — each of which is accounted for where it is
    // established. These six entries are not a complete capacity manifest.
    const PipelineContract candidate = {
        PTO_PIPELINE_CONTRACT_ABI_VERSION,
        6,
        2,
        {
            {PTO_PIPELINE_TASK_ARGS, PTO_PIPELINE_DELIVERED, sizeof(ChipStorageTaskArgs)},
            {PTO_PIPELINE_GM_HEAP, PTO_PIPELINE_SCRATCH, sizes.total_heap},
            {PTO_PIPELINE_GM_SM, PTO_PIPELINE_SCRATCH, sizes.sm_size},
            {PTO_PIPELINE_RUNTIME_IMAGE, PTO_PIPELINE_SCRATCH, sizes.runtime_image_size},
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

// per-run: latch the env-driven orchestrator/scheduler hand-off flags onto the
// runtime. Behavior-only env reads (no new gates); kept here so the args and
// image steps stay free of unrelated state.
static void apply_orch_sched_env_flags(Runtime *runtime) {
    const char *serial_env = std::getenv("SIMPLER_TMR_SERIAL_ORCH_SCHED_ENABLE");
    runtime->dev.serial_orch_sched =
        serial_env && (serial_env[0] == '1' || serial_env[0] == 't' || serial_env[0] == 'T');
    LOG_INFO(
        "Serial orchestrator-to-scheduler start gate: %s", runtime->dev.serial_orch_sched ? "enabled" : "disabled"
    );
}

// per-(cid,config): reserve and acquire the static device pools. GM heap, shared memory
// shared memory, and the prebuilt runtime arena all live in one backing
// allocation; setup_static_arena reserves the three regions and commits in one
// shot, at the sizes derive_arena_static_sizes already resolved. Idempotent
// across runs — the pools are owned by DeviceRunner and freed in
// DeviceRunner::finalize().
static int ensure_static_arenas(const HostApi *api, const ArenaStaticSizes &sizes, StaticArenaPtrs *out) {
    int64_t t_setup_start = _now_ms();
    if (const int rc = api->setup_static_arena(sizes.total_heap, sizes.sm_size, sizes.runtime_image_size); rc != 0) {
        return rc;
    }
    int64_t t_setup_end = _now_ms();

    int64_t t_heap_start = _now_ms();
    out->gm_heap = api->acquire_pooled_gm_heap();
    int64_t t_heap_end = _now_ms();
    if (out->gm_heap == nullptr) {
        LOG_ERROR("Failed to acquire pooled GM heap");
        return PTO_RUNTIME_ERR_INTERNAL;
    }

    int64_t t_sm_start = _now_ms();
    out->gm_sm = api->acquire_pooled_gm_sm();
    int64_t t_sm_end = _now_ms();
    if (out->gm_sm == nullptr) {
        LOG_ERROR("Failed to acquire pooled shared memory");
        return PTO_RUNTIME_ERR_INTERNAL;
    }

    out->runtime_arena_dev = api->acquire_pooled_runtime_arena();
    if (out->runtime_arena_dev == nullptr) {
        LOG_ERROR("Failed to acquire pooled runtime arena");
        return PTO_RUNTIME_ERR_INTERNAL;
    }

    LOG_INFO("TIMING: static_arena_setup = %" PRId64 "ms", t_setup_end - t_setup_start);
    LOG_INFO("TIMING: gm_heap_acquire = %" PRId64 "ms", t_heap_end - t_heap_start);
    LOG_INFO("TIMING: shared_mem_acquire = %" PRId64 "ms", t_sm_end - t_sm_start);
    return 0;
}

// per-(cid,config): build the prebuilt runtime-arena image on host. Pure host
// work — touches no device memory, only `host_arena` (owned by the caller so
// the image outlives this call until the upload) and the device *addresses* in
// `ptrs` (stored, never dereferenced).
//
// We pre-compute every byte the AICPU's runtime arena would otherwise have to
// write at boot: layout offsets, sub-structure init data, and pointers back to
// the SM / GM heap. AICPU boot then becomes attach + wire (cheap pointer fixup)
// + sm_handle->init (SM reset) + a handful of device-only field fixups.
//
// The layout is stashed inside the image (rt->prebuilt_layout) so the AICPU can
// recover every arena-internal offset after the rtMemcpy. Returns the layout
// via `out_layout`; the runtime-arena device base travels separately on the
// host Runtime (set on the cache-hit path), since the AICPU needs that pointer
// *before* it can dereference the image.
static bool build_runtime_image(
    const ArenaSizingConfig &sizing, const ArenaStaticSizes &sizes, const StaticArenaPtrs &ptrs,
    DeviceArena *host_arena, RuntimeArenaLayout *out_layout
) {
    RuntimeArenaLayout layout =
        runtime_reserve_layout(*host_arena, sizing.task_window_sizes, sizing.heap_sizes, sizing.dep_pool_capacities);
    if (!build_prepared_run_layout(layout.sizing, layout.prepared) || layout.prepared.sm_bytes != sizes.sm_size ||
        layout.prepared.heap_bytes != sizes.total_heap) {
        LOG_ERROR("Invalid prebuilt runtime layout");
        return false;
    }
    if (host_arena->commit(DeviceArena::kDefaultBaseAlign) == nullptr) {
        LOG_ERROR("Failed to commit host arena for prebuilt runtime image");
        return false;
    }

    RuntimeContext *rt = runtime_init_data_from_layout(
        *host_arena, layout, MODE_EXECUTE, ptrs.gm_sm, sizes.sm_size, ptrs.gm_heap, sizing.heap_sizes
    );
    if (rt == nullptr) {
        LOG_ERROR("runtime_init_data_from_layout failed");
        return false;
    }
    runtime_wire_arena_pointers(*host_arena, layout, rt);
    rt->prebuilt_layout = layout;
    auto *bootstrap = runtime_arena_bootstrap(host_arena->base(), layout.offsets.off_runtime);
    ::new (bootstrap) RuntimeArenaBootstrap{layout, reinterpret_cast<uint64_t>(ptrs.gm_heap), 1};

    *out_layout = layout;
    return true;
}

static simpler::dfx::scope_stats_runs::Capacities
scope_stats_capacities(const ArenaSizingKey &sizing, int32_t pool_size) {
    static_assert(CHIP_MAX_RING_DEPTH == SCOPE_STATS_MAX_RING_DEPTH);
    simpler::dfx::scope_stats_runs::Capacities caps;
    for (int r = 0; r < CHIP_MAX_RING_DEPTH; r++) {
        caps.task_window[r] = static_cast<int32_t>(sizing.task_window_sizes[r]);
        caps.heap[r] = sizing.heap_sizes[r];
        caps.dep_pool[r] = sizing.dep_pool_capacities[r];
    }
    caps.tensormap = pool_size;
    return caps;
}

static simpler::dfx::scope_stats_runs::Capacities scope_stats_capacities(const RuntimeArenaLayout &layout) {
    return scope_stats_capacities(layout.sizing, layout.offsets.orch.tensor_map.pool_size);
}

// The platform owns initialization and backing-lifetime proofs. It may reuse
// an initialized image or retain a snapshot for ordered publication.
static int stage_runtime_image(const HostApi *api, void *target, const void *source, size_t bytes) {
    const HostMetadataRegion region{target, source, bytes};
    const int rc = api->stage_launch_metadata(&region, 1);
    return rc > 0 ? PTO_RUNTIME_ERR_INTERNAL : rc;
}

static int bind_cached_runtime_image(
    Runtime *runtime, const HostApi *api, const PrebuiltRuntimeArenaCacheProbe &probe,
    const ChipStorageTaskArgs &device_args
) {
    void *gm_heap = nullptr;
    void *sm_ptr = nullptr;
    void *runtime_arena_dev = nullptr;
    size_t runtime_off = 0;
    const void *cached_image = nullptr;
    size_t cached_image_size = 0;
    bool cache_hit = api->lookup_prebuilt_runtime_arena_cache(
        probe.hash, probe.serialized_key.data(), probe.serialized_key.size(), &gm_heap, &sm_ptr, &runtime_arena_dev,
        &runtime_off, &cached_image, &cached_image_size
    );
    if (!cache_hit) {
        return 1;
    }

    // The cache retains the host image copied into this arena. Its layout is
    // immutable even while a predecessor executes against the device image.
    if (cached_image == nullptr || runtime_off > cached_image_size ||
        sizeof(RuntimeContext) > cached_image_size - runtime_off) {
        LOG_ERROR("Cached runtime arena has no complete host layout");
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    const char *image_layout =
        static_cast<const char *>(cached_image) + runtime_off + offsetof(RuntimeContext, prebuilt_layout);
    const char *image_offsets = image_layout + offsetof(RuntimeArenaLayout, offsets);
    size_t arena_size;
    std::memcpy(&arena_size, image_offsets + offsetof(ArenaOffsets, arena_size), sizeof(arena_size));
    if (arena_size != cached_image_size) {
        LOG_ERROR("Cached runtime image size differs from its layout");
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    const int stage_rc = stage_runtime_image(api, runtime_arena_dev, cached_image, cached_image_size);
    if (stage_rc != 0) return stage_rc;

    ArenaSizingKey sizing;
    std::memcpy(&sizing, image_layout + offsetof(RuntimeArenaLayout, sizing), sizeof(sizing));
    int32_t pool_size;
    constexpr size_t pool_off = offsetof(ArenaOffsets, orch) + offsetof(OrchestratorLayout, tensor_map) +
                                offsetof(ChipTensorMapLayout, pool_size);
    std::memcpy(&pool_size, image_offsets + pool_off, sizeof(pool_size));
    runtime->scope_stats_capacity_.values = scope_stats_capacities(sizing, pool_size);
    runtime->set_orch_args(device_args);
    runtime->set_gm_sm_ptr(sm_ptr);
    runtime->set_prebuilt_arena(runtime_arena_dev, runtime_off);
    return 0;
}

static void store_prebuilt_runtime_image(
    const HostApi *api, const PrebuiltRuntimeArenaCacheProbe &probe, const StaticArenaPtrs &ptrs,
    const RuntimeArenaLayout &layout, const DeviceArena &host_arena
) {
    api->mark_prebuilt_runtime_arena_cached(
        probe.hash, probe.serialized_key.data(), probe.serialized_key.size(), ptrs.gm_heap, ptrs.gm_sm,
        ptrs.runtime_arena_dev, layout.offsets.off_runtime, host_arena.base(), layout.offsets.arena_size
    );
}

// The image is arg-independent. The platform stages or initializes it for a run;
// explicit prewarm publishes immediately. Cache callbacks are best-effort, so the current
// bind receives fresh addresses and layout without requiring a cache round-trip.
static int build_and_cache_prebuilt_arena(
    const HostApi *api, const ArenaSizingConfig &sizing, StaticArenaPtrs *out_ptrs = nullptr,
    RuntimeArenaLayout *out_layout = nullptr, bool for_launch = false
) {
    ArenaStaticSizes sizes;
    if (!derive_arena_static_sizes(sizing, &sizes)) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }

    StaticArenaPtrs ptrs;
    if (const int rc = ensure_static_arenas(api, sizes, &ptrs); rc != 0) {
        return rc;
    }

    DeviceArena host_arena;  // libc malloc backend; owns the image until upload
    RuntimeArenaLayout layout;
    if (!build_runtime_image(sizing, sizes, ptrs, &host_arena, &layout)) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }

    const int rc_upload =
        for_launch ? stage_runtime_image(api, ptrs.runtime_arena_dev, host_arena.base(), layout.offsets.arena_size) :
                     api->copy_to_device(ptrs.runtime_arena_dev, host_arena.base(), layout.offsets.arena_size);
    if (rc_upload != 0) {
        LOG_ERROR("Prebuilt runtime arena publication failed (rc=%d)", rc_upload);
        return for_launch ? rc_upload : PTO_RUNTIME_ERR_INTERNAL;
    }

    PrebuiltRuntimeArenaCacheProbe probe = make_prebuilt_runtime_arena_cache_probe(sizing);
    store_prebuilt_runtime_image(api, probe, ptrs, layout, host_arena);
    if (out_ptrs != nullptr) {
        *out_ptrs = ptrs;
    }
    if (out_layout != nullptr) {
        *out_layout = layout;
    }
    return 0;
}

/**
 * This runtime resolves a kernel entry from the CoreCallable object the
 * dispatch path is handed, so its registration blocks carry the object table
 * alone and no resolved-entry view is built for them.
 */
extern "C" bool runtime_uses_callable_entry_table_impl() { return false; }

/**
 * Per-run binding: build device-side argument storage (tensor copy-out, GM
 * heap, shared memory) and publish it to the runtime. Assumes the
 * callable-side state (kernel binaries, orch SO bytes, func/config names)
 * is already populated by register_callable_impl.
 *
 * Splitting this from register_callable_impl matches the per-callable_id
 * design: register/run invokes this every call, while the prep
 * half runs only once per callable_id.
 *
 * Orchestrates the three lifecycles behind the bind: per-config arena sizing
 * (resolve_arena_sizing) + per-run args (copy_in_device_args) + the prebuilt
 * runtime-arena image (build_and_cache_prebuilt_arena on a cache miss, then
 * bind_cached_runtime_image wires the pointers onto the runtime).
 *
 * @param runtime    Pointer to pre-constructed Runtime
 * @param orch_args  Separated tensor/scalar arguments for this run
 * @return 0 on success, -1 on failure
 */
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

    ArenaSizingConfig sizing;
    if (!resolve_arena_sizing(ring_task_window, ring_heap, ring_dep_pool, &sizing)) {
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
    {
        STRACE("chip.run.bind.prebuilt");
        PrebuiltRuntimeArenaCacheProbe cache_probe = make_prebuilt_runtime_arena_cache_probe(sizing);
        int cache_rc = bind_cached_runtime_image(runtime, api, cache_probe, device_args);
        if (cache_rc < 0) {
            return cache_rc;
        }
        if (cache_rc != 0) {
            // Both cache paths snapshot their own image for launch. A later
            // cache hit does not depend on this run ever being launched.
            StaticArenaPtrs ptrs;
            RuntimeArenaLayout layout;
            if (const int rc = build_and_cache_prebuilt_arena(api, sizing, &ptrs, &layout, true); rc != 0) {
                return rc;
            }
            runtime->set_orch_args(device_args);
            runtime->set_gm_sm_ptr(ptrs.gm_sm);
            runtime->set_prebuilt_arena(ptrs.runtime_arena_dev, layout.offsets.off_runtime);
            runtime->scope_stats_capacity_.values = scope_stats_capacities(layout);
        }
    }
    int64_t t_prebuilt_end = _now_ms();

    LOG_INFO("Device orchestration ready: %d tensors + %d scalars", tensor_count, scalar_count);

    int64_t t_total_end = _now_ms();
    LOG_INFO("TIMING: prebuilt_runtime_arena = %" PRId64 "ms", t_prebuilt_end - t_prebuilt_start);
    LOG_INFO("TIMING: total_bind = %" PRId64 "ms", t_total_end - t_total_start);

    bind_cleanup.dismiss();
    return 0;
}

/**
 * Eagerly populate the prebuilt runtime-arena cache for a run config, so the
 * first bind_callable_to_runtime_impl with the same sizing hits the cache and
 * skips the (~800ms) build + upload. Config-only: no callable, no per-run args
 * — the arena image depends solely on the ring sizing. Requires the device to
 * be initialized (pooled-arena device_malloc + rtMemcpy need a live context).
 *
 * @return 0 on success, -1 on failure
 */
extern "C" int prewarm_config_impl(
    const HostApi *api, const uint64_t *ring_task_window, const uint64_t *ring_heap, const uint64_t *ring_dep_pool
) {
    if (api == nullptr) {
        LOG_ERROR("HostApi pointer is null");
        return PTO_RUNTIME_ERR_INTERNAL;
    }

    ArenaSizingConfig sizing;
    if (!resolve_arena_sizing(ring_task_window, ring_heap, ring_dep_pool, &sizing)) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }

    STRACE("chip.prewarm.build");
    return build_and_cache_prebuilt_arena(api, sizing);
}

/**
 * Publish the device write a run's bind prepared. Nothing to do for this runtime.
 *
 * Bind snapshots the complete arena image through stage_launch_metadata while
 * its local or cached host source is valid. The platform owns that snapshot and
 * publishes it on the ordered launch stream before the descriptor and entry.
 */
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
            log_kernel_validation(host_header.kernel_failure, api->run_epoch());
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
// device, so it exports simpler_aicpu_register_callable; the common AICPU loader
// queries this so it carries no runtime-specific symbol knowledge.
extern "C" const char *const *runtime_extra_aicpu_symbols(size_t *count) {
    static const char *const kExtra[] = {"simpler_aicpu_register_callable"};
    if (count != nullptr) {
        *count = sizeof(kExtra) / sizeof(kExtra[0]);
    }
    return kExtra;
}
